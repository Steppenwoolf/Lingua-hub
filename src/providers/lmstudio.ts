import { config } from '../config.js';
import { ProviderUnavailableError, type TranslateResponse } from './types.js';

interface LmV1LoadedInstance {
  id: string;
}

interface LmV1ModelEntry {
  key?: string;
  id?: string;
  loaded_instances?: LmV1LoadedInstance[];
}

interface LmV1ModelsResponse {
  models?: LmV1ModelEntry[];
}

interface LmChatCompletionResponse {
  choices?: Array<{
    message?: {
      content?: string;
    };
  }>;
}

export type VramPriority = 'high' | 'low';

interface QueueItem<T> {
  fn: () => Promise<T>;
  resolve: (value: T) => void;
  reject: (err: unknown) => void;
}

let offlineUntil = 0;
let vramActive = false;
const highQueue: Array<QueueItem<unknown>> = [];
const lowQueue: Array<QueueItem<unknown>> = [];

export function isLmStudioOnline(): boolean {
  return Date.now() >= offlineUntil;
}

function markOffline(): void {
  offlineUntil = Date.now() + config.LM_COOLDOWN_MS;
}

function drainVramQueue(): void {
  if (vramActive) return;
  const next = highQueue.shift() ?? lowQueue.shift();
  if (!next) return;
  vramActive = true;
  next
    .fn()
    .then(next.resolve, next.reject)
    .finally(() => {
      vramActive = false;
      drainVramQueue();
    });
}

const MAX_LOW_QUEUE = 10;

function withVramLock<T>(fn: () => Promise<T>, priority: VramPriority = 'high', signal?: AbortSignal): Promise<T> {
  if (signal?.aborted) {
    return Promise.reject(new ProviderUnavailableError('lm_studio', 'Request aborted before queuing'));
  }
  if (priority === 'low' && lowQueue.length >= MAX_LOW_QUEUE) {
    return Promise.reject(new ProviderUnavailableError('lm_studio', 'Low-priority VRAM queue is full'));
  }
  return new Promise<T>((resolve, reject) => {
    const item: QueueItem<unknown> = {
      fn: fn as () => Promise<unknown>,
      resolve: resolve as (value: unknown) => void,
      reject,
    };
    const queue = priority === 'high' ? highQueue : lowQueue;
    queue.push(item);

    if (signal) {
      const onAbort = () => {
        const idx = queue.indexOf(item);
        if (idx !== -1) {
          queue.splice(idx, 1);
          reject(new ProviderUnavailableError('lm_studio', 'Request aborted while queued'));
        }
      };
      signal.addEventListener('abort', onAbort, { once: true });
    }

    drainVramQueue();
  });
}

async function postModelLifecycle(path: string, body: Record<string, unknown>): Promise<boolean> {
  try {
    const res = await fetch(`${config.LM_STUDIO_BASE_URL}${path}`, {
      method: 'POST',
      signal: AbortSignal.timeout(config.LM_REQUEST_TIMEOUT_MS),
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const text = await res.text().catch(() => '');
    let parsed: Record<string, unknown> | null = null;
    try {
      parsed = text ? (JSON.parse(text) as Record<string, unknown>) : null;
    } catch {
      parsed = null;
    }
    if (!res.ok || (parsed && parsed.error)) {
      console.warn(`[lmstudio] ${path} failed (${res.status}): ${text.slice(0, 240)}`);
      return false;
    }
    return true;
  } catch (err) {
    console.warn(`[lmstudio] ${path} error: ${String(err)}`);
    return false;
  }
}

async function fetchV1Models(): Promise<LmV1ModelEntry[]> {
  let modelsRes: Response;
  try {
    modelsRes = await fetch(`${config.LM_STUDIO_BASE_URL}/api/v1/models`, {
      method: 'GET',
      signal: AbortSignal.timeout(config.LM_CONNECT_TIMEOUT_MS),
    });
  } catch (err) {
    markOffline();
    throw new ProviderUnavailableError('lm_studio', `LM Studio unreachable: ${String(err)}`);
  }

  if (!modelsRes.ok) {
    markOffline();
    throw new ProviderUnavailableError('lm_studio', `LM Studio /api/v1/models HTTP ${modelsRes.status}`);
  }

  const parsed = (await modelsRes.json()) as LmV1ModelsResponse;
  return Array.isArray(parsed.models) ? parsed.models : [];
}

/**
 * Ensures ONLY targetModel is loaded in VRAM via native LM Studio v1 lifecycle API.
 * Unloads all other loaded instances first and waits until VRAM clears before loading targetModel.
 */
async function ensureTranslationModelLoaded(targetModel: string = config.LM_STUDIO_MODEL): Promise<string> {
  const models = await fetchV1Models();

  const targetInstances: string[] = [];
  const otherInstances: string[] = [];
  for (const m of models) {
    const modelKey = (m.key || m.id || '').trim();
    const instances = Array.isArray(m.loaded_instances) ? m.loaded_instances : [];
    for (const inst of instances) {
      if (!inst?.id) continue;
      if (modelKey === targetModel || inst.id === targetModel) {
        targetInstances.push(inst.id);
      } else {
        otherInstances.push(inst.id);
      }
    }
  }

  // Unload extra duplicate instances of targetModel if any, plus all other models
  const toUnload = [...otherInstances, ...targetInstances.slice(1)];
  for (const instId of toUnload) {
    const ok = await postModelLifecycle('/api/v1/models/unload', { instance_id: instId });
    if (!ok) {
      throw new ProviderUnavailableError('lm_studio', `Failed to unload LM Studio model instance: ${instId}`);
    }
  }

  // Wait for LM Studio to reflect unloaded state and reclaim ROCm VRAM before loading next model
  if (toUnload.length > 0) {
    const deadline = Date.now() + 6000;
    while (Date.now() < deadline) {
      await new Promise(r => setTimeout(r, 250));
      const refreshed = await fetchV1Models();
      const stillLoaded = refreshed.some(m =>
        (m.loaded_instances ?? []).some(inst => toUnload.includes(inst.id)),
      );
      if (!stillLoaded) break;
    }
  }

  if (targetInstances.length === 0) {
    const loadedOk = await postModelLifecycle('/api/v1/models/load', {
      model: targetModel,
      offload_kv_cache_to_gpu: true,
    });
    if (!loadedOk) {
      throw new ProviderUnavailableError('lm_studio', `Failed to explicitly load LM Studio model: ${targetModel}`);
    }
    const afterLoad = await fetchV1Models();
    const matched = afterLoad.find(m => (m.key || m.id) === targetModel && (m.loaded_instances?.length ?? 0) > 0);
    return matched?.loaded_instances?.[0]?.id || targetModel;
  }

  return targetInstances[0];
}

function cleanField(val: unknown): string | undefined {
  if (typeof val !== 'string') return undefined;
  const trimmed = val.trim();
  if (!trimmed || /^(null|none|n\/a|-)$/i.test(trimmed)) return undefined;
  return trimmed;
}

function cleanArticle(val: unknown): string | undefined {
  const cleaned = cleanField(val);
  if (!cleaned) return undefined;
  return /^(der|die|das)$/i.test(cleaned) ? cleaned.toLowerCase() : undefined;
}

function cleanPlural(val: unknown, isGermanSource: boolean): string | undefined {
  const cleaned = cleanField(val);
  if (!cleaned) return undefined;
  if (isGermanSource && /[\u0400-\u04FF]/.test(cleaned)) return undefined;
  return cleaned;
}

function inferGermanArticleFromNote(note?: string): string | undefined {
  if (!note) return undefined;
  if (/чоловіч(ого|ий)\s+род/i.test(note)) return 'der';
  if (/жіноч(ого|ий)\s+род/i.test(note)) return 'die';
  if (/середнь(ого|ій)\s+род/i.test(note)) return 'das';
  return undefined;
}

function extractStructuredResult(rawContent: string, isGermanSource: boolean): Omit<TranslateResponse, 'provider' | 'cached' | 'fallback'> {
  const trimmed = rawContent.trim();
  const jsonMatch = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = jsonMatch ? jsonMatch[1].trim() : trimmed;

  const firstBrace = candidate.indexOf('{');
  const lastBrace = candidate.lastIndexOf('}');
  if (firstBrace !== -1 && lastBrace > firstBrace) {
    try {
      const obj = JSON.parse(candidate.slice(firstBrace, lastBrace + 1)) as Record<string, unknown>;
      const translation = cleanField(obj.translation) ?? '';
      if (translation) {
        const grammar_note = cleanField(obj.grammar_note);
        const article = cleanArticle(obj.article) ?? (isGermanSource ? inferGermanArticleFromNote(grammar_note) : undefined);
        return {
          translation,
          lemma: cleanField(obj.lemma),
          article,
          plural: cleanPlural(obj.plural, isGermanSource),
          grammar_note,
          explanation: cleanField(obj.explanation),
        };
      }
    } catch {
      // Fallback to raw text below
    }
  }

  return { translation: trimmed };
}

const LANGUAGE_NAMES: Record<string, string> = {
  uk: 'Ukrainian',
  ua: 'Ukrainian',
  de: 'German',
  en: 'English',
  ru: 'Russian',
  pl: 'Polish',
  fr: 'French',
  es: 'Spanish',
  it: 'Italian',
};

function resolveLanguageName(code: string): string {
  const normalized = code.trim().toLowerCase();
  return LANGUAGE_NAMES[normalized] ?? code;
}

export async function translateWithLmStudio(
  text: string,
  context: string | undefined,
  from: string,
  to: string,
): Promise<TranslateResponse> {
  if (!isLmStudioOnline()) {
    throw new ProviderUnavailableError('lm_studio', 'LM Studio circuit breaker open (cooldown)');
  }

  return withVramLock(async () => {
    const activeModelId = await ensureTranslationModelLoaded(config.LM_STUDIO_MODEL);

    const sourceName = from.toLowerCase() === 'auto' ? 'German' : resolveLanguageName(from);
    const targetName = resolveLanguageName(to);
    const isGermanSource = from.toLowerCase().startsWith('de') || from.toLowerCase() === 'auto';
    const wordCount = text.trim().split(/\s+/).filter(Boolean).length;
    const isShortPhrase = wordCount <= 3;

    const systemPrompt = isGermanSource
      ? isShortPhrase
        ? [
            `You are a precise ${sourceName}-to-${targetName} translator and grammar analyst.`,
            `CRITICAL: "translation", "grammar_note", and "explanation" MUST be written in ${targetName} ONLY.`,
            'Return ONLY a valid JSON object with these exact keys:',
            '{ "translation": string, "lemma": string | null, "article": string | null, "plural": string | null, "grammar_note": string | null, "explanation": string | null }',
            'Rules:',
            `- "translation": accurate contextual translation in ${targetName}.`,
            '- "lemma": base German dictionary form (infinitive for verbs, nominative singular for nouns), else null.',
            '- "article": "der" | "die" | "das" REQUIRED for every German noun (never null for nouns; never for verbs/adjectives), else null.',
            '- "plural": German plural form ONLY in German (never translate plural into target language), else null.',
            `- "grammar_note": concise grammar note in ${targetName} if helpful, else null.`,
            `- "explanation": concise word breakdown in ${targetName} (for compound words: components + literal meaning, e.g. "Hoffnung (надія) + -s- + Schimmer (відблиск)"; for simple words: root/prefix/origin if helpful), else null.`,
          ].join('\n')
        : [
            `You are a precise ${sourceName}-to-${targetName} translator for articles and longer passages.`,
            `CRITICAL: "translation" and "grammar_note" MUST be written in ${targetName} ONLY.`,
            'Return ONLY a valid JSON object with these exact keys:',
            '{ "translation": string, "grammar_note": string | null }',
            'Rules:',
            `- "translation": natural, accurate contextual translation of the whole passage in ${targetName}.`,
            `- "grammar_note": optional brief note in ${targetName} only if there is a tricky idiom, Konjunktiv, or complex syntax; otherwise null.`,
          ].join('\n')
      : [
          `You are a precise ${sourceName}-to-${targetName} translator.`,
          `CRITICAL: "translation" MUST be written in ${targetName} ONLY.`,
          'Return ONLY a valid JSON object: { "translation": string, "grammar_note": string | null }.',
        ].join('\n');

    const userMessage = context?.trim()
      ? `Context:\n${context.trim()}\n\nText to translate:\n${text.trim()}`
      : text.trim();

    let res: Response;
    try {
      res = await fetch(`${config.LM_STUDIO_BASE_URL}/v1/chat/completions`, {
        method: 'POST',
        signal: AbortSignal.timeout(config.LM_REQUEST_TIMEOUT_MS),
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: activeModelId,
          temperature: 0.2,
          messages: [
            { role: 'system', content: systemPrompt },
            { role: 'user', content: userMessage },
          ],
        }),
      });
    } catch (err) {
      markOffline();
      throw new ProviderUnavailableError('lm_studio', `LM Studio request failed: ${String(err)}`);
    }

    if (!res.ok) {
      const errBody = await res.text().catch(() => '');
      console.warn(`[lmstudio] HTTP ${res.status}: ${errBody.slice(0, 300)}`);
      if (res.status >= 500) markOffline();
      throw new ProviderUnavailableError('lm_studio', `LM Studio HTTP ${res.status}`);
    }

    const data = (await res.json()) as LmChatCompletionResponse;
    const rawContent = data.choices?.[0]?.message?.content?.trim();
    if (!rawContent) {
      throw new ProviderUnavailableError('lm_studio', 'LM Studio returned empty content');
    }

    offlineUntil = 0;
    const structured = extractStructuredResult(rawContent, isGermanSource);
    if (!isShortPhrase) {
      structured.lemma = undefined;
      structured.article = undefined;
      structured.plural = undefined;
    }
    return {
      ...structured,
      provider: 'lm_studio',
      cached: false,
      fallback: false,
    };
  });
}

export interface LlmChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface LlmCompleteOptions {
  messages: LlmChatMessage[];
  model?: string;
  temperature?: number;
  maxTokens?: number;
  priority?: VramPriority;
  reasoningEffort?: 'none' | 'minimal' | 'low' | 'medium' | 'high';
  signal?: AbortSignal;
}

export interface LlmCompleteResult {
  content: string;
  model: string;
  tokensIn: number;
  tokensOut: number;
}

export async function completeWithLmStudio(opts: LlmCompleteOptions): Promise<LlmCompleteResult> {
  if (!isLmStudioOnline()) {
    throw new ProviderUnavailableError('lm_studio', 'LM Studio circuit breaker open (cooldown)');
  }

  const targetModel = opts.model?.trim() || config.LM_STUDIO_MODEL;
  const priority = opts.priority ?? 'low';

  return withVramLock(async () => {
    if (opts.signal?.aborted) {
      throw new ProviderUnavailableError('lm_studio', 'Request aborted before execution');
    }

    const activeModelId = await ensureTranslationModelLoaded(targetModel);

    const timeoutSignal = AbortSignal.timeout(config.LM_REQUEST_TIMEOUT_MS);
    const combinedSignal = opts.signal ? AbortSignal.any([timeoutSignal, opts.signal]) : timeoutSignal;

    let res: Response;
    try {
      res = await fetch(`${config.LM_STUDIO_BASE_URL}/v1/chat/completions`, {
        method: 'POST',
        signal: combinedSignal,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: activeModelId,
          temperature: opts.temperature ?? 0.2,
          ...(opts.maxTokens !== undefined ? { max_tokens: opts.maxTokens } : {}),
          ...(opts.reasoningEffort ? { reasoning_effort: opts.reasoningEffort } : {}),
          messages: opts.messages,
        }),
      });
    } catch (err) {
      const isAbortOrTimeout = err instanceof Error && (err.name === 'AbortError' || err.name === 'TimeoutError');
      if (!opts.signal?.aborted && !(priority === 'low' && isAbortOrTimeout)) {
        markOffline();
      }
      throw new ProviderUnavailableError('lm_studio', `LM Studio request failed: ${String(err)}`);
    }

    if (!res.ok) {
      const errBody = await res.text().catch(() => '');
      console.warn(`[lmstudio] HTTP ${res.status}: ${errBody.slice(0, 300)}`);
      if (res.status >= 500) markOffline();
      throw new ProviderUnavailableError('lm_studio', `LM Studio HTTP ${res.status}`);
    }

    const data = (await res.json()) as LmChatCompletionResponse & {
      usage?: { prompt_tokens?: number; completion_tokens?: number };
    };
    const content = data.choices?.[0]?.message?.content?.trim();
    if (!content) {
      throw new ProviderUnavailableError('lm_studio', 'LM Studio returned empty content');
    }

    offlineUntil = 0;
    return {
      content,
      model: targetModel,
      tokensIn: data.usage?.prompt_tokens ?? 0,
      tokensOut: data.usage?.completion_tokens ?? 0,
    };
  }, priority, opts.signal);
}
