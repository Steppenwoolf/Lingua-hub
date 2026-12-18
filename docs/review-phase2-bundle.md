# BookOrbit + lingua-hub Phase 2 Code Review Bundle

## Infrastructure & Versions
- BookOrbit fork: Steppenwoolf/bookorbit, merged upstream v3.12.0 (migrations up to 0181_add_collaborative_collections).
- lingua-hub: R:\\AI\\lingua-hub -> deployed on UGREEN NAS (192.168.88.198:8086).
- LM Studio: 192.168.88.254:8085 (model hy-mt3-7b, VRAM Guard + 2s Circuit Breaker).

### File: lingua-hub/src/providers/lmstudio.ts
`	s
import { config } from '../config.js';
import { ProviderUnavailableError, type TranslateResponse } from './types.js';

interface LmModelEntry {
  id: string;
  state?: 'loaded' | 'not-loaded' | string;
}

interface LmModelsResponse {
  data?: LmModelEntry[];
}

interface LmChatCompletionResponse {
  choices?: Array<{
    message?: {
      content?: string;
    };
  }>;
}

let offlineUntil = 0;
let vramMutex: Promise<void> = Promise.resolve();

export function isLmStudioOnline(): boolean {
  return Date.now() >= offlineUntil;
}

function markOffline(): void {
  offlineUntil = Date.now() + config.LM_COOLDOWN_MS;
}

function withVramLock<T>(fn: () => Promise<T>): Promise<T> {
  const prev = vramMutex;
  let release!: () => void;
  vramMutex = new Promise<void>(resolve => {
    release = resolve;
  });
  return prev.then(fn).finally(() => release());
}

async function postModelLifecycle(path: string, body: Record<string, unknown>): Promise<boolean> {
  try {
    const res = await fetch(`${config.LM_STUDIO_BASE_URL}${path}`, {
      method: 'POST',
      signal: AbortSignal.timeout(config.LM_REQUEST_TIMEOUT_MS),
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    return res.ok;
  } catch {
    return false;
  }
}

/**
 * Ensures only LM_STUDIO_MODEL is loaded in VRAM to avoid OOM/VRAM thrashing.
 */
async function ensureTranslationModelLoaded(): Promise<void> {
  const targetModel = config.LM_STUDIO_MODEL;
  let modelsRes: Response;
  try {
    modelsRes = await fetch(`${config.LM_STUDIO_BASE_URL}/api/v0/models`, {
      method: 'GET',
      signal: AbortSignal.timeout(config.LM_CONNECT_TIMEOUT_MS),
    });
  } catch (err) {
    markOffline();
    throw new ProviderUnavailableError('lm_studio', `LM Studio unreachable: ${String(err)}`);
  }

  if (!modelsRes.ok) {
    markOffline();
    throw new ProviderUnavailableError('lm_studio', `LM Studio /api/v0/models HTTP ${modelsRes.status}`);
  }

  const parsed = (await modelsRes.json()) as LmModelsResponse;
  const models = Array.isArray(parsed.data) ? parsed.data : [];

  const targetLoaded = models.some(m => m.id === targetModel && m.state === 'loaded');
  const otherLoaded = models.filter(m => m.id !== targetModel && m.state === 'loaded');

  // Unload any other loaded models first so VRAM is free
  for (const other of otherLoaded) {
    const unloaded =
      (await postModelLifecycle('/api/v0/models/unload', { model: other.id })) ||
      (await postModelLifecycle('/api/v1/models/unload', { instance_id: other.id, model: other.id }));
    if (!unloaded) {
      console.warn(`[lmstudio] Could not explicitly unload model ${other.id}`);
    }
  }

  if (!targetLoaded) {
    await postModelLifecycle('/api/v0/models/load', { model: targetModel });
  }
}

function extractStructuredResult(rawContent: string): Omit<TranslateResponse, 'provider' | 'cached' | 'fallback'> {
  const trimmed = rawContent.trim();
  const jsonMatch = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = jsonMatch ? jsonMatch[1].trim() : trimmed;

  const firstBrace = candidate.indexOf('{');
  const lastBrace = candidate.lastIndexOf('}');
  if (firstBrace !== -1 && lastBrace > firstBrace) {
    try {
      const obj = JSON.parse(candidate.slice(firstBrace, lastBrace + 1)) as Record<string, unknown>;
      const translation = typeof obj.translation === 'string' ? obj.translation.trim() : '';
      if (translation) {
        return {
          translation,
          lemma: typeof obj.lemma === 'string' && obj.lemma.trim() ? obj.lemma.trim() : undefined,
          article: typeof obj.article === 'string' && obj.article.trim() ? obj.article.trim() : undefined,
          plural: typeof obj.plural === 'string' && obj.plural.trim() ? obj.plural.trim() : undefined,
          grammar_note:
            typeof obj.grammar_note === 'string' && obj.grammar_note.trim() ? obj.grammar_note.trim() : undefined,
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
    await ensureTranslationModelLoaded();

    const sourceName = from.toLowerCase() === 'auto' ? 'German' : resolveLanguageName(from);
    const targetName = resolveLanguageName(to);
    const isGermanSource = from.toLowerCase().startsWith('de') || from.toLowerCase() === 'auto';
    const wordCount = text.trim().split(/\s+/).filter(Boolean).length;
    const isShortPhrase = wordCount <= 3;

    const systemPrompt = isGermanSource
      ? isShortPhrase
        ? [
            `You are a precise ${sourceName}-to-${targetName} translator and grammar analyst.`,
            `CRITICAL: "translation" and "grammar_note" MUST be written in ${targetName} ONLY.`,
            'Return ONLY a valid JSON object with these exact keys:',
            '{ "translation": string, "lemma": string | null, "article": string | null, "plural": string | null, "grammar_note": string | null }',
            'Rules:',
            `- "translation": accurate contextual translation in ${targetName}.`,
            '- "lemma": base German dictionary form (infinitive for verbs, nominative singular for nouns), else null.',
            '- "article": "der" | "die" | "das" ONLY if it is a German noun (never for verbs/adjectives), else null.',
            '- "plural": German plural form ONLY if it is a German noun, else null.',
            `- "grammar_note": concise grammar note in ${targetName} if helpful, else null.`,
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
          model: config.LM_STUDIO_MODEL,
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
      if (res.status >= 500) markOffline();
      throw new ProviderUnavailableError('lm_studio', `LM Studio HTTP ${res.status}`);
    }

    const data = (await res.json()) as LmChatCompletionResponse;
    const rawContent = data.choices?.[0]?.message?.content?.trim();
    if (!rawContent) {
      throw new ProviderUnavailableError('lm_studio', 'LM Studio returned empty content');
    }

    offlineUntil = 0;
    const structured = extractStructuredResult(rawContent);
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

`

### File: lingua-hub/src/router.ts
`	s
import { TranslationCache } from './cache.js';
import { isDeeplAvailable, translateWithDeepl } from './providers/deepl.js';
import { translateWithGoogle } from './providers/google.js';
import { isLmStudioOnline, translateWithLmStudio } from './providers/lmstudio.js';
import type { TranslateMode, TranslateRequest, TranslateResponse } from './providers/types.js';

export class TranslationRouter {
  constructor(private readonly cache: TranslationCache) {}

  resolveMode(req: TranslateRequest): Exclude<TranslateMode, 'auto'> {
    if (req.mode !== 'auto') return req.mode;
    const words = req.text.trim().split(/\s+/).filter(Boolean);
    if (words.length <= 2 && !req.context?.trim()) {
      return 'fast';
    }
    return 'deep';
  }

  private async runFastWaterfall(req: TranslateRequest): Promise<TranslateResponse> {
    if (isDeeplAvailable()) {
      try {
        return await translateWithDeepl(req.text, req.from, req.to);
      } catch (err) {
        console.warn('[router] DeepL failed, falling back to Google:', err);
      }
    }
    return translateWithGoogle(req.text, req.from, req.to);
  }

  async translate(req: TranslateRequest): Promise<TranslateResponse> {
    const resolvedMode = this.resolveMode(req);
    const cacheKey = TranslationCache.computeKey(req.text, req.context, req.from, req.to, resolvedMode);

    const cached = this.cache.get(cacheKey);
    if (cached) {
      return cached;
    }

    if (resolvedMode === 'fast') {
      const result = await this.runFastWaterfall(req);
      this.cache.set(cacheKey, req.from, req.to, 'fast', result.provider, result);
      return result;
    }

    // Deep mode: try LM Studio first
    if (isLmStudioOnline()) {
      try {
        const result = await translateWithLmStudio(req.text, req.context, req.from, req.to);
        this.cache.set(cacheKey, req.from, req.to, 'deep', 'lm_studio', result);
        return result;
      } catch (err) {
        console.warn('[router] LM Studio failed, falling back to fast waterfall:', err);
      }
    }

    // Fallback when GPU PC is offline: do NOT pollute 'deep' cache so LM Studio can serve it once online
    const fallbackResult = await this.runFastWaterfall(req);
    return {
      ...fallbackResult,
      fallback: true,
    };
  }
}

`

### File: bookorbit/server/src/modules/language/language.service.ts
`	s
import { BadGatewayException, Injectable, ServiceUnavailableException } from '@nestjs/common';

import { TranslateDto } from './dto/translate.dto';

export interface GatewayTranslateResponse {
  translation: string;
  lemma?: string;
  article?: string;
  plural?: string;
  grammar_note?: string;
  provider: 'deepl' | 'google' | 'lm_studio';
  cached: boolean;
  fallback: boolean;
}

export interface GatewayHealthResponse {
  status: string;
  lmStudioOnline: boolean;
  lmStudioModel?: string;
  deeplConfigured: boolean;
  cacheCount: number;
}

@Injectable()
export class LanguageService {
  private get gatewayUrl(): string {
    const raw = process.env.TRANSLATION_GATEWAY_URL?.trim();
    return (raw && raw.length > 0 ? raw : 'http://192.168.88.198:8086').replace(/\/+$/, '');
  }

  async translate(dto: TranslateDto): Promise<GatewayTranslateResponse> {
    let response: Response;
    try {
      response = await fetch(`${this.gatewayUrl}/v1/translate`, {
        method: 'POST',
        signal: AbortSignal.timeout(60_000),
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: dto.text,
          context: dto.context,
          from: dto.from ?? 'auto',
          to: dto.to ?? 'uk',
          mode: dto.mode ?? 'auto',
        }),
      });
    } catch (err) {
      throw new ServiceUnavailableException(`Translation gateway unreachable: ${String(err)}`);
    }

    if (!response.ok) {
      const detail = await response.text().catch(() => '');
      if (response.status === 503) {
        throw new ServiceUnavailableException(detail || 'All translation providers unavailable');
      }
      throw new BadGatewayException(`Translation gateway HTTP ${response.status}: ${detail}`);
    }

    return (await response.json()) as GatewayTranslateResponse;
  }

  async health(): Promise<GatewayHealthResponse> {
    let response: Response;
    try {
      response = await fetch(`${this.gatewayUrl}/v1/health`, {
        method: 'GET',
        signal: AbortSignal.timeout(3_000),
      });
    } catch (err) {
      throw new ServiceUnavailableException(`Translation gateway unreachable: ${String(err)}`);
    }

    if (!response.ok) {
      throw new BadGatewayException(`Translation gateway health HTTP ${response.status}`);
    }

    return (await response.json()) as GatewayHealthResponse;
  }
}

`

### File: bookorbit/server/src/modules/language/language.controller.ts
`	s
import { Body, Controller, Get, Post } from '@nestjs/common';

import { TranslateDto } from './dto/translate.dto';
import { LanguageService } from './language.service';

@Controller('language')
export class LanguageController {
  constructor(private readonly languageService: LanguageService) {}

  @Post('translate')
  translate(@Body() dto: TranslateDto) {
    return this.languageService.translate(dto);
  }

  @Get('health')
  health() {
    return this.languageService.health();
  }
}

`

### File: bookorbit/client/src/features/language-lab/types.ts
`	s
export type TranslateMode = 'auto' | 'fast' | 'deep'

export type LanguageProvider = 'deepl' | 'google' | 'lm_studio'

export interface LanguageTranslateRequest {
  text: string
  context?: string
  from?: string
  to?: string
  mode?: TranslateMode
}

export interface LanguageTranslateResponse {
  translation: string
  lemma?: string
  article?: string
  plural?: string
  grammar_note?: string
  provider: LanguageProvider
  cached: boolean
  fallback: boolean
}

export interface LanguageHealthResponse {
  status: string
  lmStudioOnline: boolean
  lmStudioModel?: string
  deeplConfigured: boolean
  cacheCount: number
}

`

### File: bookorbit/client/src/features/language-lab/components/LanguagePopover.vue
`	s
<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { Check, Columns2, Copy, Loader2, RefreshCw, Sparkles, X } from '@lucide/vue'
import { copyToClipboard } from '@/lib/clipboard'
import { translateWithHub } from '../api/languageApi'
import type { LanguageTranslateResponse, TranslateMode } from '../types'

const props = withDefaults(
  defineProps<{
    visible: boolean
    text: string
    context?: string
    sourceLang?: string
    targetLang?: string
  }>(),
  {
    sourceLang: 'de',
    targetLang: 'uk',
  },
)

const emit = defineEmits<{
  close: []
  openParallel: [payload: { text: string; context?: string; result: LanguageTranslateResponse | null }]
}>()

const loading = ref(false)
const error = ref<string | null>(null)
const result = ref<LanguageTranslateResponse | null>(null)
const copied = ref(false)
const currentMode = ref<TranslateMode>('auto')

const providerLabel = computed(() => {
  if (!result.value) return ''
  switch (result.value.provider) {
    case 'lm_studio':
      return 'LM Studio (hy-mt3-7b)'
    case 'deepl':
      return 'DeepL'
    case 'google':
      return 'Google'
  }
})

const hasGrammar = computed(() => {
  const r = result.value
  return Boolean(r && (r.article || r.lemma || r.plural || r.grammar_note))
})

async function runTranslate(mode: TranslateMode = currentMode.value) {
  const trimmed = props.text.trim()
  if (!trimmed) return
  currentMode.value = mode
  loading.value = true
  error.value = null
  try {
    result.value = await translateWithHub({
      text: trimmed,
      context: props.context,
      from: props.sourceLang,
      to: props.targetLang,
      mode,
    })
  } catch (err) {
    error.value = err instanceof Error ? err.message : 'Помилка перекладу'
  } finally {
    loading.value = false
  }
}

async function handleCopy() {
  if (!result.value?.translation) return
  const ok = await copyToClipboard(result.value.translation)
  if (!ok) return
  copied.value = true
  setTimeout(() => {
    copied.value = false
  }, 1500)
}

function handleOpenParallel() {
  emit('openParallel', {
    text: props.text,
    context: props.context,
    result: result.value,
  })
}

watch(
  () => [props.visible, props.text],
  ([vis]) => {
    if (vis) {
      currentMode.value = 'auto'
      void runTranslate('auto')
    }
  },
)

onMounted(() => {
  if (props.visible && props.text.trim()) {
    void runTranslate('auto')
  }
})
</script>

<template>
  <Teleport to="body">
    <template v-if="visible">
      <div class="fixed inset-0 z-[65]" @click="emit('close')" />
      <div
        class="fixed bottom-6 right-6 z-[66] flex max-h-[80vh] w-[26rem] max-w-[calc(100vw-2rem)] flex-col rounded-xl border border-border bg-card p-4 text-card-foreground shadow-2xl"
        @mousedown.stop
        @click.stop
        @wheel.stop
      >
        <div class="mb-2 flex shrink-0 items-center justify-between gap-2">
          <div class="flex items-center gap-1.5 text-xs font-semibold text-muted-foreground">
            <span>Переклад</span>
            <span v-if="result" class="rounded bg-muted px-1.5 py-0.5 text-[10px] font-medium text-foreground">
              {{ providerLabel }}
            </span>
            <span v-if="result?.cached" class="rounded bg-primary/10 px-1.5 py-0.5 text-[10px] text-primary">
              кеш
            </span>
            <span v-if="result?.fallback" class="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] text-amber-600 dark:text-amber-400">
              резерв
            </span>
          </div>
          <button
            type="button"
            class="flex h-6 w-6 items-center justify-center rounded-md text-muted-foreground hover:bg-muted hover:text-foreground"
            aria-label="Закрити"
            @click="emit('close')"
          >
            <X :size="14" />
          </button>
        </div>

        <p class="mb-2 max-h-24 shrink-0 overflow-y-auto overscroll-contain rounded-md bg-muted/60 px-2.5 py-1.5 text-xs leading-relaxed text-muted-foreground">
          {{ text }}
        </p>

        <div v-if="loading" class="flex items-center gap-2 py-4 text-xs text-muted-foreground">
          <Loader2 :size="15" class="animate-spin text-primary" />
          <span>Перекладаю...</span>
        </div>

        <div v-else-if="error" class="space-y-2 py-2">
          <p class="text-xs text-destructive">{{ error }}</p>
          <button
            type="button"
            class="inline-flex items-center gap-1 rounded-md border border-border px-2.5 py-1 text-xs hover:bg-muted"
            @click="runTranslate(currentMode)"
          >
            <RefreshCw :size="12" />
            <span>Повторити</span>
          </button>
        </div>

        <div v-else-if="result" class="flex min-h-0 flex-1 flex-col gap-2.5">
          <div class="min-h-0 flex-1 space-y-2.5 overflow-y-auto overscroll-contain pr-1">
            <p class="whitespace-pre-wrap text-sm font-medium leading-relaxed text-foreground">
              {{ result.translation }}
            </p>

            <div v-if="hasGrammar" class="space-y-1 rounded-lg border border-border/70 bg-muted/40 p-2.5 text-xs">
              <div class="flex flex-wrap items-center gap-1.5">
                <span v-if="result.article" class="rounded bg-primary/15 px-1.5 py-0.5 font-semibold text-primary">
                  {{ result.article }}
                </span>
                <span v-if="result.lemma" class="font-semibold text-foreground">
                  {{ result.lemma }}
                </span>
                <span v-if="result.plural" class="text-muted-foreground">
                  · мн.: {{ result.plural }}
                </span>
              </div>
              <p v-if="result.grammar_note" class="leading-relaxed text-muted-foreground">
                {{ result.grammar_note }}
              </p>
            </div>
          </div>

          <div class="flex shrink-0 flex-wrap items-center justify-between gap-1.5 border-t border-border/60 pt-2">
            <div class="flex items-center gap-1.5">
              <button
                v-if="result.provider !== 'lm_studio'"
                type="button"
                class="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-[11px] font-medium hover:bg-muted"
                @click="runTranslate('deep')"
              >
                <Sparkles :size="12" class="text-primary" />
                <span>Глибокий розбір</span>
              </button>
              <button
                type="button"
                class="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-[11px] font-medium hover:bg-muted"
                @click="handleOpenParallel"
              >
                <Columns2 :size="12" />
                <span>Паралельно</span>
              </button>
            </div>
            <button
              type="button"
              class="inline-flex items-center gap-1 rounded-md bg-muted px-2 py-1 text-[11px] font-medium hover:bg-muted/80"
              @click="handleCopy"
            >
              <Check v-if="copied" :size="12" class="text-green-500" />
              <Copy v-else :size="12" />
              <span>{{ copied ? 'Скопійовано' : 'Копіювати' }}</span>
            </button>
          </div>
        </div>
      </div>
    </template>
  </Teleport>
</template>

`

### File: bookorbit/client/src/features/language-lab/components/ParallelTranslationDrawer.vue
`	s
<script setup lang="ts">
import { ref, watch } from 'vue'
import { ArrowLeft, Check, Columns2, Copy, Loader2, RefreshCw, X } from '@lucide/vue'
import { copyToClipboard } from '@/lib/clipboard'
import { translateWithHub } from '../api/languageApi'
import type { LanguageTranslateResponse, TranslateMode } from '../types'

const props = withDefaults(
  defineProps<{
    visible: boolean
    text: string
    context?: string
    initialResult?: LanguageTranslateResponse | null
    sourceLang?: string
    targetLang?: string
  }>(),
  {
    initialResult: null,
    sourceLang: 'de',
    targetLang: 'uk',
  },
)

const emit = defineEmits<{
  close: []
  back: []
}>()

const TARGET_LANGUAGES = [
  { code: 'uk', label: 'Українська' },
  { code: 'en', label: 'English' },
  { code: 'pl', label: 'Polski' },
]

const mode = ref<TranslateMode>('deep')
const selectedTargetLang = ref(props.targetLang)
const loading = ref(false)
const error = ref<string | null>(null)
const result = ref<LanguageTranslateResponse | null>(props.initialResult)
const copied = ref(false)

async function runTranslate() {
  const trimmed = props.text.trim()
  if (!trimmed) return
  loading.value = true
  error.value = null
  try {
    result.value = await translateWithHub({
      text: trimmed,
      context: props.context,
      from: props.sourceLang,
      to: selectedTargetLang.value,
      mode: mode.value,
    })
  } catch (err) {
    error.value = err instanceof Error ? err.message : 'Помилка перекладу'
  } finally {
    loading.value = false
  }
}

async function handleCopy() {
  if (!result.value?.translation) return
  const ok = await copyToClipboard(result.value.translation)
  if (!ok) return
  copied.value = true
  setTimeout(() => {
    copied.value = false
  }, 1500)
}

watch(
  () => [props.visible, props.text, props.initialResult],
  ([vis]) => {
    if (vis) {
      result.value = props.initialResult
      if (!result.value || result.value.provider !== 'lm_studio') {
        void runTranslate()
      }
    }
  },
)
</script>

<template>
  <Teleport to="body">
    <div v-if="visible" class="fixed inset-0 z-[70] flex items-end justify-center bg-scrim/60 p-4 sm:items-center" @click="emit('close')">
      <div
        class="flex h-[85vh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl border border-border bg-card text-card-foreground shadow-2xl"
        @click.stop
        @mousedown.stop
        @wheel.stop
      >
        <div class="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-border px-4 py-3">
          <div class="flex items-center gap-2">
            <button
              type="button"
              class="inline-flex items-center gap-1 rounded-lg border border-border px-2 py-1 text-xs font-medium text-muted-foreground hover:bg-muted hover:text-foreground"
              @click="emit('back')"
            >
              <ArrowLeft :size="14" />
              <span>Назад</span>
            </button>
            <Columns2 :size="16" class="text-primary" />
            <h3 class="text-sm font-semibold">Паралельний перегляд та аналіз</h3>
            <span v-if="result" class="rounded bg-muted px-2 py-0.5 text-[11px] font-medium">
              {{ result.provider }}
            </span>
          </div>

          <div class="flex flex-wrap items-center gap-2">
            <div class="inline-flex rounded-lg border border-border p-0.5 text-xs">
              <button
                v-for="m in (['auto', 'fast', 'deep'] as const)"
                :key="m"
                type="button"
                class="rounded-md px-2 py-1 capitalize transition-colors"
                :class="mode === m ? 'bg-primary text-primary-foreground' : 'text-muted-foreground hover:text-foreground'"
                @click="mode = m; runTranslate()"
              >
                {{ m }}
              </button>
            </div>

            <select
              v-model="selectedTargetLang"
              class="rounded-lg border border-border bg-background px-2 py-1 text-xs"
              @change="runTranslate()"
            >
              <option v-for="lang in TARGET_LANGUAGES" :key="lang.code" :value="lang.code">
                {{ lang.label }}
              </option>
            </select>

            <button
              type="button"
              class="inline-flex items-center gap-1 rounded-lg border border-border px-2.5 py-1 text-xs hover:bg-muted"
              @click="runTranslate()"
            >
              <RefreshCw :size="12" />
              <span>Оновити</span>
            </button>

            <button
              type="button"
              class="flex h-7 w-7 items-center justify-center rounded-lg text-muted-foreground hover:bg-muted hover:text-foreground"
              aria-label="Закрити"
              @click="emit('close')"
            >
              <X :size="16" />
            </button>
          </div>
        </div>

        <div class="grid min-h-0 flex-1 grid-cols-1 divide-y divide-border overflow-hidden md:grid-cols-2 md:divide-x md:divide-y-0">
          <div class="min-h-0 space-y-2 overflow-y-auto overscroll-contain p-5">
            <div class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">Оригінал</div>
            <p class="whitespace-pre-wrap text-sm leading-relaxed text-foreground">{{ text }}</p>
          </div>

          <div class="min-h-0 space-y-3 overflow-y-auto overscroll-contain p-5">
            <div class="flex items-center justify-between">
              <span class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">Переклад і розбір</span>
              <button
                v-if="result?.translation"
                type="button"
                class="inline-flex items-center gap-1 rounded-md bg-muted px-2 py-1 text-[11px] hover:bg-muted/80"
                @click="handleCopy"
              >
                <Check v-if="copied" :size="12" class="text-green-500" />
                <Copy v-else :size="12" />
                <span>{{ copied ? 'Скопійовано' : 'Копіювати' }}</span>
              </button>
            </div>

            <div v-if="loading" class="flex items-center gap-2 py-6 text-xs text-muted-foreground">
              <Loader2 :size="16" class="animate-spin text-primary" />
              <span>Обробка запиту...</span>
            </div>

            <div v-else-if="error" class="rounded-lg border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive">
              {{ error }}
            </div>

            <template v-else-if="result">
              <p class="whitespace-pre-wrap text-sm font-medium leading-relaxed text-foreground">
                {{ result.translation }}
              </p>

              <div
                v-if="result.article || result.lemma || result.plural || result.grammar_note"
                class="space-y-1.5 rounded-xl border border-border bg-muted/40 p-3 text-xs"
              >
                <div class="flex flex-wrap items-center gap-2">
                  <span v-if="result.article" class="rounded bg-primary/15 px-1.5 py-0.5 font-semibold text-primary">
                    {{ result.article }}
                  </span>
                  <span v-if="result.lemma" class="font-semibold text-foreground">{{ result.lemma }}</span>
                  <span v-if="result.plural" class="text-muted-foreground">· мн.: {{ result.plural }}</span>
                </div>
                <p v-if="result.grammar_note" class="leading-relaxed text-muted-foreground">
                  {{ result.grammar_note }}
                </p>
              </div>
            </template>
          </div>
        </div>
      </div>
    </div>
  </Teleport>
</template>

`

### File: bookorbit/client/src/features/reader/pdf-v4/components/PdfSelectionPopup.vue
`	s
<script setup lang="ts">
import { ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { Check, Copy, FileText, Highlighter, Languages, Trash2 } from '@lucide/vue'
import { ANNOTATION_HIGHLIGHT_COLORS } from '@bookorbit/types'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { copyToClipboard } from '@/lib/clipboard'

const { t } = useI18n()

const props = defineProps<{
  visible: boolean
  selectedText: string
  overlappingAnnotationId: number | null
  disabled?: boolean
}>()

const emit = defineEmits<{
  copy: []
  highlight: [color: string, style: string]
  note: []
  translate: []
  deleteAnnotation: [id: number]
  dismiss: []
}>()

const colors = ANNOTATION_HIGHLIGHT_COLORS
const styles = [
  { id: 'highlight', label: 'H', nameKey: 'reader.selection.styles.highlight' },
  { id: 'underline', label: 'U', nameKey: 'reader.selection.styles.underline' },
  { id: 'strikethrough', label: 'S', nameKey: 'reader.selection.styles.strikethrough' },
  { id: 'squiggly', label: '~', nameKey: 'reader.selection.styles.squiggly' },
]

const showColorPicker = ref(false)
const copied = ref(false)
const selectedColor = ref<string>(ANNOTATION_HIGHLIGHT_COLORS[0].hex)
const selectedStyle = ref('highlight')
function handleHighlightClick() {
  if (showColorPicker.value) {
    emit('highlight', selectedColor.value, selectedStyle.value)
    showColorPicker.value = false
  } else {
    showColorPicker.value = true
  }
}

function applyHighlight(color: string, style: string) {
  selectedColor.value = color
  selectedStyle.value = style
  emit('highlight', color, style)
  showColorPicker.value = false
}

function handleApply() {
  applyHighlight(selectedColor.value, selectedStyle.value)
}

function selectColor(color: string) {
  selectedColor.value = color
}

function selectStyle(style: string) {
  selectedStyle.value = style
}

function handleNote() {
  emit('note')
}

function handleDelete() {
  if (props.overlappingAnnotationId !== null) emit('deleteAnnotation', props.overlappingAnnotationId)
}

async function handleCopy() {
  const didCopy = await copyToClipboard(props.selectedText)
  if (!didCopy) return
  copied.value = true
  await new Promise((resolve) => setTimeout(resolve, 1500))
  copied.value = false
  emit('copy')
}
</script>

<template>
  <div v-if="visible" class="pointer-events-auto select-none" @mousedown.stop @pointerdown.stop>
    <div class="flex flex-col gap-1 rounded-lg border border-border bg-card p-1.5 text-card-foreground shadow-xl">
      <div class="flex gap-1">
        <Tooltip v-if="props.selectedText">
          <TooltipTrigger as-child>
            <button
              class="flex h-8 w-8 items-center justify-center rounded-lg transition-colors hover:bg-muted"
              :class="copied ? 'text-primary' : 'text-muted-foreground hover:text-foreground'"
              :aria-label="copied ? t('reader.selection.copied') : t('reader.selection.copy')"
              :disabled="props.disabled"
              @click="handleCopy"
            >
              <Check v-if="copied" :size="15" />
              <Copy v-else :size="15" />
            </button>
          </TooltipTrigger>
          <TooltipContent>{{ copied ? t('reader.selection.copied') : t('reader.selection.copy') }}</TooltipContent>
        </Tooltip>

        <Tooltip>
          <TooltipTrigger as-child>
            <button
              class="flex h-8 w-8 items-center justify-center rounded-lg transition-colors hover:bg-muted"
              :class="showColorPicker ? 'bg-muted text-foreground' : 'text-muted-foreground hover:text-foreground'"
              :aria-label="t('reader.selection.highlight')"
              :disabled="props.disabled"
              @click="handleHighlightClick"
            >
              <Highlighter :size="15" />
            </button>
          </TooltipTrigger>
          <TooltipContent>{{ t('reader.selection.highlight') }}</TooltipContent>
        </Tooltip>

        <Tooltip>
          <TooltipTrigger as-child>
            <button
              class="flex h-8 w-8 items-center justify-center rounded-lg text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
              :aria-label="t('reader.note.title')"
              :disabled="props.disabled"
              @click="handleNote"
            >
              <FileText :size="15" />
            </button>
          </TooltipTrigger>
          <TooltipContent>{{ t('reader.note.title') }}</TooltipContent>
        </Tooltip>

        <Tooltip v-if="props.selectedText">
          <TooltipTrigger as-child>
            <button
              class="flex h-8 w-8 items-center justify-center rounded-lg text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
              aria-label="Перекласти"
              :disabled="props.disabled"
              @click="emit('translate')"
            >
              <Languages :size="15" />
            </button>
          </TooltipTrigger>
          <TooltipContent>Перекласти</TooltipContent>
        </Tooltip>

        <Tooltip v-if="overlappingAnnotationId !== null">
          <TooltipTrigger as-child>
            <button
              class="flex h-8 w-8 items-center justify-center rounded-lg text-destructive transition-colors hover:bg-muted"
              :aria-label="t('reader.selection.deleteAnnotation')"
              :disabled="props.disabled"
              @click="handleDelete"
            >
              <Trash2 :size="15" />
            </button>
          </TooltipTrigger>
          <TooltipContent>{{ t('reader.selection.deleteAnnotation') }}</TooltipContent>
        </Tooltip>
      </div>

      <div v-if="showColorPicker" class="space-y-1.5 border-t border-border pt-1.5">
        <div class="flex gap-1 px-0.5">
          <button
            v-for="c in colors"
            :key="c.hex"
            class="h-6 w-6 rounded-full border-2 transition-all hover:scale-110"
            :class="selectedColor === c.hex ? 'scale-110 border-foreground' : 'border-transparent'"
            :style="{ background: c.hex }"
            :aria-label="t('reader.selection.color', { color: t(`annotations.colors.${c.name}`) })"
            :aria-pressed="selectedColor === c.hex"
            :disabled="props.disabled"
            @click="selectColor(c.hex)"
          >
            <span class="sr-only">{{ t(`annotations.colors.${c.name}`) }}</span>
          </button>
        </div>
        <div class="flex gap-1 px-0.5">
          <button
            v-for="s in styles"
            :key="s.id"
            class="h-6 w-6 rounded-xs border text-xs font-bold transition-colors"
            :class="
              selectedStyle === s.id ? 'border-primary bg-primary text-primary-foreground' : 'border-border text-muted-foreground hover:bg-muted'
            "
            :aria-label="t('reader.selection.style', { style: t(s.nameKey) })"
            :aria-pressed="selectedStyle === s.id"
            :disabled="props.disabled"
            @click="selectStyle(s.id)"
          >
            {{ s.label }}
          </button>
          <button
            class="ml-1 flex-1 rounded-xs bg-primary px-2 py-0.5 text-xs font-medium text-primary-foreground transition-colors hover:bg-primary/90"
            :disabled="props.disabled"
            @click="handleApply"
          >
            {{ t('reader.selection.apply') }}
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

`

### File: bookorbit/client/src/features/reader/epub/composables/useTranslation.ts
`	s
import { ref } from 'vue'
import { translateWithHub } from '@/features/language-lab/api/languageApi'
import { translateWithGoogle } from '../services/google-translate'
import { translateWithAzure } from '../services/azure-translate'
import { LINGUA_HUB_CHAR_LIMIT, SUPPORTED_LANGUAGES, TRANSLATION_CHAR_LIMIT } from '../services/translation.types'
import type { TranslationResult } from '../services/translation.types'

const STORAGE_KEY = 'translation_target_lang'
const DEFAULT_LANG = 'uk'

function loadPersistedLang(): string {
  try {
    const stored = localStorage.getItem(STORAGE_KEY)
    if (stored && SUPPORTED_LANGUAGES.some((l) => l.code === stored)) {
      return stored
    }
  } catch {
    // localStorage unavailable (e.g. SSR or private mode)
  }
  return DEFAULT_LANG
}

function persistLang(code: string): void {
  try {
    localStorage.setItem(STORAGE_KEY, code)
  } catch {
    // ignore
  }
}

export function useTranslation() {
  const targetLang = ref<string>(loadPersistedLang())
  const loading = ref(false)
  const error = ref<string | null>(null)
  const result = ref<TranslationResult | null>(null)

  function setTargetLang(code: string): void {
    targetLang.value = code
    persistLang(code)
  }

  async function translate(text: string, lang: string): Promise<void> {
    const trimmed = text.trim()

    if (trimmed.length > LINGUA_HUB_CHAR_LIMIT) {
      error.value = `Selection is too long. Please select ${LINGUA_HUB_CHAR_LIMIT} characters or fewer.`
      result.value = null
      return
    }

    if (!trimmed) {
      error.value = 'Nothing to translate.'
      result.value = null
      return
    }

    loading.value = true
    error.value = null
    result.value = null

    try {
      const hubRes = await translateWithHub({ text: trimmed, from: 'auto', to: lang, mode: 'auto' })
      result.value = {
        translatedText: hubRes.translation,
        detectedSourceLang: 'auto',
        provider: 'LinguaHub',
      }
      loading.value = false
      return
    } catch {
      // Fall back to direct Google/Azure if gateway is unreachable and length fits legacy limit
      if (trimmed.length > TRANSLATION_CHAR_LIMIT) {
        error.value = `Gateway unavailable and text exceeds ${TRANSLATION_CHAR_LIMIT} chars.`
        loading.value = false
        return
      }
    }

    try {
      const res = await translateWithGoogle(trimmed, lang)
      result.value = res
    } catch {
      try {
        const res = await translateWithAzure(trimmed, lang)
        result.value = res
      } catch {
        error.value = 'Translation failed. Check your connection and try again.'
      }
    } finally {
      loading.value = false
    }
  }

  function reset(): void {
    loading.value = false
    error.value = null
    result.value = null
  }

  return {
    supportedLanguages: SUPPORTED_LANGUAGES,
    targetLang,
    loading,
    error,
    result,
    setTargetLang,
    translate,
    reset,
  }
}

`

### File: bookorbit/client/src/features/reader/epub/components/TranslationPopover.vue
`	s
<script setup lang="ts">
import { nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import TranslationPanel from './TranslationPanel.vue'
import { useTranslation } from '../composables/useTranslation'
import { copyToClipboard } from '@/lib/clipboard'

const props = defineProps<{
  text: string
  position: { x: number; y: number; showBelow: boolean }
}>()

const emit = defineEmits<{
  close: []
}>()

const { supportedLanguages, targetLang, loading, error, result, setTargetLang, translate, reset } = useTranslation()

const popoverRef = ref<HTMLElement | null>(null)
const popoverStyle = ref({ left: '0px', top: '0px' })
let resizeObserver: ResizeObserver | null = null

const VIEWPORT_MARGIN = 8
const FALLBACK_WIDTH = 320
const FALLBACK_HEIGHT = 240

function clamp(value: number, min: number, max: number) {
  if (max < min) return min
  return Math.min(Math.max(value, min), max)
}

function updatePosition() {
  if (typeof window === 'undefined') return

  const popoverWidth = popoverRef.value?.offsetWidth || FALLBACK_WIDTH
  const popoverHeight = popoverRef.value?.offsetHeight || FALLBACK_HEIGHT

  const desiredLeft = props.position.x - popoverWidth / 2
  const desiredTop = props.position.showBelow ? props.position.y : props.position.y - popoverHeight

  popoverStyle.value = {
    left: `${clamp(desiredLeft, VIEWPORT_MARGIN, window.innerWidth - popoverWidth - VIEWPORT_MARGIN)}px`,
    top: `${clamp(desiredTop, VIEWPORT_MARGIN, window.innerHeight - popoverHeight - VIEWPORT_MARGIN)}px`,
  }
}

async function runTranslation() {
  reset()
  await translate(props.text, targetLang.value)
}

function handleChangeLanguage(code: string) {
  setTargetLang(code)
  runTranslation()
}

function handleCopy() {
  if (result.value) {
    void copyToClipboard(result.value.translatedText)
  }
}

onMounted(async () => {
  await nextTick()
  updatePosition()
  window.addEventListener('resize', updatePosition)
  if (typeof ResizeObserver !== 'undefined' && popoverRef.value) {
    resizeObserver = new ResizeObserver(() => updatePosition())
    resizeObserver.observe(popoverRef.value)
  }
  await runTranslation()
})

onBeforeUnmount(() => {
  window.removeEventListener('resize', updatePosition)
  resizeObserver?.disconnect()
  resizeObserver = null
})

watch(
  () => [props.position.x, props.position.y, props.position.showBelow],
  () => updatePosition(),
  { immediate: true },
)

watch([loading, result, error], async () => {
  await nextTick()
  updatePosition()
})
</script>

<template>
  <Teleport to="body">
    <div class="fixed inset-0 z-[61]" @click="emit('close')" />
    <div ref="popoverRef" class="fixed z-[62] select-none" :style="popoverStyle" @mousedown.stop @click.stop>
      <div
        class="bg-card text-card-foreground rounded-lg shadow-xl border border-border w-80 min-w-64 min-h-28 max-w-[calc(100vw-16px)] max-h-[calc(100vh-16px)] overflow-auto resize"
      >
        <TranslationPanel
          :originalText="text"
          :loading="loading"
          :error="error"
          :result="result"
          :targetLang="targetLang"
          :languages="supportedLanguages"
          @changeLanguage="handleChangeLanguage"
          @retry="runTranslation"
          @copy="handleCopy"
        />
      </div>
    </div>
  </Teleport>
</template>

`
