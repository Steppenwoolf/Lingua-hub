import { config } from '../config.js';
import { ProviderUnavailableError, type TranslateResponse } from './types.js';

let deeplQuotaExhaustedUntil = 0;

export function isDeeplConfigured(): boolean {
  return Boolean(config.DEEPL_API_KEY && config.DEEPL_API_KEY.trim().length > 0);
}

export function isDeeplAvailable(): boolean {
  return isDeeplConfigured() && Date.now() >= deeplQuotaExhaustedUntil;
}

export async function translateWithDeepl(
  text: string,
  from: string,
  to: string,
): Promise<TranslateResponse> {
  if (!isDeeplConfigured()) {
    throw new ProviderUnavailableError('deepl', 'DEEPL_API_KEY is not configured');
  }

  if (Date.now() < deeplQuotaExhaustedUntil) {
    throw new ProviderUnavailableError('deepl', 'DeepL temporary cooldown active', true);
  }

  const body = new URLSearchParams();
  body.set('text', text);
  body.set('target_lang', to.toUpperCase());
  if (from && from.toLowerCase() !== 'auto') {
    body.set('source_lang', from.toUpperCase());
  }

  const response = await fetch(config.DEEPL_API_URL, {
    method: 'POST',
    signal: AbortSignal.timeout(5000),
    headers: {
      Authorization: `DeepL-Auth-Key ${config.DEEPL_API_KEY.trim()}`,
      'Content-Type': 'application/x-www-form-urlencoded',
    },
    body: body.toString(),
  }).catch((err: unknown) => {
    throw new ProviderUnavailableError('deepl', `DeepL network error: ${String(err)}`);
  });

  if (response.status === 456 || response.status === 403 || response.status === 429) {
    deeplQuotaExhaustedUntil = Date.now() + 5 * 60_000;
    throw new ProviderUnavailableError('deepl', `DeepL quota/auth error HTTP ${response.status}`, true);
  }

  if (!response.ok) {
    throw new ProviderUnavailableError('deepl', `DeepL HTTP ${response.status}`);
  }

  const payload = (await response.json()) as {
    translations?: Array<{ text?: string }>;
  };
  const translatedText = payload.translations?.[0]?.text?.trim();
  if (!translatedText) {
    throw new ProviderUnavailableError('deepl', 'DeepL returned empty translation');
  }

  return {
    translation: translatedText,
    provider: 'deepl',
    cached: false,
    fallback: false,
  };
}
