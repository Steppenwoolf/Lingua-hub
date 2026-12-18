import { ProviderUnavailableError, type TranslateResponse } from './types.js';

const GOOGLE_GTX_URL = 'https://translate.googleapis.com/translate_a/single';
const GOOGLE_CLIENTS5_URL = 'https://clients5.google.com/translate_a/t';
const BROWSER_USER_AGENT =
  'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';

function parseGtxResponse(data: unknown): string {
  if (!Array.isArray(data) || !Array.isArray(data[0])) {
    throw new ProviderUnavailableError('google', 'Unexpected Google GTX response shape');
  }
  const segments = (data[0] as unknown[])
    .filter((seg): seg is [string, ...unknown[]] => Array.isArray(seg) && typeof seg[0] === 'string')
    .map(seg => seg[0]);
  return segments.join('').trim();
}

function parseClients5Response(data: unknown): string {
  if (!Array.isArray(data) || data.length === 0) {
    throw new ProviderUnavailableError('google', 'Unexpected Google clients5 response shape');
  }
  const segments = data
    .map(item => (typeof item === 'string' ? item : Array.isArray(item) && typeof item[0] === 'string' ? item[0] : ''))
    .filter(Boolean);
  return segments.join(' ').trim();
}

async function fetchGoogleGtx(text: string, from: string, to: string): Promise<string> {
  const url = new URL(GOOGLE_GTX_URL);
  url.searchParams.set('client', 'gtx');
  url.searchParams.set('sl', from || 'auto');
  url.searchParams.set('tl', to);
  url.searchParams.set('dt', 't');
  url.searchParams.set('q', text);

  const response = await fetch(url.toString(), {
    method: 'GET',
    signal: AbortSignal.timeout(5000),
    headers: {
      Accept: 'application/json',
      'User-Agent': BROWSER_USER_AGENT,
    },
  }).catch((err: unknown) => {
    throw new ProviderUnavailableError('google', `Google GTX network error: ${String(err)}`);
  });

  if (!response.ok) {
    throw new ProviderUnavailableError('google', `Google Translate HTTP ${response.status}`);
  }

  return parseGtxResponse(await response.json());
}

async function fetchGoogleClients5(text: string, from: string, to: string): Promise<string> {
  const url = new URL(GOOGLE_CLIENTS5_URL);
  url.searchParams.set('client', 'dict-chrome-ex');
  url.searchParams.set('sl', from || 'auto');
  url.searchParams.set('tl', to);
  url.searchParams.set('q', text);

  const response = await fetch(url.toString(), {
    method: 'GET',
    signal: AbortSignal.timeout(5000),
    headers: {
      Accept: 'application/json',
      'User-Agent': BROWSER_USER_AGENT,
    },
  }).catch((err: unknown) => {
    throw new ProviderUnavailableError('google', `Google clients5 network error: ${String(err)}`);
  });

  if (!response.ok) {
    throw new ProviderUnavailableError('google', `Google clients5 HTTP ${response.status}`);
  }

  return parseClients5Response(await response.json());
}

export async function translateWithGoogle(
  text: string,
  from: string,
  to: string,
): Promise<TranslateResponse> {
  let translatedText = '';
  try {
    translatedText = await fetchGoogleGtx(text, from, to);
  } catch (gtxErr) {
    console.warn('[google] GTX endpoint failed, trying clients5:', gtxErr);
    translatedText = await fetchGoogleClients5(text, from, to);
  }

  if (!translatedText) {
    throw new ProviderUnavailableError('google', 'Google Translate returned empty text');
  }

  return {
    translation: translatedText,
    provider: 'google',
    cached: false,
    fallback: false,
  };
}
