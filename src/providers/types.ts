export type TranslateMode = 'auto' | 'fast' | 'deep';
export type ProviderName = 'deepl' | 'google' | 'lm_studio';

export interface TranslateRequest {
  text: string;
  context?: string;
  from: string;
  to: string;
  mode: TranslateMode;
}

export interface TranslateResponse {
  translation: string;
  lemma?: string;
  article?: string;
  plural?: string;
  grammar_note?: string;
  explanation?: string;
  provider: ProviderName;
  cached: boolean;
  fallback: boolean;
}

export class ProviderUnavailableError extends Error {
  constructor(
    public readonly provider: ProviderName,
    message: string,
    public readonly isQuotaOrAuth = false,
  ) {
    super(message);
    this.name = 'ProviderUnavailableError';
  }
}
