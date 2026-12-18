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
      try {
        const result = await this.runFastWaterfall(req);
        this.cache.set(cacheKey, req.from, req.to, 'fast', result.provider, result);
        return result;
      } catch (fastErr) {
        if (isLmStudioOnline()) {
          console.warn('[router] Fast waterfall failed, falling back to LM Studio:', fastErr);
          const lmResult = await translateWithLmStudio(req.text, req.context, req.from, req.to);
          return {
            ...lmResult,
            fallback: true,
          };
        }
        throw fastErr;
      }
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
