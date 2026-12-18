import { createHash } from 'node:crypto';
import { mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import Database from 'better-sqlite3';
import type { ProviderName, TranslateMode, TranslateResponse } from './providers/types.js';

export class TranslationCache {
  private db: Database.Database;

  constructor(dbPath: string) {
    mkdirSync(dirname(dbPath), { recursive: true });
    this.db = new Database(dbPath);
    this.db.pragma('journal_mode = WAL');
    this.db.pragma('synchronous = NORMAL');
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS translation_cache (
        hash TEXT PRIMARY KEY,
        source_lang TEXT NOT NULL,
        target_lang TEXT NOT NULL,
        mode TEXT NOT NULL,
        provider TEXT NOT NULL,
        response_json TEXT NOT NULL,
        created_at INTEGER NOT NULL
      );
    `);
  }

  static computeKey(
    text: string,
    context: string | undefined,
    from: string,
    to: string,
    mode: Exclude<TranslateMode, 'auto'>,
  ): string {
    const normalized = JSON.stringify({
      text: text.trim(),
      context: context?.trim() ?? '',
      from: from.toLowerCase(),
      to: to.toLowerCase(),
      mode,
    });
    return createHash('sha256').update(normalized).digest('hex');
  }

  get(hash: string): TranslateResponse | null {
    const row = this.db
      .prepare('SELECT response_json FROM translation_cache WHERE hash = ?')
      .get(hash) as { response_json: string } | undefined;
    if (!row) return null;
    try {
      const parsed = JSON.parse(row.response_json) as TranslateResponse;
      return { ...parsed, cached: true };
    } catch {
      return null;
    }
  }

  set(
    hash: string,
    sourceLang: string,
    targetLang: string,
    mode: Exclude<TranslateMode, 'auto'>,
    provider: ProviderName,
    response: TranslateResponse,
  ): void {
    this.db
      .prepare(
        `INSERT OR REPLACE INTO translation_cache
          (hash, source_lang, target_lang, mode, provider, response_json, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(hash, sourceLang, targetLang, mode, provider, JSON.stringify(response), Date.now());
  }

  getCount(): number {
    const row = this.db.prepare('SELECT COUNT(*) AS cnt FROM translation_cache').get() as { cnt: number };
    return row.cnt;
  }

  close(): void {
    this.db.close();
  }
}
