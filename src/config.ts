import 'dotenv/config';
import { z } from 'zod';

const envSchema = z.object({
  PORT: z.coerce.number().int().positive().default(8086),
  HOST: z.string().min(1).default('0.0.0.0'),
  DB_PATH: z.string().min(1).default('./data/cache.db'),
  DEEPL_API_KEY: z.string().optional().default(''),
  DEEPL_API_URL: z.string().url().default('https://api-free.deepl.com/v2/translate'),
  LM_STUDIO_BASE_URL: z.string().url().default('http://192.168.88.254:8085'),
  LM_STUDIO_MODEL: z.string().min(1).default('hy-mt3-7b'),
  LM_CONNECT_TIMEOUT_MS: z.coerce.number().int().positive().default(2000),
  LM_REQUEST_TIMEOUT_MS: z.coerce.number().int().positive().default(45000),
  LM_COOLDOWN_MS: z.coerce.number().int().positive().default(60000),
});

export type AppConfig = z.infer<typeof envSchema>;

export const config: AppConfig = envSchema.parse(process.env);
