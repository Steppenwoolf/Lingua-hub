import cors from '@fastify/cors';
import Fastify from 'fastify';
import { z } from 'zod';
import { TranslationCache } from './cache.js';
import { config } from './config.js';
import { isDeeplConfigured } from './providers/deepl.js';
import { completeWithLmStudio, isLmStudioOnline } from './providers/lmstudio.js';
import { ProviderUnavailableError } from './providers/types.js';
import { TranslationRouter } from './router.js';

const translateBodySchema = z.object({
  text: z.string().trim().min(1, 'text must not be empty').max(20000),
  context: z.string().max(20000).optional(),
  from: z.string().trim().min(2).max(16).default('de'),
  to: z.string().trim().min(2).max(16).default('uk'),
  mode: z.enum(['auto', 'fast', 'deep']).default('auto'),
});

const llmCompleteBodySchema = z.object({
  messages: z
    .array(
      z.object({
        role: z.enum(['system', 'user', 'assistant']),
        content: z.string().min(1).max(60000),
      }),
    )
    .min(1)
    .max(20),
  model: z.string().trim().min(1).max(120).optional(),
  temperature: z.number().min(0).max(2).optional(),
  max_tokens: z.number().int().min(1).max(16384).optional(),
  priority: z.enum(['high', 'low']).default('low'),
  reasoning_effort: z.enum(['none', 'minimal', 'low', 'medium', 'high']).optional(),
});

async function bootstrap() {
  const app = Fastify({ logger: true });
  await app.register(cors, { origin: true });

  const cache = new TranslationCache(config.DB_PATH);
  const router = new TranslationRouter(cache);

  app.get('/v1/health', async () => {
    return {
      status: 'ok',
      lmStudioOnline: isLmStudioOnline(),
      lmStudioModel: config.LM_STUDIO_MODEL,
      deeplConfigured: isDeeplConfigured(),
      cacheCount: cache.getCount(),
    };
  });

  app.post('/v1/translate', async (request, reply) => {
    const parsed = translateBodySchema.safeParse(request.body);
    if (!parsed.success) {
      return reply.code(400).send({
        error: 'Invalid request body',
        details: parsed.error.flatten(),
      });
    }

    try {
      const result = await router.translate(parsed.data);
      return result;
    } catch (err) {
      if (err instanceof ProviderUnavailableError) {
        return reply.code(503).send({
          error: 'All translation providers unavailable',
          detail: err.message,
        });
      }
      request.log.error(err);
      return reply.code(500).send({ error: 'Internal translation error' });
    }
  });

  app.post('/v1/llm/complete', async (request, reply) => {
    const parsed = llmCompleteBodySchema.safeParse(request.body);
    if (!parsed.success) {
      return reply.code(400).send({
        error: 'Invalid request body',
        details: parsed.error.flatten(),
      });
    }

    const abortController = new AbortController();
    reply.raw.on('close', () => {
      if (!reply.raw.writableEnded) {
        abortController.abort();
      }
    });

    try {
      const result = await completeWithLmStudio({
        messages: parsed.data.messages,
        model: parsed.data.model,
        temperature: parsed.data.temperature,
        maxTokens: parsed.data.max_tokens,
        priority: parsed.data.priority,
        reasoningEffort: parsed.data.reasoning_effort,
        signal: abortController.signal,
      });
      return result;
    } catch (err) {
      if (err instanceof ProviderUnavailableError) {
        return reply.code(503).send({
          error: 'LM Studio unavailable',
          detail: err.message,
        });
      }
      request.log.error(err);
      return reply.code(500).send({ error: 'Internal LLM completion error' });
    }
  });

  const shutdown = async () => {
    await app.close();
    cache.close();
    process.exit(0);
  };

  process.on('SIGINT', () => void shutdown());
  process.on('SIGTERM', () => void shutdown());

  await app.listen({ port: config.PORT, host: config.HOST });
}

bootstrap().catch(err => {
  console.error('[lingua-hub] Failed to start:', err);
  process.exit(1);
});
