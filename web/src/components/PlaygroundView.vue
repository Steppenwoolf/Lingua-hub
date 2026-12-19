<script setup lang="ts">
import { onMounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { apiFetch, apiJson } from '../api/client'
import { Languages, Sparkles, Clock, Database, GitBranch, ArrowLeftRight, X, Copy, Check } from 'lucide-vue-next'
import { copyToClipboard } from '../lib/clipboard'

interface PlaygroundResult {
  translation: string
  provider: string
  model?: string
  cached?: boolean
  fallback?: boolean
  latency_ms?: number
  lemma?: string
  article?: string
  plural?: string
  grammar_note?: string
  explanation?: string
}

interface LangItem {
  code: string
  name: string
}

const { t } = useI18n()

const languages = ref<LangItem[]>([
  { code: 'de', name: 'German' },
  { code: 'en', name: 'English' },
  { code: 'uk', name: 'Ukrainian' },
  { code: 'pl', name: 'Polish' },
  { code: 'fr', name: 'French' },
  { code: 'es', name: 'Spanish' },
  { code: 'it', name: 'Italian' },
])

function readPref(key: string, fallback: string): string {
  try {
    return localStorage.getItem(key) || fallback
  } catch {
    return fallback
  }
}

const fromLang = ref(readPref('lingua_hub_pg_from', 'de'))
const toLang = ref(readPref('lingua_hub_pg_to', 'uk'))
const mode = ref<'auto' | 'fast' | 'deep'>((readPref('lingua_hub_pg_mode', 'auto') as 'auto' | 'fast' | 'deep') || 'auto')
const text = ref('')
const context = ref('')
const loading = ref(false)
const errorMsg = ref('')
const result = ref<PlaygroundResult | null>(null)
const history = ref<Array<{ text: string; from: string; to: string; result: PlaygroundResult }>>([])

watch([fromLang, toLang, mode], ([f, tl, m]) => {
  try {
    localStorage.setItem('lingua_hub_pg_from', f)
    localStorage.setItem('lingua_hub_pg_to', tl)
    localStorage.setItem('lingua_hub_pg_mode', m)
  } catch {
    // ignore
  }
})

function swapLanguages() {
  if (fromLang.value === 'auto') return
  const prevFrom = fromLang.value
  fromLang.value = toLang.value
  toLang.value = prevFrom
}

const copiedResult = ref(false)

async function copyResult() {
  if (!result.value?.translation) return
  await copyToClipboard(result.value.translation)
  copiedResult.value = true
  window.setTimeout(() => { copiedResult.value = false }, 1500)
}

function clearInputs() {
  text.value = ''
  context.value = ''
  result.value = null
  errorMsg.value = ''
}

async function runTranslate() {
  if (!text.value.trim() || loading.value) return
  loading.value = true
  errorMsg.value = ''
  try {
    const res = await apiJson<PlaygroundResult>('/v1/translate', 'POST', {
      text: text.value.trim(),
      context: context.value.trim() || null,
      from: fromLang.value || 'auto',
      to: toLang.value || 'uk',
      mode: mode.value,
    })
    result.value = res
    history.value = [{ text: text.value.trim(), from: fromLang.value, to: toLang.value, result: res }, ...history.value.slice(0, 9)]
    window.dispatchEvent(new Event('lingua:health-dirty'))
  } catch (err: any) {
    errorMsg.value = err?.message || 'Request failed'
  } finally {
    loading.value = false
  }
}

async function runAnalyze() {
  if (!text.value.trim() || loading.value) return
  loading.value = true
  errorMsg.value = ''
  try {
    const res = await apiJson<PlaygroundResult>('/v1/analyze', 'POST', {
      text: text.value.trim(),
      context: context.value.trim() || null,
      from: fromLang.value || 'de',
      to: toLang.value || 'uk',
    })
    result.value = res
    history.value = [{ text: text.value.trim(), from: fromLang.value, to: toLang.value, result: res }, ...history.value.slice(0, 9)]
    window.dispatchEvent(new Event('lingua:health-dirty'))
  } catch (err: any) {
    errorMsg.value = err?.message || 'Analysis failed'
  } finally {
    loading.value = false
  }
}

onMounted(async () => {
  try {
    const res = await apiFetch<{ items: LangItem[] }>('/v1/languages')
    if (res.items?.length) languages.value = res.items
  } catch {
    // keep defaults
  }
})
</script>

<template>
  <div class="grid grid-cols-1 gap-6 lg:grid-cols-12">
    <section class="space-y-4 rounded-2xl border border-zinc-800 bg-zinc-900/70 p-5 lg:col-span-6">
      <div>
        <h2 class="text-base font-semibold text-zinc-100">{{ t('playground.title') }}</h2>
        <p class="text-xs text-zinc-400">{{ t('playground.subtitle') }}</p>
      </div>

      <div class="grid grid-cols-1 items-end gap-2.5 sm:grid-cols-12">
        <label class="space-y-1 text-xs sm:col-span-4">
          <span class="text-zinc-400">{{ t('playground.sourceLang') }}</span>
          <select v-model="fromLang" class="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs focus:border-indigo-500 focus:outline-none">
            <option value="auto">{{ t('playground.autoDetect') }}</option>
            <option v-for="l in languages" :key="l.code" :value="l.code">{{ l.name }} ({{ l.code }})</option>
          </select>
        </label>

        <div class="flex justify-center sm:col-span-1">
          <button
            type="button"
            :disabled="fromLang === 'auto'"
            :title="t('playground.swapLangs')"
            class="rounded-xl border border-zinc-700 bg-zinc-950 p-2 text-zinc-300 hover:bg-zinc-800 disabled:opacity-40"
            @click="swapLanguages"
          >
            <ArrowLeftRight class="h-3.5 w-3.5" />
          </button>
        </div>

        <label class="space-y-1 text-xs sm:col-span-3">
          <span class="text-zinc-400">{{ t('playground.targetLang') }}</span>
          <select v-model="toLang" class="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs focus:border-indigo-500 focus:outline-none">
            <option v-for="l in languages" :key="l.code" :value="l.code">{{ l.name }} ({{ l.code }})</option>
          </select>
        </label>

        <label class="space-y-1 text-xs sm:col-span-4">
          <span class="text-zinc-400">{{ t('playground.mode') }}</span>
          <select v-model="mode" class="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs focus:border-indigo-500 focus:outline-none">
            <option value="auto">{{ t('playground.modeAuto') }}</option>
            <option value="fast">{{ t('playground.modeFast') }}</option>
            <option value="deep">{{ t('playground.modeDeep') }}</option>
          </select>
        </label>
      </div>

      <div class="space-y-1 text-xs">
        <div class="flex items-center justify-between gap-2">
          <span class="text-zinc-400">{{ t('playground.textLabel') }}</span>
          <div class="flex items-center gap-2">
            <span class="text-[11px]" :class="text.length > 18000 ? 'text-amber-400' : 'text-zinc-500'">{{ text.length }} / 20000 {{ t('playground.chars') }}</span>
            <button
              v-if="text || context || result"
              type="button"
              class="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-[11px] text-zinc-300 hover:border-rose-500/50 hover:text-rose-300"
              @click="clearInputs"
            >
              <X class="h-3 w-3" />
              {{ t('playground.clearBtn') }}
            </button>
          </div>
        </div>
        <textarea
          v-model="text"
          rows="14"
          maxlength="20000"
          :placeholder="t('playground.textPlaceholder')"
          class="min-h-[16rem] max-h-[42rem] w-full resize-y overflow-y-auto rounded-xl border border-zinc-700 bg-zinc-950 p-3 text-sm leading-relaxed focus:border-indigo-500 focus:outline-none"
          @keydown.ctrl.enter="runTranslate"
        />
      </div>

      <label class="block space-y-1 text-xs">
        <span class="text-zinc-400">{{ t('playground.contextLabel') }}</span>
        <textarea
          v-model="context"
          rows="2"
          :placeholder="t('playground.contextPlaceholder')"
          class="w-full rounded-xl border border-zinc-700 bg-zinc-950 p-3 text-xs focus:border-indigo-500 focus:outline-none"
        />
      </label>

      <div v-if="errorMsg" class="rounded-xl border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-300">
        {{ errorMsg }}
      </div>

      <div class="flex flex-wrap items-center gap-2">
        <button
          :disabled="loading || !text.trim()"
          class="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
          @click="runTranslate"
        >
          <Languages class="h-3.5 w-3.5" />
          {{ loading ? t('playground.translating') : t('playground.translateBtn') }}
        </button>
        <button
          :disabled="loading || !text.trim()"
          class="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700 bg-zinc-950 px-4 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-800 disabled:opacity-50"
          @click="runAnalyze"
        >
          <Sparkles class="h-3.5 w-3.5 text-amber-400" />
          {{ t('playground.analyzeBtn') }}
        </button>
      </div>
    </section>

    <section class="space-y-4 lg:col-span-6">
      <div class="space-y-3 rounded-2xl border border-zinc-800 bg-zinc-900/70 p-5">
        <div class="flex items-center justify-between">
          <h3 class="text-sm font-semibold text-zinc-200">{{ t('playground.resultTitle') }}</h3>
          <div v-if="result" class="flex flex-wrap items-center gap-1.5 text-[11px]">
            <span class="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-indigo-300">
              {{ result.provider }}<template v-if="result.model"> · {{ result.model }}</template>
            </span>
            <span
              class="inline-flex items-center gap-1 rounded-lg border px-2 py-0.5"
              :class="result.cached ? 'border-emerald-500/40 bg-emerald-950/40 text-emerald-300' : 'border-zinc-700 bg-zinc-950 text-zinc-300'"
            >
              <Database class="h-3 w-3" />
              {{ result.cached ? t('playground.cached') : t('playground.fresh') }}
            </span>
            <span v-if="result.fallback" class="inline-flex items-center gap-1 rounded-lg border border-amber-500/40 bg-amber-950/40 px-2 py-0.5 text-amber-300">
              <GitBranch class="h-3 w-3" />
              {{ t('playground.fallback') }}
            </span>
            <span v-if="result.latency_ms !== undefined" class="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-zinc-400">
              <Clock class="h-3 w-3" />
              {{ result.latency_ms }} ms
            </span>
            <button
              type="button"
              class="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-zinc-300 hover:border-indigo-500/50 hover:text-indigo-200"
              @click="copyResult"
            >
              <Check v-if="copiedResult" class="h-3 w-3 text-emerald-400" />
              <Copy v-else class="h-3 w-3" />
              {{ copiedResult ? 'Copied' : 'Copy' }}
            </button>
          </div>
        </div>

        <div v-if="result" class="space-y-3">
          <div class="min-h-[16rem] max-h-[42rem] overflow-y-auto overscroll-contain rounded-xl border border-zinc-800 bg-zinc-950 p-4 text-sm leading-relaxed text-zinc-100 whitespace-pre-wrap">
            {{ result.translation }}
          </div>
          <div
            v-if="result.lemma || result.article || result.plural || result.grammar_note || result.explanation"
            class="grid grid-cols-1 gap-2 rounded-xl border border-zinc-800 bg-zinc-950/70 p-3 text-xs"
          >
            <div v-if="result.lemma"><span class="text-zinc-400">{{ t('playground.lemma') }}:</span> <strong class="text-zinc-200">{{ result.lemma }}</strong></div>
            <div v-if="result.article"><span class="text-zinc-400">{{ t('playground.article') }}:</span> <strong class="text-indigo-300">{{ result.article }}</strong></div>
            <div v-if="result.plural"><span class="text-zinc-400">{{ t('playground.plural') }}:</span> <span class="text-zinc-200">{{ result.plural }}</span></div>
            <div v-if="result.grammar_note"><span class="text-zinc-400">{{ t('playground.grammarNote') }}:</span> <span class="text-zinc-300">{{ result.grammar_note }}</span></div>
            <div v-if="result.explanation"><span class="text-zinc-400">{{ t('playground.explanation') }}:</span> <span class="text-zinc-300">{{ result.explanation }}</span></div>
          </div>
        </div>
        <div v-else class="flex min-h-[16rem] items-center justify-center rounded-xl border border-dashed border-zinc-800 p-8 text-center text-xs text-zinc-500">
          {{ t('playground.textPlaceholder') }}
        </div>
      </div>

      <div v-if="history.length" class="space-y-2 rounded-2xl border border-zinc-800 bg-zinc-900/50 p-4">
        <div class="flex items-center justify-between">
          <h4 class="text-xs font-semibold uppercase tracking-wider text-zinc-400">{{ t('playground.history') }}</h4>
          <button
            type="button"
            class="rounded-md border border-zinc-800 px-2 py-0.5 text-[11px] text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
            @click="history = []"
          >
            {{ t('playground.clearHistory') }}
          </button>
        </div>
        <div class="max-h-56 space-y-1.5 overflow-y-auto overscroll-contain pr-1">
          <button
            v-for="(item, idx) in history"
            :key="idx"
            class="block w-full rounded-xl border border-zinc-800 bg-zinc-950 p-2.5 text-left text-xs hover:border-indigo-500/50"
            @click="() => { text = item.text; fromLang = item.from; toLang = item.to; result = item.result }"
          >
            <div class="flex items-center justify-between gap-2 text-zinc-400">
              <span>{{ item.from }} → {{ item.to }}</span>
              <span class="text-[11px] text-indigo-300">{{ item.result.provider }}</span>
            </div>
            <div class="mt-0.5 truncate font-medium text-zinc-200">{{ item.text }}</div>
            <div class="truncate text-zinc-400">{{ item.result.translation }}</div>
          </button>
        </div>
      </div>
    </section>
  </div>
</template>
