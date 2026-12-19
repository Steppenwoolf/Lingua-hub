<script setup lang="ts">
import { computed, onActivated, onBeforeUnmount, onDeactivated, onMounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { apiFetch, apiJson } from '../api/client'
import {
  Activity,
  ChevronDown,
  ChevronRight,
  Copy,
  HelpCircle,
  Play,
  Plus,
  Save,
  Trash2,
  X,
} from 'lucide-vue-next'

interface ProviderLite {
  id: string
  name: string
  kind: string
  model: string | null
  selected_models?: string[]
  enabled: boolean
}

interface DatasetSummary {
  dataset_id: string
  name: string
  version: string
  source_lang: string
  target_lang: string
  description: string
  words_count: number
  has_passage: boolean
  glossary_count: number
  readonly: boolean
  updated_at: string
}

interface ResultRow {
  filename: string
  dataset_id: string
  profile: string
  provider: string
  model_id: string
  reasoning_mode: string
  timestamp: string
  date: string
  word_count: number
  word_det_avg_40: number
  raw_json_rate_pct: number
  repaired_json_rate_pct: number
  article_rate_pct: number
  purity_rate_pct: number
  word_avg_time_s: number
  passage_det_20: number
  passage_glossary_hits: number
  passage_glossary_total: number
  passage_time_s: number
  avg_tps: number
}

interface WordDraft {
  id: string
  term: string
  tier: string
  category: string
  context: string
  reason: string
  expected_lemma: string
  expected_article: string
  expected_plural: string
}

interface GlossaryDraft {
  source: string
  target: string
}

const props = defineProps<{
  providers: ProviderLite[]
  providerModels: Record<string, Array<{ id: string; label: string }>>
  languages: Array<{ code: string; name: string }>
}>()

const { t } = useI18n()

const LAST_DATASET_KEY = 'lingua_hub_last_benchmark_dataset'

const isOpen = ref(false)
const activeSubTab = ref<'results' | 'builder' | 'guide'>('results')
const activeTip = ref<string>('')
const datasets = ref<DatasetSummary[]>([])
const results = ref<ResultRow[]>([])
const jobs = ref<any[]>([])
const filterDatasetId = ref('')
const banner = ref('')
const errMsg = ref('')

// Sorting
type SortKey =
  | 'profile'
  | 'date'
  | 'word_det_avg_40'
  | 'raw_json_rate_pct'
  | 'repaired_json_rate_pct'
  | 'article_rate_pct'
  | 'purity_rate_pct'
  | 'word_avg_time_s'
  | 'passage_det_20'
  | 'passage_glossary_hits'
  | 'passage_time_s'
  | 'avg_tps'
const sortKey = ref<SortKey>('word_det_avg_40')
const sortDir = ref<'asc' | 'desc'>('desc')

// Run form
const runDatasetId = ref('')
const runProviderId = ref('')
const runModelId = ref('')
const runMode = ref<'default' | 'no_think' | 'think' | 'official'>('no_think')
const runDelay = ref(0)
const runningSubmitting = ref(false)

// Detail modal
const detailData = ref<any>(null)

// Builder form (clean on first visit; loads last-used from localStorage if present)
const selectedPresetId = ref('')
const formReadonly = ref(false)
const formDatasetId = ref('')
const formName = ref('')
const formDescription = ref('')
const formSrcLang = ref('')
const formTgtLang = ref('')
const formWords = ref<WordDraft[]>([])
const formPassageSource = ref('')
const formPassageText = ref('')
const formGlossary = ref<GlossaryDraft[]>([])
const formTrapsText = ref('')
const savingPreset = ref(false)

let pollTimer: ReturnType<typeof setInterval> | null = null

const runnableProviders = computed(() =>
  props.providers.filter(p => p.enabled && ['lm_studio', 'gemini', 'openai_compat'].includes(p.kind)),
)

const availableModelsForRun = computed(() => {
  const pid = runProviderId.value
  const prov = props.providers.find(p => p.id === pid)
  if (!prov) return []
  const ids = new Set<string>()
  for (const m of prov.selected_models || []) if (m) ids.add(m)
  if (prov.model) ids.add(prov.model)
  for (const d of props.providerModels[pid] || []) if (d.id) ids.add(d.id)
  return Array.from(ids)
})

const hasActiveJob = computed(() => jobs.value.some(j => j.status === 'queued' || j.status === 'running'))

const sortedResults = computed(() => {
  const arr = [...results.value]
  const k = sortKey.value
  const dir = sortDir.value === 'asc' ? 1 : -1
  arr.sort((a, b) => {
    const va = a[k]
    const vb = b[k]
    if (typeof va === 'number' && typeof vb === 'number') return (va - vb) * dir
    return String(va || '').localeCompare(String(vb || '')) * dir
  })
  return arr
})

function toggleSort(key: SortKey) {
  if (sortKey.value === key) {
    sortDir.value = sortDir.value === 'asc' ? 'desc' : 'asc'
  } else {
    sortKey.value = key
    sortDir.value = key === 'profile' || key === 'word_avg_time_s' || key === 'passage_time_s' ? 'asc' : 'desc'
  }
}

function sortArrow(key: SortKey): string {
  if (sortKey.value !== key) return ''
  return sortDir.value === 'asc' ? ' ↑' : ' ↓'
}

const GUIDE_METRICS: Array<{ colKey: string; tipKey: string }> = [
  { colKey: 'benchmark.colWord', tipKey: 'benchmark.tipWord' },
  { colKey: 'benchmark.colRawJson', tipKey: 'benchmark.tipRawJson' },
  { colKey: 'benchmark.colRepJson', tipKey: 'benchmark.tipRepJson' },
  { colKey: 'benchmark.colArticle', tipKey: 'benchmark.tipArticle' },
  { colKey: 'benchmark.colPurity', tipKey: 'benchmark.tipPurity' },
  { colKey: 'benchmark.colWordS', tipKey: 'benchmark.tipWordS' },
  { colKey: 'benchmark.colPassage', tipKey: 'benchmark.tipPassage' },
  { colKey: 'benchmark.colGlossary', tipKey: 'benchmark.tipGlossary' },
  { colKey: 'benchmark.colPassageS', tipKey: 'benchmark.tipPassageS' },
  { colKey: 'benchmark.colTps', tipKey: 'benchmark.tipTps' },
  { colKey: 'benchmark.colDate', tipKey: 'benchmark.tipDate' },
]

function toggleTip(tipKey: string) {
  activeTip.value = activeTip.value === tipKey ? '' : tipKey
}

function persistLastDataset(id: string) {
  try {
    if (id) localStorage.setItem(LAST_DATASET_KEY, id)
    else localStorage.removeItem(LAST_DATASET_KEY)
  } catch {
    // ignore storage errors
  }
}

function getLastDataset(): string {
  try {
    return localStorage.getItem(LAST_DATASET_KEY) || ''
  } catch {
    return ''
  }
}

function resetBuilderForm() {
  selectedPresetId.value = ''
  formReadonly.value = false
  formDatasetId.value = ''
  formName.value = ''
  formDescription.value = ''
  formSrcLang.value = props.languages[0]?.code || ''
  formTgtLang.value = props.languages[1]?.code || ''
  formWords.value = []
  formPassageSource.value = ''
  formPassageText.value = ''
  formGlossary.value = []
  formTrapsText.value = ''
}

async function loadDatasets() {
  const res = await apiFetch<{ items: DatasetSummary[] }>('/v1/benchmarks/datasets')
  datasets.value = res.items || []
}

async function loadResults() {
  const q = filterDatasetId.value ? `?dataset_id=${encodeURIComponent(filterDatasetId.value)}` : ''
  const res = await apiFetch<{ items: ResultRow[] }>(`/v1/benchmarks/results${q}`)
  results.value = res.items || []
}

async function loadJobs() {
  const res = await apiFetch<{ items: any[] }>('/v1/benchmarks/jobs')
  jobs.value = res.items || []
  syncPolling()
}

function syncPolling() {
  if (hasActiveJob.value && !pollTimer) {
    pollTimer = setInterval(async () => {
      await loadJobs()
      if (!hasActiveJob.value) {
        await loadResults()
      }
    }, 2500)
  } else if (!hasActiveJob.value && pollTimer) {
    clearInterval(pollTimer)
    pollTimer = null
  }
}

async function loadPresetIntoBuilder(datasetId: string, persist = true) {
  errMsg.value = ''
  if (!datasetId) {
    resetBuilderForm()
    return
  }
  try {
    const d = await apiFetch<any>(`/v1/benchmarks/datasets/${encodeURIComponent(datasetId)}`)
    selectedPresetId.value = d.dataset_id
    runDatasetId.value = d.dataset_id
    formReadonly.value = Boolean(d.readonly)
    formDatasetId.value = d.dataset_id || ''
    formName.value = d.name || d.dataset_id || ''
    formDescription.value = d.description || ''
    formSrcLang.value = d.source_lang || ''
    formTgtLang.value = d.target_lang || ''
    formWords.value = (d.words || []).map((w: any, idx: number) => ({
      id: w.id || `w${String(idx + 1).padStart(2, '0')}`,
      term: w.term || '',
      tier: w.tier || 'B2',
      category: w.category || 'custom',
      context: w.context || '',
      reason: w.reason || '',
      expected_lemma: w.expected?.lemma || '',
      expected_article: w.expected?.article || '',
      expected_plural: w.expected?.plural_contains || '',
    }))
    const p = d.passage || {}
    formPassageSource.value = p.source || ''
    formPassageText.value = p.text || ''
    formGlossary.value = (p.glossary || []).map((g: any) => ({ source: g.source || '', target: g.target || '' }))
    formTrapsText.value = (p.traps || []).join('\n')
    if (persist) persistLastDataset(d.dataset_id)
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to load preset'
  }
}

function cloneCurrentPreset() {
  const base = (formDatasetId.value || 'custom').replace(/[^a-z0-9_-]/gi, '').toLowerCase()
  formDatasetId.value = `${base}_copy`
  formName.value = formName.value ? `${formName.value} (copy)` : 'Custom copy'
  formReadonly.value = false
  selectedPresetId.value = ''
}

function addWordRow() {
  const idx = formWords.value.length + 1
  formWords.value.push({
    id: `w${String(idx).padStart(2, '0')}`,
    term: '',
    tier: 'B2',
    category: 'custom',
    context: '',
    reason: '',
    expected_lemma: '',
    expected_article: '',
    expected_plural: '',
  })
}

function addGlossaryRow() {
  formGlossary.value.push({ source: '', target: '' })
}

async function savePreset() {
  errMsg.value = ''
  banner.value = ''
  const did = formDatasetId.value.trim().toLowerCase()
  if (!did) {
    errMsg.value = 'Preset ID is required (lowercase letters, digits, - or _)'
    return
  }
  if (!formSrcLang.value || !formTgtLang.value) {
    errMsg.value = 'Select source and target languages'
    return
  }
  savingPreset.value = true
  try {
    const payload = {
      dataset_id: did,
      name: formName.value.trim() || did,
      version: '1.0.0',
      source_lang: formSrcLang.value,
      target_lang: formTgtLang.value,
      description: formDescription.value.trim(),
      words: formWords.value
        .filter(w => w.term.trim())
        .map((w, idx) => ({
          id: w.id || `w${String(idx + 1).padStart(2, '0')}`,
          term: w.term.trim(),
          tier: w.tier || 'B2',
          category: w.category || 'custom',
          context: w.context.trim() || null,
          reason: w.reason.trim() || '',
          expected: {
            lemma: w.expected_lemma.trim() || null,
            article: w.expected_article.trim() || null,
            plural_contains: w.expected_plural.trim() || null,
          },
        })),
      passage: {
        id: 'p01',
        source: formPassageSource.value.trim(),
        text: formPassageText.value.trim(),
        glossary: formGlossary.value
          .filter(g => g.source.trim() && g.target.trim())
          .map(g => ({ source: g.source.trim(), target: g.target.trim() })),
        traps: formTrapsText.value
          .split('\n')
          .map(s => s.trim())
          .filter(Boolean),
      },
    }
    await apiJson(`/v1/benchmarks/datasets/${encodeURIComponent(did)}`, 'PUT', payload)
    selectedPresetId.value = did
    runDatasetId.value = did
    persistLastDataset(did)
    await loadDatasets()
    banner.value = t('benchmark.savedOk')
    setTimeout(() => { banner.value = '' }, 3000)
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to save preset'
  } finally {
    savingPreset.value = false
  }
}

async function deletePreset() {
  if (!selectedPresetId.value || formReadonly.value) return
  if (!confirm(t('benchmark.confirmDeletePreset', { name: formName.value || selectedPresetId.value }))) return
  errMsg.value = ''
  try {
    await apiFetch(`/v1/benchmarks/datasets/${encodeURIComponent(selectedPresetId.value)}`, { method: 'DELETE' })
    persistLastDataset('')
    resetBuilderForm()
    await loadDatasets()
    banner.value = t('benchmark.deletedOk')
    setTimeout(() => { banner.value = '' }, 2500)
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to delete preset'
  }
}

async function startRun() {
  if (!runDatasetId.value || !runProviderId.value || !runModelId.value.trim()) return
  errMsg.value = ''
  runningSubmitting.value = true
  try {
    persistLastDataset(runDatasetId.value)
    await apiJson('/v1/benchmarks/run', 'POST', {
      dataset_id: runDatasetId.value,
      provider_id: runProviderId.value,
      model_id: runModelId.value.trim(),
      reasoning_mode: runMode.value,
      delay_s: Number(runDelay.value) || 0,
    })
    await loadJobs()
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to start benchmark'
  } finally {
    runningSubmitting.value = false
  }
}

async function cancelRun(jobId: string) {
  await apiFetch(`/v1/benchmarks/jobs/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' })
  await loadJobs()
}

async function openResultDetail(filename: string) {
  errMsg.value = ''
  try {
    detailData.value = await apiFetch<any>(`/v1/benchmarks/results/${encodeURIComponent(filename)}`)
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to load result details'
  }
}

async function removeResult(row: ResultRow) {
  if (!confirm(t('benchmark.confirmDeleteResult', { name: row.profile }))) return
  errMsg.value = ''
  try {
    await apiFetch(`/v1/benchmarks/results/${encodeURIComponent(row.filename)}`, { method: 'DELETE' })
    await loadResults()
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to delete result'
  }
}

watch(
  () => runnableProviders.value,
  (list) => {
    if (!runProviderId.value && list.length) {
      runProviderId.value = list[0].id
    }
  },
  { immediate: true },
)

watch(
  () => runProviderId.value,
  () => {
    const first = availableModelsForRun.value[0] || ''
    if (!availableModelsForRun.value.includes(runModelId.value)) {
      runModelId.value = first
    }
  },
)

let dataLoaded = false

async function ensureBenchmarkLoaded() {
  if (dataLoaded) return
  dataLoaded = true
  await Promise.all([loadDatasets(), loadResults(), loadJobs()])
  const lastId = getLastDataset()
  if (lastId && datasets.value.some(d => d.dataset_id === lastId)) {
    await loadPresetIntoBuilder(lastId, false)
  } else {
    resetBuilderForm()
  }
}

watch(isOpen, (open) => {
  if (open) {
    ensureBenchmarkLoaded()
    if (hasActiveJob.value) syncPolling()
  } else if (pollTimer) {
    clearInterval(pollTimer)
    pollTimer = null
  }
})

onMounted(() => {
  if (isOpen.value) ensureBenchmarkLoaded()
})

onActivated(() => {
  if (isOpen.value && hasActiveJob.value) syncPolling()
})
onDeactivated(() => {
  if (pollTimer) {
    clearInterval(pollTimer)
    pollTimer = null
  }
})
onBeforeUnmount(() => {
  if (pollTimer) {
    clearInterval(pollTimer)
    pollTimer = null
  }
})
</script>

<template>
  <section class="rounded-2xl border border-zinc-800 bg-zinc-900/70">
    <!-- Accordion Header -->
    <button
      type="button"
      class="flex w-full items-center justify-between gap-3 px-5 py-4 text-left transition hover:bg-zinc-800/30"
      @click="isOpen = !isOpen"
    >
      <div class="flex items-center gap-2.5">
        <ChevronDown v-if="isOpen" class="h-4 w-4 text-zinc-400" />
        <ChevronRight v-else class="h-4 w-4 text-zinc-400" />
        <Activity class="h-4 w-4 text-indigo-400" />
        <div>
          <div class="flex items-center gap-2">
            <h3 class="text-sm font-semibold text-zinc-100">{{ t('benchmark.title') }}</h3>
            <span class="rounded-full border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-[10px] text-zinc-400">
              {{ t('benchmark.runsBadge', { runs: results.length, sets: datasets.length }) }}
            </span>
          </div>
          <p class="text-[11px] text-zinc-400">{{ t('benchmark.subtitle') }}</p>
        </div>
      </div>
      <span v-if="hasActiveJob" class="rounded-full border border-amber-500/40 bg-amber-950/40 px-2.5 py-0.5 text-[11px] text-amber-300">
        {{ t('benchmark.running') }}…
      </span>
    </button>

    <!-- Accordion Body -->
    <div v-if="isOpen" class="space-y-4 border-t border-zinc-800 p-5 text-xs">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div class="inline-flex rounded-xl border border-zinc-700 bg-zinc-950 p-0.5">
          <button
            class="rounded-lg px-3 py-1 font-medium transition"
            :class="activeSubTab === 'results' ? 'bg-indigo-600 text-white' : 'text-zinc-400 hover:text-zinc-200'"
            @click="activeSubTab = 'results'"
          >
            {{ t('benchmark.tabResults') }} ({{ results.length }})
          </button>
          <button
            class="rounded-lg px-3 py-1 font-medium transition"
            :class="activeSubTab === 'builder' ? 'bg-indigo-600 text-white' : 'text-zinc-400 hover:text-zinc-200'"
            @click="activeSubTab = 'builder'"
          >
            {{ t('benchmark.tabBuilder') }} ({{ datasets.length }})
          </button>
          <button
            class="inline-flex items-center gap-1 rounded-lg px-3 py-1 font-medium transition"
            :class="activeSubTab === 'guide' ? 'bg-indigo-600 text-white' : 'text-zinc-400 hover:text-zinc-200'"
            @click="activeSubTab = 'guide'"
          >
            <HelpCircle class="h-3.5 w-3.5" />
            {{ t('benchmark.tabGuide') }}
          </button>
        </div>

        <div v-if="banner" class="rounded-lg border border-emerald-500/40 bg-emerald-950/40 px-2.5 py-1 text-[11px] text-emerald-300">
          {{ banner }}
        </div>
      </div>

      <div v-if="errMsg" class="rounded-xl border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-[11px] text-rose-300">
        {{ errMsg }}
      </div>

      <!-- TAB 1: LEADERBOARD & RUN -->
      <div v-if="activeSubTab === 'results'" class="space-y-4">
        <!-- Run bar -->
        <div class="grid grid-cols-1 gap-2 rounded-xl border border-zinc-800 bg-zinc-950/70 p-3 sm:grid-cols-2 lg:grid-cols-6">
          <select v-model="runDatasetId" class="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-zinc-100">
            <option value="">{{ t('benchmark.selectPreset') }}</option>
            <option v-for="d in datasets" :key="d.dataset_id" :value="d.dataset_id">
              {{ d.name }} ({{ d.source_lang }}→{{ d.target_lang }})
            </option>
          </select>
          <select v-model="runProviderId" class="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-zinc-100">
            <option v-for="p in runnableProviders" :key="p.id" :value="p.id">{{ p.name }}</option>
          </select>
          <input
            v-model="runModelId"
            list="bench-model-options"
            :placeholder="t('benchmark.model')"
            class="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-zinc-100"
          />
          <datalist id="bench-model-options">
            <option v-for="m in availableModelsForRun" :key="m" :value="m" />
          </datalist>
          <select v-model="runMode" class="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-zinc-100">
            <option value="no_think">no_think</option>
            <option value="default">default</option>
            <option value="think">think</option>
            <option value="official">official</option>
          </select>
          <input
            v-model.number="runDelay"
            type="number"
            min="0"
            max="30"
            step="0.5"
            :placeholder="t('benchmark.delaySec')"
            :title="t('benchmark.delaySec')"
            class="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-zinc-100"
          />
          <button
            :disabled="runningSubmitting || !runDatasetId || !runProviderId || !runModelId.trim()"
            class="inline-flex items-center justify-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500 disabled:opacity-40"
            @click="startRun"
          >
            <Play class="h-3.5 w-3.5" />
            {{ t('benchmark.runBtn') }}
          </button>
        </div>

        <!-- Active / failed jobs -->
        <div v-if="jobs.some(x => x.status === 'queued' || x.status === 'running' || x.status === 'error')" class="space-y-1.5">
          <div
            v-for="j in jobs.filter(x => x.status === 'queued' || x.status === 'running' || x.status === 'error')"
            :key="j.job_id"
            class="flex items-center justify-between gap-2 rounded-xl border px-3 py-2 text-[11px]"
            :class="j.status === 'error' ? 'border-rose-500/40 bg-rose-950/30' : 'border-indigo-500/40 bg-indigo-950/30'"
          >
            <span :class="j.status === 'error' ? 'text-rose-200' : 'text-indigo-200'">
              <strong>{{ j.model_id }}</strong> ({{ j.reasoning_mode }}) · {{ j.completed }}/{{ j.total }} · {{ j.message || j.error || j.status }}
            </span>
            <button
              v-if="j.status === 'queued' || j.status === 'running'"
              class="rounded border border-rose-500/40 px-2 py-0.5 text-rose-300 hover:bg-rose-950/40"
              @click="cancelRun(j.job_id)"
            >
              {{ t('benchmark.cancelBtn') }}
            </button>
          </div>
        </div>

        <!-- Filter & mobile info hint -->
        <div class="flex flex-wrap items-center justify-between gap-2">
          <select
            v-model="filterDatasetId"
            class="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-[11px] text-zinc-200"
            @change="loadResults"
          >
            <option value="">{{ t('benchmark.allSets') }}</option>
            <option v-for="d in datasets" :key="d.dataset_id" :value="d.dataset_id">
              {{ d.name }}
            </option>
          </select>
          <span class="text-[10px] text-zinc-500">{{ t('benchmark.guideOpenHint') }}</span>
        </div>

        <!-- Tap-friendly metric explanation banner (phones/tablets & desktop) -->
        <div v-if="activeTip" class="flex items-start justify-between gap-2 rounded-xl border border-indigo-500/40 bg-indigo-950/30 px-3 py-2 text-[11px] text-indigo-100">
          <span>{{ t(activeTip) }}</span>
          <button class="shrink-0 text-indigo-300 hover:text-white" @click="activeTip = ''">✕</button>
        </div>

        <!-- Sortable Leaderboard Table -->
        <div v-if="sortedResults.length" class="overflow-x-auto rounded-xl border border-zinc-800 bg-zinc-950/50">
          <table class="w-full text-left text-[11px]">
            <thead class="border-b border-zinc-800 bg-zinc-900/70 text-[10px] uppercase text-zinc-400">
              <tr>
                <th class="cursor-pointer whitespace-nowrap px-3 py-2 hover:text-zinc-100" @click="toggleSort('profile')">
                  {{ t('benchmark.colModel') }}{{ sortArrow('profile') }}
                </th>
                <th class="cursor-pointer whitespace-nowrap px-2 py-2 text-right hover:text-zinc-100" :title="t('benchmark.tipWord')" @click="toggleSort('word_det_avg_40')">
                  {{ t('benchmark.colWord') }}{{ sortArrow('word_det_avg_40') }}
                  <button type="button" class="ml-0.5 text-zinc-500 hover:text-indigo-300" @click.stop="toggleTip('benchmark.tipWord')">?</button>
                </th>
                <th class="cursor-pointer whitespace-nowrap px-2 py-2 text-right hover:text-zinc-100" :title="t('benchmark.tipRawJson')" @click="toggleSort('raw_json_rate_pct')">
                  {{ t('benchmark.colRawJson') }}{{ sortArrow('raw_json_rate_pct') }}
                  <button type="button" class="ml-0.5 text-zinc-500 hover:text-indigo-300" @click.stop="toggleTip('benchmark.tipRawJson')">?</button>
                </th>
                <th class="cursor-pointer whitespace-nowrap px-2 py-2 text-right hover:text-zinc-100" :title="t('benchmark.tipRepJson')" @click="toggleSort('repaired_json_rate_pct')">
                  {{ t('benchmark.colRepJson') }}{{ sortArrow('repaired_json_rate_pct') }}
                  <button type="button" class="ml-0.5 text-zinc-500 hover:text-indigo-300" @click.stop="toggleTip('benchmark.tipRepJson')">?</button>
                </th>
                <th class="cursor-pointer whitespace-nowrap px-2 py-2 text-right hover:text-zinc-100" :title="t('benchmark.tipArticle')" @click="toggleSort('article_rate_pct')">
                  {{ t('benchmark.colArticle') }}{{ sortArrow('article_rate_pct') }}
                  <button type="button" class="ml-0.5 text-zinc-500 hover:text-indigo-300" @click.stop="toggleTip('benchmark.tipArticle')">?</button>
                </th>
                <th class="cursor-pointer whitespace-nowrap px-2 py-2 text-right hover:text-zinc-100" :title="t('benchmark.tipPurity')" @click="toggleSort('purity_rate_pct')">
                  {{ t('benchmark.colPurity') }}{{ sortArrow('purity_rate_pct') }}
                  <button type="button" class="ml-0.5 text-zinc-500 hover:text-indigo-300" @click.stop="toggleTip('benchmark.tipPurity')">?</button>
                </th>
                <th class="cursor-pointer whitespace-nowrap px-2 py-2 text-right hover:text-zinc-100" :title="t('benchmark.tipWordS')" @click="toggleSort('word_avg_time_s')">
                  {{ t('benchmark.colWordS') }}{{ sortArrow('word_avg_time_s') }}
                  <button type="button" class="ml-0.5 text-zinc-500 hover:text-indigo-300" @click.stop="toggleTip('benchmark.tipWordS')">?</button>
                </th>
                <th class="cursor-pointer whitespace-nowrap px-2 py-2 text-right hover:text-zinc-100" :title="t('benchmark.tipPassage')" @click="toggleSort('passage_det_20')">
                  {{ t('benchmark.colPassage') }}{{ sortArrow('passage_det_20') }}
                  <button type="button" class="ml-0.5 text-zinc-500 hover:text-indigo-300" @click.stop="toggleTip('benchmark.tipPassage')">?</button>
                </th>
                <th class="cursor-pointer whitespace-nowrap px-2 py-2 text-right hover:text-zinc-100" :title="t('benchmark.tipGlossary')" @click="toggleSort('passage_glossary_hits')">
                  {{ t('benchmark.colGlossary') }}{{ sortArrow('passage_glossary_hits') }}
                  <button type="button" class="ml-0.5 text-zinc-500 hover:text-indigo-300" @click.stop="toggleTip('benchmark.tipGlossary')">?</button>
                </th>
                <th class="cursor-pointer whitespace-nowrap px-2 py-2 text-right hover:text-zinc-100" :title="t('benchmark.tipPassageS')" @click="toggleSort('passage_time_s')">
                  {{ t('benchmark.colPassageS') }}{{ sortArrow('passage_time_s') }}
                  <button type="button" class="ml-0.5 text-zinc-500 hover:text-indigo-300" @click.stop="toggleTip('benchmark.tipPassageS')">?</button>
                </th>
                <th class="cursor-pointer whitespace-nowrap px-2 py-2 text-right hover:text-zinc-100" :title="t('benchmark.tipTps')" @click="toggleSort('avg_tps')">
                  {{ t('benchmark.colTps') }}{{ sortArrow('avg_tps') }}
                  <button type="button" class="ml-0.5 text-zinc-500 hover:text-indigo-300" @click.stop="toggleTip('benchmark.tipTps')">?</button>
                </th>
                <th class="cursor-pointer whitespace-nowrap px-2 py-2 hover:text-zinc-100" :title="t('benchmark.tipDate')" @click="toggleSort('date')">
                  {{ t('benchmark.colDate') }}{{ sortArrow('date') }}
                  <button type="button" class="ml-0.5 text-zinc-500 hover:text-indigo-300" @click.stop="toggleTip('benchmark.tipDate')">?</button>
                </th>
                <th class="px-2 py-2 text-right"></th>
              </tr>
            </thead>
            <tbody class="divide-y divide-zinc-800/60">
              <tr
                v-for="r in sortedResults"
                :key="r.filename"
                class="cursor-pointer transition hover:bg-zinc-800/40"
                @click="openResultDetail(r.filename)"
              >
                <td class="whitespace-nowrap px-3 py-2 font-mono font-medium text-zinc-100">{{ r.profile }}</td>
                <td class="px-2 py-2 text-right font-semibold text-indigo-300">{{ r.word_det_avg_40.toFixed(1) }}</td>
                <td class="px-2 py-2 text-right text-zinc-300">{{ Math.round(r.raw_json_rate_pct) }}%</td>
                <td class="px-2 py-2 text-right text-zinc-300">{{ Math.round(r.repaired_json_rate_pct) }}%</td>
                <td class="px-2 py-2 text-right" :class="r.article_rate_pct >= 85 ? 'text-emerald-300 font-semibold' : 'text-zinc-300'">
                  {{ Math.round(r.article_rate_pct) }}%
                </td>
                <td class="px-2 py-2 text-right text-zinc-300">{{ Math.round(r.purity_rate_pct) }}%</td>
                <td class="px-2 py-2 text-right text-zinc-400">{{ r.word_avg_time_s.toFixed(2) }}s</td>
                <td class="px-2 py-2 text-right font-semibold text-emerald-300">{{ r.passage_det_20 }}</td>
                <td class="px-2 py-2 text-right text-zinc-300">{{ r.passage_glossary_hits }}/{{ r.passage_glossary_total }}</td>
                <td class="px-2 py-2 text-right text-zinc-400">{{ r.passage_time_s.toFixed(2) }}s</td>
                <td class="px-2 py-2 text-right text-zinc-400">{{ r.avg_tps.toFixed(1) }}</td>
                <td class="whitespace-nowrap px-2 py-2 text-zinc-400">{{ r.date }}</td>
                <td class="px-2 py-2 text-right" @click.stop>
                  <button
                    :title="t('benchmark.deleteResult')"
                    class="rounded p-1 text-zinc-500 hover:bg-rose-950/50 hover:text-rose-300"
                    @click="removeResult(r)"
                  >
                    <Trash2 class="h-3.5 w-3.5" />
                  </button>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <div v-else class="rounded-xl border border-zinc-800 bg-zinc-950/40 p-6 text-center text-zinc-500">
          {{ t('benchmark.noResults') }}
        </div>
      </div>

      <!-- TAB 2: DATASET BUILDER -->
      <div v-else-if="activeSubTab === 'builder'" class="space-y-4">
        <div class="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-zinc-800 bg-zinc-950/70 p-3">
          <div class="flex flex-wrap items-center gap-2">
            <select
              :value="selectedPresetId"
              class="w-full rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-zinc-100 sm:w-auto sm:min-w-[220px]"
              @change="loadPresetIntoBuilder(($event.target as HTMLSelectElement).value)"
            >
              <option value="">{{ t('benchmark.selectPreset') }}</option>
              <option v-for="d in datasets" :key="d.dataset_id" :value="d.dataset_id">
                {{ d.name }} ({{ d.source_lang }}→{{ d.target_lang }} · {{ d.words_count }}w)
              </option>
            </select>
            <button class="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-zinc-200 hover:bg-zinc-800" @click="resetBuilderForm">
              <Plus class="h-3.5 w-3.5" />
              {{ t('benchmark.newPreset') }}
            </button>
            <button
              v-if="selectedPresetId"
              class="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-zinc-200 hover:bg-zinc-800"
              @click="cloneCurrentPreset"
            >
              <Copy class="h-3.5 w-3.5" />
              {{ t('benchmark.clonePreset') }}
            </button>
          </div>
          <div class="flex items-center gap-2">
            <button
              v-if="selectedPresetId && !formReadonly"
              class="inline-flex items-center gap-1 rounded-lg border border-rose-500/40 px-2.5 py-1.5 text-rose-300 hover:bg-rose-950/40"
              @click="deletePreset"
            >
              <Trash2 class="h-3.5 w-3.5" />
              {{ t('benchmark.deletePreset') }}
            </button>
            <button
              :disabled="savingPreset || formReadonly"
              class="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-3.5 py-1.5 font-medium text-white hover:bg-indigo-500 disabled:opacity-40"
              @click="savePreset"
            >
              <Save class="h-3.5 w-3.5" />
              {{ t('benchmark.savePreset') }}
            </button>
          </div>
        </div>

        <div v-if="formReadonly" class="rounded-xl border border-amber-500/40 bg-amber-950/30 px-3 py-2 text-[11px] text-amber-200">
          {{ t('benchmark.readonlyNotice') }}
        </div>

        <!-- Metadata with clear labels -->
        <div class="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div class="space-y-1">
            <label class="block text-[11px] font-medium text-zinc-300">{{ t('benchmark.labelPresetId') }}</label>
            <input
              v-model="formDatasetId"
              :disabled="formReadonly"
              :placeholder="t('benchmark.datasetId')"
              class="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-zinc-100 disabled:opacity-60"
            />
            <p class="text-[10px] text-zinc-500">{{ t('benchmark.labelPresetIdHint') }}</p>
          </div>
          <div class="space-y-1">
            <label class="block text-[11px] font-medium text-zinc-300">{{ t('benchmark.labelPresetName') }}</label>
            <input
              v-model="formName"
              :disabled="formReadonly"
              :placeholder="t('benchmark.datasetName')"
              class="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100 disabled:opacity-60"
            />
            <p class="text-[10px] text-zinc-500">{{ t('benchmark.labelPresetNameHint') }}</p>
          </div>
          <div class="space-y-1">
            <label class="block text-[11px] font-medium text-zinc-300">{{ t('benchmark.labelSourceLang') }}</label>
            <select v-model="formSrcLang" :disabled="formReadonly" class="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100 disabled:opacity-60">
              <option value="">{{ t('benchmark.sourceLang') }}...</option>
              <option v-for="l in languages" :key="l.code" :value="l.code">{{ l.name }} ({{ l.code }})</option>
            </select>
          </div>
          <div class="space-y-1">
            <label class="block text-[11px] font-medium text-zinc-300">{{ t('benchmark.labelTargetLang') }}</label>
            <select v-model="formTgtLang" :disabled="formReadonly" class="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100 disabled:opacity-60">
              <option value="">{{ t('benchmark.targetLang') }}...</option>
              <option v-for="l in languages" :key="l.code" :value="l.code">{{ l.name }} ({{ l.code }})</option>
            </select>
          </div>
        </div>

        <div class="space-y-1">
          <label class="block text-[11px] font-medium text-zinc-300">{{ t('benchmark.labelDescription') }}</label>
          <input
            v-model="formDescription"
            :disabled="formReadonly"
            :placeholder="t('benchmark.description')"
            class="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100 disabled:opacity-60"
          />
        </div>

        <!-- Words editor -->
        <div class="space-y-2 rounded-xl border border-zinc-800 bg-zinc-950/50 p-3">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h4 class="font-semibold text-zinc-200">{{ t('benchmark.wordsTitle') }} ({{ formWords.length }})</h4>
              <p class="text-[10px] text-zinc-500">{{ t('benchmark.wordsHint') }}</p>
            </div>
            <button
              v-if="!formReadonly"
              class="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] text-indigo-300 hover:bg-zinc-800"
              @click="addWordRow"
            >
              {{ t('benchmark.addWord') }}
            </button>
          </div>
          <div class="max-h-72 space-y-1.5 overflow-y-auto pr-1">
            <div v-for="(w, idx) in formWords" :key="`${w.id}-${idx}`" class="grid grid-cols-1 gap-1.5 rounded-lg border border-zinc-800 bg-zinc-900/60 p-2 md:grid-cols-[1.5fr_70px_1.2fr_75px_1.2fr_auto]">
              <input v-model="w.term" :disabled="formReadonly" :placeholder="t('benchmark.term')" class="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100 disabled:opacity-60" />
              <select v-model="w.tier" :disabled="formReadonly" class="rounded border border-zinc-700 bg-zinc-950 px-1.5 py-1 text-zinc-200 disabled:opacity-60">
                <option value="A2">A2</option>
                <option value="B1">B1</option>
                <option value="B2">B2</option>
                <option value="C1">C1</option>
                <option value="C2">C2</option>
              </select>
              <input v-model="w.expected_lemma" :disabled="formReadonly" :placeholder="t('benchmark.expLemma')" class="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100 disabled:opacity-60" />
              <input v-model="w.expected_article" :disabled="formReadonly" :placeholder="t('benchmark.expArticle')" class="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100 disabled:opacity-60" />
              <input v-model="w.expected_plural" :disabled="formReadonly" :placeholder="t('benchmark.expPlural')" class="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100 disabled:opacity-60" />
              <button
                v-if="!formReadonly"
                class="rounded border border-zinc-800 px-2 py-1 text-zinc-400 hover:text-rose-300"
                @click="formWords.splice(idx, 1)"
              >
                ✕
              </button>
              <input
                v-model="w.context"
                :disabled="formReadonly"
                :placeholder="t('benchmark.context')"
                class="rounded border border-zinc-800 bg-zinc-950/70 px-2 py-1 text-[11px] text-zinc-300 disabled:opacity-60 md:col-span-3"
              />
              <input
                v-model="w.reason"
                :disabled="formReadonly"
                :placeholder="t('benchmark.reason')"
                class="rounded border border-zinc-800 bg-zinc-950/70 px-2 py-1 text-[11px] text-zinc-300 disabled:opacity-60 md:col-span-3"
              />
            </div>
          </div>
        </div>

        <!-- Passage editor -->
        <div class="space-y-2 rounded-xl border border-zinc-800 bg-zinc-950/50 p-3">
          <h4 class="font-semibold text-zinc-200">{{ t('benchmark.passageTitle') }}</h4>
          <input
            v-model="formPassageSource"
            :disabled="formReadonly"
            :placeholder="t('benchmark.passageSource')"
            class="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100 disabled:opacity-60"
          />
          <textarea
            v-model="formPassageText"
            :disabled="formReadonly"
            rows="6"
            :placeholder="t('benchmark.passageText')"
            class="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-zinc-100 disabled:opacity-60"
          />

          <div class="space-y-1.5 pt-1">
            <div class="flex items-center justify-between">
              <span class="text-[11px] font-medium text-zinc-300">{{ t('benchmark.glossaryTitle') }}</span>
              <button
                v-if="!formReadonly"
                class="rounded border border-zinc-700 bg-zinc-900 px-2 py-0.5 text-[10px] text-indigo-300 hover:bg-zinc-800"
                @click="addGlossaryRow"
              >
                {{ t('benchmark.addGlossary') }}
              </button>
            </div>
            <div v-for="(g, idx) in formGlossary" :key="idx" class="flex items-center gap-1.5">
              <input v-model="g.source" :disabled="formReadonly" placeholder="Source term" class="flex-1 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100 disabled:opacity-60" />
              <span class="text-zinc-500">→</span>
              <input v-model="g.target" :disabled="formReadonly" placeholder="Target term" class="flex-1 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100 disabled:opacity-60" />
              <button v-if="!formReadonly" class="rounded border border-zinc-800 px-2 py-1 text-zinc-400 hover:text-rose-300" @click="formGlossary.splice(idx, 1)">✕</button>
            </div>
          </div>

          <div class="space-y-1">
            <label class="block text-[11px] font-medium text-zinc-300">{{ t('benchmark.trapsTitle') }}</label>
            <textarea
              v-model="formTrapsText"
              :disabled="formReadonly"
              rows="3"
              :placeholder="t('benchmark.trapsHint')"
              class="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-[11px] text-zinc-300 disabled:opacity-60"
            />
          </div>
        </div>
      </div>

      <!-- TAB 3: GUIDE & METRICS -->
      <div v-else class="space-y-4 text-xs">
        <div class="rounded-xl border border-zinc-800 bg-zinc-950/60 p-4">
          <h4 class="mb-2 text-sm font-semibold text-zinc-100">{{ t('benchmark.guideMetricsTitle') }}</h4>
          <dl class="divide-y divide-zinc-800/70">
            <div v-for="m in GUIDE_METRICS" :key="m.colKey" class="grid gap-1 py-2 md:grid-cols-[170px_1fr]">
              <dt class="font-semibold text-indigo-300">{{ t(m.colKey) }}</dt>
              <dd class="text-zinc-300">{{ t(m.tipKey) }}</dd>
            </div>
          </dl>
        </div>

        <div class="grid gap-4 md:grid-cols-2">
          <div class="space-y-1.5 rounded-xl border border-zinc-800 bg-zinc-950/60 p-4">
            <h4 class="text-sm font-semibold text-zinc-100">{{ t('benchmark.guideBuilderTitle') }}</h4>
            <p class="text-zinc-300">{{ t('benchmark.guideBuilderStep1') }}</p>
            <p class="text-zinc-300">{{ t('benchmark.guideBuilderStep2') }}</p>
            <p class="text-zinc-300">{{ t('benchmark.guideBuilderStep3') }}</p>
            <p class="text-zinc-300">{{ t('benchmark.guideBuilderStep4') }}</p>
            <p class="text-zinc-300">{{ t('benchmark.guideBuilderStep5') }}</p>
          </div>

          <div class="space-y-2 rounded-xl border border-zinc-800 bg-zinc-950/60 p-4">
            <h4 class="text-sm font-semibold text-zinc-100">{{ t('benchmark.guideRunTitle') }}</h4>
            <p class="leading-relaxed text-zinc-300">{{ t('benchmark.guideRunModes') }}</p>
            <p class="leading-relaxed text-zinc-400">{{ t('benchmark.guideRunDelay') }}</p>
          </div>
        </div>
      </div>
    </div>

    <!-- Result Detail Modal -->
    <div v-if="detailData" class="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4" @click.self="detailData = null">
      <div class="flex max-h-[88vh] w-full max-w-4xl flex-col rounded-2xl border border-zinc-700 bg-zinc-900 shadow-2xl">
        <div class="flex items-center justify-between border-b border-zinc-800 px-5 py-3">
          <div>
            <h3 class="text-sm font-semibold text-zinc-100">{{ t('benchmark.detailTitle') }}: <span class="font-mono text-indigo-300">{{ detailData.profile }}</span></h3>
            <p class="text-[11px] text-zinc-400">{{ detailData.date }} · {{ detailData.dataset_id }}</p>
          </div>
          <button class="rounded p-1 text-zinc-400 hover:bg-zinc-800" @click="detailData = null">
            <X class="h-4 w-4" />
          </button>
        </div>
        <div class="space-y-4 overflow-y-auto p-5 text-xs">
          <div v-if="detailData.passage?.translated_text" class="space-y-1.5">
            <h4 class="font-semibold text-zinc-200">{{ t('benchmark.translatedPassage') }}</h4>
            <div class="whitespace-pre-line rounded-xl border border-zinc-800 bg-zinc-950 p-3.5 leading-relaxed text-zinc-200">
              {{ detailData.passage.translated_text }}
            </div>
          </div>

          <div v-if="detailData.words?.length" class="space-y-1.5">
            <h4 class="font-semibold text-zinc-200">{{ t('benchmark.wordsBreakdown') }} ({{ detailData.words.length }})</h4>
            <div class="overflow-x-auto rounded-xl border border-zinc-800">
              <table class="w-full text-left text-[11px]">
                <thead class="border-b border-zinc-800 bg-zinc-950 text-[10px] uppercase text-zinc-400">
                  <tr>
                    <th class="px-2.5 py-1.5">Term</th>
                    <th class="px-2 py-1.5">Art</th>
                    <th class="px-2 py-1.5">Lemma</th>
                    <th class="px-2 py-1.5">Translation</th>
                    <th class="px-2 py-1.5 text-right">Score</th>
                  </tr>
                </thead>
                <tbody class="divide-y divide-zinc-800/60 bg-zinc-900/40">
                  <tr v-for="w in detailData.words" :key="w.id">
                    <td class="px-2.5 py-1.5 font-medium text-zinc-100">{{ w.term }}</td>
                    <td class="px-2 py-1.5 font-mono" :class="w.score?.article_ok ? 'text-emerald-300' : 'text-rose-300'">
                      {{ w.score?.parsed?.article ?? '—' }}
                    </td>
                    <td class="px-2 py-1.5 text-zinc-300">{{ w.score?.parsed?.lemma ?? '—' }}</td>
                    <td class="px-2 py-1.5 text-zinc-300">{{ w.score?.parsed?.translation ?? '—' }}</td>
                    <td class="px-2 py-1.5 text-right font-mono text-indigo-300">{{ w.score?.det_score_40 ?? 0 }}/40</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  </section>
</template>
