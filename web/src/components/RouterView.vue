<script setup lang="ts">
import { computed, onActivated, onDeactivated, onMounted, onUnmounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { apiFetch, apiJson } from '../api/client'
import BenchmarkAccordion from './BenchmarkAccordion.vue'
import { Cpu, Plus, Play, Trash2, ArrowUp, ArrowDown, RefreshCw, Layers, BookOpen, Download, Upload, Search } from 'lucide-vue-next'

interface ProviderItem {
  id: string
  name: string
  kind: 'lm_studio' | 'gemini' | 'openai_compat' | 'deepl' | 'google' | 'dictionary'
  base_url: string | null
  model: string | null
  selected_models: string[]
  api_key_env: string | null
  capabilities: string[]
  limits: Record<string, any>
  enabled: boolean
  is_local_gpu: boolean
}

interface DiscoveredModel {
  id: string
  label: string
  loaded?: boolean
  context_length?: number | null
}

interface ChainStep {
  step_order: number
  provider_id: string
  model_override: string | null
  params: Record<string, any>
  enabled: boolean
}

interface TierMeta {
  id: string
  label: string
  description: string
}

const { t, locale } = useI18n()

const providers = ref<ProviderItem[]>([])
const providerModels = ref<Record<string, DiscoveredModel[]>>({})
const providerDiscoveryErr = ref<Record<string, string>>({})
const discoveringId = ref<string | null>(null)
const chains = ref<Record<string, ChainStep[]>>({})
const policies = ref<Record<string, string>>({})
const tiersMeta = ref<TierMeta[]>([])
const health = ref<any>(null)
const usage = ref<any>(null)
const testResults = ref<Record<string, any>>({})
const testingId = ref<string | null>(null)
const probingGpu = ref(false)
const errMsg = ref('')
const modalErr = ref('')
const statusBanner = ref('')
const showAddModal = ref(false)
const addStepProvider = ref<Record<string, string>>({})

// Offline Dictionaries state
const dictSources = ref<any[]>([])
const dictLanguages = ref<Array<{ code: string; name: string }>>([])
const kaikkiAvailableCodes = ref<string[]>([])
const dictStats = ref<any>({})
const dictJobs = ref<any[]>([])
const dictBatchJobs = ref<any[]>([])
const dictSettings = ref({ auto_collect: true, allow_mt_bare: true })
const dictKaikkiFrom = ref('')
const dictKaikkiTo = ref('')
const dictKaikkiCustomUrl = ref('')
const dictUploadLangFrom = ref('')
const dictUploadLangTo = ref('')
const dictUploadName = ref('')
const dictUploadFile = ref<File | null>(null)
const dictUploading = ref(false)
const dictTestWord = ref('')
const dictTestFrom = ref('')
const dictTestTo = ref('')
const dictTestRes = ref<any>(null)
const showDictBrowser = ref(false)
const dictBrowseSourceId = ref('')
const dictBrowseQuery = ref('')
const dictBrowseItems = ref<any[]>([])
const dictBrowseTotal = ref(0)
const dictBrowseOffset = ref(0)
const DICT_BROWSE_LIMIT = 40
const dictEditingEntry = ref<any>(null)
const showDictBatch = ref(false)
const dictBatchText = ref('')
const dictBatchFile = ref<File | null>(null)
const dictBatchTier = ref('book_pass2')
const dictBatchStarting = ref(false)
let dictPollTimer: ReturnType<typeof setInterval> | null = null

const KIND_DEFAULTS: Record<ProviderItem['kind'], { url: string; env: string; gpu: boolean; caps: string }> = {
  openai_compat: { url: 'https://api.deepseek.com/v1', env: 'OPENAI_COMPAT_API_KEY', gpu: false, caps: 'translate,analyze,chat,glossary' },
  lm_studio: { url: 'http://127.0.0.1:8085', env: '', gpu: true, caps: 'translate,analyze,chat,json,glossary,edit' },
  gemini: { url: 'https://generativelanguage.googleapis.com/v1beta', env: 'GEMINI_API_KEY', gpu: false, caps: 'translate,analyze,chat,json,glossary,edit' },
  deepl: { url: 'https://api-free.deepl.com/v2/translate', env: 'DEEPL_API_KEY', gpu: false, caps: 'translate' },
  google: { url: '', env: '', gpu: false, caps: 'translate' },
  dictionary: { url: '', env: '', gpu: false, caps: 'translate' },
}

const newProv = ref({
  id: '',
  name: '',
  kind: 'openai_compat' as ProviderItem['kind'],
  base_url: KIND_DEFAULTS.openai_compat.url,
  model: '',
  api_key_env: KIND_DEFAULTS.openai_compat.env,
  capabilities: KIND_DEFAULTS.openai_compat.caps,
  is_local_gpu: false,
  enabled: true,
})

watch(
  () => newProv.value.kind,
  (k) => {
    const def = KIND_DEFAULTS[k]
    newProv.value.base_url = def.url
    newProv.value.api_key_env = def.env
    newProv.value.is_local_gpu = def.gpu
    newProv.value.capabilities = def.caps
  }
)

const hasDuplicates = computed(() => {
  const seen = new Set<string>()
  for (const p of providers.value) {
    if (p.kind !== 'lm_studio' && p.kind !== 'gemini') continue
    const sig = `${p.kind}::${(p.base_url || '').toLowerCase()}::${p.api_key_env || ''}`
    if (seen.has(sig)) return true
    seen.add(sig)
  }
  return false
})

const orderedTiers = computed<TierMeta[]>(() => {
  if (tiersMeta.value.length) return tiersMeta.value
  return Object.keys(chains.value).map(id => ({ id, label: id, description: '' }))
})

async function discoverProviderModels(providerId: string, refresh = false) {
  if (refresh) discoveringId.value = providerId
  try {
    const res = await apiFetch<{ ok: boolean; models: DiscoveredModel[]; error?: string }>(
      `/v1/providers/${encodeURIComponent(providerId)}/models?refresh=${refresh ? 'true' : 'false'}`
    )
    providerModels.value[providerId] = res.models || []
    providerDiscoveryErr.value[providerId] = res.ok ? '' : (res.error || '')
  } catch (err: any) {
    providerDiscoveryErr.value[providerId] = err?.message || 'Discovery failed'
  } finally {
    if (refresh) discoveringId.value = null
  }
}

async function loadAll(probeGpu = false) {
  errMsg.value = ''
  if (probeGpu) probingGpu.value = true
  try {
    const [pRes, cRes, hRes, uRes, dRes] = await Promise.all([
      apiFetch<{ items: ProviderItem[] }>('/v1/providers'),
      apiFetch<{ chains: Record<string, ChainStep[]>; policies: Record<string, string>; tiers_meta?: TierMeta[] }>('/v1/chains'),
      apiFetch(probeGpu ? '/v1/health?probe=1' : '/v1/health'),
      apiFetch('/v1/usage'),
      apiFetch<any>('/v1/dictionaries').catch(() => null),
    ])
    providers.value = pRes.items || []
    chains.value = cRes.chains || {}
    policies.value = cRes.policies || {}
    tiersMeta.value = cRes.tiers_meta || []
    health.value = hRes
    usage.value = uRes
    if (dRes) applyDictResponse(dRes)

    for (const tMeta of orderedTiers.value) {
      if (!addStepProvider.value[tMeta.id] && providers.value.length) {
        addStepProvider.value[tMeta.id] = providers.value[0].id
      }
    }

    await Promise.all(
      providers.value
        .filter(p => p.enabled && (p.kind === 'lm_studio' || p.kind === 'gemini' || p.kind === 'openai_compat'))
        .map(p => discoverProviderModels(p.id, probeGpu))
    )
    if (probeGpu) window.dispatchEvent(new Event('lingua:health-dirty'))
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to load router data'
  } finally {
    if (probeGpu) probingGpu.value = false
  }
}

/** Full discovered catalog for picking rows inside a Provider Connection card. */
function discoveredCatalogForProvider(providerId: string, currentVal?: string | null): DiscoveredModel[] {
  const list = [...(providerModels.value[providerId] || [])]
  const prov = providers.value.find(p => p.id === providerId)
  if (prov?.model && !list.some(m => m.id === prov.model)) {
    list.push({ id: prov.model, label: prov.model })
  }
  if (currentVal && !list.some(m => m.id === currentVal)) {
    list.unshift({ id: currentVal, label: `${currentVal} (saved)` })
  }
  return list
}

/** Working models ONLY for Chain step dropdowns (avoids flooding chains with 100+ unused models). */
function workingModelsForChain(providerId: string, currentVal?: string | null): DiscoveredModel[] {
  const prov = providers.value.find(p => p.id === providerId)
  if (!prov) return currentVal ? [{ id: currentVal, label: currentVal }] : []
  if (prov.kind === 'deepl' || prov.kind === 'google' || prov.kind === 'dictionary') return []

  const catalog = providerModels.value[providerId] || []
  const catalogById = new Map(catalog.map(m => [m.id, m]))
  const selectedIds = prov.selected_models?.length ? prov.selected_models : (prov.model ? [prov.model] : [])
  const out: DiscoveredModel[] = selectedIds.map(id => catalogById.get(id) || { id, label: id })
  if (currentVal && !out.some(m => m.id === currentVal)) {
    out.unshift(catalogById.get(currentVal) || { id: currentVal, label: `${currentVal} (saved)` })
  }
  return out
}

function effectiveSelectedRows(p: ProviderItem): string[] {
  if (p.selected_models && p.selected_models.length) return p.selected_models
  return p.model ? [p.model] : []
}

async function updateSelectedModelRow(p: ProviderItem, idx: number, newModelId: string) {
  const next = [...effectiveSelectedRows(p)]
  if (!newModelId) {
    next.splice(idx, 1)
  } else {
    next[idx] = newModelId
  }
  const deduped = Array.from(new Set(next.filter(Boolean)))
  await patchProvider(p, { selected_models: deduped })
}

async function addWorkingModelRow(p: ProviderItem) {
  const current = effectiveSelectedRows(p)
  const catalog = discoveredCatalogForProvider(p.id)
  const candidate = catalog.find(m => !current.includes(m.id))?.id || catalog[0]?.id || p.model || ''
  if (!candidate) {
    providerDiscoveryErr.value[p.id] = 'No models discovered yet — click Discover Models first'
    return
  }
  if (current.includes(candidate)) {
    providerDiscoveryErr.value[p.id] = 'All discovered models are already added'
    return
  }
  await patchProvider(p, { selected_models: [...current, candidate] })
}

async function removeWorkingModelRow(p: ProviderItem, idx: number) {
  const next = [...effectiveSelectedRows(p)]
  next.splice(idx, 1)
  await patchProvider(p, { selected_models: next })
}

const editingLimitKey = ref<string | null>(null)
const limitDraft = ref<{
  rpm: string
  tpm: string
  rpd: string
  temperature: string
  max_tokens: string
  thinking_level: string
}>({ rpm: '', tpm: '', rpd: '', temperature: '', max_tokens: '', thinking_level: '' })

function modelOverrideSummary(p: ProviderItem, mId: string): string {
  const ov = (p.limits?.model_overrides && typeof p.limits.model_overrides === 'object')
    ? p.limits.model_overrides[mId]
    : null
  if (!ov || typeof ov !== 'object') return ''
  const parts: string[] = []
  if (ov.rpm) parts.push(`${ov.rpm} rpm`)
  if (ov.tpm) parts.push(`${ov.tpm} tpm`)
  if (ov.rpd) parts.push(`${ov.rpd} rpd`)
  if (ov.thinking_level) parts.push(String(ov.thinking_level))
  return parts.join(' · ')
}

function toggleModelLimitEditor(p: ProviderItem, mId: string) {
  const key = `${p.id}::${mId}`
  if (editingLimitKey.value === key) {
    editingLimitKey.value = null
    return
  }
  const ov = (p.limits?.model_overrides && typeof p.limits.model_overrides === 'object')
    ? (p.limits.model_overrides[mId] || {})
    : {}
  limitDraft.value = {
    rpm: ov.rpm !== undefined ? String(ov.rpm) : '',
    tpm: ov.tpm !== undefined ? String(ov.tpm) : '',
    rpd: ov.rpd !== undefined ? String(ov.rpd) : '',
    temperature: ov.temperature !== undefined ? String(ov.temperature) : '',
    max_tokens: ov.max_tokens !== undefined ? String(ov.max_tokens) : '',
    thinking_level: ov.thinking_level !== undefined ? String(ov.thinking_level) : '',
  }
  editingLimitKey.value = key
}

async function saveModelLimits(p: ProviderItem, mId: string) {
  errMsg.value = ''
  try {
    const curLimits = { ...(p.limits || {}) }
    const curOverrides = { ...(curLimits.model_overrides || {}) }
    const prev = { ...(curOverrides[mId] || {}) }
    const d = limitDraft.value

    const setNum = (field: string, raw: string | number | null | undefined, isFloat = false) => {
      const t = String(raw ?? '').trim()
      if (!t) {
        delete prev[field]
        return
      }
      const n = isFloat ? Number(t) : parseInt(t, 10)
      if (!Number.isNaN(n) && n >= 0) prev[field] = n
    }

    setNum('rpm', d.rpm)
    setNum('tpm', d.tpm)
    setNum('rpd', d.rpd)
    setNum('temperature', d.temperature, true)
    setNum('max_tokens', d.max_tokens)
    const think = String(d.thinking_level ?? '').trim()
    if (think) {
      prev.thinking_level = think
    } else {
      delete prev.thinking_level
    }

    curOverrides[mId] = prev
    curLimits.model_overrides = curOverrides
    await patchProvider(p, { limits: curLimits })
    editingLimitKey.value = null
    statusBanner.value = `Saved limits for ${mId}`
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to save model limits'
  }
}

function makeSlug(text: string): string {
  const cleaned = text.trim().toLowerCase().replace(/[^a-z0-9_-]+/g, '_').replace(/^[_-]+|[_-]+$/g, '')
  return cleaned.length >= 2 ? cleaned.slice(0, 64) : `${newProv.value.kind}_${Date.now().toString().slice(-4)}`
}

async function createProvider() {
  modalErr.value = ''
  const cleanName = newProv.value.name.trim()
  let cleanId = newProv.value.id.trim().toLowerCase()
  if (!cleanName) {
    modalErr.value = t('router.idNameRequired')
    return
  }
  if (!cleanId) {
    cleanId = makeSlug(cleanName)
  }
  try {
    await apiJson('/v1/providers', 'POST', {
      id: cleanId,
      name: cleanName,
      kind: newProv.value.kind,
      base_url: newProv.value.base_url.trim() || null,
      model: newProv.value.model.trim() || null,
      selected_models: newProv.value.model.trim() ? [newProv.value.model.trim()] : [],
      api_key_env: newProv.value.api_key_env.trim() || null,
      capabilities: newProv.value.capabilities.split(',').map(s => s.trim()).filter(Boolean),
      enabled: newProv.value.enabled,
      is_local_gpu: newProv.value.is_local_gpu,
    })
    showAddModal.value = false
    newProv.value = {
      id: '',
      name: '',
      kind: 'openai_compat',
      base_url: KIND_DEFAULTS.openai_compat.url,
      model: '',
      api_key_env: KIND_DEFAULTS.openai_compat.env,
      capabilities: KIND_DEFAULTS.openai_compat.caps,
      is_local_gpu: false,
      enabled: true,
    }
    await loadAll(false)
  } catch (err: any) {
    modalErr.value = err?.message || 'Failed to register provider'
  }
}

async function patchProvider(p: ProviderItem, patch: Partial<ProviderItem>) {
  errMsg.value = ''
  try {
    await apiJson(`/v1/providers/${encodeURIComponent(p.id)}`, 'PATCH', patch)
    await loadAll(false)
  } catch (err: any) {
    errMsg.value = err?.message || 'Update failed'
  }
}

async function deleteProvider(id: string) {
  if (!confirm(`Delete provider "${id}"? Routing chains referencing it will be updated.`)) return
  errMsg.value = ''
  try {
    await apiFetch(`/v1/providers/${encodeURIComponent(id)}`, { method: 'DELETE' })
    await loadAll(false)
  } catch (err: any) {
    errMsg.value = err?.message || 'Delete failed'
  }
}

async function consolidateProviders() {
  errMsg.value = ''
  try {
    const res = await apiJson<{ removed_providers: number }>('/v1/providers/consolidate', 'POST')
    statusBanner.value = `Merged duplicate connections (${res.removed_providers} removed)`
    setTimeout(() => { statusBanner.value = '' }, 4000)
    await loadAll(false)
  } catch (err: any) {
    errMsg.value = err?.message || 'Consolidation failed'
  }
}

async function testProvider(id: string) {
  testingId.value = id
  try {
    testResults.value[id] = await apiJson(`/v1/providers/${encodeURIComponent(id)}/test`, 'POST')
    window.dispatchEvent(new Event('lingua:health-dirty'))
  } catch (err: any) {
    testResults.value[id] = { ok: false, error: err?.message || 'Probe failed' }
  } finally {
    testingId.value = null
  }
}

function moveStep(tier: string, idx: number, dir: -1 | 1) {
  const list = [...(chains.value[tier] || [])]
  const target = idx + dir
  if (target < 0 || target >= list.length) return
  ;[list[idx], list[target]] = [list[target], list[idx]]
  chains.value[tier] = list
}

function removeStep(tier: string, idx: number) {
  const list = [...(chains.value[tier] || [])]
  list.splice(idx, 1)
  chains.value[tier] = list
}

function addStep(tier: string) {
  const pid = addStepProvider.value[tier]
  if (!pid) return
  const opts = workingModelsForChain(pid)
  const defaultMod = opts.length ? opts[0].id : null
  const list = [...(chains.value[tier] || [])]
  list.push({ step_order: list.length, provider_id: pid, model_override: defaultMod, params: {}, enabled: true })
  chains.value[tier] = list
}

function onChainStepProviderChange(st: ChainStep) {
  const opts = workingModelsForChain(st.provider_id)
  st.model_override = opts.length ? opts[0].id : null
}

async function saveChain(tier: string) {
  errMsg.value = ''
  try {
    const steps = (chains.value[tier] || []).map(st => ({
      provider_id: st.provider_id,
      model_override: st.model_override?.trim() || null,
      params: st.params || {},
      enabled: st.enabled,
    }))
    await apiJson(`/v1/chains/${encodeURIComponent(tier)}`, 'PUT', {
      steps,
      offline_policy: policies.value[tier] || null,
    })
    statusBanner.value = `Saved chain: ${tier}`
    setTimeout(() => { statusBanner.value = '' }, 2500)
    await loadAll(false)
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to save chain'
  }
}

async function clearCache(kind: 'quick' | 'chunk' | 'all') {
  if (!confirm(`Clear ${kind} translation cache?`)) return
  errMsg.value = ''
  try {
    await apiFetch(`/v1/cache?kind=${kind}`, { method: 'DELETE' })
    await loadAll(false)
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to clear cache'
  }
}

function applyDictResponse(dRes: any) {
  dictSources.value = dRes.sources || []
  dictLanguages.value = dRes.languages || []
  kaikkiAvailableCodes.value = dRes.kaikki_available_codes || []
  dictStats.value = dRes.stats || {}
  dictJobs.value = dRes.jobs || []
  dictBatchJobs.value = dRes.batch_jobs || []
  if (dRes.settings) {
    dictSettings.value = {
      auto_collect: Boolean(dRes.settings.auto_collect),
      allow_mt_bare: Boolean(dRes.settings.allow_mt_bare),
    }
  }

  const langs = dictLanguages.value.map(l => l.code)
  const uiTarget = langs.includes(locale.value) ? locale.value : (langs[1] || langs[0] || 'en')
  const defaultSrc = langs.find(c => c !== uiTarget) || langs[0] || 'en'
  if (!dictKaikkiFrom.value) dictKaikkiFrom.value = defaultSrc
  if (!dictKaikkiTo.value) dictKaikkiTo.value = uiTarget
  if (!dictUploadLangFrom.value) dictUploadLangFrom.value = defaultSrc
  if (!dictUploadLangTo.value) dictUploadLangTo.value = uiTarget
  if (!dictTestFrom.value || !dictTestTo.value) {
    if (dictSources.value.length) {
      dictTestFrom.value = dictSources.value[0].source_lang
      dictTestTo.value = dictSources.value[0].target_lang
    } else {
      dictTestFrom.value = defaultSrc
      dictTestTo.value = uiTarget
    }
  }
  syncDictPolling()
}

const dictAllSourceOptions = computed(() => {
  const byCode = new Map(dictLanguages.value.map(l => [l.code, l.name]))
  for (const code of kaikkiAvailableCodes.value) {
    if (!byCode.has(code)) byCode.set(code, code.toUpperCase())
  }
  return Array.from(byCode.entries()).map(([code, name]) => ({
    code,
    name,
    hasAuto: kaikkiAvailableCodes.value.includes(code),
  }))
})

const currentKaikkiPairInstalled = computed(() => {
  const sid = `kaikki-${dictKaikkiFrom.value}-${dictKaikkiTo.value}`
  return dictSources.value.some((s: any) => s.id === sid)
})

const currentKaikkiPairRunning = computed(() => {
  const sid = `kaikki-${dictKaikkiFrom.value}-${dictKaikkiTo.value}`
  return dictJobs.value.some(
    (j: any) => j.source_id === sid && (j.status === 'queued' || j.status === 'downloading' || j.status === 'parsing')
  )
})

async function loadDictionaries() {
  try {
    const dRes = await apiFetch<any>('/v1/dictionaries')
    applyDictResponse(dRes)
  } catch {
    // ignore background poll errors
  }
}

function syncDictPolling() {
  const activeImport = dictJobs.value.some((j: any) => j.status === 'queued' || j.status === 'downloading' || j.status === 'parsing')
  const activeBatch = dictBatchJobs.value.some((b: any) => b.status === 'queued' || b.status === 'running')
  if ((activeImport || activeBatch) && !dictPollTimer) {
    dictPollTimer = setInterval(() => loadDictionaries(), 2000)
  } else if (!activeImport && !activeBatch && dictPollTimer) {
    clearInterval(dictPollTimer)
    dictPollTimer = null
  }
}

async function saveDictSettings(patch: { auto_collect?: boolean; allow_mt_bare?: boolean }) {
  try {
    const res = await apiJson<any>('/v1/dictionaries/settings', 'PUT', patch)
    dictSettings.value = { auto_collect: Boolean(res.auto_collect), allow_mt_bare: Boolean(res.allow_mt_bare) }
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to update dictionary settings'
  }
}

async function loadDictEntries(resetOffset = false) {
  if (resetOffset) dictBrowseOffset.value = 0
  try {
    const params = new URLSearchParams({
      q: dictBrowseQuery.value.trim(),
      limit: String(DICT_BROWSE_LIMIT),
      offset: String(dictBrowseOffset.value),
    })
    if (dictBrowseSourceId.value) params.set('source_id', dictBrowseSourceId.value)
    const res = await apiFetch<{ items: any[]; total: number }>(`/v1/dictionaries/entries?${params.toString()}`)
    dictBrowseItems.value = res.items || []
    dictBrowseTotal.value = res.total || 0
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to load entries'
  }
}

function openDictBrowser(sourceId = '') {
  dictBrowseSourceId.value = sourceId
  dictBrowseOffset.value = 0
  showDictBrowser.value = true
  loadDictEntries(true)
}

async function saveEditedEntry() {
  if (!dictEditingEntry.value) return
  try {
    await apiJson(`/v1/dictionaries/entries/${dictEditingEntry.value.id}`, 'PATCH', {
      lemma: dictEditingEntry.value.lemma,
      translation: dictEditingEntry.value.translationText,
      article: dictEditingEntry.value.article || null,
      plural: dictEditingEntry.value.plural || null,
      explanation: dictEditingEntry.value.explanation || null,
    })
    dictEditingEntry.value = null
    await loadDictEntries()
    await loadDictionaries()
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to save dictionary entry'
  }
}

async function removeDictEntry(entryId: number) {
  try {
    await apiFetch(`/v1/dictionaries/entries/${entryId}`, { method: 'DELETE' })
    await loadDictEntries()
    await loadDictionaries()
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to delete dictionary entry'
  }
}

async function startBatchGenerator() {
  if (!dictBatchFile.value && !dictBatchText.value.trim()) return
  errMsg.value = ''
  dictBatchStarting.value = true
  try {
    const fd = new FormData()
    fd.append('source_lang', dictKaikkiFrom.value)
    fd.append('target_lang', dictKaikkiTo.value)
    fd.append('task_tier', dictBatchTier.value)
    fd.append('wordlist_text', dictBatchText.value)
    if (dictBatchFile.value) fd.append('file', dictBatchFile.value)
    const res = await apiFetch<any>('/v1/dictionaries/batch', { method: 'POST', body: fd })
    statusBanner.value = `Batch queued: ${res.pending_items ?? 0} terms (skipped ${res.skipped_existing ?? 0} existing)`
    setTimeout(() => { statusBanner.value = '' }, 4000)
    dictBatchText.value = ''
    dictBatchFile.value = null
    await loadDictionaries()
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to start batch generator'
  } finally {
    dictBatchStarting.value = false
  }
}

async function toggleBatchJob(job: any) {
  const action = job.status === 'running' ? 'pause' : 'resume'
  try {
    await apiFetch(`/v1/dictionaries/batch/${encodeURIComponent(job.id)}/${action}`, { method: 'POST' })
    await loadDictionaries()
  } catch (err: any) {
    errMsg.value = err?.message || `Failed to ${action} batch job`
  }
}

async function importKaikkiPair() {
  errMsg.value = ''
  try {
    await apiJson('/v1/dictionaries/import/kaikki', 'POST', {
      source_lang: dictKaikkiFrom.value,
      target_lang: dictKaikkiTo.value,
      url: dictKaikkiCustomUrl.value.trim() || null,
    })
    await loadDictionaries()
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to start dictionary import'
  }
}

async function deleteDictSource(sourceId: string) {
  if (!confirm(`Delete dictionary source "${sourceId}" and all its entries?`)) return
  errMsg.value = ''
  try {
    await apiFetch(`/v1/dictionaries/${encodeURIComponent(sourceId)}`, { method: 'DELETE' })
    await loadDictionaries()
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to remove dictionary'
  }
}

async function uploadCustomDict() {
  if (!dictUploadFile.value) return
  errMsg.value = ''
  dictUploading.value = true
  try {
    const fd = new FormData()
    fd.append('file', dictUploadFile.value)
    fd.append('source_lang', dictUploadLangFrom.value)
    fd.append('target_lang', dictUploadLangTo.value)
    fd.append('name', dictUploadName.value.trim())
    const res = await apiFetch<any>('/v1/dictionaries/import/upload', { method: 'POST', body: fd })
    statusBanner.value = `Imported ${res.entries ?? 0} entries (${res.forms ?? 0} forms)`
    setTimeout(() => { statusBanner.value = '' }, 3500)
    dictUploadFile.value = null
    dictUploadName.value = ''
    await loadDictionaries()
  } catch (err: any) {
    errMsg.value = err?.message || 'Dictionary upload failed'
  } finally {
    dictUploading.value = false
  }
}

async function testDictionaryLookup() {
  const q = dictTestWord.value.trim()
  if (!q) return
  errMsg.value = ''
  try {
    dictTestRes.value = await apiFetch<any>(
      `/v1/dictionaries/lookup?text=${encodeURIComponent(q)}&from=${encodeURIComponent(dictTestFrom.value)}&to=${encodeURIComponent(dictTestTo.value)}&compound_fallback=true`
    )
  } catch (err: any) {
    errMsg.value = err?.message || 'Dictionary lookup failed'
  }
}

const gpuState = computed(() => health.value?.gpu || health.value?.vram || {})

onMounted(() => loadAll(false))
onActivated(() => syncDictPolling())
onDeactivated(() => {
  if (dictPollTimer) {
    clearInterval(dictPollTimer)
    dictPollTimer = null
  }
})
onUnmounted(() => {
  if (dictPollTimer) clearInterval(dictPollTimer)
})
</script>

<template>
  <div class="space-y-6">
    <div class="flex flex-wrap items-center justify-between gap-3">
      <div>
        <h2 class="text-base font-semibold text-zinc-100">{{ t('router.title') }}</h2>
        <p class="text-xs text-zinc-400">{{ t('router.subtitle') }}</p>
      </div>
      <div class="flex items-center gap-2">
        <button class="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700 px-3 py-1.5 text-xs hover:bg-zinc-800" @click="loadAll(true)">
          <RefreshCw class="h-3.5 w-3.5" :class="probingGpu ? 'animate-spin' : ''" />
          {{ t('app.checkGpu') }}
        </button>
      </div>
    </div>

    <div v-if="errMsg" class="rounded-xl border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-300">
      {{ errMsg }}
    </div>
    <div v-if="statusBanner" class="rounded-xl border border-emerald-500/40 bg-emerald-950/30 px-3 py-2 text-xs text-emerald-300">
      {{ statusBanner }}
    </div>

    <section v-if="health && usage" class="grid grid-cols-1 gap-4 md:grid-cols-3">
      <div class="flex flex-col justify-between rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4 text-xs">
        <div>
          <div class="flex items-center justify-between text-zinc-400">
            <span>{{ t('router.vramTitle') }}</span>
            <button class="rounded border border-zinc-700 px-2 py-0.5 text-[11px] hover:bg-zinc-800" @click="loadAll(true)">↻</button>
          </div>
          <div class="mt-2 flex items-center gap-2 text-sm font-semibold">
            <Cpu class="h-4 w-4 text-indigo-400" />
            <span :class="gpuState.online ? 'text-emerald-300' : 'text-amber-300'">
              {{ gpuState.online ? t('app.gpuOnline') : t('app.gpuOffline') }}
            </span>
          </div>
          <div class="mt-1 text-[11px] text-zinc-400">
            Model: <strong class="text-zinc-200">{{ gpuState.active_model || 'idle' }}</strong> · P0={{ gpuState.queues?.p0 || 0 }} / P1={{ gpuState.queues?.p1 || 0 }} / P2={{ gpuState.queues?.p2 || 0 }}
          </div>
        </div>
        <div class="mt-2 text-[11px] text-zinc-500">
          {{ t('router.dailyUsage') }} ({{ usage.date_pt }}): {{ Object.keys(usage.daily_llm || {}).length }} models tracked
        </div>
      </div>

      <div class="flex flex-col justify-between rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4 text-xs">
        <div>
          <div class="font-medium text-zinc-200">{{ t('router.quickCacheTitle') }}</div>
          <p class="mt-0.5 text-[11px] text-zinc-400">{{ t('router.quickCacheDesc') }}</p>
        </div>
        <div class="mt-3 flex items-center justify-between">
          <div>
            <span class="text-xl font-semibold text-zinc-100">{{ usage.cache?.quick_count ?? 0 }}</span>
            <div class="text-[10px] text-zinc-500">
              {{ t('router.cacheLimitMeta', { max: usage.cache?.quick_max_entries || '∞', days: usage.cache?.quick_ttl_days || '∞' }) }}
            </div>
          </div>
          <button class="rounded-lg border border-rose-500/40 px-2.5 py-1 text-[11px] text-rose-300 hover:bg-rose-950/40" @click="clearCache('quick')">
            {{ t('router.clearQuickCache') }}
          </button>
        </div>
      </div>

      <div class="flex flex-col justify-between rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4 text-xs">
        <div>
          <div class="font-medium text-zinc-200">{{ t('router.chunkCacheTitle') }}</div>
          <p class="mt-0.5 text-[11px] text-zinc-400">{{ t('router.chunkCacheDesc') }}</p>
        </div>
        <div class="mt-3 flex items-center justify-between">
          <div>
            <span class="text-xl font-semibold text-zinc-100">{{ usage.cache?.chunk_count ?? 0 }}</span>
            <div class="text-[10px] text-zinc-500">
              {{ t('router.cacheLimitMeta', { max: usage.cache?.chunk_max_entries || '∞', days: usage.cache?.chunk_ttl_days || '∞' }) }}
            </div>
          </div>
          <button class="rounded-lg border border-rose-500/40 px-2.5 py-1 text-[11px] text-rose-300 hover:bg-rose-950/40" @click="clearCache('chunk')">
            {{ t('router.clearChunkCache') }}
          </button>
        </div>
      </div>
    </section>

    <section class="space-y-3 rounded-2xl border border-zinc-800 bg-zinc-900/70 p-5">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <h3 class="text-sm font-semibold text-zinc-200">{{ t('router.providersTitle') }}</h3>
        <div class="flex items-center gap-2">
          <button
            v-if="hasDuplicates"
            class="inline-flex items-center gap-1 rounded-xl border border-amber-500/50 bg-amber-950/30 px-3 py-1.5 text-xs text-amber-200 hover:bg-amber-950/60"
            @click="consolidateProviders"
          >
            <Layers class="h-3.5 w-3.5" />
            {{ t('router.consolidateBtn') }}
          </button>
          <button class="inline-flex items-center gap-1 rounded-xl bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500" @click="() => { modalErr = ''; showAddModal = true }">
            <Plus class="h-3.5 w-3.5" />
            {{ t('router.addProvider') }}
          </button>
        </div>
      </div>

      <div class="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <div v-for="p in providers" :key="p.id" class="space-y-2.5 rounded-xl border border-zinc-800 bg-zinc-950 p-3.5 text-xs">
          <div class="flex items-start justify-between gap-2">
            <div>
              <div class="flex items-center gap-2">
                <span class="font-semibold text-zinc-100">{{ p.name }}</span>
                <span class="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">{{ p.kind }}</span>
                <span v-if="p.is_local_gpu" class="rounded bg-indigo-950 px-1.5 py-0.5 text-[10px] text-indigo-300">VRAM</span>
              </div>
              <div class="mt-0.5 font-mono text-[11px] text-zinc-400">{{ p.id }} · {{ p.base_url || 'built-in' }}</div>
            </div>
            <label class="inline-flex items-center gap-1 text-[11px] text-zinc-300">
              <input type="checkbox" :checked="p.enabled" @change="patchProvider(p, { enabled: !p.enabled })" />
              {{ t('router.enabled') }}
            </label>
          </div>

          <input
            v-if="p.kind !== 'google' && p.kind !== 'dictionary'"
            :value="p.base_url || ''"
            placeholder="base_url"
            class="w-full rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 text-[11px] focus:border-indigo-500 focus:outline-none"
            @change="patchProvider(p, { base_url: ($event.target as HTMLInputElement).value })"
          />

          <!-- Working Models Registry (row-by-row picker) -->
          <div v-if="p.kind === 'lm_studio' || p.kind === 'gemini' || p.kind === 'openai_compat'" class="space-y-1.5 rounded-xl border border-zinc-800/80 bg-zinc-900/40 p-2.5">
            <div class="flex items-center justify-between text-[11px] text-zinc-400">
              <span>{{ t('router.workingModels') }} ({{ effectiveSelectedRows(p).length }})</span>
              <button
                type="button"
                class="inline-flex items-center gap-1 rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-[11px] text-indigo-300 hover:bg-zinc-800"
                @click="addWorkingModelRow(p)"
              >
                {{ t('router.addModelRow') }}
              </button>
            </div>

            <div v-for="(mId, idx) in effectiveSelectedRows(p)" :key="`${p.id}-row-${idx}`" class="space-y-1">
              <div class="flex items-center gap-1.5">
                <select
                  :value="mId"
                  class="min-w-0 flex-1 rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 text-[11px] text-zinc-200 focus:border-indigo-500 focus:outline-none"
                  @change="updateSelectedModelRow(p, idx, ($event.target as HTMLSelectElement).value)"
                >
                  <option v-for="opt in discoveredCatalogForProvider(p.id, mId)" :key="opt.id" :value="opt.id">
                    {{ opt.label }}
                  </option>
                </select>
                <button
                  type="button"
                  title="Model limits (RPM / TPM / RPD / Thinking)"
                  class="shrink-0 rounded-lg border px-2 py-1 text-[11px] transition"
                  :class="editingLimitKey === `${p.id}::${mId}` ? 'border-indigo-500 bg-indigo-950/60 text-indigo-200' : 'border-zinc-800 text-zinc-400 hover:border-zinc-600 hover:text-zinc-200'"
                  @click="toggleModelLimitEditor(p, mId)"
                >
                  ⚙
                </button>
                <button
                  v-if="effectiveSelectedRows(p).length > 1"
                  type="button"
                  :title="t('router.removeModelRow')"
                  class="rounded-lg border border-zinc-800 px-2 py-1 text-[11px] text-zinc-400 hover:border-rose-500/50 hover:text-rose-400"
                  @click="removeWorkingModelRow(p, idx)"
                >
                  ✕
                </button>
              </div>
              <div v-if="modelOverrideSummary(p, mId) || usage?.daily_llm?.[mId]" class="flex flex-wrap items-center gap-2 px-1 text-[10px] text-zinc-500">
                <span v-if="modelOverrideSummary(p, mId)">{{ modelOverrideSummary(p, mId) }}</span>
                <span v-if="usage?.daily_llm?.[mId]" class="text-indigo-300/90">
                  Today: {{ usage.daily_llm[mId].requests }}<template v-if="p.limits?.model_overrides?.[mId]?.rpd">/{{ p.limits.model_overrides[mId].rpd }}</template>
                </span>
              </div>
              <div
                v-if="editingLimitKey === `${p.id}::${mId}`"
                class="grid grid-cols-2 gap-1.5 rounded-lg border border-indigo-500/30 bg-zinc-950 p-2 text-[10px] sm:grid-cols-3"
              >
                <label class="space-y-0.5">
                  <span class="text-zinc-400">RPM</span>
                  <input v-model="limitDraft.rpm" type="number" min="0" placeholder="15" class="w-full rounded border border-zinc-800 bg-zinc-900 px-1.5 py-1 text-[11px] text-zinc-100" />
                </label>
                <label class="space-y-0.5">
                  <span class="text-zinc-400">TPM</span>
                  <input v-model="limitDraft.tpm" type="number" min="0" placeholder="14000" class="w-full rounded border border-zinc-800 bg-zinc-900 px-1.5 py-1 text-[11px] text-zinc-100" />
                </label>
                <label class="space-y-0.5">
                  <span class="text-zinc-400">RPD</span>
                  <input v-model="limitDraft.rpd" type="number" min="0" placeholder="14400" class="w-full rounded border border-zinc-800 bg-zinc-900 px-1.5 py-1 text-[11px] text-zinc-100" />
                </label>
                <label class="space-y-0.5">
                  <span class="text-zinc-400">Temp</span>
                  <input v-model="limitDraft.temperature" type="number" step="0.05" min="0" max="2" placeholder="0.2" class="w-full rounded border border-zinc-800 bg-zinc-900 px-1.5 py-1 text-[11px] text-zinc-100" />
                </label>
                <label class="space-y-0.5">
                  <span class="text-zinc-400">Max tok</span>
                  <input v-model="limitDraft.max_tokens" type="number" min="0" placeholder="4096" class="w-full rounded border border-zinc-800 bg-zinc-900 px-1.5 py-1 text-[11px] text-zinc-100" />
                </label>
                <label v-if="p.kind === 'gemini'" class="space-y-0.5">
                  <span class="text-zinc-400">Thinking</span>
                  <select v-model="limitDraft.thinking_level" class="w-full rounded border border-zinc-800 bg-zinc-900 px-1.5 py-1 text-[11px] text-zinc-100">
                    <option value="">auto</option>
                    <option value="minimal">minimal</option>
                    <option value="low">low</option>
                    <option value="medium">medium</option>
                    <option value="high">high</option>
                  </select>
                </label>
                <div class="col-span-2 flex justify-end gap-1.5 pt-1 sm:col-span-3">
                  <button type="button" class="rounded border border-zinc-700 px-2 py-0.5 text-zinc-300 hover:bg-zinc-800" @click="editingLimitKey = null">Cancel</button>
                  <button type="button" class="rounded bg-indigo-600 px-2.5 py-0.5 font-medium text-white hover:bg-indigo-500" @click="saveModelLimits(p, mId)">Save</button>
                </div>
              </div>
            </div>
          </div>

          <div class="flex flex-wrap items-center justify-between gap-2 pt-1">
            <div class="text-[11px] text-zinc-500">
              Env: <code class="text-zinc-300">{{ p.api_key_env || 'none' }}</code>
              <template v-if="p.model && usage?.daily_llm?.[p.model]">
                · RPD: <strong class="text-indigo-300">{{ usage.daily_llm[p.model].requests }}</strong><template v-if="p.limits?.rpd">/{{ p.limits.rpd }}</template>
              </template>
            </div>
            <div class="flex items-center gap-1.5">
              <button
                v-if="p.kind === 'lm_studio' || p.kind === 'gemini' || p.kind === 'openai_compat'"
                class="inline-flex items-center gap-1 rounded-lg border border-zinc-700 px-2 py-1 text-[11px] hover:bg-zinc-800"
                @click="discoverProviderModels(p.id, true)"
              >
                <RefreshCw class="h-3 w-3 text-indigo-400" :class="discoveringId === p.id ? 'animate-spin' : ''" />
                {{ discoveringId === p.id ? t('router.discoveringModels') : t('router.refreshModels') }}
              </button>
              <button class="inline-flex items-center gap-1 rounded-lg border border-zinc-700 px-2.5 py-1 text-[11px] hover:bg-zinc-800" @click="testProvider(p.id)">
                <Play class="h-3 w-3 text-emerald-400" />
                {{ testingId === p.id ? t('router.testing') : t('router.test') }}
              </button>
              <button class="rounded-lg border border-zinc-800 px-2 py-1 text-[11px] text-zinc-400 hover:text-rose-400" @click="deleteProvider(p.id)">
                <Trash2 class="h-3 w-3" />
              </button>
            </div>
          </div>

          <div v-if="providerDiscoveryErr[p.id]" class="text-[11px] text-amber-400">
            {{ providerDiscoveryErr[p.id] }}
          </div>
          <div v-if="testResults[p.id]" class="rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 font-mono text-[11px]" :class="testResults[p.id].ok ? 'text-emerald-300' : 'text-rose-300'">
            {{ JSON.stringify(testResults[p.id]) }}
          </div>
        </div>
      </div>
    </section>

    <BenchmarkAccordion
      :providers="providers"
      :provider-models="providerModels"
      :languages="dictLanguages"
    />

    <section class="space-y-4 rounded-2xl border border-zinc-800 bg-zinc-900/70 p-5">
      <div class="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 class="flex items-center gap-2 text-sm font-semibold text-zinc-200">
            <BookOpen class="h-4 w-4 text-emerald-400" />
            {{ t('router.dictTitle') }}
          </h3>
          <p class="mt-0.5 text-xs text-zinc-400">{{ t('router.dictSubtitle') }}</p>
        </div>
        <div v-if="dictStats?.sources_count" class="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1 text-[11px] text-zinc-300">
          {{ dictStats.total_entries?.toLocaleString() }} {{ t('router.dictEntries') }} · {{ dictStats.total_forms?.toLocaleString() }} {{ t('router.dictForms') }}
        </div>
      </div>

      <!-- Auto-learn toggles -->
      <div class="flex flex-wrap items-center gap-4 text-[11px] text-zinc-300">
        <label class="inline-flex items-center gap-1.5">
          <input type="checkbox" :checked="dictSettings.auto_collect" @change="saveDictSettings({ auto_collect: !dictSettings.auto_collect })" />
          {{ t('router.dictAutoCollect') }}
        </label>
        <label class="inline-flex items-center gap-1.5 text-zinc-400">
          <input type="checkbox" :checked="dictSettings.allow_mt_bare" :disabled="!dictSettings.auto_collect" @change="saveDictSettings({ allow_mt_bare: !dictSettings.allow_mt_bare })" />
          {{ t('router.dictAllowMtBare') }}
        </label>
      </div>

      <!-- Installed Sources -->
      <div v-if="dictSources.length" class="grid grid-cols-1 gap-2 md:grid-cols-2 lg:grid-cols-3">
        <div v-for="src in dictSources" :key="src.id" class="flex items-center justify-between gap-2 rounded-xl border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs">
          <div class="min-w-0">
            <div class="flex items-center gap-1.5">
              <span class="truncate font-medium text-zinc-100">{{ src.name }}</span>
              <span class="rounded bg-zinc-800 px-1 py-0.5 font-mono text-[9px] text-zinc-300">{{ src.format }}</span>
            </div>
            <div class="mt-0.5 font-mono text-[10px] text-zinc-400">
              {{ src.source_lang }} → {{ src.target_lang }} · {{ src.entries_count?.toLocaleString() }} {{ t('router.dictEntries') }}
            </div>
          </div>
          <div class="flex shrink-0 items-center gap-1">
            <button class="rounded border border-zinc-800 px-1.5 py-1 text-[10px] text-zinc-300 hover:bg-zinc-800" @click="openDictBrowser(src.id)">
              {{ t('router.dictBrowse') }}
            </button>
            <a :href="`/v1/dictionaries/${encodeURIComponent(src.id)}/export`" class="rounded border border-zinc-800 px-1.5 py-1 text-[10px] text-indigo-300 hover:bg-zinc-800">
              {{ t('router.dictExport') }}
            </a>
            <button class="rounded-lg border border-zinc-800 p-1 text-zinc-400 hover:border-rose-500/40 hover:text-rose-300" @click="deleteDictSource(src.id)">
              <Trash2 class="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>

      <!-- Active / Recent Import Jobs -->
      <div v-if="dictJobs.some((j: any) => j.status === 'queued' || j.status === 'downloading' || j.status === 'parsing' || j.status === 'error')" class="space-y-1.5">
        <div v-for="job in dictJobs.slice(0, 3)" :key="job.job_id" class="rounded-xl border border-zinc-800 bg-zinc-950 px-3 py-2 text-[11px]">
          <div class="flex items-center justify-between">
            <span class="font-medium text-zinc-200">{{ job.name }} ({{ job.source_lang }} → {{ job.target_lang }})</span>
            <span :class="job.status === 'error' ? 'text-rose-400' : job.status === 'done' ? 'text-emerald-400' : 'text-indigo-300'">
              {{ job.status }} · {{ job.entries_imported?.toLocaleString() }} {{ t('router.dictEntries') }}
              <template v-if="job.total_bytes"> ({{ Math.round((job.bytes_downloaded / job.total_bytes) * 100) }}%)</template>
            </span>
          </div>
          <div v-if="job.error_message" class="mt-1 text-rose-400">{{ job.error_message }}</div>
        </div>
      </div>

      <!-- Dynamic Kaikki / Wiktionary language-pair downloader -->
      <div class="space-y-2 rounded-xl border border-zinc-800 bg-zinc-950 p-3 text-xs">
        <div class="text-[11px] font-medium text-zinc-300">{{ t('router.dictDownloadTitle') }}</div>
        <div class="flex flex-wrap items-center gap-2">
          <select v-model="dictKaikkiFrom" class="min-w-[160px] rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-200">
            <option v-for="opt in dictAllSourceOptions" :key="`kf-${opt.code}`" :value="opt.code">
              {{ opt.name }} ({{ opt.code }}){{ opt.hasAuto ? ' ✓' : '' }}
            </option>
          </select>
          <span class="text-zinc-500">→</span>
          <select v-model="dictKaikkiTo" class="min-w-[160px] rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-200">
            <option v-for="opt in dictLanguages" :key="`kt-${opt.code}`" :value="opt.code">
              {{ opt.name }} ({{ opt.code }})
            </option>
          </select>
          <input
            v-model="dictKaikkiCustomUrl"
            class="min-w-[200px] flex-1 rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px]"
            :placeholder="t('router.dictCustomUrlPlaceholder')"
          />
          <button
            :disabled="currentKaikkiPairRunning || dictKaikkiFrom === dictKaikkiTo"
            class="inline-flex shrink-0 items-center gap-1.5 rounded-lg border px-3 py-1 text-[11px] font-medium disabled:opacity-50"
            :class="currentKaikkiPairInstalled ? 'border-emerald-500/40 bg-emerald-950/30 text-emerald-300 hover:bg-emerald-950/60' : 'border-indigo-500/50 bg-indigo-950/40 text-indigo-200 hover:bg-indigo-950/70'"
            @click="importKaikkiPair"
          >
            <Download class="h-3.5 w-3.5" />
            {{ currentKaikkiPairInstalled ? t('router.dictReinstallBtn') : t('router.dictInstallBtn') }}
          </button>
        </div>
      </div>

      <!-- Custom Upload & Quick Test Lookup -->
      <div class="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <div class="space-y-2 rounded-xl border border-zinc-800 bg-zinc-950 p-3 text-xs">
          <div class="text-[11px] font-medium text-zinc-300">{{ t('router.dictUploadTitle') }}</div>
          <div class="flex flex-wrap items-center gap-2">
            <select v-model="dictUploadLangFrom" class="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px]">
              <option v-for="opt in dictLanguages" :key="`uf-${opt.code}`" :value="opt.code">{{ opt.code }}</option>
            </select>
            <span class="text-zinc-500">→</span>
            <select v-model="dictUploadLangTo" class="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px]">
              <option v-for="opt in dictLanguages" :key="`ut-${opt.code}`" :value="opt.code">{{ opt.code }}</option>
            </select>
            <input v-model="dictUploadName" class="min-w-[120px] flex-1 rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px]" :placeholder="t('router.name')" />
          </div>
          <div class="flex flex-wrap items-center gap-2">
            <input
              type="file"
              accept=".zip,.tar.gz,.tgz,.tar.bz2,.tbz2,.jsonl,.gz,.tsv,.txt,.tab,.json"
              class="min-w-0 flex-1 text-[11px] text-zinc-400 file:mr-2 file:rounded file:border-0 file:bg-zinc-800 file:px-2 file:py-1 file:text-[11px] file:text-zinc-200"
              @change="(e: any) => { dictUploadFile = e.target.files?.[0] || null }"
            />
            <button
              :disabled="!dictUploadFile || dictUploading"
              class="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1 text-[11px] font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
              @click="uploadCustomDict"
            >
              <Upload class="h-3 w-3" />
              {{ t('router.dictUploadBtn') }}
            </button>
          </div>
        </div>

        <div class="space-y-2 rounded-xl border border-zinc-800 bg-zinc-950 p-3 text-xs">
          <div class="flex flex-wrap items-center gap-2">
            <select v-model="dictTestFrom" class="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px]">
              <option v-for="opt in dictLanguages" :key="`tf-${opt.code}`" :value="opt.code">{{ opt.code }}</option>
            </select>
            <span class="text-zinc-500">→</span>
            <select v-model="dictTestTo" class="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px]">
              <option v-for="opt in dictLanguages" :key="`tt-${opt.code}`" :value="opt.code">{{ opt.code }}</option>
            </select>
            <input
              v-model="dictTestWord"
              class="min-w-[140px] flex-1 rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px]"
              :placeholder="t('router.dictLookupPlaceholder')"
              @keydown.enter="testDictionaryLookup"
            />
            <button class="inline-flex items-center gap-1 rounded-lg border border-zinc-700 px-2.5 py-1 text-[11px] hover:bg-zinc-800" @click="testDictionaryLookup">
              <Search class="h-3 w-3 text-emerald-400" />
              {{ t('router.dictLookupBtn') }}
            </button>
          </div>
          <div v-if="dictTestRes" class="rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 text-[11px]">
            <template v-if="dictTestRes.found">
              <div class="font-medium text-emerald-300">
                <span v-if="dictTestRes.result?.article" class="mr-1 text-indigo-300">{{ dictTestRes.result.article }}</span>
                {{ dictTestRes.result?.lemma }} → {{ dictTestRes.result?.translation }}
              </div>
              <div class="mt-0.5 text-[10px] text-zinc-400">
                {{ [dictTestRes.result?.plural ? `pl. ${dictTestRes.result.plural}` : '', dictTestRes.result?.grammar_note].filter(Boolean).join(' · ') }}
              </div>
            </template>
            <div v-else class="text-amber-300">{{ t('router.dictNotFound') }}</div>
          </div>
        </div>
      </div>

      <!-- Optional Batch Vocabulary Generator & Entry Browser -->
      <div class="flex flex-wrap items-center gap-2 text-[11px]">
        <button class="rounded-lg border border-zinc-700 px-2.5 py-1 text-zinc-300 hover:bg-zinc-800" @click="showDictBrowser ? (showDictBrowser = false) : openDictBrowser(dictBrowseSourceId)">
          {{ t('router.dictBrowse') }} ({{ dictStats?.total_entries ?? 0 }})
        </button>
        <button class="rounded-lg border border-zinc-700 px-2.5 py-1 text-zinc-300 hover:bg-zinc-800" @click="showDictBatch = !showDictBatch">
          {{ t('router.dictBatchTitle') }}
        </button>
      </div>

      <div v-if="showDictBatch" class="space-y-2 rounded-xl border border-zinc-800 bg-zinc-950 p-3 text-xs">
        <div class="flex flex-wrap items-center gap-2">
          <select v-model="dictBatchTier" class="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px]">
            <option value="book_pass2">book_pass2</option>
            <option value="word_deep_analyze">word_deep_analyze</option>
          </select>
          <input
            type="file"
            accept=".txt,.tsv"
            class="min-w-0 flex-1 text-[11px] text-zinc-400 file:mr-2 file:rounded file:border-0 file:bg-zinc-800 file:px-2 file:py-1 file:text-[11px] file:text-zinc-200"
            @change="(e: any) => { dictBatchFile = e.target.files?.[0] || null }"
          />
          <button
            :disabled="dictBatchStarting || (!dictBatchFile && !dictBatchText.trim())"
            class="rounded-lg bg-indigo-600 px-3 py-1 text-[11px] font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
            @click="startBatchGenerator"
          >
            {{ t('router.dictBatchStart') }}
          </button>
        </div>
        <textarea
          v-model="dictBatchText"
          rows="2"
          class="w-full rounded border border-zinc-800 bg-zinc-900 p-2 text-[11px]"
          :placeholder="t('router.dictBatchPlaceholder')"
        />
        <div v-for="bj in dictBatchJobs.slice(0, 3)" :key="bj.id" class="flex items-center justify-between rounded border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 text-[11px]">
          <span>{{ bj.name }} ({{ bj.source_lang }}→{{ bj.target_lang }}) · {{ bj.processed_items }}/{{ bj.total_items }} ({{ bj.status }})</span>
          <button v-if="bj.status === 'running' || bj.status === 'paused' || bj.status === 'error'" class="rounded border border-zinc-700 px-2 py-0.5 text-[10px]" @click="toggleBatchJob(bj)">
            {{ bj.status === 'running' ? t('workbench.pause') : t('workbench.start') }}
          </button>
        </div>
      </div>

      <div v-if="showDictBrowser" class="space-y-2 rounded-xl border border-zinc-800 bg-zinc-950 p-3 text-xs">
        <div class="flex flex-wrap items-center gap-2">
          <select v-model="dictBrowseSourceId" class="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px]" @change="loadDictEntries(true)">
            <option value="">All sources</option>
            <option v-for="src in dictSources" :key="`br-${src.id}`" :value="src.id">{{ src.name }}</option>
          </select>
          <input v-model="dictBrowseQuery" class="min-w-[160px] flex-1 rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px]" :placeholder="t('workbench.searchPlaceholder')" @keydown.enter="loadDictEntries(true)" />
          <button class="rounded border border-zinc-700 px-2.5 py-1 text-[11px] hover:bg-zinc-800" @click="loadDictEntries(true)">{{ t('router.dictLookupBtn') }}</button>
          <span class="text-[11px] text-zinc-400">{{ dictBrowseTotal }} {{ t('router.dictEntries') }}</span>
        </div>

        <div class="max-h-72 space-y-1.5 overflow-y-auto pr-1">
          <div v-for="ent in dictBrowseItems" :key="ent.id" class="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-zinc-800 bg-zinc-900/70 px-2.5 py-1.5 text-[11px]">
            <template v-if="dictEditingEntry?.id === ent.id">
              <div class="flex flex-1 flex-wrap items-center gap-1.5">
                <input v-model="dictEditingEntry.article" class="w-14 rounded border border-zinc-700 bg-zinc-950 px-1.5 py-0.5" placeholder="art." />
                <input v-model="dictEditingEntry.lemma" class="w-32 rounded border border-zinc-700 bg-zinc-950 px-1.5 py-0.5" />
                <input v-model="dictEditingEntry.translationText" class="w-full min-w-0 flex-1 rounded border border-zinc-700 bg-zinc-950 px-1.5 py-0.5 sm:w-auto sm:min-w-[160px]" />
                <input v-model="dictEditingEntry.plural" class="w-24 rounded border border-zinc-700 bg-zinc-950 px-1.5 py-0.5" placeholder="plural" />
                <button class="rounded bg-emerald-600 px-2 py-0.5 text-white" @click="saveEditedEntry">{{ t('router.save') }}</button>
                <button class="rounded border border-zinc-700 px-2 py-0.5" @click="dictEditingEntry = null">{{ t('workbench.cancel') }}</button>
              </div>
            </template>
            <template v-else>
              <div class="min-w-0 flex-1">
                <span class="mr-1.5 rounded bg-zinc-800 px-1 py-0.5 font-mono text-[9px] text-zinc-400">L{{ ent.enrichment_level }}</span>
                <span v-if="ent.article" class="mr-1 text-indigo-300">{{ ent.article }}</span>
                <strong class="text-zinc-100">{{ ent.lemma }}</strong>
                <span class="mx-1 text-zinc-500">→</span>
                <span class="text-emerald-300">{{ (ent.translations || []).join('; ') }}</span>
                <span v-if="ent.plural" class="ml-2 text-zinc-400">(pl. {{ ent.plural }})</span>
              </div>
              <div class="flex shrink-0 items-center gap-1">
                <button class="rounded border border-zinc-700 px-1.5 py-0.5 text-[10px]" @click="dictEditingEntry = { ...ent, translationText: (ent.translations || []).join('; ') }">Edit</button>
                <button class="rounded border border-zinc-800 px-1.5 py-0.5 text-[10px] text-rose-300" @click="removeDictEntry(ent.id)">✕</button>
              </div>
            </template>
          </div>
        </div>
        <div v-if="dictBrowseTotal > DICT_BROWSE_LIMIT" class="flex items-center justify-between border-t border-zinc-800 pt-2 text-[11px] text-zinc-400">
          <span>{{ dictBrowseOffset + 1 }}–{{ Math.min(dictBrowseOffset + dictBrowseItems.length, dictBrowseTotal) }} / {{ dictBrowseTotal }}</span>
          <div class="flex gap-1.5">
            <button
              :disabled="dictBrowseOffset === 0"
              class="rounded border border-zinc-700 px-2 py-0.5 hover:bg-zinc-800 disabled:opacity-40"
              @click="() => { dictBrowseOffset = Math.max(0, dictBrowseOffset - DICT_BROWSE_LIMIT); loadDictEntries(false) }"
            >
              Prev
            </button>
            <button
              :disabled="dictBrowseOffset + DICT_BROWSE_LIMIT >= dictBrowseTotal"
              class="rounded border border-zinc-700 px-2 py-0.5 hover:bg-zinc-800 disabled:opacity-40"
              @click="() => { dictBrowseOffset += DICT_BROWSE_LIMIT; loadDictEntries(false) }"
            >
              Next
            </button>
          </div>
        </div>
      </div>
    </section>

    <section class="space-y-4 rounded-2xl border border-zinc-800 bg-zinc-900/70 p-5">
      <h3 class="text-sm font-semibold text-zinc-200">{{ t('router.chainsTitle') }}</h3>
      <div class="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <div v-for="tMeta in orderedTiers" :key="tMeta.id" class="space-y-3 rounded-xl border border-zinc-800 bg-zinc-950 p-4 text-xs">
          <div class="flex flex-wrap items-start justify-between gap-2">
            <div>
              <div class="font-mono text-sm font-semibold text-indigo-300">{{ tMeta.label }}</div>
              <div v-if="tMeta.description" class="text-[11px] text-zinc-400">{{ tMeta.id }} · {{ tMeta.description }}</div>
            </div>
            <select v-if="tMeta.id.startsWith('book_')" v-model="policies[tMeta.id]" class="rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px]">
              <option value="wait_for_gpu">{{ t('router.policyWait') }}</option>
              <option value="fallback_chain">{{ t('router.policyFallback') }}</option>
            </select>
          </div>

          <div class="space-y-1.5">
            <div v-for="(st, idx) in chains[tMeta.id] || []" :key="`${tMeta.id}-${idx}`" class="flex flex-wrap items-center gap-2 rounded-lg border border-zinc-800 bg-zinc-900/80 px-2.5 py-1.5">
              <span class="w-4 text-[11px] text-zinc-500">{{ idx + 1 }}.</span>
              <select
                v-model="st.provider_id"
                class="w-full min-w-0 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-[11px] font-medium text-zinc-200 sm:w-auto sm:min-w-[130px]"
                @change="onChainStepProviderChange(st)"
              >
                <option v-for="p in providers" :key="p.id" :value="p.id">{{ p.name }}</option>
              </select>

              <select
                v-model="st.model_override"
                class="w-full min-w-0 flex-1 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-[11px] text-indigo-200 sm:w-auto sm:min-w-[150px]"
              >
                <option :value="null">-- provider default --</option>
                <option v-for="m in workingModelsForChain(st.provider_id, st.model_override)" :key="m.id" :value="m.id">
                  {{ m.label }}
                </option>
              </select>

              <button class="rounded border border-zinc-700 p-1 hover:bg-zinc-800" :title="t('router.moveUp')" @click="moveStep(tMeta.id, idx, -1)"><ArrowUp class="h-3 w-3" /></button>
              <button class="rounded border border-zinc-700 p-1 hover:bg-zinc-800" :title="t('router.moveDown')" @click="moveStep(tMeta.id, idx, 1)"><ArrowDown class="h-3 w-3" /></button>
              <button class="rounded border border-zinc-700 px-2 py-0.5 text-[11px] text-rose-300 hover:bg-rose-950/40" @click="removeStep(tMeta.id, idx)">✕</button>
            </div>
          </div>

          <div class="flex flex-wrap items-center justify-between gap-2 pt-1">
            <div class="flex items-center gap-1.5">
              <select v-model="addStepProvider[tMeta.id]" class="rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px]">
                <option v-for="p in providers" :key="p.id" :value="p.id">{{ p.name }} ({{ p.id }})</option>
              </select>
              <button class="rounded-lg border border-zinc-700 px-2.5 py-1 text-[11px] hover:bg-zinc-800" @click="addStep(tMeta.id)">
                {{ t('router.addStep') }}
              </button>
            </div>
            <button class="rounded-lg bg-indigo-600 px-3 py-1.5 text-[11px] font-medium text-white hover:bg-indigo-500" @click="saveChain(tMeta.id)">
              {{ t('router.saveChain') }}
            </button>
          </div>
        </div>
      </div>
    </section>

    <div v-if="showAddModal" class="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
      <div class="w-full max-w-md space-y-3 rounded-2xl border border-zinc-800 bg-zinc-900 p-5 text-xs">
        <div class="flex items-center justify-between">
          <h3 class="text-sm font-semibold">{{ t('router.newProvider') }}</h3>
          <button class="text-zinc-400 hover:text-white" @click="showAddModal = false">✕</button>
        </div>
        <input v-model="newProv.name" :placeholder="t('router.name')" class="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2" />
        <input v-model="newProv.id" :placeholder="t('router.idSlug') + ' (auto)'" class="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2" />
        <select v-model="newProv.kind" class="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2">
          <option value="openai_compat">openai_compat (Mistral / DeepSeek / OpenRouter / Ollama)</option>
          <option value="lm_studio">lm_studio</option>
          <option value="gemini">gemini</option>
          <option value="deepl">deepl</option>
          <option value="google">google</option>
        </select>
        <input v-model="newProv.base_url" :placeholder="t('router.baseUrl')" class="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2" />
        <input v-model="newProv.model" :placeholder="t('router.model')" class="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2" />
        <input v-model="newProv.api_key_env" :placeholder="t('router.apiKeyEnv')" class="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2" />
        <input v-model="newProv.capabilities" :placeholder="t('router.capabilities')" class="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2" />
        <label class="flex items-center gap-2 text-zinc-300">
          <input v-model="newProv.is_local_gpu" type="checkbox" />
          {{ t('router.isLocalGpu') }}
        </label>

        <div v-if="modalErr" class="rounded-lg border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-[11px] text-rose-300">
          {{ modalErr }}
        </div>

        <div class="flex justify-end gap-2 pt-2">
          <button class="rounded-lg border border-zinc-700 px-3 py-1.5" @click="showAddModal = false">{{ t('workbench.cancel') }}</button>
          <button class="rounded-lg bg-indigo-600 px-4 py-1.5 font-medium text-white hover:bg-indigo-500" @click="createProvider">{{ t('router.save') }}</button>
        </div>
      </div>
    </div>
  </div>
</template>
