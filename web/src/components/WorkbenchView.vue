<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { apiFetch, apiJson } from '../api/client'
import { Plus, Play, Pause, Sparkles, RotateCcw, Trash2, Download, ChevronLeft, ChevronRight } from 'lucide-vue-next'

interface ProjectSummary {
  id: number
  title: string
  source_lang: string
  target_lang: string
  genre: string
  status: string
  model_profile: string
  warning_message?: string | null
  chapter_count: number
  chunk_count: number
  total_chars: number
}

interface ChapterItem {
  id: number
  idx: number
  title_orig: string
  title_trans?: string | null
  summary?: string | null
  enabled: number
  chunk_count: number
  done_count: number
  error_count: number
  char_count: number
}

interface ChunkItem {
  id: number
  chapter_id: number
  idx: number
  source_text: string
  structure_meta_json?: string | null
  draft_translation?: string | null
  final_translation?: string | null
  qa_flags_json?: string | null
  status: string
  error_message?: string | null
}

interface GlossaryItem {
  id: number
  term_orig: string
  term_trans: string
  category: string
  locked: number
}

interface ProfileItem {
  id: string
  label: string
  provider: string
  model: string | null
}

const { t } = useI18n()

const projects = ref<ProjectSummary[]>([])
const searchQuery = ref('')
const profiles = ref<ProfileItem[]>([])
const selectedProfile = ref('default')
const exportFormat = ref<'epub' | 'bilingual_epub' | 'html' | 'bilingual_html' | 'md'>('epub')

const currentProjectId = ref<number | null>(null)
const currentProject = ref<ProjectSummary | null>(null)
const chapters = ref<ChapterItem[]>([])
const selectedChapterId = ref<number | null>(null)
const statusFilter = ref('')
const offset = ref(0)
const limit = 40
const totalChunks = ref(0)
const chunks = ref<ChunkItem[]>([])
const glossary = ref<GlossaryItem[]>([])

const activeSubTab = ref<'editor' | 'chapters' | 'glossary'>('editor')
const bannerText = ref('')
const busyChunkIds = ref<Record<number, boolean>>({})
const savedChunkIds = ref<Record<number, boolean>>({})
const editBuffers = ref<Record<number, string>>({})
const dirtyChunkIds = ref<Record<number, boolean>>({})
const errMsg = ref('')

const gOrig = ref('')
const gTrans = ref('')
const gCat = ref('term')

const showNewModal = ref(false)
const creating = ref(false)
const uploadProgress = ref('')
const modalError = ref('')
const newTitle = ref('')
const newSource = ref('de')
const newTarget = ref('uk')
const newGenre = ref('journalism')
const newProfile = ref('default')
const newStyle = ref('')
const newUrl = ref('')
const newPdfMode = ref('auto')
const newPageRange = ref('')
const newRawText = ref('')
const fileInput = ref<HTMLInputElement | null>(null)

let evtSource: EventSource | null = null

const filteredProjects = computed(() => {
  const q = searchQuery.value.trim().toLowerCase()
  return q ? projects.value.filter(p => p.title.toLowerCase().includes(q)) : projects.value
})

const currentChapter = computed(() => chapters.value.find(c => c.id === selectedChapterId.value) || null)

function parseMeta(raw?: string | null): Record<string, any> {
  if (!raw) return {}
  try {
    return JSON.parse(raw) || {}
  } catch {
    return {}
  }
}

function parseQa(raw?: string | null): string[] {
  if (!raw) return []
  try {
    const arr = JSON.parse(raw)
    return Array.isArray(arr) ? arr : []
  } catch {
    return []
  }
}

function roleClass(meta: Record<string, any>): string {
  const role = meta.font_role || meta.role || 'body'
  if (role === 'h1_title' || role === 'title') return 'text-lg font-bold leading-snug text-zinc-100'
  if (role === 'kicker') return 'text-xs font-semibold uppercase tracking-wider text-indigo-300'
  if (role === 'lead' || role === 'subheading') return 'text-[15px] font-medium leading-snug text-zinc-200'
  if (role === 'pullquote') return 'border-l-2 border-indigo-400 pl-3 italic text-sm text-indigo-100'
  if (role === 'sidebar_title') return 'text-sm font-semibold text-amber-200'
  if (role === 'sidebar_body') return 'rounded-lg bg-zinc-900/70 p-2 text-xs text-zinc-300'
  if (role === 'caption' || role === 'diagram_legend') return 'text-xs italic text-zinc-400'
  return 'text-[13px] leading-relaxed text-zinc-200'
}

async function loadProfiles() {
  try {
    const res = await apiFetch<{ default_profile: string; items: ProfileItem[] }>('/v1/profiles')
    profiles.value = res.items || []
    if (!currentProjectId.value) {
      selectedProfile.value = res.default_profile || 'default'
    }
    newProfile.value = res.default_profile || 'default'
  } catch {
    // ignore
  }
}

async function loadProjects() {
  try {
    const res = await apiFetch<{ items: ProjectSummary[] }>('/v1/projects')
    projects.value = res.items || []
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to load projects'
  }
}

function closeSse() {
  if (evtSource) {
    evtSource.close()
    evtSource = null
  }
}

function chunkImages(meta: Record<string, any>): Array<{ href: string; caption?: string }> {
  const raw = Array.isArray(meta.images) ? meta.images : (Array.isArray(meta.figures) ? meta.figures : [])
  return raw
    .map((it: any) => ({ href: it?.href || it?.filename || '', caption: it?.caption || '' }))
    .filter((it: { href: string }) => Boolean(it.href))
}

function markChunkDirty(ckId: number) {
  dirtyChunkIds.value[ckId] = true
}

function syncBuffersFromChunks(items: ChunkItem[], forceAll = false) {
  const nextBuf: Record<number, string> = { ...editBuffers.value }
  const activeIds = new Set(items.map(c => c.id))
  for (const k of Object.keys(nextBuf)) {
    if (!activeIds.has(Number(k))) delete nextBuf[Number(k)]
  }
  for (const ck of items) {
    if (forceAll || !dirtyChunkIds.value[ck.id] || !(ck.id in nextBuf)) {
      nextBuf[ck.id] = ck.final_translation ?? ck.draft_translation ?? ''
      if (forceAll) delete dirtyChunkIds.value[ck.id]
    }
  }
  editBuffers.value = nextBuf
}

async function refreshProjectMeta(pid: number) {
  try {
    const res = await apiFetch<{ project: ProjectSummary; chapters: ChapterItem[] }>(`/v1/projects/${pid}`)
    if (currentProjectId.value === pid) {
      currentProject.value = res.project
      chapters.value = res.chapters || []
    }
  } catch {
    // ignore transient errors
  }
}

function openSse(pid: number) {
  closeSse()
  evtSource = new EventSource(`/v1/projects/${pid}/events`)
  evtSource.onmessage = (ev) => {
    try {
      const data = JSON.parse(ev.data)
      if (data.type === 'project_status') {
        const st = data.status || ''
        if (currentProject.value) currentProject.value.status = st
        if (st === 'pass1_started') {
          bannerText.value = data.detail || 'Pass 1: extracting glossary...'
        } else if (st === 'pass1_done') {
          bannerText.value = data.detail || 'Pass 1 done'
          loadGlossary(pid)
          refreshProjectMeta(pid)
        } else if (st === 'pass1_error') {
          bannerText.value = ''
          errMsg.value = data.detail || 'Pass 1 failed'
        } else if (st === 'waiting_for_gpu') {
          bannerText.value = data.detail || 'Waiting for local GPU...'
        } else if (['completed', 'completed_with_errors', 'paused', 'error'].includes(st)) {
          bannerText.value = ''
          loadProjects()
          refreshProjectMeta(pid)
          loadChunks(false)
        } else if (data.detail) {
          bannerText.value = data.detail
        }
      } else if (data.type === 'pass1_progress') {
        const done = data.done ?? 0
        const tot = data.total ?? 0
        bannerText.value = `pass1: ${done}/${tot}${data.detail ? ` · ${data.detail}` : ''}`
      } else if (data.type === 'chapter_updated') {
        const ch = chapters.value.find(c => c.id === data.chapter_id)
        if (ch) {
          if (data.title_trans !== undefined) ch.title_trans = data.title_trans
          if (data.summary !== undefined) ch.summary = data.summary
        } else {
          refreshProjectMeta(pid)
        }
      } else if (data.type === 'chunk_updated') {
        const done = data.done ?? 0
        const tot = data.total ?? 0
        const eta = data.eta_sec ? ` · ~${data.eta_sec}s` : ''
        bannerText.value = `${data.phase || 'pass2'}: ${done}/${tot}${eta}`
        const target = data.chunk_id ? chunks.value.find(c => c.id === data.chunk_id) : null
        if (target && (data.status || data.draft_translation !== undefined || data.final_translation !== undefined)) {
          if (data.status) target.status = data.status
          if (data.draft_translation !== undefined) target.draft_translation = data.draft_translation
          if (data.final_translation !== undefined) target.final_translation = data.final_translation
          if (data.qa_flags_json !== undefined) target.qa_flags_json = data.qa_flags_json
          if (data.error_message !== undefined) target.error_message = data.error_message
          if (!dirtyChunkIds.value[target.id]) {
            editBuffers.value[target.id] = target.final_translation ?? target.draft_translation ?? ''
          }
        } else {
          loadChunks(false)
        }
        window.dispatchEvent(new Event('lingua:health-dirty'))
      } else if (data.type === 'glossary_done') {
        bannerText.value = `Pass 1 done (${data.terms_count ?? 0} terms)`
        loadGlossary(pid)
      }
    } catch {
      // ignore keepalives
    }
  }
}

async function openProject(pid: number, keepSelection = false) {
  errMsg.value = ''
  currentProjectId.value = pid
  try {
    const res = await apiFetch<{ project: ProjectSummary; chapters: ChapterItem[] }>(`/v1/projects/${pid}`)
    currentProject.value = res.project
    chapters.value = res.chapters || []
    selectedProfile.value = profiles.value.some(p => p.id === res.project.model_profile)
      ? res.project.model_profile
      : (profiles.value[0]?.id || 'default')
    if (!keepSelection) {
      offset.value = 0
      const firstEnabled = chapters.value.find(c => c.enabled) || chapters.value[0]
      selectedChapterId.value = firstEnabled ? firstEnabled.id : null
      dirtyChunkIds.value = {}
      window.history.replaceState(null, '', `#project=${pid}`)
    }
    await Promise.all([loadChunks(!keepSelection), loadGlossary(pid)])
    openSse(pid)
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to open project'
  }
}

async function loadChunks(forceResetBuffers = true) {
  if (!currentProjectId.value) return
  const params = new URLSearchParams()
  if (selectedChapterId.value !== null) params.set('chapter_id', String(selectedChapterId.value))
  if (statusFilter.value) params.set('status', statusFilter.value)
  params.set('offset', String(offset.value))
  params.set('limit', String(limit))

  const res = await apiFetch<{ items: ChunkItem[]; total: number }>(`/v1/projects/${currentProjectId.value}/chunks?${params.toString()}`)
  chunks.value = res.items || []
  totalChunks.value = res.total ?? chunks.value.length
  syncBuffersFromChunks(chunks.value, forceResetBuffers)
}

async function loadGlossary(pid: number) {
  const res = await apiFetch<{ items: GlossaryItem[] }>(`/v1/projects/${pid}/glossary`)
  glossary.value = res.items || []
}

async function onProfileChange() {
  await apiJson('/v1/settings/default-profile', 'PUT', { model_profile: selectedProfile.value }).catch(() => {})
  if (currentProjectId.value) {
    await apiJson(`/v1/projects/${currentProjectId.value}`, 'PATCH', { model_profile: selectedProfile.value })
  }
}

async function deleteProject(p: ProjectSummary) {
  if (!confirm(t('workbench.confirmDeleteProject', { title: p.title }))) return
  errMsg.value = ''
  try {
    await apiFetch(`/v1/projects/${p.id}`, { method: 'DELETE' })
    if (currentProjectId.value === p.id) {
      closeSse()
      currentProjectId.value = null
      currentProject.value = null
      chunks.value = []
    }
    await loadProjects()
  } catch (err: any) {
    errMsg.value = err?.message || 'Delete failed'
  }
}

async function triggerAction(path: string) {
  if (!currentProjectId.value) return
  errMsg.value = ''
  try {
    await apiJson(path, 'POST')
    await openProject(currentProjectId.value, true)
    await loadProjects()
  } catch (err: any) {
    errMsg.value = err?.message || 'Action failed'
  }
}

async function saveChunk(ck: ChunkItem) {
  busyChunkIds.value[ck.id] = true
  try {
    await apiJson(`/v1/chunks/${ck.id}`, 'PATCH', {
      final_translation: editBuffers.value[ck.id] ?? '',
      status: 'approved',
    })
    delete dirtyChunkIds.value[ck.id]
    savedChunkIds.value[ck.id] = true
    setTimeout(() => { savedChunkIds.value[ck.id] = false }, 1500)
    await loadChunks(false)
  } catch (err: any) {
    errMsg.value = err?.message || 'Save failed'
  } finally {
    busyChunkIds.value[ck.id] = false
  }
}

async function runChunkPass(ck: ChunkItem, kind: 'retranslate' | 'pass3') {
  busyChunkIds.value[ck.id] = true
  errMsg.value = ''
  try {
    await apiJson(`/v1/chunks/${ck.id}/${kind}`, 'POST')
    delete dirtyChunkIds.value[ck.id]
    await loadChunks(false)
    window.dispatchEvent(new Event('lingua:health-dirty'))
  } catch (err: any) {
    errMsg.value = err?.message || 'LLM call failed'
  } finally {
    busyChunkIds.value[ck.id] = false
  }
}

async function removeChunk(ck: ChunkItem) {
  errMsg.value = ''
  try {
    await apiFetch(`/v1/chunks/${ck.id}`, { method: 'DELETE' })
    delete dirtyChunkIds.value[ck.id]
    await loadChunks(false)
    await loadProjects()
  } catch (err: any) {
    errMsg.value = err?.message || 'Delete chunk failed'
  }
}

async function deleteCurrentChapter() {
  if (!selectedChapterId.value || !currentProjectId.value) return
  if (!confirm(t('workbench.confirmDeleteChapter'))) return
  errMsg.value = ''
  try {
    await apiFetch(`/v1/chapters/${selectedChapterId.value}`, { method: 'DELETE' })
    await openProject(currentProjectId.value, false)
    await loadProjects()
  } catch (err: any) {
    errMsg.value = err?.message || 'Delete chapter failed'
  }
}

async function toggleChapter(ch: ChapterItem) {
  errMsg.value = ''
  try {
    await apiJson(`/v1/chapters/${ch.id}`, 'PATCH', { enabled: !ch.enabled })
    if (currentProjectId.value) await refreshProjectMeta(currentProjectId.value)
  } catch (err: any) {
    errMsg.value = err?.message || 'Update chapter failed'
  }
}

async function bulkEnable(enabled: boolean) {
  if (!currentProjectId.value) return
  errMsg.value = ''
  try {
    await apiJson(`/v1/projects/${currentProjectId.value}/chapters/bulk-enable`, 'POST', { enabled })
    await refreshProjectMeta(currentProjectId.value)
  } catch (err: any) {
    errMsg.value = err?.message || 'Bulk update failed'
  }
}

async function addGlossaryTerm() {
  if (!currentProjectId.value || !gOrig.value.trim() || !gTrans.value.trim()) return
  errMsg.value = ''
  try {
    await apiJson(`/v1/projects/${currentProjectId.value}/glossary`, 'POST', {
      term_orig: gOrig.value.trim(),
      term_trans: gTrans.value.trim(),
      category: gCat.value,
      locked: true,
    })
    gOrig.value = ''
    gTrans.value = ''
    await loadGlossary(currentProjectId.value)
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to add glossary term'
  }
}

async function deleteGlossary(id: number) {
  if (!currentProjectId.value) return
  errMsg.value = ''
  try {
    await apiFetch(`/v1/glossary/${id}`, { method: 'DELETE' })
    await loadGlossary(currentProjectId.value)
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to delete glossary term'
  }
}

async function submitNewProject() {
  if (creating.value) return
  modalError.value = ''
  creating.value = true
  uploadProgress.value = t('workbench.creating')

  const fd = new FormData()
  fd.append('title', newTitle.value.trim())
  fd.append('source_lang', newSource.value.trim() || 'de')
  fd.append('target_lang', newTarget.value.trim() || 'uk')
  fd.append('genre', newGenre.value)
  fd.append('model_profile', newProfile.value)
  fd.append('style_prompt', newStyle.value.trim())
  fd.append('url', newUrl.value.trim())
  fd.append('pdf_mode', newPdfMode.value)
  fd.append('page_range', newPageRange.value.trim())
  fd.append('raw_text', newRawText.value.trim())
  const f = fileInput.value?.files?.[0]
  if (f) fd.append('file', f)

  try {
    const res = await apiFetch<{ id: number }>('/v1/projects', { method: 'POST', body: fd })
    showNewModal.value = false
    newTitle.value = ''
    newUrl.value = ''
    newRawText.value = ''
    newPageRange.value = ''
    if (fileInput.value) fileInput.value.value = ''
    await loadProjects()
    await openProject(res.id)
  } catch (err: any) {
    modalError.value = err?.message || 'Creation failed'
  } finally {
    creating.value = false
    uploadProgress.value = ''
  }
}

watch([selectedChapterId, statusFilter], () => {
  offset.value = 0
  loadChunks()
})

onMounted(async () => {
  await Promise.all([loadProfiles(), loadProjects()])
  const hashMatch = window.location.hash.match(/^#project=(\d+)$/)
  if (hashMatch) {
    const pid = Number(hashMatch[1])
    if (projects.value.some(p => p.id === pid)) {
      await openProject(pid)
      return
    }
  }
  if (projects.value.length) {
    await openProject(projects.value[0].id)
  }
})

onBeforeUnmount(closeSse)
</script>

<template>
  <div class="grid grid-cols-1 gap-5 lg:grid-cols-12">
    <aside class="flex flex-col gap-3 rounded-2xl border border-zinc-800 bg-zinc-900/50 p-3.5 lg:sticky lg:top-4 lg:col-span-3 lg:h-[calc(100vh-7.5rem)]">
      <div class="flex items-center justify-between gap-2">
        <h2 class="text-xs font-semibold uppercase tracking-wider text-zinc-400">
          {{ t('workbench.projects') }} ({{ projects.length }})
        </h2>
        <button
          class="rounded-lg bg-indigo-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-indigo-500"
          @click="showNewModal = true"
        >
          {{ t('workbench.newProject') }}
        </button>
      </div>

      <input
        v-model="searchQuery"
        type="search"
        :placeholder="t('workbench.searchPlaceholder')"
        class="w-full rounded-xl border border-zinc-800 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-200 placeholder-zinc-500 focus:border-indigo-500 focus:outline-none"
      />

      <div class="min-h-0 flex-1 space-y-2 overflow-y-auto overscroll-contain pr-1">
        <div
          v-for="p in filteredProjects"
          :key="p.id"
          class="cursor-pointer rounded-xl border p-2.5 transition"
          :class="currentProjectId === p.id ? 'border-indigo-500 bg-indigo-950/30' : 'border-zinc-800 bg-zinc-950/70 hover:border-zinc-700'"
          @click="openProject(p.id)"
        >
          <div class="flex items-start justify-between gap-2">
            <span :title="p.title" class="line-clamp-2 break-words text-xs font-medium leading-snug text-zinc-100">{{ p.title }}</span>
            <div class="flex shrink-0 items-center gap-1">
              <span class="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] uppercase text-zinc-300">{{ p.status }}</span>
              <button class="rounded p-0.5 text-zinc-500 hover:text-rose-400" @click.stop="deleteProject(p)">
                <Trash2 class="h-3 w-3" />
              </button>
            </div>
          </div>
          <div class="mt-1 text-[11px] text-zinc-400">
            {{ p.source_lang }} → {{ p.target_lang }} · {{ p.chapter_count }} {{ t('workbench.chapters') }} · {{ p.chunk_count }} {{ t('workbench.chunks') }} · {{ (p.total_chars / 1000).toFixed(1) }} {{ t('workbench.chars') }}
          </div>
        </div>
      </div>
    </aside>

    <main class="space-y-4 lg:col-span-9">
      <div v-if="errMsg" class="rounded-xl border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-300">
        {{ errMsg }}
      </div>

      <div v-if="!currentProject" class="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-10 text-center text-sm text-zinc-400">
        {{ t('workbench.emptyHint') }}
      </div>

      <template v-else>
        <div class="space-y-3 rounded-2xl border border-zinc-800 bg-zinc-900/80 p-4">
          <div class="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 class="text-base font-semibold text-zinc-100">{{ currentProject.title }}</h2>
              <p class="text-xs text-zinc-400">
                {{ currentProject.source_lang }} → {{ currentProject.target_lang }} · {{ currentProject.genre }} · {{ currentProject.status }}
              </p>
              <p v-if="currentProject.warning_message" class="mt-1 text-xs text-amber-300">{{ currentProject.warning_message }}</p>
            </div>

            <div class="flex items-center gap-2 text-xs">
              <span class="text-zinc-400">{{ t('workbench.activeScheme') }}:</span>
              <select
                v-model="selectedProfile"
                class="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-200 sm:w-auto sm:min-w-[220px] sm:max-w-[340px]"
                @change="onProfileChange"
              >
                <option v-for="prof in profiles" :key="prof.id" :value="prof.id">{{ prof.label }}</option>
              </select>
            </div>
          </div>

          <div class="flex flex-wrap items-center gap-2 border-t border-zinc-800/80 pt-3 text-xs">
            <button class="rounded-lg border border-zinc-700 px-3 py-1.5 hover:bg-zinc-800" @click="triggerAction(`/v1/projects/${currentProject.id}/pass1`)">
              {{ t('workbench.pass1') }}
            </button>
            <button class="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500" @click="triggerAction(`/v1/projects/${currentProject.id}/start`)">
              <Play class="h-3.5 w-3.5" /> {{ t('workbench.start') }}
            </button>
            <button class="inline-flex items-center gap-1 rounded-lg border border-indigo-500/50 px-3 py-1.5 text-indigo-300 hover:bg-zinc-800" @click="triggerAction(`/v1/projects/${currentProject.id}/start?force_full_pass3=true`)">
              <Sparkles class="h-3.5 w-3.5" /> {{ t('workbench.pass3All') }}
            </button>
            <button class="inline-flex items-center gap-1 rounded-lg border border-amber-600/60 px-3 py-1.5 text-amber-300 hover:bg-zinc-800" @click="triggerAction(`/v1/projects/${currentProject.id}/pause`)">
              <Pause class="h-3.5 w-3.5" /> {{ t('workbench.pause') }}
            </button>
            <button class="inline-flex items-center gap-1 rounded-lg border border-rose-600/50 px-3 py-1.5 text-rose-300 hover:bg-zinc-800" @click="triggerAction(`/v1/projects/${currentProject.id}/retry-errors`)">
              <RotateCcw class="h-3.5 w-3.5" /> {{ t('workbench.retryErrors') }}
            </button>

            <!-- Compact Export Control -->
            <div class="ml-auto flex items-center gap-1.5">
              <select v-model="exportFormat" class="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-200">
                <option value="epub">EPUB</option>
                <option value="bilingual_epub">Bilingual EPUB</option>
                <option value="html">HTML</option>
                <option value="bilingual_html">Bilingual HTML</option>
                <option value="md">Markdown (.md)</option>
              </select>
              <a
                :href="`/v1/projects/${currentProject.id}/export?format=${exportFormat}`"
                class="inline-flex items-center gap-1.5 rounded-lg bg-zinc-800 px-3 py-1.5 font-medium text-zinc-100 hover:bg-zinc-700"
              >
                <Download class="h-3.5 w-3.5 text-indigo-400" />
                {{ t('workbench.exportBtn') }}
              </a>
            </div>
          </div>

          <div v-if="bannerText" class="flex items-center gap-2 rounded-xl border border-indigo-500/30 bg-indigo-950/40 px-3 py-2 text-xs text-indigo-200">
            <span class="inline-block h-2.5 w-2.5 animate-ping rounded-full bg-indigo-400"></span>
            <span>{{ bannerText }}</span>
          </div>
        </div>

        <div class="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 pb-2 text-xs">
          <div class="flex gap-1.5">
            <button
              v-for="st in (['editor', 'chapters', 'glossary'] as const)"
              :key="st"
              class="rounded-lg px-3 py-1.5 font-medium"
              :class="activeSubTab === st ? 'bg-zinc-800 text-white' : 'text-zinc-400 hover:text-zinc-200'"
              @click="activeSubTab = st"
            >
              {{ st === 'editor' ? t('workbench.tabEditor') : st === 'chapters' ? t('workbench.tabChapters') : t('workbench.tabGlossary') }}
            </button>
          </div>

          <div v-if="activeSubTab === 'editor'" class="flex flex-wrap items-center gap-2">
            <select v-model="selectedChapterId" class="max-w-[260px] rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs">
              <option :value="null">{{ t('workbench.allChapters') }}</option>
              <option v-for="ch in chapters" :key="ch.id" :value="ch.id">
                {{ ch.enabled ? '' : '[off] ' }}{{ ch.title_trans || ch.title_orig }} ({{ ch.done_count }}/{{ ch.chunk_count }})
              </option>
            </select>

            <select v-model="statusFilter" class="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs">
              <option value="">{{ t('workbench.allStatuses') }}</option>
              <option value="error">{{ t('workbench.statusError') }}</option>
              <option value="qa_flagged">{{ t('workbench.statusQa') }}</option>
              <option value="pending">{{ t('workbench.statusPending') }}</option>
              <option value="approved">{{ t('workbench.statusDone') }}</option>
            </select>

            <button v-if="selectedChapterId" :title="t('workbench.deleteChapter')" class="rounded-lg border border-zinc-700 p-1.5 text-zinc-400 hover:text-rose-400" @click="deleteCurrentChapter">
              <Trash2 class="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <details v-if="activeSubTab === 'editor' && currentChapter?.summary" class="rounded-xl border border-zinc-800 bg-zinc-900/70 px-3 py-2 text-xs text-zinc-300">
          <summary class="cursor-pointer font-medium text-zinc-400">{{ t('workbench.summaryTitle') }}</summary>
          <p class="mt-1.5 leading-relaxed">{{ currentChapter.summary }}</p>
        </details>

        <div v-if="activeSubTab === 'editor'" class="space-y-3">
          <div v-for="ck in chunks" :key="ck.id" class="rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4">
            <div class="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-zinc-400">
              <div class="flex items-center gap-2">
                <span class="font-mono text-zinc-300">#{{ ck.idx + 1 }}</span>
                <span class="rounded bg-zinc-800 px-1.5 py-0.5 uppercase text-zinc-300">{{ ck.status }}</span>
                <span v-for="flg in parseQa(ck.qa_flags_json)" :key="flg" class="rounded border border-amber-500/40 bg-amber-950/40 px-1.5 py-0.5 text-amber-300">
                  {{ flg }}
                </span>
                <span v-if="ck.error_message" class="text-rose-400">{{ ck.error_message }}</span>
              </div>

              <div class="flex items-center gap-1.5">
                <button :disabled="busyChunkIds[ck.id]" class="rounded border border-zinc-700 px-2 py-0.5 hover:bg-zinc-800 disabled:opacity-50" @click="runChunkPass(ck, 'retranslate')">
                  ↻ {{ t('workbench.retranslate') }}
                </button>
                <button :disabled="busyChunkIds[ck.id]" class="rounded border border-indigo-500/50 px-2 py-0.5 text-indigo-300 hover:bg-zinc-800 disabled:opacity-50" @click="runChunkPass(ck, 'pass3')">
                  ✨ {{ t('workbench.pass3Chunk') }}
                </button>
                <button :disabled="busyChunkIds[ck.id]" class="rounded bg-indigo-600 px-2.5 py-0.5 text-white hover:bg-indigo-500 disabled:opacity-50" @click="saveChunk(ck)">
                  {{ savedChunkIds[ck.id] ? t('workbench.saved') : t('workbench.saveChunk') }}
                </button>
                <button :title="t('workbench.deleteChunk')" class="rounded border border-zinc-800 px-1.5 py-0.5 text-zinc-500 hover:text-rose-400" @click="removeChunk(ck)">
                  ✕
                </button>
              </div>
            </div>

            <div class="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <div class="space-y-2 border-zinc-800 lg:border-r lg:pr-4">
                <img
                  v-for="fig in chunkImages(parseMeta(ck.structure_meta_json))"
                  :key="fig.href"
                  :src="`/v1/projects/${currentProject.id}/assets/${fig.href}`"
                  :alt="fig.caption || 'figure'"
                  class="max-h-56 rounded-lg border border-zinc-800 object-contain"
                />
                <div :class="roleClass(parseMeta(ck.structure_meta_json))" class="whitespace-pre-wrap">{{ ck.source_text }}</div>
              </div>

              <div>
                <textarea
                  v-model="editBuffers[ck.id]"
                  :rows="Math.max(3, Math.min(14, Math.ceil((editBuffers[ck.id] || ck.source_text).length / 75)))"
                  :class="roleClass(parseMeta(ck.structure_meta_json))"
                  class="w-full rounded-xl border border-zinc-800 bg-zinc-950 p-2.5 focus:border-indigo-500 focus:outline-none"
                  @input="markChunkDirty(ck.id)"
                />
              </div>
            </div>
          </div>

          <div v-if="totalChunks > limit" class="flex items-center justify-between rounded-xl border border-zinc-800 bg-zinc-900/60 px-4 py-2.5 text-xs">
            <span class="text-zinc-400">
              {{ t('workbench.showing') }} {{ offset + 1 }}–{{ Math.min(offset + chunks.length, totalChunks) }} {{ t('workbench.of') }} {{ totalChunks }}
            </span>
            <div class="flex gap-2">
              <button :disabled="offset === 0" class="inline-flex items-center gap-1 rounded-lg border border-zinc-700 px-2.5 py-1 disabled:opacity-40" @click="() => { offset = Math.max(0, offset - limit); loadChunks() }">
                <ChevronLeft class="h-3.5 w-3.5" /> {{ t('workbench.prevPage') }}
              </button>
              <button :disabled="offset + limit >= totalChunks" class="inline-flex items-center gap-1 rounded-lg border border-zinc-700 px-2.5 py-1 disabled:opacity-40" @click="() => { offset += limit; loadChunks() }">
                {{ t('workbench.nextPage') }} <ChevronRight class="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </div>

        <div v-else-if="activeSubTab === 'chapters'" class="space-y-3 rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4 text-xs">
          <div class="flex gap-2">
            <button class="rounded-lg border border-zinc-700 px-3 py-1 hover:bg-zinc-800" @click="bulkEnable(true)">{{ t('workbench.enableAll') }}</button>
            <button class="rounded-lg border border-zinc-700 px-3 py-1 hover:bg-zinc-800" @click="bulkEnable(false)">{{ t('workbench.disableAll') }}</button>
          </div>
          <div class="space-y-2">
            <div v-for="ch in chapters" :key="ch.id" class="flex items-center justify-between gap-3 rounded-xl border border-zinc-800 bg-zinc-950 p-3">
              <label class="flex items-center gap-2.5">
                <input type="checkbox" :checked="Boolean(ch.enabled)" @change="toggleChapter(ch)" />
                <span class="font-medium text-zinc-200">{{ ch.title_trans || ch.title_orig }}</span>
              </label>
              <span class="text-zinc-400">{{ ch.done_count }}/{{ ch.chunk_count }} · {{ (ch.char_count / 1000).toFixed(1) }} {{ t('workbench.chars') }}</span>
            </div>
          </div>
        </div>

        <div v-else class="space-y-4 rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4 text-xs">
          <div class="flex flex-wrap gap-2">
            <input v-model="gOrig" :placeholder="t('workbench.termOrig')" class="w-full min-w-0 flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 sm:w-auto sm:min-w-[160px]" />
            <input v-model="gTrans" :placeholder="t('workbench.termTrans')" class="w-full min-w-0 flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 sm:w-auto sm:min-w-[160px]" />
            <select v-model="gCat" class="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5">
              <option value="term">term</option>
              <option value="person">person</option>
              <option value="org">org</option>
              <option value="place">place</option>
            </select>
            <button class="rounded-lg bg-indigo-600 px-3.5 py-1.5 font-medium text-white hover:bg-indigo-500" @click="addGlossaryTerm">
              <Plus class="mr-1 inline h-3.5 w-3.5" />{{ t('workbench.addTerm') }}
            </button>
          </div>
          <div class="divide-y divide-zinc-800 rounded-xl border border-zinc-800 bg-zinc-950">
            <div v-for="g in glossary" :key="g.id" class="flex items-center justify-between gap-3 px-3 py-2">
              <div>
                <strong class="text-zinc-200">{{ g.term_orig }}</strong>
                <span class="mx-2 text-zinc-500">→</span>
                <span class="text-indigo-300">{{ g.term_trans }}</span>
                <span class="ml-2 rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] text-zinc-400">{{ g.category }}</span>
              </div>
              <button class="text-zinc-500 hover:text-rose-400" @click="deleteGlossary(g.id)">{{ t('workbench.delete') }}</button>
            </div>
          </div>
        </div>
      </template>
    </main>

    <div v-if="showNewModal" class="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
      <form class="w-full max-w-lg space-y-3 rounded-2xl border border-zinc-800 bg-zinc-900 p-5 text-xs shadow-2xl" @submit.prevent="submitNewProject">
        <div class="flex items-center justify-between">
          <h3 class="text-sm font-semibold">{{ t('workbench.modalTitle') }}</h3>
          <button type="button" class="text-zinc-400 hover:text-white" @click="showNewModal = false">✕</button>
        </div>

        <input v-model="newTitle" :placeholder="t('workbench.projTitle')" class="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2" />
        <div class="grid grid-cols-1 gap-2 sm:grid-cols-3">
          <input v-model="newSource" class="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2" />
          <input v-model="newTarget" class="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2" />
          <select v-model="newGenre" class="rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-2">
            <option value="nonfiction">{{ t('workbench.genreNonfiction') }}</option>
            <option value="journalism">{{ t('workbench.genreJournalism') }}</option>
            <option value="fiction">{{ t('workbench.genreFiction') }}</option>
            <option value="technical">{{ t('workbench.genreTechnical') }}</option>
          </select>
        </div>

        <select v-model="newProfile" class="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2">
          <option v-for="prof in profiles" :key="prof.id" :value="prof.id">{{ prof.label }}</option>
        </select>

        <textarea v-model="newStyle" rows="2" :placeholder="t('workbench.stylePrompt')" class="w-full rounded-lg border border-zinc-700 bg-zinc-950 p-2.5" />
        <input v-model="newUrl" :placeholder="t('workbench.urlPlaceholder')" class="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2" />
        <input ref="fileInput" type="file" accept=".epub,.pdf,.txt,.md" class="block w-full text-zinc-400" />

        <div class="grid grid-cols-1 gap-2 sm:grid-cols-2">
          <select v-model="newPdfMode" class="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-2">
            <option value="auto">{{ t('workbench.pdfModeAuto') }}</option>
            <option value="magazine_book">{{ t('workbench.pdfModeMagBook') }}</option>
            <option value="magazine_multi">{{ t('workbench.pdfModeMagMulti') }}</option>
            <option value="standard">{{ t('workbench.pdfModeStandard') }}</option>
          </select>
          <input v-model="newPageRange" :placeholder="t('workbench.pageRange')" class="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2" />
        </div>

        <textarea v-model="newRawText" rows="4" :placeholder="t('workbench.rawText')" class="w-full rounded-lg border border-zinc-700 bg-zinc-950 p-2.5" />

        <div v-if="uploadProgress" class="rounded-lg border border-indigo-500/40 bg-indigo-950/40 px-3 py-2 text-indigo-200">{{ uploadProgress }}</div>
        <div v-if="modalError" class="rounded-lg border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-rose-300">{{ modalError }}</div>

        <div class="flex justify-end gap-2 pt-1">
          <button type="button" class="rounded-lg border border-zinc-700 px-3 py-1.5" @click="showNewModal = false">{{ t('workbench.cancel') }}</button>
          <button type="submit" :disabled="creating" class="rounded-lg bg-indigo-600 px-4 py-1.5 font-medium text-white hover:bg-indigo-500 disabled:opacity-50">
            {{ creating ? t('workbench.creating') : t('workbench.createBtn') }}
          </button>
        </div>
      </form>
    </div>
  </div>
</template>
