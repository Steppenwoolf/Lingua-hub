<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { setLocale } from './i18n'
import { apiFetch, fetchAuthMe, loginWithToken, logoutSession } from './api/client'
import PlaygroundView from './components/PlaygroundView.vue'
import WorkbenchView from './components/WorkbenchView.vue'
import VocabView from './components/VocabView.vue'
import RouterView from './components/RouterView.vue'
import IntegrationsView from './components/IntegrationsView.vue'
import { Globe, ExternalLink, KeyRound, RefreshCw } from 'lucide-vue-next'

const { t, locale } = useI18n()

type TabId = 'playground' | 'workbench' | 'vocab' | 'router' | 'integrations'
const VALID_TABS: TabId[] = ['playground', 'workbench', 'vocab', 'router', 'integrations']

function initialTab(): TabId {
  const h = window.location.hash || ''
  if (h.startsWith('#project=')) return 'workbench'
  const tabMatch = h.match(/^#tab=([a-z]+)$/)
  if (tabMatch && VALID_TABS.includes(tabMatch[1] as TabId)) return tabMatch[1] as TabId
  const saved = localStorage.getItem('lingua_active_tab') as TabId | null
  if (saved && VALID_TABS.includes(saved)) return saved
  return 'workbench'
}

const activeTab = ref<TabId>(initialTab())
const authEpoch = ref(0)
const gpuOnline = ref(false)
const activeModel = ref<string | null>(null)
const probingGpu = ref(false)
const authMode = ref('open')
const authenticated = ref(true)
const showTokenBar = ref(false)
const tokenInput = ref('')
const authError = ref('')
let healthDirtyTimer: number | null = null
let lastHealthFetchAt = 0

const tabComponents = {
  playground: PlaygroundView,
  workbench: WorkbenchView,
  vocab: VocabView,
  router: RouterView,
  integrations: IntegrationsView,
} as const

const activeComponent = computed(() => tabComponents[activeTab.value])

async function loadHeaderHealth(probe = false) {
  if (probe) probingGpu.value = true
  lastHealthFetchAt = Date.now()
  try {
    const [h, me] = await Promise.all([
      apiFetch<any>(probe ? '/v1/health?probe=1' : '/v1/health'),
      fetchAuthMe().catch(() => null),
    ])
    const gpu = h.gpu || h.vram || {}
    gpuOnline.value = Boolean(gpu.online ?? h.lmStudioOnline)
    activeModel.value = gpu.active_model || (gpuOnline.value ? h.lmStudioModel : null)
    if (me) {
      authMode.value = h.auth_mode || me.auth_mode || 'open'
      authenticated.value = Boolean(me.authenticated)
    } else if (h.auth_mode) {
      authMode.value = h.auth_mode
    }
  } catch {
    // ignore transient poll errors
  } finally {
    if (probe) probingGpu.value = false
  }
}

function onHealthDirty() {
  const now = Date.now()
  const elapsed = now - lastHealthFetchAt
  if (elapsed >= 4000) {
    if (healthDirtyTimer !== null) {
      window.clearTimeout(healthDirtyTimer)
      healthDirtyTimer = null
    }
    loadHeaderHealth(false)
    return
  }
  if (healthDirtyTimer === null) {
    healthDirtyTimer = window.setTimeout(() => {
      healthDirtyTimer = null
      loadHeaderHealth(false)
    }, 4000 - elapsed)
  }
}

function onUnauthorized() {
  if (authMode.value !== 'open') {
    authenticated.value = false
    showTokenBar.value = true
  } else {
    showTokenBar.value = true
  }
}

function selectTab(tab: TabId) {
  activeTab.value = tab
  localStorage.setItem('lingua_active_tab', tab)
  if (tab !== 'workbench' || !window.location.hash.startsWith('#project=')) {
    window.history.replaceState(null, '', `#tab=${tab}`)
  }
}

function toggleLang() {
  setLocale(locale.value === 'en' ? 'uk' : 'en')
}

async function applySignIn() {
  authError.value = ''
  if (!tokenInput.value.trim()) return
  try {
    await loginWithToken(tokenInput.value)
    tokenInput.value = ''
    showTokenBar.value = false
    await loadHeaderHealth(false)
    authEpoch.value += 1
  } catch (err: any) {
    authError.value = err?.message || 'Sign in failed'
  }
}

async function signOut() {
  await logoutSession()
  tokenInput.value = ''
  showTokenBar.value = false
  await loadHeaderHealth(false)
  authEpoch.value += 1
}

onMounted(() => {
  loadHeaderHealth(true)
  window.addEventListener('lingua:health-dirty', onHealthDirty)
  window.addEventListener('lingua:unauthorized', onUnauthorized)
})

onBeforeUnmount(() => {
  window.removeEventListener('lingua:health-dirty', onHealthDirty)
  window.removeEventListener('lingua:unauthorized', onUnauthorized)
  if (healthDirtyTimer !== null) {
    window.clearTimeout(healthDirtyTimer)
    healthDirtyTimer = null
  }
})
</script>

<template>
  <div class="min-h-screen bg-zinc-950 text-zinc-100">
    <header class="border-b border-zinc-800 bg-zinc-950/90 backdrop-blur">
      <div class="mx-auto max-w-[1440px] space-y-2.5 px-3 py-2.5 sm:px-4 sm:py-3">
        <!-- Row 1: Brand + Status/Controls (stable across EN/UK and screen widths) -->
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div class="flex min-w-0 items-center gap-2.5">
            <div class="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-indigo-600 text-sm font-bold text-white shadow">LH</div>
            <div class="min-w-0">
              <div class="flex items-center gap-2">
                <h1 class="truncate text-sm font-semibold tracking-tight text-zinc-100">{{ t('app.title') }}</h1>
              </div>
              <p class="hidden truncate text-[11px] text-zinc-400 sm:block">{{ t('app.subtitle') }}</p>
            </div>
          </div>

          <div class="flex flex-wrap items-center justify-end gap-1.5 text-xs sm:gap-2">
            <div
              class="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-xl border px-2 py-1 text-[11px] sm:px-2.5"
              :class="gpuOnline ? 'border-emerald-500/40 bg-emerald-950/30 text-emerald-300' : 'border-zinc-700 bg-zinc-900 text-zinc-400'"
            >
              <span class="h-2 w-2 shrink-0 rounded-full" :class="gpuOnline ? 'bg-emerald-400' : 'bg-zinc-500'"></span>
              <span class="max-w-[140px] truncate sm:max-w-[220px]">{{ gpuOnline ? t('app.gpuOnline') : t('app.gpuOffline') }}<template v-if="activeModel"> · {{ activeModel }}</template></span>
              <button
                :title="t('app.checkGpu')"
                :disabled="probingGpu"
                class="ml-0.5 rounded p-0.5 hover:bg-white/10 disabled:opacity-50"
                @click="loadHeaderHealth(true)"
              >
                <RefreshCw class="h-3 w-3" :class="probingGpu ? 'animate-spin' : ''" />
              </button>
            </div>

            <button
              class="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-xl border px-2 py-1 text-[11px] hover:bg-zinc-800 sm:px-2.5"
              :class="authMode !== 'open' && !authenticated ? 'border-amber-500/50 bg-amber-950/30 text-amber-300' : 'border-zinc-700 bg-zinc-900 text-zinc-200'"
              @click="showTokenBar = !showTokenBar"
            >
              <KeyRound class="h-3 w-3 text-indigo-400" />
              {{ authMode }}
              <template v-if="authMode !== 'open'"> · {{ authenticated ? t('app.authenticated') : t('app.signInRequired') }}</template>
            </button>

            <button
              class="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-xl border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] font-semibold uppercase text-zinc-200 hover:bg-zinc-800 sm:px-2.5"
              @click="toggleLang"
            >
              <Globe class="h-3 w-3 text-indigo-400" />
              {{ locale }}
            </button>

            <a
              href="/docs"
              target="_blank"
              rel="noopener noreferrer"
              class="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-xl border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-300 hover:bg-zinc-800 sm:px-2.5"
            >
              <span class="hidden sm:inline">{{ t('app.docs') }}</span>
              <span class="sm:hidden">API</span>
              <ExternalLink class="h-3 w-3" />
            </a>
          </div>
        </div>

        <!-- Row 2: Single-line scrollable navigation bar (never wraps unevenly on EN/UK or mobile) -->
        <nav class="flex items-center gap-1 overflow-x-auto rounded-xl border border-zinc-800 bg-zinc-900/70 p-1 text-xs">
          <button
            v-for="tab in (['playground', 'workbench', 'vocab', 'router', 'integrations'] as const)"
            :key="tab"
            class="shrink-0 whitespace-nowrap rounded-lg px-3 py-1.5 font-medium transition"
            :class="activeTab === tab ? 'bg-indigo-600 text-white' : 'text-zinc-400 hover:text-zinc-200'"
            @click="selectTab(tab)"
          >
            {{ t(`tabs.${tab}`) }}
          </button>
        </nav>
      </div>

      <div v-if="showTokenBar || (authMode !== 'open' && !authenticated)" class="border-t border-zinc-800 bg-zinc-900/90 px-3 py-2 sm:px-4">
        <div class="mx-auto flex max-w-[1440px] flex-wrap items-center gap-2 text-xs">
          <input
            v-model="tokenInput"
            type="password"
            :placeholder="t('app.tokenPlaceholder')"
            class="w-full min-w-0 flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 sm:w-auto sm:min-w-[260px]"
            @keydown.enter="applySignIn"
          />
          <button class="rounded-lg bg-indigo-600 px-3 py-1.5 font-medium text-white hover:bg-indigo-500" @click="applySignIn">{{ t('app.saveToken') }}</button>
          <button v-if="authenticated && authMode !== 'open'" class="rounded-lg border border-zinc-700 px-3 py-1.5 hover:bg-zinc-800" @click="signOut">{{ t('app.clearToken') }}</button>
          <span v-if="authError" class="text-rose-400">{{ authError }}</span>
        </div>
      </div>
    </header>

    <div class="mx-auto max-w-[1440px] px-3 py-4 sm:px-4 sm:py-5">
      <KeepAlive>
        <component :is="activeComponent" :key="`${activeTab}-${authEpoch}`" />
      </KeepAlive>
    </div>
  </div>
</template>
