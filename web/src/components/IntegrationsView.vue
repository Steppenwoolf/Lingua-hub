<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { apiFetch, apiJson } from '../api/client'
import { copyToClipboard } from '../lib/clipboard'
import { KeyRound, ShieldCheck, Trash2, Copy, Check } from 'lucide-vue-next'

interface ProviderSecretItem {
  name: string
  label: string
  is_set: boolean
  masked: string
  in_env_file: boolean
}

interface ApiKeyItem {
  id: number
  name: string
  key_prefix: string
  scopes: string[]
  enabled: boolean
  last_used_at: string | null
  created_at: string
}

const { t } = useI18n()

const keys = ref<ApiKeyItem[]>([])
const newKeyName = ref('')
const selectedScopes = ref<string[]>(['translate', 'llm', 'projects', 'ingest'])
const availableScopes = ['translate', 'llm', 'projects', 'ingest', 'read', 'vocab', 'benchmarks', 'admin', '*']
const createdSecret = ref('')
const copiedBadge = ref('')
const errMsg = ref('')
const providerSecrets = ref<ProviderSecretItem[]>([])
const secretDrafts = ref<Record<string, string>>({})
const customSecretName = ref('')
const customSecretVal = ref('')
const secretMsg = ref('')
const secretErr = ref('')

const originUrl = computed(() => (typeof window !== 'undefined' ? window.location.origin : 'http://127.0.0.1:8086'))

async function loadKeys() {
  errMsg.value = ''
  try {
    const res = await apiFetch<{ items: ApiKeyItem[] }>('/v1/api-keys')
    keys.value = res.items || []
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to load keys'
  }
}

async function createKey() {
  if (!newKeyName.value.trim() || !selectedScopes.value.length) return
  errMsg.value = ''
  createdSecret.value = ''
  try {
    const res = await apiJson<{ api_key: string }>('/v1/api-keys', 'POST', {
      name: newKeyName.value.trim(),
      scopes: selectedScopes.value,
    })
    createdSecret.value = res.api_key
    newKeyName.value = ''
    await loadKeys()
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to create key'
  }
}

async function toggleKeyEnabled(k: ApiKeyItem) {
  errMsg.value = ''
  try {
    await apiJson(`/v1/api-keys/${k.id}`, 'PATCH', { enabled: !k.enabled })
    await loadKeys()
  } catch (err: any) {
    errMsg.value = err?.message || 'Update failed'
  }
}

async function revokeKey(id: number) {
  errMsg.value = ''
  try {
    await apiFetch(`/v1/api-keys/${id}`, { method: 'DELETE' })
    await loadKeys()
  } catch (err: any) {
    errMsg.value = err?.message || 'Failed to delete key'
  }
}

async function handleCopy(tag: string, value: string) {
  const ok = await copyToClipboard(value)
  if (ok) {
    copiedBadge.value = tag
    setTimeout(() => {
      if (copiedBadge.value === tag) copiedBadge.value = ''
    }, 1500)
  }
}

function toggleScope(scope: string) {
  if (selectedScopes.value.includes(scope)) {
    selectedScopes.value = selectedScopes.value.filter(s => s !== scope)
  } else {
    selectedScopes.value = [...selectedScopes.value, scope]
  }
}

async function loadProviderSecrets() {
  try {
    const res = await apiFetch<{ items: ProviderSecretItem[] }>('/v1/provider-secrets')
    providerSecrets.value = res.items || []
  } catch (err: any) {
    secretErr.value = err?.message || 'Failed to load provider keys'
  }
}

async function saveProviderSecret(name: string, rawVal: string) {
  const val = rawVal.trim()
  if (!name.trim() || !val) return
  secretErr.value = ''
  secretMsg.value = ''
  try {
    const res = await apiJson<{ name: string; masked: string }>(
      `/v1/provider-secrets/${encodeURIComponent(name.trim().toUpperCase())}`,
      'PUT',
      { value: val },
    )
    secretDrafts.value[name] = ''
    customSecretName.value = ''
    customSecretVal.value = ''
    secretMsg.value = `${res.name} → ${res.masked}`
    await loadProviderSecrets()
  } catch (err: any) {
    secretErr.value = err?.message || 'Failed to save provider key'
  }
}

async function removeProviderSecret(name: string) {
  secretErr.value = ''
  secretMsg.value = ''
  try {
    await apiFetch(`/v1/provider-secrets/${encodeURIComponent(name)}`, { method: 'DELETE' })
    await loadProviderSecrets()
  } catch (err: any) {
    secretErr.value = err?.message || 'Failed to remove provider key'
  }
}

onMounted(() => {
  loadProviderSecrets()
  loadKeys()
})
</script>

<template>
  <div class="space-y-6">
    <div>
      <h2 class="text-base font-semibold text-zinc-100">{{ t('integrations.title') }}</h2>
      <p class="text-xs text-zinc-400">{{ t('integrations.subtitle') }}</p>
    </div>

    <section class="space-y-4 rounded-2xl border border-zinc-800 bg-zinc-900/70 p-5">
      <div>
        <h3 class="flex items-center gap-2 text-sm font-semibold text-zinc-200">
          <ShieldCheck class="h-4 w-4 text-emerald-400" />
          {{ t('integrations.providerKeysTitle') }}
        </h3>
        <p class="mt-0.5 text-[11px] text-zinc-400">{{ t('integrations.providerKeysSubtitle') }}</p>
      </div>

      <div v-if="secretMsg" class="rounded-xl border border-emerald-500/40 bg-emerald-950/30 px-3 py-2 text-xs text-emerald-300">
        {{ secretMsg }}
      </div>
      <div v-if="secretErr" class="rounded-xl border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-300">
        {{ secretErr }}
      </div>

      <div class="space-y-2">
        <div
          v-for="item in providerSecrets"
          :key="item.name"
          class="flex flex-wrap items-center gap-2 rounded-xl border border-zinc-800 bg-zinc-950/60 px-3 py-2.5 text-xs"
        >
          <div class="w-full min-w-0 flex-1 sm:w-auto sm:min-w-[220px]">
            <div class="flex items-center gap-2">
              <span class="font-medium text-zinc-200">{{ item.label }}</span>
              <span
                class="rounded-full border px-2 py-0.5 text-[10px]"
                :class="item.is_set ? 'border-emerald-700/60 bg-emerald-950/60 text-emerald-300' : 'border-zinc-700 bg-zinc-900 text-zinc-500'"
              >
                {{ item.is_set ? `${t('integrations.providerKeySet')}: ${item.masked}` : t('integrations.providerKeyMissing') }}
              </span>
            </div>
            <div class="mt-0.5 font-mono text-[10px] text-zinc-500">{{ item.name }}</div>
          </div>
          <input
            v-model="secretDrafts[item.name]"
            type="password"
            autocomplete="off"
            :placeholder="t('integrations.providerKeyPlaceholder')"
            class="w-full min-w-0 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-100 focus:border-emerald-500 focus:outline-none sm:w-auto sm:min-w-[210px]"
          />
          <button
            :disabled="!(secretDrafts[item.name] || '').trim()"
            class="rounded-lg bg-emerald-600 px-3 py-1.5 text-[11px] font-medium text-white hover:bg-emerald-500 disabled:opacity-40"
            @click="saveProviderSecret(item.name, secretDrafts[item.name] || '')"
          >
            {{ t('integrations.providerKeySave') }}
          </button>
          <button
            v-if="item.is_set"
            class="rounded-lg border border-zinc-700 px-2.5 py-1.5 text-[11px] text-rose-300 hover:bg-rose-950/40"
            @click="removeProviderSecret(item.name)"
          >
            {{ t('integrations.providerKeyDelete') }}
          </button>
        </div>
      </div>

      <div class="flex flex-wrap items-center gap-2 border-t border-zinc-800/80 pt-3 text-xs">
        <input
          v-model="customSecretName"
          :placeholder="t('integrations.customEnvName')"
          class="w-full min-w-0 rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100 sm:w-auto sm:min-w-[210px]"
        />
        <input
          v-model="customSecretVal"
          type="password"
          autocomplete="off"
          :placeholder="t('integrations.providerKeyPlaceholder')"
          class="w-full min-w-0 flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 sm:w-auto sm:min-w-[210px]"
        />
        <button
          :disabled="!customSecretName.trim() || !customSecretVal.trim()"
          class="rounded-lg bg-indigo-600 px-3.5 py-1.5 font-medium text-white hover:bg-indigo-500 disabled:opacity-40"
          @click="saveProviderSecret(customSecretName, customSecretVal)"
        >
          {{ t('integrations.addProviderKey') }}
        </button>
      </div>
    </section>

    <section class="space-y-4 rounded-2xl border border-zinc-800 bg-zinc-900/70 p-5">
      <h3 class="flex items-center gap-2 text-sm font-semibold text-zinc-200">
        <KeyRound class="h-4 w-4 text-indigo-400" />
        {{ t('integrations.keysTitle') }}
      </h3>

      <div class="flex flex-wrap items-center gap-2">
        <input
          v-model="newKeyName"
          :placeholder="t('integrations.keyName')"
          class="w-full min-w-0 flex-1 rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs focus:border-indigo-500 focus:outline-none sm:w-auto sm:min-w-[220px]"
        />
        <div class="flex flex-wrap gap-1.5">
          <button
            v-for="sc in availableScopes"
            :key="sc"
            type="button"
            class="rounded-lg border px-2 py-1 text-[11px]"
            :class="selectedScopes.includes(sc) ? 'border-indigo-500 bg-indigo-950/60 text-indigo-200' : 'border-zinc-700 bg-zinc-950 text-zinc-400'"
            @click="toggleScope(sc)"
          >
            {{ sc }}
          </button>
        </div>
        <button
          :disabled="!newKeyName.trim() || !selectedScopes.length"
          class="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
          @click="createKey"
        >
          {{ t('integrations.createKey') }}
        </button>
      </div>

      <div v-if="createdSecret" class="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-emerald-500/40 bg-emerald-950/30 p-3 text-xs">
        <div class="min-w-0 flex-1">
          <div class="font-medium text-emerald-300">{{ t('integrations.copyOnce') }}</div>
          <input :value="createdSecret" readonly class="mt-1 w-full rounded bg-zinc-950 px-2 py-1 font-mono text-zinc-100" />
        </div>
        <div class="flex items-center gap-1.5">
          <button class="inline-flex items-center gap-1 rounded-lg border border-emerald-500/40 px-2.5 py-1.5 text-emerald-200 hover:bg-emerald-900/40" @click="handleCopy('secret', createdSecret)">
            <Check v-if="copiedBadge === 'secret'" class="h-3.5 w-3.5" />
            <Copy v-else class="h-3.5 w-3.5" />
            <span>{{ copiedBadge === 'secret' ? t('integrations.copied') : t('integrations.copyBtn') }}</span>
          </button>
          <button class="rounded-lg border border-zinc-700 px-2.5 py-1.5 text-zinc-300 hover:bg-zinc-800" @click="createdSecret = ''">×</button>
        </div>
      </div>

      <div v-if="errMsg" class="rounded-xl border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-300">
        {{ errMsg }}
      </div>

      <div class="overflow-x-auto">
        <table class="w-full text-left text-xs">
          <thead class="border-b border-zinc-800 text-zinc-400">
            <tr>
              <th class="py-2 pr-3 font-medium">Name</th>
              <th class="py-2 pr-3 font-medium">{{ t('integrations.prefix') }}</th>
              <th class="py-2 pr-3 font-medium">{{ t('integrations.scopes') }}</th>
              <th class="py-2 pr-3 font-medium">{{ t('integrations.lastUsed') }}</th>
              <th class="py-2 text-right font-medium"></th>
            </tr>
          </thead>
          <tbody class="divide-y divide-zinc-800/70">
            <tr v-for="k in keys" :key="k.id" :class="k.enabled ? 'text-zinc-200' : 'text-zinc-500'">
              <td class="py-2.5 pr-3 font-medium">{{ k.name }}</td>
              <td class="py-2.5 pr-3 font-mono text-zinc-400">{{ k.key_prefix }}…</td>
              <td class="py-2.5 pr-3">
                <span v-for="s in k.scopes" :key="s" class="mr-1 rounded bg-zinc-800 px-1.5 py-0.5 text-[11px] text-zinc-300">{{ s }}</span>
              </td>
              <td class="py-2.5 pr-3 text-zinc-400">{{ k.last_used_at || t('integrations.never') }}</td>
              <td class="space-x-1.5 py-2.5 text-right">
                <button class="rounded-lg border border-zinc-700 px-2 py-1 text-[11px] hover:bg-zinc-800" @click="toggleKeyEnabled(k)">
                  {{ k.enabled ? t('integrations.disable') : t('integrations.enable') }}
                </button>
                <button class="inline-flex items-center gap-1 rounded-lg border border-zinc-700 px-2 py-1 text-[11px] text-rose-300 hover:bg-rose-950/40" @click="revokeKey(k.id)">
                  <Trash2 class="h-3 w-3" />
                  {{ t('integrations.revoke') }}
                </button>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <section class="grid grid-cols-1 gap-4 lg:grid-cols-2">
      <div class="space-y-2 rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4">
        <div class="flex items-center justify-between">
          <div class="text-xs font-semibold text-indigo-300">OpenAI SDK Compatible (/v1)</div>
          <button class="text-[11px] text-zinc-400 hover:text-zinc-200" @click="handleCopy('openai', `from openai import OpenAI\nclient = OpenAI(base_url='${originUrl}/v1', api_key='lh_...')\nresp = client.chat.completions.create(model='lingua/auto', messages=[{'role':'user','content':'Translate to Ukrainian: Zeitgeist'}])`)">
            {{ copiedBadge === 'openai' ? t('integrations.copied') : t('integrations.copyBtn') }}
          </button>
        </div>
        <pre class="overflow-x-auto rounded-xl bg-zinc-950 p-3 text-[11px] text-zinc-300">from openai import OpenAI
client = OpenAI(base_url="{{ originUrl }}/v1", api_key="lh_...")
resp = client.chat.completions.create(
    model="lingua/auto",
    messages=[{"role": "user", "content": "Translate to Ukrainian: Zeitgeist"}],
)</pre>
      </div>

      <div class="space-y-2 rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4">
        <div class="flex items-center justify-between">
          <div class="text-xs font-semibold text-emerald-300">LibreTranslate / Calibre / KOReader</div>
          <button class="text-[11px] text-zinc-400 hover:text-zinc-200" @click="handleCopy('libre', `${originUrl}/translate`)">
            {{ copiedBadge === 'libre' ? t('integrations.copied') : t('integrations.copyBtn') }}
          </button>
        </div>
        <pre class="overflow-x-auto rounded-xl bg-zinc-950 p-3 text-[11px] text-zinc-300">POST {{ originUrl }}/translate
{"q": "Guten Morgen", "source": "de", "target": "uk", "api_key": "lh_..."}</pre>
      </div>

      <div class="space-y-2 rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4">
        <div class="flex items-center justify-between">
          <div class="text-xs font-semibold text-amber-300">DeepL-Compatible (/v2/translate)</div>
          <button class="text-[11px] text-zinc-400 hover:text-zinc-200" @click="handleCopy('deepl', `${originUrl}/v2/translate`)">
            {{ copiedBadge === 'deepl' ? t('integrations.copied') : t('integrations.copyBtn') }}
          </button>
        </div>
        <pre class="overflow-x-auto rounded-xl bg-zinc-950 p-3 text-[11px] text-zinc-300">POST {{ originUrl }}/v2/translate
Authorization: DeepL-Auth-Key lh_...
{"text": ["Guten Morgen"], "source_lang": "DE", "target_lang": "UK"}</pre>
      </div>

      <div class="space-y-2 rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4">
        <div class="flex items-center justify-between">
          <div class="text-xs font-semibold text-sky-300">BookOrbit Unified Connector</div>
          <button class="text-[11px] text-zinc-400 hover:text-zinc-200" @click="handleCopy('bookorbit', `LINGUA_HUB_URL=${originUrl}`)">
            {{ copiedBadge === 'bookorbit' ? t('integrations.copied') : t('integrations.copyBtn') }}
          </button>
        </div>
        <pre class="overflow-x-auto rounded-xl bg-zinc-950 p-3 text-[11px] text-zinc-300">LINGUA_HUB_URL={{ originUrl }}
LINGUA_HUB_TOKEN=&lt;INTERNAL_API_TOKEN or lh_* key&gt;
POST /v1/translate · POST /v1/ingest/pdf-clips · POST /v1/ingest/text-clips</pre>
      </div>
    </section>
  </div>
</template>
