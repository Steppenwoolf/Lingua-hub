<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { apiFetch, apiJson } from '../api/client'
import { BookOpen, Layers, Plus, RotateCcw, Search, Sparkles, Trash2, Edit3, Check, X } from 'lucide-vue-next'

const { t } = useI18n()

interface Deck {
  id: number
  name: string
  description: string | null
  kind: string
  source_lang: string
  target_lang: string
  total_cards: number
  new_cards: number
  learning_cards: number
  review_cards: number
  due_cards: number
}

interface Card {
  id: number
  deck_id: number
  word: string
  lemma: string | null
  article: string | null
  plural: string | null
  translation: string
  grammar_note: string | null
  explanation: string | null
  context: string | null
  examples: any[]
  source_lang: string
  target_lang: string
  state: string
  interval_days: number
  ease_factor: number
  repetitions: number
  next_review_at: string | null
}

const decks = ref<Deck[]>([])
const stats = ref({ decks: 0, cards: 0, new_cards: 0, review_cards: 0, due_cards: 0, review_logs: 0 })
const selectedDeckId = ref<number | null>(null)
const mode = ref<'study' | 'browse'>('study')

const showNewDeck = ref(false)
const newDeckName = ref('')
const newDeckSrc = ref('de')
const newDeckTgt = ref('uk')

const queue = ref<Card[]>([])
const dueTotal = ref(0)
const newTotal = ref(0)
const revealed = ref(false)
const reviewStartMs = ref(0)
const lastLogId = ref<number | null>(null)
const busy = ref(false)
const analyzing = ref(false)
const analyzeError = ref('')

const currentCard = computed(() => queue.value[0] || null)
const activeDeck = computed(() => decks.value.find((d) => d.id === selectedDeckId.value) || null)

const browseItems = ref<Card[]>([])
const browseTotal = ref(0)
const browseQuery = ref('')
const browseState = ref('')
const browseDueOnly = ref(false)
const browseOffset = ref(0)
const browseLimit = 50

const editingCard = ref<Card | null>(null)
const cardForm = ref({
  word: '',
  translation: '',
  article: '',
  plural: '',
  grammar_note: '',
  explanation: '',
  context: '',
})
const showCardModal = ref(false)

async function loadOverview() {
  const [dRes, sRes] = await Promise.all([
    apiFetch<{ decks: Deck[] }>('/v1/vocab/decks'),
    apiFetch<typeof stats.value>('/v1/vocab/stats'),
  ])
  decks.value = dRes.decks
  stats.value = sRes
}

async function loadQueue() {
  const params = new URLSearchParams({ limit: '25' })
  if (selectedDeckId.value !== null) params.set('deck_id', String(selectedDeckId.value))
  const res = await apiFetch<{ due_total: number; new_total: number; items: Card[] }>(`/v1/vocab/study-queue?${params}`)
  queue.value = res.items
  dueTotal.value = res.due_total
  newTotal.value = res.new_total
  revealed.value = false
  reviewStartMs.value = Date.now()
}

async function loadBrowse() {
  const params = new URLSearchParams({
    limit: String(browseLimit),
    offset: String(browseOffset.value),
  })
  if (selectedDeckId.value !== null) params.set('deck_id', String(selectedDeckId.value))
  if (browseQuery.value.trim()) params.set('q', browseQuery.value.trim())
  if (browseState.value) params.set('state', browseState.value)
  if (browseDueOnly.value) params.set('due_only', 'true')
  const res = await apiFetch<{ total: number; items: Card[] }>(`/v1/vocab/cards?${params}`)
  browseTotal.value = res.total
  browseItems.value = res.items
}

async function selectDeck(id: number | null) {
  selectedDeckId.value = id
  browseOffset.value = 0
  await Promise.all([loadQueue(), loadBrowse()])
}

async function createDeck() {
  if (!newDeckName.value.trim()) return
  busy.value = true
  try {
    const created = await apiJson<Deck>('/v1/vocab/decks', 'POST', {
      name: newDeckName.value.trim(),
      source_lang: newDeckSrc.value.trim().toLowerCase(),
      target_lang: newDeckTgt.value.trim().toLowerCase(),
    })
    newDeckName.value = ''
    showNewDeck.value = false
    await loadOverview()
    await selectDeck(created.id)
  } finally {
    busy.value = false
  }
}

async function removeDeck(d: Deck) {
  if (!confirm(t('vocab.confirmDeleteDeck', { name: d.name }))) return
  await apiFetch(`/v1/vocab/decks/${d.id}`, { method: 'DELETE' })
  if (selectedDeckId.value === d.id) selectedDeckId.value = null
  await loadOverview()
  await Promise.all([loadQueue(), loadBrowse()])
}

async function submitGrade(grade: 'again' | 'hard' | 'good' | 'easy') {
  const card = currentCard.value
  if (!card || busy.value) return
  busy.value = true
  try {
    const duration_ms = Math.max(0, Date.now() - reviewStartMs.value)
    const res = await apiJson<{ log_id: number }>(`/v1/vocab/cards/${card.id}/review`, 'POST', {
      grade,
      duration_ms,
    })
    lastLogId.value = res.log_id
    queue.value.shift()
    revealed.value = false
    reviewStartMs.value = Date.now()
    await loadOverview()
    if (queue.value.length === 0) await loadQueue()
  } finally {
    busy.value = false
  }
}

async function undoLast() {
  if (!lastLogId.value || busy.value) return
  busy.value = true
  try {
    await apiFetch(`/v1/vocab/reviews/${lastLogId.value}/undo`, { method: 'POST' })
    lastLogId.value = null
    await Promise.all([loadOverview(), loadQueue(), loadBrowse()])
  } finally {
    busy.value = false
  }
}

function showInlineArticle(c: Card): boolean {
  const art = (c.article || '').trim()
  if (!art) return false
  return !c.word.trim().toLowerCase().startsWith(`${art.toLowerCase()} `)
}

async function analyzeCurrentCard() {
  const card = currentCard.value
  if (!card || analyzing.value) return
  analyzing.value = true
  analyzeError.value = ''
  try {
    const res = await apiJson<any>('/v1/analyze', 'POST', {
      text: card.word,
      context: card.context || undefined,
      from: card.source_lang,
      to: card.target_lang,
    })
    const existingNote = (card.grammar_note || '').trim()
    const newNote = (res.grammar_note || '').trim()
    let mergedNote: string | null = existingNote || null
    if (newNote && !existingNote.includes(newNote)) {
      mergedNote = existingNote ? `${existingNote}\n${newNote}` : newNote
    }
    const patch = {
      lemma: res.lemma || card.lemma || null,
      article: res.article || card.article || null,
      plural: res.plural || card.plural || null,
      grammar_note: mergedNote,
      explanation: res.explanation || card.explanation || null,
      translation: card.translation || (res.translation && !String(res.translation).trim().startsWith('{') ? res.translation : ''),
    }
    const changed =
      patch.lemma !== card.lemma ||
      patch.article !== card.article ||
      patch.plural !== card.plural ||
      patch.grammar_note !== card.grammar_note ||
      patch.explanation !== card.explanation
    if (!changed) {
      analyzeError.value = 'Модель не повернула нових граматичних полів'
      return
    }
    const updated = await apiJson<Card>(`/v1/vocab/cards/${card.id}`, 'PATCH', patch)
    if (queue.value[0]?.id === card.id) {
      queue.value[0] = updated
    }
  } catch (err: any) {
    analyzeError.value = err?.message || 'Analyze failed'
  } finally {
    analyzing.value = false
  }
}

function openAddCard() {
  editingCard.value = null
  cardForm.value = { word: '', translation: '', article: '', plural: '', grammar_note: '', explanation: '', context: '' }
  showCardModal.value = true
}

function openEditCard(c: Card) {
  editingCard.value = c
  cardForm.value = {
    word: c.word || '',
    translation: c.translation || '',
    article: c.article || '',
    plural: c.plural || '',
    grammar_note: c.grammar_note || '',
    explanation: c.explanation || '',
    context: c.context || '',
  }
  showCardModal.value = true
}

async function saveCard() {
  if (!cardForm.value.word.trim() || !cardForm.value.translation.trim()) return
  const targetDeckId = editingCard.value?.deck_id ?? selectedDeckId.value ?? decks.value[0]?.id
  if (!targetDeckId) return
  busy.value = true
  try {
    const payload = {
      deck_id: targetDeckId,
      word: cardForm.value.word.trim(),
      translation: cardForm.value.translation.trim(),
      article: cardForm.value.article.trim() || null,
      plural: cardForm.value.plural.trim() || null,
      grammar_note: cardForm.value.grammar_note.trim() || null,
      explanation: cardForm.value.explanation.trim() || null,
      context: cardForm.value.context.trim() || null,
    }
    if (editingCard.value) {
      await apiJson(`/v1/vocab/cards/${editingCard.value.id}`, 'PATCH', payload)
    } else {
      await apiJson('/v1/vocab/cards', 'POST', payload)
    }
    showCardModal.value = false
    await Promise.all([loadOverview(), loadQueue(), loadBrowse()])
  } finally {
    busy.value = false
  }
}

async function removeCard(c: Card) {
  if (!confirm(t('vocab.confirmDeleteCard', { word: c.word }))) return
  await apiFetch(`/v1/vocab/cards/${c.id}`, { method: 'DELETE' })
  await Promise.all([loadOverview(), loadQueue(), loadBrowse()])
}

function exampleText(ex: any): string {
  if (typeof ex === 'string') return ex
  if (ex?.sentence && ex?.translation) return `${ex.sentence} — ${ex.translation}`
  return ex?.sentence || ex?.text || ex?.de || JSON.stringify(ex)
}

function stateBadgeClass(state: string): string {
  if (state === 'review') return 'bg-emerald-950/60 text-emerald-300 border-emerald-700/50'
  if (state === 'learning' || state === 'relearning') return 'bg-amber-950/60 text-amber-300 border-amber-700/50'
  return 'bg-sky-950/60 text-sky-300 border-sky-700/50'
}

onMounted(async () => {
  await loadOverview()
  await Promise.all([loadQueue(), loadBrowse()])
})
</script>

<template>
  <div class="grid gap-4 lg:grid-cols-[290px_1fr]">
    <!-- Sidebar: Decks -->
    <aside class="flex flex-col rounded-2xl border border-zinc-800 bg-zinc-900/70 p-3">
      <div class="mb-3 flex items-center justify-between">
        <div class="flex items-center gap-2 text-xs font-semibold text-zinc-200">
          <Layers class="h-4 w-4 text-indigo-400" />
          {{ t('vocab.decks') }} ({{ stats.decks }})
        </div>
        <button
          class="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-2 py-1 text-[11px] font-medium text-white hover:bg-indigo-500"
          @click="showNewDeck = !showNewDeck"
        >
          <Plus class="h-3 w-3" />
          {{ t('vocab.newDeck') }}
        </button>
      </div>

      <div v-if="showNewDeck" class="mb-3 space-y-2 rounded-xl border border-zinc-700 bg-zinc-950 p-2.5 text-xs">
        <input
          v-model="newDeckName"
          :placeholder="t('vocab.deckName')"
          class="w-full rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1.5 text-zinc-100"
        />
        <div class="grid grid-cols-2 gap-1.5">
          <input v-model="newDeckSrc" placeholder="de" class="rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1 font-mono" />
          <input v-model="newDeckTgt" placeholder="uk" class="rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1 font-mono" />
        </div>
        <div class="flex justify-end gap-1.5">
          <button class="rounded-lg px-2 py-1 text-zinc-400 hover:text-zinc-200" @click="showNewDeck = false">{{ t('vocab.cancel') }}</button>
          <button class="rounded-lg bg-indigo-600 px-2.5 py-1 text-white hover:bg-indigo-500" @click="createDeck">{{ t('vocab.save') }}</button>
        </div>
      </div>

      <div class="max-h-56 space-y-1 overflow-y-auto pr-1 lg:max-h-[72vh]">
        <button
          class="flex w-full items-center justify-between rounded-xl px-2.5 py-2 text-left text-xs transition"
          :class="selectedDeckId === null ? 'bg-indigo-600/20 text-indigo-200 border border-indigo-500/40' : 'text-zinc-300 hover:bg-zinc-800/70 border border-transparent'"
          @click="selectDeck(null)"
        >
          <span class="truncate font-medium">{{ t('vocab.allDecks') }}</span>
          <span class="ml-2 shrink-0 text-[10px] text-zinc-400">
            <span class="text-amber-300">{{ stats.due_cards }}</span> / {{ stats.cards }}
          </span>
        </button>

        <div
          v-for="d in decks"
          :key="d.id"
          class="group flex items-center justify-between rounded-xl px-2.5 py-2 text-xs transition"
          :class="selectedDeckId === d.id ? 'bg-indigo-600/20 text-indigo-200 border border-indigo-500/40' : 'text-zinc-300 hover:bg-zinc-800/70 border border-transparent'"
        >
          <button class="min-w-0 flex-1 text-left" @click="selectDeck(d.id)">
            <div class="truncate font-medium" :title="d.name">{{ d.name }}</div>
            <div class="mt-0.5 text-[10px] text-zinc-500">
              {{ d.source_lang }}→{{ d.target_lang }} ·
              <span class="text-amber-300">{{ d.due_cards }}</span> due ·
              <span class="text-sky-300">{{ d.new_cards }}</span> new ·
              {{ d.total_cards }}
            </div>
          </button>
          <button
            class="ml-1 inline-flex rounded p-1 text-zinc-500 hover:bg-red-950/60 hover:text-red-300 lg:hidden lg:group-hover:inline-flex"
            :title="t('vocab.delete')"
            @click="removeDeck(d)"
          >
            <Trash2 class="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </aside>

    <!-- Main Content -->
    <section class="space-y-4">
      <!-- Top Bar -->
      <div class="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-zinc-800 bg-zinc-900/70 px-4 py-3">
        <div>
          <h2 class="text-sm font-semibold text-zinc-100">
            {{ activeDeck ? activeDeck.name : t('vocab.allDecks') }}
          </h2>
          <p class="mt-0.5 text-[11px] text-zinc-400">
            {{ t('vocab.due') }}: <span class="font-semibold text-amber-300">{{ dueTotal }}</span> ·
            {{ t('vocab.new') }}: <span class="font-semibold text-sky-300">{{ newTotal }}</span> ·
            {{ t('vocab.total') }}: <span class="font-semibold text-zinc-200">{{ activeDeck ? activeDeck.total_cards : stats.cards }}</span>
          </p>
        </div>
        <div class="flex flex-wrap items-center gap-2 text-xs">
          <div class="inline-flex rounded-xl border border-zinc-700 bg-zinc-950 p-0.5">
            <button
              class="rounded-lg px-3 py-1 font-medium transition"
              :class="mode === 'study' ? 'bg-indigo-600 text-white' : 'text-zinc-400 hover:text-zinc-200'"
              @click="mode = 'study'"
            >
              <BookOpen class="mr-1 inline h-3.5 w-3.5" />
              {{ t('vocab.studyMode') }}
            </button>
            <button
              class="rounded-lg px-3 py-1 font-medium transition"
              :class="mode === 'browse' ? 'bg-indigo-600 text-white' : 'text-zinc-400 hover:text-zinc-200'"
              @click="mode = 'browse'"
            >
              {{ t('vocab.browseMode') }} ({{ browseTotal }})
            </button>
          </div>
          <button
            v-if="lastLogId"
            class="inline-flex items-center gap-1 rounded-xl border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-zinc-300 hover:bg-zinc-800"
            @click="undoLast"
          >
            <RotateCcw class="h-3.5 w-3.5" />
            {{ t('vocab.undo') }}
          </button>
          <button
            class="inline-flex items-center gap-1 rounded-xl bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500"
            @click="openAddCard"
          >
            <Plus class="h-3.5 w-3.5" />
            {{ t('vocab.addCard') }}
          </button>
        </div>
      </div>

      <!-- STUDY MODE -->
      <div v-if="mode === 'study'" class="flex min-h-[380px] flex-col items-center justify-center rounded-2xl border border-zinc-800 bg-zinc-900/70 p-6">
        <div v-if="!currentCard" class="text-center text-sm text-zinc-400">
          {{ t('vocab.queueEmpty') }}
        </div>
        <div v-else class="w-full max-w-2xl space-y-5">
          <div class="flex items-center justify-between text-[11px] text-zinc-400">
            <span class="rounded-full border px-2 py-0.5 capitalize" :class="stateBadgeClass(currentCard.state)">
              {{ currentCard.state }}
            </span>
            <span>{{ currentCard.source_lang }} → {{ currentCard.target_lang }}</span>
          </div>

          <div class="rounded-2xl border border-zinc-700/80 bg-zinc-950 p-6 text-center shadow-inner">
            <div class="text-2xl font-bold tracking-tight text-zinc-100">
              <span v-if="showInlineArticle(currentCard)" class="mr-2 text-xl font-semibold text-indigo-400">{{ currentCard.article }}</span>{{ currentCard.word }}
            </div>
            <div v-if="currentCard.context && !revealed" class="mt-3 text-xs italic text-zinc-400">
              “{{ currentCard.context }}”
            </div>

            <template v-if="revealed">
              <div class="my-5 border-t border-zinc-800"></div>
              <div class="text-xl font-bold text-zinc-100">{{ currentCard.translation }}</div>

              <div
                v-if="currentCard.lemma || currentCard.plural || currentCard.grammar_note || currentCard.explanation || currentCard.context || currentCard.examples?.length"
                class="mt-4 space-y-2 rounded-2xl border border-zinc-700/80 bg-zinc-900/50 px-4 py-3.5 text-left text-xs"
              >
                <div v-if="currentCard.lemma || currentCard.plural" class="text-zinc-200">
                  <span v-if="currentCard.lemma" class="font-bold text-zinc-100">{{ currentCard.lemma }}</span>
                  <span v-if="currentCard.lemma && currentCard.plural" class="mx-1.5 text-zinc-500">·</span>
                  <span v-if="currentCard.plural" class="text-zinc-300">мн.: {{ currentCard.plural }}</span>
                </div>
                <div v-if="currentCard.grammar_note" class="whitespace-pre-line leading-relaxed text-zinc-400">
                  {{ currentCard.grammar_note }}
                </div>
                <div v-if="currentCard.explanation" class="leading-relaxed text-zinc-200">
                  <span class="mr-1.5 font-semibold text-sky-400">Розбір слова:</span>{{ currentCard.explanation }}
                </div>
                <div v-if="currentCard.context" class="italic text-zinc-400">
                  “{{ currentCard.context }}”
                </div>
                <ul v-if="currentCard.examples?.length" class="space-y-1 pt-1 text-zinc-400">
                  <li v-for="(ex, idx) in currentCard.examples.slice(0, 3)" :key="idx" class="rounded-lg bg-zinc-950/70 px-2.5 py-1.5">
                    {{ exampleText(ex) }}
                  </li>
                </ul>
              </div>
            </template>
          </div>

          <div v-if="!revealed" class="flex justify-center">
            <button
              class="rounded-xl bg-indigo-600 px-8 py-2.5 text-sm font-semibold text-white hover:bg-indigo-500"
              @click="revealed = true"
            >
              {{ t('vocab.showAnswer') }}
            </button>
          </div>
          <div v-else class="space-y-3">
            <div class="flex flex-col items-center gap-1.5">
              <button
                :disabled="analyzing || busy"
                class="inline-flex items-center gap-1.5 rounded-xl border border-zinc-600 bg-zinc-900 px-4 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-800 disabled:opacity-50"
                @click="analyzeCurrentCard"
              >
                <Sparkles class="h-3.5 w-3.5 text-indigo-400" :class="analyzing ? 'animate-pulse' : ''" />
                {{ analyzing ? t('vocab.analyzing') : t('vocab.analyzeWord') }}
              </button>
              <span v-if="analyzeError" class="text-[11px] text-rose-400">{{ analyzeError }}</span>
            </div>
            <div class="grid grid-cols-2 gap-2 sm:grid-cols-4">
              <button
                :disabled="busy"
                class="rounded-xl border border-rose-700/60 bg-rose-950/60 py-2.5 text-xs font-semibold text-rose-200 hover:bg-rose-900/70 disabled:opacity-50"
                @click="submitGrade('again')"
              >
                {{ t('vocab.again') }}
              </button>
              <button
                :disabled="busy"
                class="rounded-xl border border-amber-700/60 bg-amber-950/60 py-2.5 text-xs font-semibold text-amber-200 hover:bg-amber-900/70 disabled:opacity-50"
                @click="submitGrade('hard')"
              >
                {{ t('vocab.hard') }}
              </button>
              <button
                :disabled="busy"
                class="rounded-xl border border-emerald-700/60 bg-emerald-950/60 py-2.5 text-xs font-semibold text-emerald-200 hover:bg-emerald-900/70 disabled:opacity-50"
                @click="submitGrade('good')"
              >
                {{ t('vocab.good') }}
              </button>
              <button
                :disabled="busy"
                class="rounded-xl border border-sky-700/60 bg-sky-950/60 py-2.5 text-xs font-semibold text-sky-200 hover:bg-sky-900/70 disabled:opacity-50"
                @click="submitGrade('easy')"
              >
                {{ t('vocab.easy') }}
              </button>
            </div>
          </div>
        </div>
      </div>

      <!-- BROWSE MODE -->
      <div v-else class="space-y-3 rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4">
        <div class="flex flex-wrap items-center gap-2 text-xs">
          <div class="relative w-full min-w-0 flex-1 sm:w-auto sm:min-w-[220px]">
            <Search class="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-zinc-500" />
            <input
              v-model="browseQuery"
              :placeholder="t('vocab.searchPlaceholder')"
              class="w-full rounded-xl border border-zinc-700 bg-zinc-950 py-1.5 pl-8 pr-3 text-zinc-100"
              @keyup.enter="browseOffset = 0; loadBrowse()"
            />
          </div>
          <select
            v-model="browseState"
            class="rounded-xl border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-200"
            @change="browseOffset = 0; loadBrowse()"
          >
            <option value="">{{ t('vocab.allStates') }}</option>
            <option value="new">{{ t('vocab.stateNew') }}</option>
            <option value="learning">{{ t('vocab.stateLearning') }}</option>
            <option value="review">{{ t('vocab.stateReview') }}</option>
            <option value="relearning">{{ t('vocab.stateRelearning') }}</option>
          </select>
          <label class="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-300">
            <input v-model="browseDueOnly" type="checkbox" @change="browseOffset = 0; loadBrowse()" />
            {{ t('vocab.dueOnly') }}
          </label>
          <button
            class="rounded-xl bg-zinc-800 px-3 py-1.5 text-zinc-200 hover:bg-zinc-700"
            @click="browseOffset = 0; loadBrowse()"
          >
            <Search class="h-3.5 w-3.5" />
          </button>
        </div>

        <div class="overflow-x-auto">
          <table class="w-full text-left text-xs">
            <thead class="border-b border-zinc-800 text-[11px] uppercase text-zinc-500">
              <tr>
                <th class="py-2 pr-3">{{ t('vocab.word') }}</th>
                <th class="py-2 pr-3">{{ t('vocab.translation') }}</th>
                <th class="py-2 pr-3">State</th>
                <th class="py-2 text-right">Actions</th>
              </tr>
            </thead>
            <tbody class="divide-y divide-zinc-800/60">
              <tr v-for="c in browseItems" :key="c.id" class="hover:bg-zinc-800/30">
                <td class="py-2 pr-3">
                  <span v-if="showInlineArticle(c)" class="mr-1.5 text-[12px] font-semibold text-indigo-400">{{ c.article }}</span>
                  <span class="font-medium text-zinc-100">{{ c.word }}</span>
                  <div v-if="c.grammar_note" class="text-[11px] text-zinc-500">{{ c.grammar_note }}</div>
                </td>
                <td class="py-2 pr-3 text-emerald-300/90">
                  {{ c.translation }}
                  <div v-if="c.explanation" class="line-clamp-1 text-[11px] text-zinc-500">{{ c.explanation }}</div>
                </td>
                <td class="py-2 pr-3">
                  <span class="rounded-full border px-2 py-0.5 text-[10px] capitalize" :class="stateBadgeClass(c.state)">
                    {{ c.state }}
                  </span>
                </td>
                <td class="py-2 text-right">
                  <button class="rounded p-1 text-zinc-400 hover:bg-zinc-700 hover:text-zinc-100" @click="openEditCard(c)">
                    <Edit3 class="h-3.5 w-3.5" />
                  </button>
                  <button class="ml-1 rounded p-1 text-zinc-400 hover:bg-red-950/60 hover:text-red-300" @click="removeCard(c)">
                    <Trash2 class="h-3.5 w-3.5" />
                  </button>
                </td>
              </tr>
            </tbody>
          </table>
        </div>

        <div class="flex items-center justify-between pt-2 text-[11px] text-zinc-400">
          <span>{{ browseTotal === 0 ? 0 : browseOffset + 1 }}–{{ Math.min(browseOffset + browseLimit, browseTotal) }} / {{ browseTotal }}</span>
          <div class="flex gap-2">
            <button
              :disabled="browseOffset === 0"
              class="rounded-lg border border-zinc-700 px-2.5 py-1 hover:bg-zinc-800 disabled:opacity-40"
              @click="browseOffset = Math.max(0, browseOffset - browseLimit); loadBrowse()"
            >
              {{ t('vocab.prev') }}
            </button>
            <button
              :disabled="browseOffset + browseLimit >= browseTotal"
              class="rounded-lg border border-zinc-700 px-2.5 py-1 hover:bg-zinc-800 disabled:opacity-40"
              @click="browseOffset += browseLimit; loadBrowse()"
            >
              {{ t('vocab.next') }}
            </button>
          </div>
        </div>
      </div>
    </section>

    <!-- Add/Edit Card Modal -->
    <div v-if="showCardModal" class="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
      <div class="w-full max-w-lg rounded-2xl border border-zinc-700 bg-zinc-900 p-5 shadow-2xl">
        <div class="mb-4 flex items-center justify-between">
          <h3 class="text-sm font-semibold text-zinc-100">{{ editingCard ? t('vocab.edit') : t('vocab.addCard') }}</h3>
          <button class="rounded p-1 text-zinc-400 hover:bg-zinc-800" @click="showCardModal = false">
            <X class="h-4 w-4" />
          </button>
        </div>
        <div class="space-y-3 text-xs">
          <div>
            <label class="mb-1 block text-zinc-400">{{ t('vocab.word') }}</label>
            <input v-model="cardForm.word" class="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100" />
          </div>
          <div>
            <label class="mb-1 block text-zinc-400">{{ t('vocab.translation') }}</label>
            <input v-model="cardForm.translation" class="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100" />
          </div>
          <div class="grid grid-cols-2 gap-2">
            <div>
              <label class="mb-1 block text-zinc-400">{{ t('vocab.article') }}</label>
              <input v-model="cardForm.article" class="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100" />
            </div>
            <div>
              <label class="mb-1 block text-zinc-400">{{ t('vocab.plural') }}</label>
              <input v-model="cardForm.plural" class="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100" />
            </div>
          </div>
          <div>
            <label class="mb-1 block text-zinc-400">{{ t('vocab.grammarNote') }}</label>
            <input v-model="cardForm.grammar_note" class="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100" />
          </div>
          <div>
            <label class="mb-1 block text-zinc-400">{{ t('vocab.explanation') }}</label>
            <textarea v-model="cardForm.explanation" rows="2" class="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100" />
          </div>
          <div>
            <label class="mb-1 block text-zinc-400">{{ t('vocab.context') }}</label>
            <textarea v-model="cardForm.context" rows="2" class="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100" />
          </div>
        </div>
        <div class="mt-5 flex justify-end gap-2 text-xs">
          <button class="rounded-xl border border-zinc-700 px-3 py-1.5 text-zinc-300 hover:bg-zinc-800" @click="showCardModal = false">
            {{ t('vocab.cancel') }}
          </button>
          <button
            :disabled="busy"
            class="inline-flex items-center gap-1 rounded-xl bg-indigo-600 px-4 py-1.5 font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
            @click="saveCard"
          >
            <Check class="h-3.5 w-3.5" />
            {{ t('vocab.save') }}
          </button>
        </div>
      </div>
    </div>
  </div>
</template>
