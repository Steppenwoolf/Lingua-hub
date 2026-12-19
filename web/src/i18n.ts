import { createI18n } from 'vue-i18n'
import en from './locales/en.json'
import uk from './locales/uk.json'

const STORAGE_KEY = 'lingua_hub_locale'

function loadInitialLocale(): 'en' | 'uk' {
  try {
    const saved = localStorage.getItem(STORAGE_KEY)
    if (saved === 'uk' || saved === 'en') return saved
  } catch {
    // ignore storage errors
  }
  return 'en'
}

export const i18n = createI18n({
  legacy: false,
  locale: loadInitialLocale(),
  fallbackLocale: 'en',
  messages: { en, uk },
})

export function setLocale(next: 'en' | 'uk'): void {
  i18n.global.locale.value = next
  try {
    localStorage.setItem(STORAGE_KEY, next)
  } catch {
    // ignore
  }
}
