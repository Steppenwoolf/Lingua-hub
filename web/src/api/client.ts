export async function apiFetch<T = any>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers || {})
  if (!headers.has('X-Requested-With')) {
    headers.set('X-Requested-With', 'fetch')
  }
  const signal = init.signal ?? (typeof AbortSignal !== 'undefined' && 'timeout' in AbortSignal ? AbortSignal.timeout(60_000) : undefined)
  const res = await fetch(path, {
    ...init,
    credentials: 'same-origin',
    headers,
    signal,
  })
  if (!res.ok) {
    if (res.status === 401 && !path.startsWith('/v1/auth/')) {
      window.dispatchEvent(new CustomEvent('lingua:unauthorized', { detail: { path } }))
    }
    let msg = `HTTP ${res.status}`
    try {
      const data = await res.json()
      if (data?.detail) msg = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)
    } catch {
      const txt = await res.text().catch(() => '')
      if (txt) msg = txt.slice(0, 200)
    }
    throw new Error(msg)
  }
  const ctype = res.headers.get('content-type') || ''
  if (ctype.includes('application/json')) {
    return (await res.json()) as T
  }
  return (await res.text()) as unknown as T
}

export function apiJson<T = any>(path: string, method: string, body?: unknown): Promise<T> {
  return apiFetch<T>(path, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  })
}

export async function loginWithToken(rawToken: string): Promise<{ ok: boolean; scopes: string[] }> {
  return apiJson<{ ok: boolean; scopes: string[] }>('/v1/auth/session', 'POST', {
    api_key: rawToken.trim(),
  })
}

export async function logoutSession(): Promise<void> {
  await apiJson('/v1/auth/session', 'DELETE').catch(() => {})
}

export async function fetchAuthMe(): Promise<{ auth_mode: string; authenticated: boolean; scopes: string[] }> {
  return apiFetch('/v1/auth/me')
}
