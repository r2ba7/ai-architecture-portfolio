export type User = {
  username: string
  role: 'admin' | 'employee' | 'customer'
  customer_id: string | null
}

export type ChatSource = {
  number: number // as cited in the reply, e.g. [1]
  title: string
  section: string
  pages: number[]
  text: string // the passage the answer is based on
}

export type Audience = 'staff' | 'all'

export type DocumentStatus = 'pending' | 'processing' | 'done' | 'failed' | 'superseded' | 'deleted'

export type DocumentInfo = {
  document_id: string
  file_name: string
  title: string
  description: string
  audience: Audience
  version: number // latest version, whatever its status
  live_version: number | null // version currently searchable
  status: DocumentStatus // status of the latest version
  stage: string | null // job stage of the latest version, e.g. "embedding 8/23"
  progress: number // 0-100
  error: string | null
  chunk_count: number | null
  page_count: number
  version_info: string | null
  uploaded_by: string
  uploaded_at: string
  updated_at: string
  deleted: boolean
}

export type DocumentPreview = {
  status: 'ready' | 'unchanged'
  message: string
  upload_id: string | null
  document_id: string
  file_name: string
  title: string
  description: string | null
  audience: Audience
  outline: { level: number; title: string; page: number | null }[]
  page_count: number
  heading_source: string | null
  version_info: string[]
  current_version: number | null
  next_version: number
  llm_provider: string | null
  forced: boolean // re-ingesting a file identical to the live version
}

export type UploadProgress = {
  upload_id: string
  step: number
  total_steps: number
  stage: string
  finished: boolean
}

export type IngestionHealth = {
  status: 'ok' | 'unhealthy'
  dependencies: Record<string, { ok: boolean; detail: string }>
}

/** FastAPI errors carry `detail` as a string, or as {message} for the health gate. */
function errorMessage(detail: unknown, status: number): string {
  if (typeof detail === 'string') return detail
  if (detail && typeof detail === 'object' && 'message' in detail) return String(detail.message)
  if (Array.isArray(detail)) return detail.map((d) => d?.msg ?? String(d)).join('; ')
  return `Request failed (${status})`
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  // FormData sets its own multipart Content-Type (with the boundary).
  const isForm = init?.body instanceof FormData
  const res = await fetch(path, {
    credentials: 'same-origin',
    headers: isForm ? undefined : { 'Content-Type': 'application/json' },
    ...init,
  })
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw new Error(errorMessage(body.detail, res.status))
  }
  return res.status === 204 ? (undefined as T) : res.json()
}

/**
 * POST a form with XMLHttpRequest, because fetch can't report upload progress.
 * onProgress gets the uploaded fraction (0-1); onUploaded fires when the file is sent
 * and the server starts working on it.
 */
function postFormWithProgress<T>(
  path: string,
  form: FormData,
  onProgress: (fraction: number) => void,
  onUploaded: () => void,
): Promise<T> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', path)
    xhr.withCredentials = true
    xhr.responseType = 'json'
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total) }
    xhr.upload.onload = () => { onProgress(1); onUploaded() }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.response as T)
      else reject(new Error(errorMessage(xhr.response?.detail, xhr.status)))
    }
    xhr.onerror = () => reject(new Error('Network error during upload'))
    xhr.send(form)
  })
}

export type ChatReply = { reply: string; sources: ChatSource[] }

type ChatEvent =
  | { type: 'text'; text: string }
  | ({ type: 'done' } & ChatReply)
  | { type: 'error'; detail: string }

/** Ask a question. onText gets each piece of the answer; the returned reply is the final one. */
async function streamChat(message: string, onText: (piece: string) => void): Promise<ChatReply> {
  const res = await fetch('/api/chat', {
    method: 'POST',
    credentials: 'same-origin',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message }),
  })
  if (!res.ok || !res.body) {
    const body = await res.json().catch(() => ({}))
    throw new Error(errorMessage(body.detail, res.status))
  }
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  for (;;) {
    const { done, value } = await reader.read()
    if (done) throw new Error('The answer was cut off, please try again')
    buffer += value
    const lines = buffer.split('\n')
    buffer = lines.pop() ?? '' // the last line may not be complete yet
    for (const line of lines) {
      const event = JSON.parse(line) as ChatEvent
      if (event.type === 'text') onText(event.text)
      else if (event.type === 'done') return { reply: event.reply, sources: event.sources }
      else throw new Error(event.detail)
    }
  }
}

export const api = {
  me: () => request<User>('/api/auth/me'),
  login: (username: string, password: string) =>
    request<User>('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    }),
  logout: () => request<void>('/api/auth/logout', { method: 'POST' }),
  chat: streamChat,

  // Admin only: document management (forwarded to the Ingestion Service)
  documents: {
    list: () => request<DocumentInfo[]>('/api/admin/documents'),
    health: () => request<IngestionHealth>('/api/admin/documents/health'),
    /** Step 1. uploadId is chosen here so the steps can be polled while the server works. */
    preview: (
      file: File,
      audience: Audience,
      uploadId: string,
      force: boolean,
      onProgress: (fraction: number) => void,
      onUploaded: () => void,
    ) => {
      const form = new FormData()
      form.append('file', file)
      form.append('audience', audience)
      form.append('upload_id', uploadId)
      form.append('force', String(force))
      return postFormWithProgress<DocumentPreview>(
        '/api/admin/documents/preview', form, onProgress, onUploaded)
    },
    uploadProgress: (uploadId: string) =>
      request<UploadProgress>(`/api/admin/documents/uploads/${uploadId}/progress`),
    ingest: (uploadId: string, description: string) =>
      request<{ document_id: string; version: number; status: string; message: string }>(
        '/api/admin/documents/ingest',
        { method: 'POST', body: JSON.stringify({ upload_id: uploadId, description }) },
      ),
    remove: (documentId: string) =>
      request<DocumentInfo>(`/api/admin/documents/${encodeURIComponent(documentId)}`, { method: 'DELETE' }),
  },
}
