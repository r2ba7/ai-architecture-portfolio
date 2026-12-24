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

export type DatabaseQuery = {
  purpose: string
  sql: string
  error: string | null // why it failed
  columns: string[]
  rows: (string | number | boolean | null)[][] // the first ones
  row_count: number
  truncated: boolean // there are more rows than row_count
}

/** How one part of a question was answered from the sales database. */
export type DatabasePart = {
  question: string
  tables: string[]
  status: 'answered' | 'refused' | 'unanswerable' | 'failed'
  answer: string
  queries: DatabaseQuery[]
  answered_by: 'agent' | 'validator'
  verdict: 'approved' | 'rejected' | 'no_verdict'
  feedback: string | null
}

export type Rating = 'good' | 'bad'

export type Feedback = 'up' | 'down'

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

/** A chart of one query result, decided by the SQL agent's code. rows: [x, y1, y2, ...] per point. */
export type PlotData = {
  kind: 'line' | 'bar'
  title: string
  x: string // column name
  y: string[] // column names, one series each
  rows: (string | number | null)[][]
}

export type ChatReply = {
  reply: string
  sources: ChatSource[]
  database: DatabasePart[] // staff only: the queries and checks behind an orders answer
  plots: PlotData[] // for every role; shown with the fresh answer only, never saved
}

/** What is being done, and for which part of the question. */
export type Step = { stage: string; part: number; parts: number }

/** The numbers of one LLM call. null: the provider doesn't report it. */
export type LLMInfo = {
  prompt_id: string
  prompt_fingerprint: string
  prompt_version?: number | null // null: MLflow doesn't know it (yet)
  provider: string
  model: string
  input_tokens: number
  memory_tokens: number | null
  cached_input_tokens: number | null
  output_tokens: number
  reasoning_tokens: number | null
  ttft_ms: number | null
  context_exceeded: boolean
}

/** One message of an LLM call, word for word. */
export type PromptMessage = {
  role: string // system, human, ai or tool
  content: string
  tool_calls?: { name: string; args: Record<string, unknown> }[]
  reasoning?: string
  name?: string // of the tool that answered
}

/** What an LLM call was sent, and its settings. Only in the stream: it is not saved. */
export type PromptLog = {
  messages: PromptMessage[]
  params: Record<string, unknown> // temperature, max_tokens, thinking, and more for some calls
}

/** A step that has ended, with what it did. For the debug panel. */
export type StepDetail = {
  kind: string
  name: string
  started_ms: number
  duration_ms: number
  error: string | null
  // Whole for the input agent and similar questions, else the start of it.
  input: Record<string, unknown> | string
  output: Record<string, unknown> | string
  llm: LLMInfo | null
  prompt: PromptLog | null // null: no LLM call, or one made in another service
}

export type MemoryTurn = {
  number: number | null
  message: string
  answer: string
  asked: { query: string; ask: string; asks_for?: string }[]
}

/** What was recalled for a message. For the debug panel. */
export type MemoryShown = {
  facts: string[] // what the user said about themselves, oldest first
  earlier: string // this conversation's compaction summary
  turns: MemoryTurn[] // every turn after it, oldest first
}

/** A conversation in the history. */
export type PastConversation = { conversation_id: string; title: string } // the start of the first message

export type PastTurn = { turn: number; message: string; answer: string }

/** Where an answer was saved. */
export type Saved = {
  conversation_id: string | null // what to continue with; null if a new one couldn't be saved
  turn: number | null // null if the answer wasn't saved
}

type ChatEvent =
  | { type: 'progress'; stage: string; part: number; parts: number }
  | ({ type: 'step' } & StepDetail)
  | ({ type: 'memory' } & MemoryShown)
  | { type: 'text'; text: string }
  | ({ type: 'done' } & Saved & ChatReply)
  | ({ type: 'error'; detail: string } & Saved)

/**
 * Ask a question, in a new conversation if conversationId is null. onProgress gets each step as
 * it starts, onMemory what was recalled and onStepDone each ended step (both for the debug panel),
 * onText each piece of the answer, onSaved where it was saved (also after a failed answer); the
 * returned reply is the final one.
 */
async function streamChat(
  message: string,
  conversationId: string | null,
  onProgress: (step: Step) => void,
  onMemory: (memory: MemoryShown) => void,
  onStepDone: (step: StepDetail) => void,
  onText: (piece: string) => void,
  onSaved: (saved: Saved) => void,
): Promise<ChatReply> {
  const res = await fetch('/api/chat', {
    method: 'POST',
    credentials: 'same-origin',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, conversation_id: conversationId }),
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
      if (event.type === 'progress') onProgress(event)
      else if (event.type === 'memory') onMemory(event)
      else if (event.type === 'step') onStepDone(event)
      else if (event.type === 'text') onText(event.text)
      else {
        onSaved(event)
        if (event.type === 'error') throw new Error(event.detail)
        return { reply: event.reply, sources: event.sources, database: event.database, plots: event.plots ?? [] }
      }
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

  conversations: {
    list: () => request<PastConversation[]>('/api/conversations'),
    read: (id: string) => request<PastTurn[]>(`/api/conversations/${id}`),
    /** It can't be continued afterwards. */
    end: (id: string) => request<void>(`/api/conversations/${id}/end`, { method: 'POST' }),
    /** For a page that is being closed: the browser still sends it. */
    endOnClose: (id: string) => { navigator.sendBeacon(`/api/conversations/${id}/end`) },
    rate: (id: string, rating: Rating) =>
      request<void>(`/api/conversations/${id}/rating`, { method: 'PUT', body: JSON.stringify({ rating }) }),
    giveFeedback: (id: string, turn: number, feedback: Feedback) =>
      request<void>(`/api/conversations/${id}/turns/${turn}/feedback`,
        { method: 'PUT', body: JSON.stringify({ feedback }) }),
  },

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
