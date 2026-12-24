import { useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { api } from './api'
import type { ChatSource, DatabasePart, DatabaseQuery, MemoryShown, PlotData, Step, StepDetail, User } from './api'
import { Chart } from './Chart'
import { DebugView } from './DebugPanel'
import { DocumentsPanel } from './Documents'
import { RateConversation, Thumbs } from './Feedback'
import { History } from './History'
import './App.css'

type Theme = 'dark' | 'light'

function ThemeToggle() {
  const [theme, setTheme] = useState<Theme>(() =>
    document.documentElement.dataset.theme === 'light' ? 'light' : 'dark')

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try { localStorage.setItem('theme', theme) } catch { /* ignore */ }
  }, [theme])

  const next: Theme = theme === 'dark' ? 'light' : 'dark'
  return (
    <button type="button" className="theme-toggle" onClick={() => setTheme(next)}
      aria-label={`Switch to ${next} mode`} title={`Switch to ${next} mode`}>
      {theme === 'dark' ? (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
          <circle cx="12" cy="12" r="4" />
          <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
        </svg>
      ) : (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z" />
        </svg>
      )}
    </button>
  )
}

/** The username: pressing it opens a menu with "Log out". */
function UserMenu({ username, onLogout }: { username: string; onLogout: () => void }) {
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)

  // A click elsewhere or Escape closes it.
  useEffect(() => {
    if (!open) return
    const onClick = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node)) setOpen(false) }
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    document.addEventListener('mousedown', onClick)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onClick)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  return (
    <div className="user-menu" ref={ref}>
      <button type="button" className="header-btn secondary" aria-expanded={open} onClick={() => setOpen(!open)}>
        {username}
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"
          strokeLinejoin="round" aria-hidden="true">
          <path d="M6 9l6 6 6-6" />
        </svg>
      </button>
      {open && (
        <div className="user-menu-list">
          <button type="button" onClick={() => { setOpen(false); onLogout() }}>Log out</button>
        </div>
      )}
    </div>
  )
}

/** Always at the far left: the three-bar button opens and closes the side panel. */
function SideStrip({ open, onToggle }: { open: boolean; onToggle: () => void }) {
  return (
    <div className="side-strip">
      <button type="button" className="strip-btn" onClick={onToggle} aria-label="Side panel"
        aria-expanded={open} title={open ? 'Close side panel' : 'Open side panel'}>
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
          <path d="M4 6h16M4 12h16M4 18h16" />
        </svg>
      </button>
    </div>
  )
}

export default function App() {
  const [user, setUser] = useState<User | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    api.me().then(setUser).catch(() => setUser(null)).finally(() => setLoading(false))
  }, [])

  if (loading) return <div className="center muted">Loading…</div>
  return user ? (
    <Chat user={user} onLogout={() => api.logout().finally(() => setUser(null))} />
  ) : (
    <Login onLogin={setUser} />
  )
}

function Login({ onLogin }: { onLogin: (u: User) => void }) {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function submit(e: FormEvent) {
    e.preventDefault()
    setBusy(true)
    setError('')
    try {
      onLogin(await api.login(username, password))
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="center">
      <div className="toggle-corner"><ThemeToggle /></div>
      <form className="card login" onSubmit={submit}>
        <h1>Musa3id</h1>
        <p className="muted">Sign in to continue</p>
        <input placeholder="Username" value={username} autoFocus autoComplete="username"
          onChange={(e) => setUsername(e.target.value)} />
        <input placeholder="Password" type="password" value={password} autoComplete="current-password"
          onChange={(e) => setPassword(e.target.value)} />
        {error && <div className="error">{error}</div>}
        <button disabled={busy || !username || !password}>
          {busy ? 'Signing in…' : 'Sign in'}
        </button>
      </form>
    </div>
  )
}

type Message = {
  from: 'user' | 'bot'
  text: string
  sources?: ChatSource[]
  database?: DatabasePart[]
  plots?: PlotData[] // charts of an orders answer, only while the page is open
  steps?: Step[] // so far, while the answer is being made
  details?: StepDetail[] // ended steps with what they did and their prompts: for the debug panel
  memory?: MemoryShown // what was recalled for the question: for the debug panel
  turn?: number // once the answer is saved
}

/** What each step is called, and how full the bar is once it starts (a step count, not time). */
const STAGES: Record<string, { label: string; percent: number }> = {
  recall: { label: 'Remembering our conversations', percent: 3 },
  compact: { label: 'Compacting the conversation', percent: 5 },
  understand: { label: 'Understanding the question', percent: 8 },
  remember: { label: 'Looking in our conversations', percent: 60 },
  search_documents: { label: 'Searching the documents', percent: 20 },
  reuse_sources: { label: 'Opening the sections of a similar question', percent: 38 },
  verify_sources: { label: 'Checking the sources', percent: 38 },
  rewrite_question: { label: 'Asking the question in other words', percent: 50 },
  waiting: { label: 'Waiting for another question to finish', percent: 12 },
  explore: { label: 'Checking the orders database', percent: 20 },
  write_query: { label: 'Creating the query', percent: 38 },
  run_query: { label: 'Running the query', percent: 56 },
  fix_query: { label: 'Fixing the query', percent: 56 },
  write_answer: { label: 'Writing the answer', percent: 72 },
  check_answer: { label: 'Checking the answer', percent: 88 },
  fix_answer: { label: 'Correcting the answer', percent: 88 },
  combine: { label: 'Putting the answers together', percent: 95 },
}

/** The bar and the step being worked on: one line, for everyone. */
function Progress({ steps: all }: { steps: Step[] }) {
  const steps = all.filter((s) => s.stage in STAGES)
  // Every part of the question gets an equal share. Never backwards, even when the agent has to
  // try again.
  const percent = Math.round(Math.max(0, ...steps.map(
    (s) => (100 * (s.part - 1) + STAGES[s.stage].percent) / s.parts)))
  const now = steps.at(-1)
  return (
    <div className="progress-steps">
      <div className="bar" role="progressbar" aria-label="Answer progress" aria-valuenow={percent}
        aria-valuemin={0} aria-valuemax={100}>
        <div style={{ width: `${percent}%` }} />
      </div>
      <div className="now" aria-live="polite">
        {now ? `${now.parts > 1 ? `${now.part} of ${now.parts}: ` : ''}${STAGES[now.stage].label}` : 'Starting'}
      </div>
    </div>
  )
}

function Sources({ sources }: { sources: ChatSource[] }) {
  return (
    <div className="sources">
      {sources.map((s) => (
        <details key={s.number}>
          <summary>
            [{s.number}] {[s.title, s.section.replaceAll(' > ', ' › ')].filter(Boolean).join(' › ')}
            {s.pages.length > 0 && `, p. ${s.pages.join(', ')}`}
          </summary>
          <div className="passage">{s.text}</div>
        </details>
      ))}
    </div>
  )
}

const VERDICTS: Record<DatabasePart['verdict'], string> = {
  approved: 'approved by the validator',
  rejected: 'rejected by the validator',
  no_verdict: 'not confirmed by the validator',
}

function QueryResult({ query }: { query: DatabaseQuery }) {
  if (query.error) return <div className="query-error">Failed: {query.error}</div>
  if (!query.rows.length) return <div className="query-note">No rows</div>
  const hidden = query.row_count - query.rows.length
  return (
    <>
      <div className="query-result">
        <table>
          <thead><tr>{query.columns.map((c, i) => <th key={i}>{c}</th>)}</tr></thead>
          <tbody>
            {query.rows.map((row, i) => (
              <tr key={i}>{row.map((v, j) => <td key={j}>{v === null ? '–' : String(v)}</td>)}</tr>
            ))}
          </tbody>
        </table>
      </div>
      {(hidden > 0 || query.truncated) && (
        <div className="query-note">
          First {query.rows.length} of {query.truncated ? `more than ${query.row_count}` : query.row_count} rows
        </div>
      )}
    </>
  )
}

/** Every query behind an orders answer, with its result, and what the validator said. */
function DatabaseReport({ parts }: { parts: DatabasePart[] }) {
  const total = parts.reduce((n, p) => n + p.queries.length, 0)
  return (
    <div className="sources">
      <details>
        <summary>{total} SQL {total === 1 ? 'query' : 'queries'} and checks</summary>
        {parts.map((p, i) => (
          <section key={i} className="database-part">
            {parts.length > 1 && <strong>{p.question}</strong>}
            <div className="query-note">
              Tables: {p.tables.join(', ') || 'none'} · {p.status}
              {p.answered_by === 'validator' && ', finished by the validator'} · {VERDICTS[p.verdict]}
              {p.feedback && `: ${p.feedback}`}
            </div>
            {p.queries.map((q, j) => (
              <details key={j}>
                <summary>{j + 1}. {q.purpose || 'Query'}{q.error && ' (failed)'}</summary>
                <div className="passage sql">{q.sql}</div>
                <QueryResult query={q} />
              </details>
            ))}
          </section>
        ))}
      </details>
    </div>
  )
}

function Chat({ user, onLogout }: { user: User; onLogout: () => void }) {
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [showDocs, setShowDocs] = useState(false)
  const [view, setView] = useState<'debug' | 'history'>('debug') // what the side panel shows
  // The answer shown in the side panel's debug view. null: panel closed, -1: opened before the first question.
  const [debugFor, setDebugFor] = useState<number | null>(null)
  const [conversationId, setConversationId] = useState<string | null>(null) // null: not started
  const [ending, setEnding] = useState<'new' | 'logout' | null>(null) // the rating is asked first
  const turns = messages.filter((m) => m.from === 'user').length
  const endRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'auto' })
  }, [messages, busy])

  // Closing or reloading the page ends the conversation too.
  useEffect(() => {
    if (!conversationId) return
    const onHide = () => api.conversations.endOnClose(conversationId)
    window.addEventListener('pagehide', onHide)
    return () => window.removeEventListener('pagehide', onHide)
  }, [conversationId])

  /** It stays stored, but can't be continued. If that fails, the user can still go on. */
  async function endConversation() {
    if (conversationId) await api.conversations.end(conversationId).catch(() => undefined)
  }

  function startNew() {
    void endConversation()
    setMessages([])
    setConversationId(null)
    setDebugFor(null)
  }

  function finish(next: 'new' | 'logout') {
    setEnding(null)
    if (next === 'new') startNew()
    else void endConversation().then(onLogout)
  }

  /** Asks for a rating first, if there is something to rate. */
  function leave(next: 'new' | 'logout') {
    if (conversationId) setEnding(next)
    else finish(next)
  }

  async function send(e: FormEvent) {
    e.preventDefault()
    const text = input.trim()
    if (!text || busy) return // one question at a time, or answers would mix
    setInput('')
    setMessages((m) => [...m, { from: 'user', text }, { from: 'bot', text: '' }])
    // An open debug panel follows the newest answer.
    if (debugFor !== null) setDebugFor(messages.length + 1)
    setBusy(true)
    const updateAnswer = (change: (answer: Message) => Message) =>
      setMessages((m) => [...m.slice(0, -1), change(m[m.length - 1])])
    let turn: number | undefined
    try {
      const { reply, sources, database, plots } = await api.chat(
        text,
        conversationId,
        (step) => updateAnswer((a) => {
          const last = a.steps?.at(-1)
          if (last?.stage === step.stage && last.part === step.part) return a
          // A new step after some text means that text is being replaced.
          return { ...a, text: '', steps: [...(a.steps ?? []), step] }
        }),
        (memory) => updateAnswer((a) => ({ ...a, memory })),
        (detail) => updateAnswer((a) => ({ ...a, details: [...(a.details ?? []), detail] })),
        (piece) => updateAnswer((a) => ({ ...a, text: a.text + piece })),
        (saved) => {
          setConversationId(saved.conversation_id)
          turn = saved.turn ?? undefined
        },
      )
      updateAnswer((a) => ({ from: 'bot', text: reply, sources, database, plots, turn, details: a.details, memory: a.memory }))
    } catch (err) {
      updateAnswer((a) => ({
        from: 'bot', text: `Error: ${(err as Error).message}`, details: a.details, memory: a.memory }))
    } finally {
      setBusy(false)
    }
  }

  const debugged = debugFor !== null ? messages[debugFor] : undefined
  const debugShown = view === 'debug' ? debugFor : null
  return (
    <div className="chat-row">
      <SideStrip open={debugFor !== null}
        onToggle={() => setDebugFor(debugFor === null ? messages.length - 1 : null)} />
      {debugFor !== null && (
        <aside className="debug-panel" aria-label="Side panel">
          <div className="panel-head">
            <button type="button" aria-pressed={view === 'debug'} onClick={() => setView('debug')}>Debug</button>
            <button type="button" aria-pressed={view === 'history'} onClick={() => setView('history')}>
              Conversation History
            </button>
          </div>
          {view === 'history' ? <History current={conversationId} /> : (
            <DebugView question={messages[debugFor - 1]?.text} steps={debugged?.details ?? []}
              memory={debugged?.memory} answered={!!debugged?.text} />
          )}
        </aside>
      )}
      <div className="chat">
        <header>
          <strong>Musa3id</strong>
          <div className="header-right">
            {/* Not while an answer is being made: it belongs to this conversation. */}
            <button type="button" className="header-btn secondary" disabled={busy || turns === 0}
              onClick={() => leave('new')}>
              New conversation
            </button>
            {user.role === 'admin' && (
              <button type="button" className="header-btn" onClick={() => setShowDocs(true)}>
                Documents
              </button>
            )}
            <UserMenu username={user.username} onLogout={() => leave('logout')} />
            <ThemeToggle />
          </div>
        </header>
        <main>
          {messages.length === 0 && <div className="center muted">Ask a question to start.</div>}
          {messages.map((m, i) => (
            <div key={i} className={`bubble ${m.from}`}>
              {m.text ? <div className="bubble-text">{m.text}</div> : <Progress steps={m.steps ?? []} />}
              {(!!m.details?.length || !!m.memory) && (
                <button type="button" className={`link debug-toggle${debugShown === i ? ' active' : ''}`}
                  onClick={() => { setView('debug'); setDebugFor(debugShown === i ? null : i) }}>
                  {debugShown === i ? 'Hide debug' : 'Debug'}
                </button>
              )}
              {m.plots?.map((p, k) => <Chart key={k} plot={p} />)}
              {!!m.sources?.length && <Sources sources={m.sources} />}
              {!!m.database?.length && <DatabaseReport parts={m.database} />}
              {conversationId && m.turn && <Thumbs conversationId={conversationId} turn={m.turn} />}
            </div>
          ))}
          <div ref={endRef} />
        </main>
        <form className="composer" onSubmit={send}>
          <input placeholder="Type a message…" value={input} autoFocus
            onChange={(e) => setInput(e.target.value)} />
          <button disabled={busy || !input.trim()}>Send</button>
        </form>
        {ending && conversationId && (
          <RateConversation conversationId={conversationId} onDone={() => finish(ending)} onCancel={() => setEnding(null)} />
        )}
        {showDocs && <DocumentsPanel onClose={() => setShowDocs(false)} />}
      </div>
    </div>
  )
}
