import { useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { api } from './api'
import type { ChatSource, DatabasePart, DatabaseQuery, Rating, User } from './api'
import { ConversationsPanel, RatingPrompt } from './Conversations'
import { DocumentsPanel } from './Documents'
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
        <h1>Operations Assistant</h1>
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

const TURNS_BEFORE_RATING = 3

type Message = {
  from: 'user' | 'bot'
  text: string
  sources?: ChatSource[]
  database?: DatabasePart[]
  stages?: string[] // steps so far, while the answer is being made
}

/** What each step is called, and how full the bar is once it starts (a step count, not time). */
const STAGES: Record<string, { label: string; percent: number }> = {
  understand: { label: 'Understanding the question', percent: 8 },
  search_documents: { label: 'Searching the documents', percent: 20 },
  verify_sources: { label: 'Checking the sources', percent: 38 },
  rewrite_question: { label: 'Rewriting the question', percent: 50 },
  waiting: { label: 'Waiting for another question to finish', percent: 12 },
  explore: { label: 'Checking the orders database', percent: 20 },
  write_query: { label: 'Creating the query', percent: 38 },
  run_query: { label: 'Running the query', percent: 56 },
  fix_query: { label: 'Fixing the query', percent: 56 },
  write_answer: { label: 'Writing the answer', percent: 72 },
  check_answer: { label: 'Checking the answer', percent: 88 },
  fix_answer: { label: 'Correcting the answer', percent: 88 },
}

function Progress({ stages }: { stages: string[] }) {
  const steps = stages.filter((s) => s in STAGES)
  // Never backwards, even when the agent has to try again.
  const percent = Math.max(0, ...steps.map((s) => STAGES[s].percent))
  return (
    <div className="progress-steps">
      <div className="bar" role="progressbar" aria-label="Answer progress" aria-valuenow={percent}
        aria-valuemin={0} aria-valuemax={100}>
        <div style={{ width: `${percent}%` }} />
      </div>
      <ol aria-live="polite">
        {steps.map((s, i) => (
          <li key={i} className={i === steps.length - 1 ? 'active' : 'done'}>{STAGES[s].label}</li>
        ))}
      </ol>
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
  const [showHistory, setShowHistory] = useState(false)
  const [conversationId, setConversationId] = useState<string | null>(null) // null: not started
  const [rating, setRating] = useState<Rating | null>(null)
  const turns = messages.filter((m) => m.from === 'user').length
  const endRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'auto' })
  }, [messages, busy]) // the rating prompt appears when the answer is done

  function startNew() {
    setMessages([])
    setConversationId(null)
    setRating(null)
  }

  async function openConversation(id: string) {
    const c = await api.conversations.get(id)
    setMessages(c.history.flatMap((t): Message[] => [
      { from: 'user', text: t.message },
      t.failed
        ? { from: 'bot', text: `Error: ${t.reply}` }
        : { from: 'bot', text: t.reply, sources: t.sources, database: t.database },
    ]))
    setConversationId(id)
    setRating(c.rating)
    setShowHistory(false)
  }

  async function send(e: FormEvent) {
    e.preventDefault()
    const text = input.trim()
    if (!text || busy) return // one question at a time, or answers would mix
    setInput('')
    setMessages((m) => [...m, { from: 'user', text }, { from: 'bot', text: '' }])
    setBusy(true)
    const updateAnswer = (change: (answer: Message) => Message) =>
      setMessages((m) => [...m.slice(0, -1), change(m[m.length - 1])])
    try {
      const { reply, sources, database } = await api.chat(
        text,
        conversationId,
        (stage) => updateAnswer((a) =>
          a.stages?.at(-1) === stage ? a
            // A new step after some text means that text is being replaced.
            : { ...a, text: '', stages: [...(a.stages ?? []), stage] }),
        (piece) => updateAnswer((a) => ({ ...a, text: a.text + piece })),
        setConversationId,
      )
      updateAnswer(() => ({ from: 'bot', text: reply, sources, database }))
    } catch (err) {
      updateAnswer(() => ({ from: 'bot', text: `Error: ${(err as Error).message}` }))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="chat">
      <header>
        <strong>Operations Assistant</strong>
        <div className="header-right">
          {/* Not while an answer is being made: it belongs to this conversation. */}
          <button type="button" className="header-btn secondary" disabled={busy || turns === 0} onClick={startNew}>
            New conversation
          </button>
          <button type="button" className="header-btn secondary" disabled={busy} onClick={() => setShowHistory(true)}>
            History
          </button>
          {user.role === 'admin' && (
            <button type="button" className="header-btn" onClick={() => setShowDocs(true)}>
              Documents
            </button>
          )}
          <span className="muted">
            {user.username} · {user.role}
            <button className="link" onClick={onLogout}>Log out</button>
          </span>
          <ThemeToggle />
        </div>
      </header>
      <main>
        {messages.length === 0 && <div className="center muted">Ask a question to start.</div>}
        {messages.map((m, i) => (
          <div key={i} className={`bubble ${m.from}`}>
            {m.text || <Progress stages={m.stages ?? []} />}
            {!!m.sources?.length && <Sources sources={m.sources} />}
            {!!m.database?.length && <DatabaseReport parts={m.database} />}
          </div>
        ))}
        {conversationId && !busy && turns >= TURNS_BEFORE_RATING && (
          <RatingPrompt conversationId={conversationId} rating={rating} onRated={setRating} />
        )}
        <div ref={endRef} />
      </main>
      <form className="composer" onSubmit={send}>
        <input placeholder="Type a message…" value={input} autoFocus
          onChange={(e) => setInput(e.target.value)} />
        <button disabled={busy || !input.trim()}>Send</button>
      </form>
      {showHistory && (
        <ConversationsPanel currentId={conversationId} onOpen={openConversation}
          onClose={() => setShowHistory(false)} />
      )}
      {showDocs && <DocumentsPanel onClose={() => setShowDocs(false)} />}
    </div>
  )
}
