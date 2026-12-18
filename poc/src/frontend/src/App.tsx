import { useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { api } from './api'
import type { User } from './api'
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

type Message = { from: 'user' | 'bot'; text: string }

function Chat({ user, onLogout }: { user: User; onLogout: () => void }) {
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [showDocs, setShowDocs] = useState(false)
  const endRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  async function send(e: FormEvent) {
    e.preventDefault()
    const text = input.trim()
    if (!text) return
    setInput('')
    setMessages((m) => [...m, { from: 'user', text }])
    setBusy(true)
    try {
      const { reply } = await api.chat(text)
      setMessages((m) => [...m, { from: 'bot', text: reply }])
    } catch (err) {
      setMessages((m) => [...m, { from: 'bot', text: `Error: ${(err as Error).message}` }])
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="chat">
      <header>
        <strong>Operations Assistant</strong>
        <div className="header-right">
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
          <div key={i} className={`bubble ${m.from}`}>{m.text}</div>
        ))}
        {busy && <div className="bubble bot muted">…</div>}
        <div ref={endRef} />
      </main>
      <form className="composer" onSubmit={send}>
        <input placeholder="Type a message…" value={input} autoFocus
          onChange={(e) => setInput(e.target.value)} />
        <button disabled={busy || !input.trim()}>Send</button>
      </form>
      {showDocs && <DocumentsPanel onClose={() => setShowDocs(false)} />}
    </div>
  )
}
