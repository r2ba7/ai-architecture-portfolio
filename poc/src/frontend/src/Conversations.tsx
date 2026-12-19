import { useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import { api } from './api'
import type { ConversationInfo, Rating } from './api'

const THUMB = 'M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.3a2 2 0 0 0 2-1.7l1.4-9a2 2 0 0 0-2-2.3zM7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3'

const RATINGS: { value: Rating; label: string; icon: ReactNode }[] = [
  { value: 'good', label: 'Good', icon: <path d={THUMB} /> },
  {
    value: 'neutral', label: 'Neutral',
    icon: <><circle cx="12" cy="12" r="10" /><path d="M8 15h8M9 9h.01M15 9h.01" /></>,
  },
  { value: 'bad', label: 'Bad', icon: <path d={THUMB} transform="rotate(180 12 12)" /> },
]

function RatingIcon({ rating }: { rating: Rating }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"
      strokeLinejoin="round" aria-hidden="true">
      {RATINGS.find((r) => r.value === rating)?.icon}
    </svg>
  )
}

/** Thumbs up, neutral or thumbs down for the whole conversation. It can be changed any time. */
export function RatingPrompt({ conversationId, rating, onRated }: {
  conversationId: string
  rating: Rating | null
  onRated: (rating: Rating) => void
}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function rate(value: Rating) {
    setBusy(true)
    setError('')
    try {
      await api.conversations.rate(conversationId, value)
      onRated(value)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="rating" role="group" aria-label="Rate this conversation">
      <span>{rating ? 'Thanks for the rating' : 'How is this conversation going?'}</span>
      {RATINGS.map(({ value, label }) => (
        <button key={value} type="button" className={`rate ${rating === value ? 'chosen' : ''}`}
          disabled={busy} aria-pressed={rating === value} aria-label={label} title={label}
          onClick={() => { void rate(value) }}>
          <RatingIcon rating={value} />
        </button>
      ))}
      {error && <span className="error">{error}</span>}
    </div>
  )
}

/** Modal with the user's previous conversations. */
export function ConversationsPanel({ currentId, onOpen, onClose }: {
  currentId: string | null
  onOpen: (conversationId: string) => Promise<void>
  onClose: () => void
}) {
  const [items, setItems] = useState<ConversationInfo[] | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    api.conversations.list().then(setItems).catch((err: Error) => setError(err.message))
  }, [])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  async function open(id: string) {
    setBusy(true)
    setError('')
    try {
      await onOpen(id)
    } catch (err) {
      setError((err as Error).message)
      setBusy(false)
    }
  }

  return (
    <div className="modal-backdrop" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div className="card modal conversations" role="dialog" aria-modal="true"
        aria-labelledby="conversations-title">
        <div className="modal-head">
          <h2 id="conversations-title">Previous conversations</h2>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close" autoFocus>×</button>
        </div>
        {error && <div className="error" role="alert">{error}</div>}
        {!items && !error && <div className="muted">Loading…</div>}
        {items?.length === 0 && <div className="muted">No conversations yet.</div>}
        {items?.map((c) => (
          <button key={c.conversation_id} type="button" disabled={busy}
            className={`conversation ${c.conversation_id === currentId ? 'current' : ''}`}
            onClick={() => { void open(c.conversation_id) }}>
            <span className="conversation-title">{c.title}</span>
            <span className="small muted">
              {new Date(c.last_active_at).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })}
              {' · '}{c.turns} {c.turns === 1 ? 'question' : 'questions'}
              {c.conversation_id === currentId && ' · open now'}
            </span>
            {c.rating && <RatingIcon rating={c.rating} />}
          </button>
        ))}
      </div>
    </div>
  )
}
