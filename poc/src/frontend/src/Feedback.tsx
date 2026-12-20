import { useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import { api } from './api'
import type { Feedback, Rating } from './api'

const THUMB = 'M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.3a2 2 0 0 0 2-1.7l1.4-9a2 2 0 0 0-2-2.3zM7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3'

type Option<T> = { value: T; label: string; icon: ReactNode }

const UP = <path d={THUMB} />
const DOWN = <path d={THUMB} transform="rotate(180 12 12)" />

const RATINGS: Option<Rating>[] = [
  { value: 'good', label: 'Good', icon: UP },
  {
    value: 'neutral', label: 'Neutral',
    icon: <><circle cx="12" cy="12" r="10" /><path d="M8 15h8M9 9h.01M15 9h.01" /></>,
  },
  { value: 'bad', label: 'Bad', icon: DOWN },
]

const THUMBS: Option<Feedback>[] = [
  { value: 'up', label: 'Good answer', icon: UP },
  { value: 'down', label: 'Bad answer', icon: DOWN },
]

/** Buttons of which one can be chosen. The choice is saved at once and can be changed. */
function Choice<T extends string>({ options, chosen, save }: {
  options: Option<T>[]
  chosen: T | null
  save: (value: T) => Promise<void>
}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function choose(value: T) {
    setBusy(true)
    setError('')
    try {
      await save(value)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <>
      {options.map(({ value, label, icon }) => (
        <button key={value} type="button" className={`rate ${chosen === value ? 'chosen' : ''}`}
          disabled={busy} aria-pressed={chosen === value} aria-label={label} title={label}
          onClick={() => { void choose(value) }}>
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"
            strokeLinejoin="round" aria-hidden="true">
            {icon}
          </svg>
        </button>
      ))}
      {error && <span className="error" role="alert">{error}</span>}
    </>
  )
}

/** Asked when a conversation ends: good, neutral, bad, or skip. */
export function RateConversation({ conversationId, onDone, onCancel }: {
  conversationId: string
  onDone: () => void
  onCancel: () => void
}) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onCancel() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onCancel])

  return (
    <div className="modal-backdrop" onMouseDown={(e) => { if (e.target === e.currentTarget) onCancel() }}>
      <div className="card modal rate-conversation" role="dialog" aria-modal="true" aria-labelledby="rate-title">
        <h2 id="rate-title">How was this conversation?</h2>
        <div className="rating" role="group" aria-label="Rate this conversation">
          <Choice options={RATINGS} chosen={null} save={async (value) => {
            await api.conversations.rate(conversationId, value)
            onDone()
          }} />
        </div>
        <button type="button" className="link" autoFocus onClick={onDone}>Skip</button>
      </div>
    </div>
  )
}

/** Thumbs up or down for one answer. */
export function Thumbs({ conversationId, turn }: { conversationId: string; turn: number }) {
  const [feedback, setFeedback] = useState<Feedback | null>(null)
  return (
    <div className="thumbs" role="group" aria-label="Rate this answer">
      <Choice options={THUMBS} chosen={feedback} save={async (value) => {
        await api.conversations.giveFeedback(conversationId, turn, value)
        setFeedback(value)
      }} />
    </div>
  )
}
