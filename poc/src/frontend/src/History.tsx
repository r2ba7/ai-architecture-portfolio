import { useEffect, useState } from 'react'
import { api } from './api'
import type { PastConversation, PastTurn } from './api'

/** The user's own conversations, newest first. One can be opened to read it, nothing else. */
export function History({ current }: { current: string | null }) {
  const [list, setList] = useState<PastConversation[] | null>(null) // null: still loading
  const [opened, setOpened] = useState<PastConversation | null>(null)
  const [turns, setTurns] = useState<PastTurn[] | null>(null)
  const [error, setError] = useState('')

  // Again once a new conversation is saved, so that it is in the list.
  useEffect(() => {
    let gone = false
    api.conversations.list()
      .then((l) => { if (!gone) { setList(l); setError('') } })
      .catch((e: Error) => { if (!gone) setError(e.message) })
    return () => { gone = true }
  }, [current])

  useEffect(() => {
    if (!opened) return
    let gone = false
    api.conversations.read(opened.conversation_id)
      .then((t) => { if (!gone) setTurns(t) })
      .catch((e: Error) => { if (!gone) setError(e.message) })
    return () => { gone = true }
  }, [opened])

  function show(conversation: PastConversation | null) {
    setTurns(null)
    setError('')
    setOpened(conversation)
  }

  if (opened) {
    return (
      <>
        <div className="history-head">
          <button type="button" className="link" onClick={() => show(null)}>Back</button>
          <strong title={opened.title}>{opened.title}</strong>
        </div>
        <div className="panel-body history-turns">
          {error ? <p className="error">{error}</p> : !turns && <p className="muted">Loading…</p>}
          {turns?.map((t) => (
            <div key={t.turn} className="history-turn">
              <div className="bubble user">{t.message}</div>
              <div className="bubble bot">{t.answer}</div>
            </div>
          ))}
        </div>
      </>
    )
  }
  return (
    <div className="panel-body history-list">
      {error ? <p className="error">{error}</p> : !list && <p className="muted">Loading…</p>}
      {list?.length === 0 && !error && <p className="muted">No conversations yet.</p>}
      {list?.map((c) => (
        <button key={c.conversation_id} type="button" title={c.title} onClick={() => show(c)}>{c.title}</button>
      ))}
    </div>
  )
}
