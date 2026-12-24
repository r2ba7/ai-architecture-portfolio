import { useState } from 'react'
import type { LLMInfo, MemoryShown, PromptLog, StepDetail } from './api'

type Tab = 'prompt' | 'memory' | 'steps' | 'tools'

const TABS: { id: Tab; label: string }[] = [
  { id: 'prompt', label: 'Prompt' },
  { id: 'memory', label: 'Memory' },
  { id: 'steps', label: 'Steps' },
  { id: 'tools', label: 'Tools' },
]

type Handled = { part: string; action: string; text: string }
type ToolResult = { tool: string; accepted: boolean; said: string }

const ACTIONS: Record<string, string> = {
  database: 'sales database', documents: 'documents', reply: 'own reply', ask: 'asked back',
  discard: 'discarded',
}

function asObject(value: Record<string, unknown> | string | undefined): Record<string, unknown> {
  return value && typeof value === 'object' ? value : {}
}

function shown(value: unknown): string {
  return typeof value === 'string' ? value : JSON.stringify(value, null, 2)
}

function seconds(ms: number): string {
  return `${(ms / 1000).toFixed(2)} s`
}

/** The input agent's run: what it was given, its tool results and the parts it handled. */
function inputAgent(steps: StepDetail[]) {
  const agent = steps.find((s) => s.kind === 'check' && s.name === 'input_agent')
  const out = asObject(agent?.output)
  return {
    agent,
    latestTurns: typeof asObject(agent?.input).turns === 'number' ? asObject(agent?.input).turns as number : 0,
    handled: (out.handled ?? []) as Handled[],
    results: (out.results ?? []) as ToolResult[],
  }
}

function byStart(steps: StepDetail[]): StepDetail[] {
  return [...steps].sort((a, b) => a.started_ms - b.started_ms)
}

function Params({ step, llm, prompt }: { step: StepDetail; llm: LLMInfo | null; prompt: PromptLog | null }) {
  const rows: [string, unknown][] = [
    ['Prompt', llm ? `${llm.prompt_id} v${llm.prompt_version ?? '?'} (${llm.prompt_fingerprint.slice(0, 12)})` : null],
    ['Provider', llm?.provider],
    ['Model', llm?.model],
    ...Object.entries(prompt?.params ?? {}).map(([k, v]): [string, unknown] => [k, v]),
    ['Input tokens', llm?.input_tokens],
    ['Of it memory', llm?.memory_tokens],
    ['Of it cached', llm?.cached_input_tokens],
    ['Output tokens', llm?.output_tokens],
    ['Of it reasoning', llm?.reasoning_tokens],
    ['First token', llm?.ttft_ms != null ? `${llm.ttft_ms} ms` : null],
    ['Too long for Qwen', llm?.context_exceeded ? 'yes, another provider answered' : null],
    ['Duration', seconds(step.duration_ms)],
    ['Started', `${step.started_ms} ms`],
  ]
  return (
    <table className="detail-table">
      <tbody>
        {rows.filter(([, v]) => v !== null && v !== undefined).map(([k, v]) => (
          <tr key={k}><th>{k}</th><td>{Array.isArray(v) ? v.join(', ') : String(v)}</td></tr>
        ))}
      </tbody>
    </table>
  )
}

/** The line of an entry that opens: name, prompt ID or kind, and time to the right. */
function EntryLine({ name, id, time, error }: { name: string; id: string; time: string; error: string | null }) {
  return (
    <summary className="entry-line">
      <span className="entry-name">{name}</span>{' '}
      <span className="entry-id">{id}</span>{' '}
      <span className="entry-time">{time}</span>
      {error && <span className="entry-error">error: {error}</span>}
    </summary>
  )
}

/** Every LLM call of the message: the messages it was sent and its settings. */
function PromptTab({ steps }: { steps: StepDetail[] }) {
  const calls = byStart(steps).filter((s) => s.llm || s.prompt)
  if (!calls.length) return <p className="muted">No LLM calls yet.</p>
  return (
    <ol className="panel-list">
      {calls.map((s, i) => (
        <li key={i} className={s.error ? 'turned-down' : ''}>
          <details>
            <EntryLine name={s.name} id={s.llm?.prompt_id ?? s.kind} time={seconds(s.duration_ms)} error={s.error} />
            <Params step={s} llm={s.llm} prompt={s.prompt} />
            {s.prompt ? (
              <>
                <strong>Messages sent ({s.prompt.messages.length})</strong>
                {s.prompt.messages.map((m, j) => (
                  <div key={j} className={`prompt-message role-${m.role}`}>
                    <div className="prompt-role">{m.role}{m.name && ` · ${m.name}`}</div>
                    {m.reasoning && <div className="passage muted">{m.reasoning}</div>}
                    {m.content && <div className="passage">{m.content}</div>}
                    {m.tool_calls?.map((c, k) => (
                      <div key={k} className="passage">{c.name}({JSON.stringify(c.args, null, 2)})</div>
                    ))}
                  </div>
                ))}
              </>
            ) : (
              <p className="muted">The messages of this call are not sent: it was made in another service.</p>
            )}
            <strong>Output</strong>
            <div className="passage">{shown(s.output)}</div>
          </details>
        </li>
      ))}
    </ol>
  )
}

/** What was recalled for the message, and what fetch_memories found. */
function MemoryTab({ memory, steps }: { memory?: MemoryShown; steps: StepDetail[] }) {
  const { latestTurns, results } = inputAgent(steps)
  const fetched = results.filter((r) => r.tool === 'fetch_memories')
  if (!memory) return <p className="muted">No memory was sent with this answer.</p>
  const seenFrom = memory.turns.length - latestTurns
  return (
    <>
      <section>
        <strong>Facts about the user ({memory.facts.length})</strong>
        {memory.facts.length ? (
          <ol className="detail-list">{memory.facts.map((f, i) => <li key={i}>{f}</li>)}</ol>
        ) : <p className="muted">None.</p>}
      </section>
      <section>
        <strong>Compaction summary of this conversation</strong>
        {memory.earlier ? <div className="passage">{memory.earlier}</div> : <p className="muted">None.</p>}
      </section>
      <section>
        <strong>Turns after it ({memory.turns.length})</strong>
        {latestTurns > 0 && <span className="muted"> · the input agent saw the latest {latestTurns}</span>}
        {memory.turns.length ? (
          <ol className="panel-list">
            {memory.turns.map((t, i) => (
              <li key={i} className={i >= seenFrom && latestTurns > 0 ? 'seen' : ''}>
                <div className="prompt-role">Turn {t.number ?? i + 1}{i >= seenFrom && latestTurns > 0 && ' · seen'}</div>
                <div className="passage">User: {t.message}{'\n\n'}Assistant: {t.answer}</div>
                {t.asked.map((a, j) => (
                  <div key={j} className="said">Asked back about “{a.query}”: {a.ask}</div>
                ))}
              </li>
            ))}
          </ol>
        ) : <p className="muted">None.</p>}
      </section>
      <section>
        <strong>fetch_memories ({fetched.length})</strong>
        {fetched.length ? fetched.map((r, i) => (
          <div key={i} className="passage">{r.said}</div>
        )) : <p className="muted">Not called.</p>}
      </section>
    </>
  )
}

/** Every step with its times, input, output and error. */
function StepsTab({ steps }: { steps: StepDetail[] }) {
  if (!steps.length) return <p className="muted">No steps yet.</p>
  const similar = steps.filter((s) => s.name === 'similar_question')
  return (
    <>
      {similar.length > 0 && (
        <section>
          <strong>Similar earlier questions</strong>
          <ol className="detail-list">
            {similar.map((s, i) => {
              const o = asObject(s.output) as { matched?: boolean; place?: string; similarity?: number }
              return (
                <li key={i}>
                  {s.error ? `failed: ${s.error}` : o.matched
                    ? `found one in ${o.place}, ${Math.round((o.similarity ?? 0) * 100)}% alike`
                    : 'none found'}
                </li>
              )
            })}
          </ol>
        </section>
      )}
      <ol className="panel-list">
        {byStart(steps).map((s, i) => (
          <li key={i} className={s.error ? 'turned-down' : ''}>
            <details>
              <EntryLine name={s.name} id={s.kind} error={s.error}
                time={`at ${seconds(s.started_ms)} · ${seconds(s.duration_ms)}`} />
              <strong>Input</strong>
              <div className="passage">{shown(s.input)}</div>
              <strong>Output</strong>
              <div className="passage">{shown(s.output)}</div>
            </details>
          </li>
        ))}
      </ol>
    </>
  )
}

/** The input agent's tool calls, what they said back, and the parts it handled. */
function ToolsTab({ steps }: { steps: StepDetail[] }) {
  const { handled, results } = inputAgent(steps)
  const rounds = byStart(steps).filter((s) => s.kind === 'llm' && s.name === 'input_agent')
  if (!rounds.length && !results.length) return <p className="muted">The input agent made no tool calls.</p>
  return (
    <>
      <section>
        <strong>Calls by round</strong>
        <ol className="panel-list">
          {rounds.map((s, i) => (
            <li key={i}>
              <div className="prompt-role">Round {i + 1} · {seconds(s.duration_ms)}</div>
              {((asObject(s.output).calls ?? []) as string[]).map((c, j) => (
                <div key={j} className="passage">{c}</div>
              ))}
            </li>
          ))}
        </ol>
      </section>
      <section>
        <strong>Results</strong>
        <ol className="detail-list">
          {results.map((r, i) => (
            <li key={i} className={r.accepted ? '' : 'turned-down'}>
              {r.tool}: {r.accepted ? 'accepted' : 'turned down'}
              {r.said && <div className="said">{r.said}</div>}
            </li>
          ))}
        </ol>
      </section>
      {handled.length > 0 && (
        <section>
          <strong>Parts of the message</strong>
          <table className="detail-table">
            <thead><tr><th>User's words</th><th>Went to</th><th>Query / reply</th></tr></thead>
            <tbody>
              {handled.map((h, i) => (
                <tr key={i}><td>{h.part}</td><td>{ACTIONS[h.action] ?? h.action}</td><td>{h.text}</td></tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </>
  )
}

/** In the side panel: what went into the answer to one message. Filled while it works. */
export function DebugView({ question, steps, memory, answered }: {
  question?: string // none before the first question
  steps: StepDetail[]
  memory?: MemoryShown
  answered: boolean // the answer has text
}) {
  const [tab, setTab] = useState<Tab>('prompt')
  let empty = ''
  if (question === undefined) empty = 'Ask a question to see how its answer was made.'
  // The server can hide the details.
  else if (answered && !steps.length && !memory) empty = 'No details for this answer.'
  return (
    <>
      {empty ? <p className="panel-empty muted">{empty}</p> : (
        <>
          <div className="panel-question muted" title={question}>{question}</div>
          <div className="panel-tabs" role="tablist">
            {TABS.map((t) => (
              <button key={t.id} type="button" role="tab" aria-selected={tab === t.id}
                className={tab === t.id ? 'active' : ''} onClick={() => setTab(t.id)}>
                {t.label}
              </button>
            ))}
          </div>
          <div className="panel-body sources" role="tabpanel">
            {tab === 'prompt' && <PromptTab steps={steps} />}
            {tab === 'memory' && <MemoryTab memory={memory} steps={steps} />}
            {tab === 'steps' && <StepsTab steps={steps} />}
            {tab === 'tools' && <ToolsTab steps={steps} />}
          </div>
        </>
      )}
    </>
  )
}
