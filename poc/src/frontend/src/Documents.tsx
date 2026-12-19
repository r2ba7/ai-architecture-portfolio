import { useCallback, useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { api } from './api'
import type { Audience, DocumentInfo, DocumentPreview, IngestionHealth, UploadProgress } from './api'

const LIST_POLL_MS = 1500
const STEP_POLL_MS = 700
const ACTIVE = new Set(['pending', 'processing'])
const AUDIENCE_LABEL: Record<Audience, string> = {
  staff: 'Staff only',
  all: 'Everyone',
}

/** 32 hex chars, the upload id format the server accepts. */
function newUploadId(): string {
  return crypto.randomUUID().replace(/-/g, '')
}

function ProgressBar({ percent, label }: { percent: number | null; label: string }) {
  // percent === null -> indeterminate (animated) bar
  return (
    <div className="progress-wrap">
      <div className={`progress ${percent === null ? 'indeterminate' : ''}`} role="progressbar"
        aria-label={label} aria-valuemin={0} aria-valuemax={100}
        aria-valuenow={percent ?? undefined}>
        <span style={percent === null ? undefined : { width: `${percent}%` }} />
      </div>
      <div className="small muted">{label}</div>
    </div>
  )
}

/** Admin-only modal: upload (preview -> review description -> Next), list, delete. */
export function DocumentsPanel({ onClose }: { onClose: () => void }) {
  const [docs, setDocs] = useState<DocumentInfo[]>([])
  const [listError, setListError] = useState('')
  const [health, setHealth] = useState<IngestionHealth | null>(null)

  const refresh = useCallback(async () => {
    try {
      setDocs(await api.documents.list())
      setListError('')
    } catch (err) {
      setListError((err as Error).message)
    }
  }, [])

  useEffect(() => {
    api.documents.list().then(setDocs).catch((err: Error) => setListError(err.message))
    api.documents.health().then(setHealth).catch(() => setHealth(null))
  }, [])

  // Poll while any ingestion job is running.
  const anyActive = docs.some((d) => ACTIVE.has(d.status))
  useEffect(() => {
    if (!anyActive) return
    const id = setInterval(() => { void refresh() }, LIST_POLL_MS)
    return () => { clearInterval(id) }
  }, [anyActive, refresh])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => { window.removeEventListener('keydown', onKey) }
  }, [onClose])

  async function remove(doc: DocumentInfo) {
    if (!confirm(`Delete "${doc.title}"? Its vectors are removed; stored files are kept.`)) return
    try {
      await api.documents.remove(doc.document_id)
    } catch (err) {
      alert((err as Error).message)
    }
    await refresh()
  }

  return (
    <div className="modal-backdrop" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div className="card modal" role="dialog" aria-modal="true" aria-labelledby="docs-title">
        <div className="modal-head">
          <h2 id="docs-title">Documents</h2>
          <HealthBadge health={health} />
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close">×</button>
        </div>

        <Upload docs={docs} onIngestStarted={refresh} />

        <h3>Library</h3>
        {listError && <div className="error">{listError}</div>}
        {docs.length === 0 && !listError ? (
          <p className="muted">No documents yet.</p>
        ) : (
          <div className="table-wrap">
            <table className="docs-table">
              <thead>
                <tr>
                  <th>Title</th><th>Version</th><th>Audience</th><th>Status</th>
                  <th>Chunks</th><th>Uploaded</th><th />
                </tr>
              </thead>
              <tbody>
                {docs.map((d) => (
                  <tr key={d.document_id}>
                    <td>
                      <div className="doc-title" title={d.description}>{d.title}</div>
                      <div className="muted small">{d.file_name} · {d.page_count} pages</div>
                    </td>
                    <td>
                      v{d.version}
                      {d.live_version !== null && d.live_version !== d.version && (
                        <div className="muted small">live: v{d.live_version}</div>
                      )}
                    </td>
                    <td>{AUDIENCE_LABEL[d.audience]}</td>
                    <td>
                      <div className="status-cell">
                        <span className={`badge ${d.status}`} title={d.error ?? undefined}>{d.status}</span>
                        {ACTIVE.has(d.status) && (
                          <ProgressBar percent={d.progress} label={d.stage ?? 'queued'} />
                        )}
                      </div>
                    </td>
                    <td>{d.chunk_count ?? '–'}</td>
                    <td>
                      {new Date(d.uploaded_at).toLocaleDateString()}
                      <div className="muted small">{d.uploaded_by}</div>
                    </td>
                    <td>
                      <button type="button" className="danger small-btn" disabled={ACTIVE.has(d.status)}
                        onClick={() => { void remove(d) }}>Delete</button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}

function HealthBadge({ health }: { health: IngestionHealth | null }) {
  if (!health) return <span className="badge failed">ingestion unreachable</span>
  if (health.status === 'ok') return <span className="badge done">all services healthy</span>
  const failed = Object.entries(health.dependencies).filter(([, d]) => !d.ok).map(([name]) => name)
  return <span className="badge failed" title={failed.join(', ')}>unhealthy: {failed.join(', ')}</span>
}

type Phase =
  | { kind: 'idle' }
  | { kind: 'uploading'; percent: number }
  | { kind: 'processing'; uploadId: string; step: UploadProgress | null }
  | { kind: 'review'; preview: DocumentPreview }
  | { kind: 'starting' }

/**
 * Step 1: pick a PDF + audience -> upload (real byte progress) -> server steps
 * (parsing, normalizing, LLM description; polled). Step 2: review/edit -> Next ->
 * the ingestion job's stages are followed from the document list.
 */
function Upload({ docs, onIngestStarted }: { docs: DocumentInfo[]; onIngestStarted: () => Promise<void> }) {
  const [file, setFile] = useState<File | null>(null)
  const [audience, setAudience] = useState<Audience>('staff')
  const [force, setForce] = useState(false)
  const [phase, setPhase] = useState<Phase>({ kind: 'idle' })
  const [description, setDescription] = useState('')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [job, setJob] = useState<{ documentId: string; version: number } | null>(null)
  const fileInput = useRef<HTMLInputElement>(null)

  // While the server works on the preview, poll which step it is on.
  const processingId = phase.kind === 'processing' ? phase.uploadId : null
  useEffect(() => {
    if (!processingId) return
    const id = setInterval(() => {
      api.documents.uploadProgress(processingId)
        .then((step) => setPhase((p) => (p.kind === 'processing' ? { ...p, step } : p)))
        .catch(() => { /* not started yet or already finished */ })
    }, STEP_POLL_MS)
    return () => { clearInterval(id) }
  }, [processingId])

  // The running ingestion job, as reported by the (polled) document list.
  const jobDoc = job ? docs.find((d) => d.document_id === job.documentId && d.version === job.version) : undefined
  const jobFinished = jobDoc !== undefined && !ACTIVE.has(jobDoc.status)

  function reset() {
    setFile(null)
    setForce(false)
    setPhase({ kind: 'idle' })
    setDescription('')
    if (fileInput.current) fileInput.current.value = ''
  }

  async function upload(e: FormEvent) {
    e.preventDefault()
    if (!file) return
    const uploadId = newUploadId()
    setError('')
    setNotice('')
    setJob(null)
    setPhase({ kind: 'uploading', percent: 0 })
    try {
      const p = await api.documents.preview(
        file, audience, uploadId, force,
        (fraction) => setPhase((ph) => (ph.kind === 'uploading' ? { ...ph, percent: Math.round(fraction * 100) } : ph)),
        () => setPhase({ kind: 'processing', uploadId, step: null }),
      )
      if (p.status === 'unchanged') {
        setNotice(`${p.file_name}: ${p.message}`)
        reset()
      } else {
        setDescription(p.description ?? '')
        setPhase({ kind: 'review', preview: p })
      }
    } catch (err) {
      setError((err as Error).message)
      setPhase({ kind: 'idle' })
    }
  }

  async function next(preview: DocumentPreview) {
    if (!preview.upload_id) return
    setError('')
    setPhase({ kind: 'starting' })
    try {
      const r = await api.documents.ingest(preview.upload_id, description.trim())
      setJob({ documentId: r.document_id, version: r.version })
      reset()
      await onIngestStarted()
    } catch (err) {
      setError((err as Error).message)
      setPhase({ kind: 'review', preview })
    }
  }

  return (
    <section className="upload">
      {(phase.kind === 'idle' || phase.kind === 'uploading' || phase.kind === 'processing') && (
        <form className="upload-row" onSubmit={upload}>
          <input ref={fileInput} type="file" accept="application/pdf,.pdf" disabled={phase.kind !== 'idle'}
            onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
          <select value={audience} onChange={(e) => setAudience(e.target.value as Audience)}
            aria-label="Audience" disabled={phase.kind !== 'idle'}>
            <option value="staff">Staff only (admin, employee)</option>
            <option value="all">Everyone (incl. customers)</option>
          </select>
          <button disabled={!file || phase.kind !== 'idle'}>Upload</button>
          <label className="check small muted">
            <input type="checkbox" checked={force} disabled={phase.kind !== 'idle'}
              onChange={(e) => setForce(e.target.checked)} />
            Force re-ingest (new version even if the file is unchanged)
          </label>
        </form>
      )}

      {phase.kind === 'uploading' && (
        <ProgressBar percent={phase.percent} label={`Uploading ${file?.name ?? ''}: ${phase.percent}%`} />
      )}
      {phase.kind === 'processing' && (
        <ProgressBar percent={null} label={phase.step
          ? `Step ${phase.step.step}/${phase.step.total_steps}: ${phase.step.stage}…`
          : 'Processing…'} />
      )}

      {phase.kind === 'review' && (
        <Review preview={phase.preview} description={description} onDescription={setDescription}
          onCancel={reset} onNext={() => { void next(phase.preview) }} />
      )}
      {phase.kind === 'starting' && <ProgressBar percent={null} label="Starting ingestion…" />}

      {job && jobDoc && !jobFinished && (
        <div className="job">
          <div className="small"><strong>{jobDoc.title}</strong> v{jobDoc.version}</div>
          <ProgressBar percent={jobDoc.progress} label={`${jobDoc.stage ?? 'queued'} · ${jobDoc.progress}%`} />
        </div>
      )}
      {job && jobDoc && jobFinished && (
        jobDoc.status === 'done'
          ? <div className="notice small">Ingested {jobDoc.title} v{jobDoc.version}: {jobDoc.chunk_count} chunks.</div>
          : <div className="error">Ingestion of {jobDoc.title} v{jobDoc.version} failed: {jobDoc.error}</div>
      )}
      {error && <div className="error">{error}</div>}
      {notice && <div className="notice small">{notice}</div>}
    </section>
  )
}

function Review({ preview, description, onDescription, onCancel, onNext }: {
  preview: DocumentPreview
  description: string
  onDescription: (d: string) => void
  onCancel: () => void
  onNext: () => void
}) {
  return (
    <div className="review">
      <div className="review-head">
        <strong>{preview.title}</strong>
        <span className="muted small">
          {preview.file_name} · {preview.page_count} pages · {AUDIENCE_LABEL[preview.audience]} ·{' '}
          {preview.current_version ? `v${preview.current_version} → ` : ''}v{preview.next_version}
          {preview.forced && ' (file unchanged, forced)'}
        </span>
        {preview.version_info.length > 0 && (
          <span className="muted small">{preview.version_info.join(' · ')}</span>
        )}
      </div>
      <label className="small muted" htmlFor="doc-desc">
        Description (written by {preview.llm_provider ?? 'the LLM'}; edit if needed)
      </label>
      <textarea id="doc-desc" rows={5} value={description}
        onChange={(e) => onDescription(e.target.value)} />
      <details>
        <summary className="small">
          Outline: {preview.outline.length} headings (from {preview.heading_source})
        </summary>
        <ul className="outline">
          {preview.outline.map((h, i) => (
            <li key={i} style={{ paddingLeft: `${(h.level - 1) * 16}px` }}>
              {h.title} {h.page !== null && <span className="muted small">p{h.page}</span>}
            </li>
          ))}
        </ul>
      </details>
      <div className="review-actions">
        <button type="button" className="secondary" onClick={onCancel}>Cancel</button>
        <button type="button" disabled={description.trim().length < 10} onClick={onNext}>Next</button>
      </div>
    </div>
  )
}
