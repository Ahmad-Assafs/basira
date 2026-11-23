import { useState } from 'react'

import { ago, type Frame, usePoll } from '../api'
import SpotlightCard from '../components/reactbits/SpotlightCard'

const REASON: Record<string, string> = {
  kept_new: 'Kept because the scene changed',
  kept_refresh: 'Kept as a periodic refresh of the same scene',
}

const WHERE = { left: 'left', center: 'ahead', right: 'right' }

type Props = { id: number | null; retentionMinutes: number; now: number }

export function Inspector({ id, retentionMinutes, now }: Props) {
  const [boxes, setBoxes] = useState(false)
  // Polled: OCR and detection finish a moment after the frame is stored
  const { data: frame, error } = usePoll<Frame>(id === null ? null : `/frames/${id}`, 3000)

  if (id === null) {
    return <p className="empty inspector-empty">Choose a frame above to see what the server read and detected in it.</p>
  }
  if (error && frame?.id !== id) {
    return <p className="empty inspector-empty">Frame {id} is gone: it was older than {retentionMinutes} minutes and was deleted.</p>
  }
  if (!frame || frame.id !== id) return <p className="empty inspector-empty">Loading frame {id}…</p>

  const age = now - frame.timestamp
  const left = Math.max(0, retentionMinutes - age / 60)
  const analysis = frame.analysis

  return (
    <SpotlightCard
      className="inspector"
      spotlightColor="#FFC23D"
      intensity={0.12}
      borderGlow={0.5}
      style={{ '--spotlight-card-surface': 'var(--surface)', '--spotlight-card-border': 'var(--line)' } as React.CSSProperties}
      aria-label={`Frame ${frame.id}`}
    >
      <figure>
        <img
          src={boxes && analysis ? frame.annotated_url : frame.image_url}
          alt={`Frame ${frame.id}${boxes ? ', with boxes around what was detected' : ''}`}
        />
        <figcaption>
          <label className="toggle">
            <input type="checkbox" checked={boxes} disabled={!analysis} onChange={e => setBoxes(e.target.checked)} />
            Show detections
          </label>
        </figcaption>
      </figure>

      <div className="inspector-body">
        <h3 className="t-heading">Frame {frame.id}</h3>
        <p className="muted">
          {new Date(frame.timestamp * 1000).toLocaleTimeString()}, {ago(age)}. Deleted in {Math.ceil(left)} min.
        </p>
        <p>{REASON[frame.reason] ?? frame.reason}
          {frame.enhancements.length > 0 && `, then enhanced (${frame.enhancements.join(', ')})`}.</p>

        <h4 className="t-title">Text read</h4>
        {!analysis ? <p className="muted">Being analyzed…</p>
          : analysis.texts.length === 0 ? <p className="muted">No text found.</p>
          : (
            <ul className="read">
              {analysis.texts.map((t, i) => (
                <li key={i}>
                  <bdi lang={t.language}>{t.text}</bdi> <span className="muted t-caption">{Math.round(t.confidence * 100)}%</span>
                </li>
              ))}
            </ul>
          )}

        <h4 className="t-title">Objects detected</h4>
        {!analysis ? <p className="muted">Being analyzed…</p>
          : analysis.objects.length === 0 ? <p className="muted">No objects found.</p>
          : (
            <ul className="found">
              {analysis.objects.map((o, i) => (
                <li key={i}>
                  {o.label}, {WHERE[o.position]}{' '}
                  <span className="muted t-caption">{Math.round(o.confidence * 100)}% sure, {Math.round(o.area * 100)}% of the view</span>
                </li>
              ))}
            </ul>
          )}
      </div>
    </SpotlightCard>
  )
}
