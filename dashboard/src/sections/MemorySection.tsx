import { useGSAP } from '@gsap/react'
import { gsap } from 'gsap'
import { useEffect, useMemo, useRef, useState } from 'react'

import { ago, type Frame, usePoll } from '../api'
import { Inspector } from './Inspector'

type Props = { retentionMinutes: number; stored: number | null; selected: number | null; onSelect: (id: number) => void }

// Older frames fade toward the deletion edge; never below this so they stay readable
const MIN_OPACITY = 0.35

function useNow(ms: number) {
  const [now, setNow] = useState(() => Date.now() / 1000)
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now() / 1000), ms)
    return () => clearInterval(timer)
  }, [ms])
  return now
}

function describe(frame: Frame) {
  const objects = [...new Set(frame.analysis?.objects.map(o => o.label) ?? [])]
  const texts = frame.analysis?.texts.map(t => t.text) ?? []
  return [objects.join(', '), texts.length ? `text ${texts.join(' ')}` : ''].filter(Boolean).join('; ')
}

export function MemorySection({ retentionMinutes, stored, selected, onSelect }: Props) {
  const [text, setText] = useState('')
  const [object, setObject] = useState('')
  const [meaning, setMeaning] = useState('')
  const [applied, setApplied] = useState({ text: '', object: '', meaning: '' })
  const now = useNow(5000)

  const params = new URLSearchParams({ minutes: String(retentionMinutes), limit: applied.meaning ? '40' : '300' })
  if (applied.text) params.set('text', applied.text)
  if (applied.object) params.set('object', applied.object)
  if (applied.meaning) params.set('q', applied.meaning)
  const { data, error } = usePoll<Frame[]>(`${applied.meaning ? '/frames/search' : '/frames'}?${params}`, 3000)

  // Oldest on the left, now on the right: the same direction as the time axis
  const frames = useMemo(() => [...(data ?? [])].sort((a, b) => a.timestamp - b.timestamp), [data])
  const objectChoices = useMemo(
    () => [...new Set((data ?? []).flatMap(f => f.analysis?.objects.map(o => o.label) ?? []))].sort(),
    [data],
  )
  const span = retentionMinutes * 60
  const position = (f: Frame) => Math.min(100, Math.max(0, 100 * (1 - (now - f.timestamp) / span)))
  const opacity = (f: Frame) => MIN_OPACITY + (1 - MIN_OPACITY) * (position(f) / 100)
  const filtered = Boolean(applied.text || applied.object || applied.meaning)

  // New frames slide in at the "now" end; frames already on screen don't move
  const strip = useRef<HTMLOListElement>(null)
  const seen = useRef(new Set<number>())
  useGSAP(() => {
    const fresh = frames.filter(f => !seen.current.has(f.id))
    const first = seen.current.size === 0
    frames.forEach(f => seen.current.add(f.id))
    if (!fresh.length || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
    const nodes = fresh.map(f => strip.current?.querySelector(`[data-id="${f.id}"]`)).filter(Boolean)
    gsap.from(nodes, { opacity: 0, x: first ? 0 : 40, scale: 0.9, duration: 0.6, ease: 'power3.out', stagger: 0.04, clearProps: 'transform' })
    if (!first) strip.current?.scrollTo({ left: strip.current.scrollWidth, behavior: 'smooth' })
  }, { dependencies: [frames], scope: strip })

  useEffect(() => {
    // Start at the newest frames
    if (strip.current) strip.current.scrollLeft = strip.current.scrollWidth
  }, [frames.length > 0]) // eslint-disable-line react-hooks/exhaustive-deps

  const ticks = Array.from({ length: Math.floor(retentionMinutes / 5) + 1 }, (_, i) => i * 5)

  return (
    <section id="memory" className="memory" aria-labelledby="memory-title">
      <div className="section-head">
        <h2 id="memory-title" className="t-heading">Memory</h2>
        <p className="muted">
          {stored === null ? 'Frames the server kept: sharp, well lit and new.'
            : `${stored} frames kept from the last ${retentionMinutes} minutes. Each one is deleted when it reaches the left edge.`}
        </p>
      </div>

      <form
        className="filters"
        onSubmit={e => {
          e.preventDefault()
          setApplied({ text: text.trim(), object, meaning: meaning.trim() })
        }}
      >
        <label>
          <span className="t-label">Words on the frame</span>
          <input value={text} onChange={e => setText(e.target.value)} placeholder="exit, مخرج" dir="auto" />
        </label>
        <label>
          <span className="t-label">Object</span>
          <select value={object} onChange={e => setObject(e.target.value)}>
            <option value="">Any</option>
            {[...new Set([...objectChoices, object].filter(Boolean))].map(o => <option key={o}>{o}</option>)}
          </select>
        </label>
        <label>
          <span className="t-label">Looks like</span>
          <input value={meaning} onChange={e => setMeaning(e.target.value)} placeholder="a red door" />
        </label>
        <div className="filter-actions">
          <button type="submit" className="primary">Search</button>
          {filtered && (
            <button type="button" onClick={() => {
              setText(''); setObject(''); setMeaning('')
              setApplied({ text: '', object: '', meaning: '' })
            }}>Show all</button>
          )}
        </div>
      </form>
      {error && <p className="error" role="alert">{error}</p>}

      <div className="axis" aria-hidden="true">
        <div className="track">
          {frames.map(f => (
            <span
              key={f.id}
              className={`mark${f.id === selected ? ' on' : ''}${f.reason === 'kept_new' ? '' : ' refresh'}`}
              style={{ left: `${position(f)}%`, opacity: opacity(f) }}
            />
          ))}
        </div>
        <ol className="ticks">
          {ticks.map(m => (
            <li key={m} style={{ left: `${100 - (100 * m) / retentionMinutes}%` }}>{m === 0 ? 'now' : `${m} min`}</li>
          ))}
        </ol>
      </div>

      {frames.length === 0 ? (
        <p className="empty">
          {filtered ? 'No stored frame matches. Try another word, or clear the search.'
            : 'Nothing stored yet. Point the phone camera at something well lit; kept frames show up here.'}
        </p>
      ) : (
        <ol ref={strip} className="strip" aria-label="Stored frames, oldest first">
          {frames.map(f => (
            <li key={f.id} data-id={f.id} style={{ opacity: opacity(f) }}>
              <button
                type="button"
                className={`thumb${f.id === selected ? ' on' : ''}`}
                aria-pressed={f.id === selected}
                aria-label={`Frame ${f.id}, ${ago(now - f.timestamp)}${describe(f) ? `: ${describe(f)}` : ''}`}
                onClick={() => onSelect(f.id)}
              >
                <img src={f.image_url} alt="" loading="lazy" />
                <span className="thumb-meta t-caption">
                  {ago(now - f.timestamp)}
                  {f.similarity !== undefined && <b>{Math.round(f.similarity * 100)}% match</b>}
                </span>
              </button>
            </li>
          ))}
        </ol>
      )}

      <Inspector id={selected} retentionMinutes={retentionMinutes} now={now} />
    </section>
  )
}
