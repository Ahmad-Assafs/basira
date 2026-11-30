import { useGSAP } from '@gsap/react'
import { gsap } from 'gsap'
import { useRef } from 'react'

import type { FrameStats, StreamStatus } from '../api'
import SplitText from '../components/reactbits/SplitText'

// Why a checked frame was kept or skipped, in the order the bar shows them
const OUTCOMES = [
  { key: 'kept_new', label: 'Kept: new scene', tone: 'success' },
  { key: 'kept_refresh', label: 'Kept: periodic refresh', tone: 'info' },
  { key: 'duplicate', label: 'Skipped: same as before', tone: 'muted' },
  { key: 'blurry', label: 'Skipped: blurry', tone: 'warn' },
  { key: 'uninformative', label: 'Skipped: nothing to see', tone: 'muted-2' },
  { key: 'too_dark', label: 'Skipped: too dark', tone: 'record' },
] as const

const VIEW = {
  ok: { word: 'Seeing', note: 'Frames are arriving and usable.' },
  dark: { word: 'Too dark', note: 'Most frames are too dark. Questions about now get an honest "too dark" answer.' },
  offline: { word: 'Not streaming', note: 'Open the Basira app on the phone to start the camera.' },
}

// Counts up to the new value instead of jumping, so a change is noticed
function Count({ value }: { value: number }) {
  const ref = useRef<HTMLSpanElement>(null)
  const shown = useRef({ n: 0 })
  useGSAP(() => {
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    gsap.to(shown.current, {
      n: value,
      duration: reduce ? 0 : 0.8,
      ease: 'power2.out',
      onUpdate: () => {
        if (ref.current) ref.current.textContent = Math.round(shown.current.n).toLocaleString()
      },
    })
  }, { dependencies: [value] })
  return <span ref={ref}>{value.toLocaleString()}</span>
}

export function LiveSection({ stream, stats }: { stream: StreamStatus | null; stats: FrameStats | null }) {
  const view = VIEW[stats?.live_view ?? 'offline']
  const total = stats?.evaluated ?? 0
  // MediaMTX's WebRTC player, on the same machine as the server
  const player = `http://${window.location.hostname}:8889/live/?controls=false&muted=true&autoplay=true`

  return (
    <section id="live" className="live" aria-labelledby="live-title">
      <div className="live-intro">
        <SplitText
          tag="h1"
          text="What Basira sees, remembers and says"
          className="t-display"
          splitType="words"
          trigger="load"
          textAlign="left"
          delay={70}
          duration={0.9}
        />
        <p className="muted lead">
          The phone camera, the frames the server chose to keep, and every question the user asked.
        </p>
      </div>

      <div className="video" aria-label="Live camera">
        {stream?.connected ? (
          <iframe src={player} title="Live camera from the phone" allow="autoplay" />
        ) : (
          <p className="muted">No video. Open the Basira app on the phone; the stream appears here within a few seconds.</p>
        )}
      </div>

      <aside className="now" aria-label="Right now">
        <div className={`view view-${stats?.live_view ?? 'offline'}`}>
          <span className="view-word t-heading">{view.word}</span>
          <p className="muted t-caption">{view.note}</p>
        </div>
        <dl className="facts">
          <div><dt>Video</dt><dd>{stream?.width ? `${stream.width} × ${stream.height}` : '–'}</dd></div>
          <div><dt>Received</dt><dd>{stream?.connected ? `${stream.fps.toFixed(0)} fps` : '–'}</dd></div>
          <div><dt>In memory</dt><dd>{stats ? <><Count value={stats.stored} /> frames</> : '–'}</dd></div>
          <div><dt>Forgets after</dt><dd>{stats ? `${stats.retention.max_age_minutes} min` : '–'}</dd></div>
        </dl>

        <h2 className="t-title">Frames checked since start: {stats ? <Count value={total} /> : '–'}</h2>
        <div className="outcomes" role="img" aria-label={OUTCOMES.map(o => `${o.label}: ${stats?.outcomes[o.key] ?? 0}`).join(', ')}>
          {total > 0 && OUTCOMES.map(o => {
            const n = stats?.outcomes[o.key] ?? 0
            return n ? <span key={o.key} className={`seg tone-${o.tone}`} style={{ flexGrow: n }} /> : null
          })}
        </div>
        <ul className="legend t-caption">
          {OUTCOMES.map(o => (
            <li key={o.key}><span className={`dot tone-${o.tone}`} />{o.label}<b>{(stats?.outcomes[o.key] ?? 0).toLocaleString()}</b></li>
          ))}
        </ul>

        <ul className="rules t-caption muted">
          <li>No face recognition. {stats?.faces_blurred != null
            ? `Faces are pixelated before a frame is stored (${stats.faces_blurred.toLocaleString()} so far).`
            : 'Face blurring is off.'}</li>
          {stats?.sensitive_blurred != null && (
            <li>Bank cards and IDs are pixelated too ({stats.sensitive_blurred.toLocaleString()} text lines so far).</li>
          )}
          <li>Frames are deleted after {stats?.retention.max_age_minutes ?? 30} minutes.</li>
          <li>Tested only with people who agreed.</li>
        </ul>
      </aside>
    </section>
  )
}
