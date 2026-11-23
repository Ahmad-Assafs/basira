import type { AskStatus, FrameStats, StreamStatus } from '../api'

type Props = { stream: StreamStatus | null; stats: FrameStats | null; ask: AskStatus | null; offline: boolean }

export function TopBar({ stream, stats, ask, offline }: Props) {
  const camera = offline ? <span className="pill warn">Server offline</span>
    : !stream?.connected ? <span className="pill">No camera</span>
    : stats?.live_view === 'dark' ? <span className="pill warn">Too dark to see</span>
    : <span className="pill live">Camera live</span>
  const answers = !ask ? null
    : ask.enabled === false ? <span className="pill">Assistant off</span>
    : !ask.configured ? <span className="pill warn">No API key</span>
    : <span className={`pill ${ask.speech?.ready ? 'success' : ''}`}>{ask.speech?.ready ? 'Answers ready' : 'Speech loading'}</span>

  return (
    <header className="topbar">
      <a className="lockup" href="#live" aria-label="Basira, back to top">
        <img src="/logo-mark.svg" alt="" />
        <span className="name">Basira</span>
        <span className="name-ar" lang="ar">بصيرة</span>
      </a>
      <nav aria-label="Sections">
        <a href="#live">Live</a>
        <a href="#memory">Memory</a>
        <a href="#questions">Questions</a>
      </nav>
      <div className="pills" aria-live="polite">
        {camera}
        {answers}
      </div>
    </header>
  )
}
