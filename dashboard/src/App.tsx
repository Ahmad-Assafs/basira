import { useState } from 'react'

import { type AskStatus, type FrameStats, type StreamStatus, usePoll } from './api'
import { LiveSection } from './sections/LiveSection'
import { MemorySection } from './sections/MemorySection'
import { QuestionsSection } from './sections/QuestionsSection'
import { TopBar } from './sections/TopBar'

export default function App() {
  const stream = usePoll<StreamStatus>('/stream/status', 2000)
  const stats = usePoll<FrameStats>('/frames/stats', 2000)
  const ask = usePoll<AskStatus>('/ask/status', 5000)
  // Shared so a question's frame can be opened in the memory inspector
  const [selected, setSelected] = useState<number | null>(null)

  const offline = stream.error !== null && stream.data === null
  return (
    <>
      <a className="skip" href="#memory">Skip to stored frames</a>
      <TopBar stream={stream.data} stats={stats.data} ask={ask.data} offline={offline} />
      <main>
        {offline && (
          <p className="banner" role="alert">
            Can't reach the Basira server on port 8100. Start it with <code>uvicorn app.main:app --port 8100</code> in{' '}
            <code>server/</code>, then this page updates by itself.
          </p>
        )}
        <LiveSection stream={stream.data} stats={stats.data} />
        <MemorySection
          retentionMinutes={stats.data?.retention.max_age_minutes ?? 30}
          stored={stats.data?.stored ?? null}
          selected={selected}
          onSelect={setSelected}
        />
        <QuestionsSection onOpenFrame={id => {
          setSelected(id)
          document.getElementById('memory')?.scrollIntoView({ behavior: 'smooth' })
        }} />
      </main>
    </>
  )
}
