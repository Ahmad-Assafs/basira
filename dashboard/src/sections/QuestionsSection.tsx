import { type QA, usePoll } from '../api'
import AnimatedContent from '../components/reactbits/AnimatedContent'

const LANGUAGE = { en: 'English', fr: 'Français', ar: 'العربية' }

// What each safety rule in server/app/assistant/safety.py did to the answer
const RULES: Record<string, { label: string; tone: string }> = {
  no_safety_claims: { label: 'Removed a "safe" claim', tone: 'warn' },
  not_sure: { label: 'Said not sure', tone: 'info' },
  too_dark: { label: 'Too dark to see', tone: 'warn' },
  camera_off: { label: 'Camera was off', tone: 'warn' },
  service_error: { label: 'Answer service failed', tone: 'live' },
}

const CONFIDENCE = { high: 'success', medium: 'info', low: 'warn' }

export function QuestionsSection({ onOpenFrame }: { onOpenFrame: (id: number) => void }) {
  const { data, error } = usePoll<QA[]>('/ask/history?limit=50', 4000)

  return (
    <section id="questions" className="questions" aria-labelledby="questions-title">
      <div className="section-head">
        <h2 id="questions-title" className="t-heading">Questions</h2>
        <p className="muted">What the user asked, what Basira answered, and the frames it looked at. Newest first.</p>
      </div>
      {error && !data && <p className="error" role="alert">{error}</p>}
      {data?.length === 0 && <p className="empty">No questions yet. Hold the yellow button in the phone app and ask one.</p>}

      <AnimatedContent distance={48} duration={0.7} stagger={0.05}>
        {data?.map(qa => (
          <article key={qa.id} className="qa">
            <header className="qa-head">
              <time className="t-caption muted" dateTime={qa.asked_at}>
                {new Date(qa.asked_at).toLocaleTimeString()}
              </time>
              <span className="pill" lang={qa.language}>{LANGUAGE[qa.language]}</span>
              <span className={`pill ${CONFIDENCE[qa.confidence]}`}>{qa.confidence} confidence</span>
              {qa.rules_applied.map(r => (
                <span key={r} className={`pill ${RULES[r]?.tone ?? ''}`}>{RULES[r]?.label ?? r}</span>
              ))}
              <span className="t-caption muted timing">
                {qa.source === 'voice' ? 'Spoken' : 'Typed'}, answered in {((qa.timings.total_ms ?? 0) / 1000).toFixed(1)} s
              </span>
            </header>
            <p className="question t-title" lang={qa.language} dir="auto">{qa.question || '(nothing heard)'}</p>
            <p className="answer t-answer" lang={qa.language} dir="auto">{qa.answer}</p>
            {qa.frames.length > 0 && (
              <div className="qa-frames">
                {qa.frames.map(f => (
                  <button key={f.id} type="button" className="mini" onClick={() => onOpenFrame(f.id)} aria-label={`Open frame ${f.id}`}>
                    <img src={f.image_url} alt="" loading="lazy" onError={e => e.currentTarget.classList.add('gone')} />
                  </button>
                ))}
              </div>
            )}
          </article>
        ))}
      </AnimatedContent>
    </section>
  )
}
