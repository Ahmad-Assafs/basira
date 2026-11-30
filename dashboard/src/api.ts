import { useEffect, useState } from 'react'

// Shapes returned by the Basira server (see http://localhost:8100/docs)

export type DetectedObject = { label: string; confidence: number; position: 'left' | 'center' | 'right'; area: number }
export type TextItem = { text: string; confidence: number; language?: string }

export type Frame = {
  id: number
  timestamp: number
  captured_at: string
  reason: string
  enhancements: string[]
  metrics: { sharpness: number; brightness: number; contrast: number }
  analysis: { texts: TextItem[]; objects: DetectedObject[] } | null
  image_url: string
  annotated_url: string
  similarity?: number
}

export type StreamStatus = {
  connected: boolean
  fps: number
  width: number | null
  height: number | null
  last_frame_at: number | null
  error: string | null
}

export type FrameStats = {
  evaluated: number
  kept: number
  outcomes: Record<string, number>
  stored: number
  live_view: 'ok' | 'dark' | 'offline'
  faces_blurred: number | null // null: blurring is switched off
  sensitive_blurred: number | null // Text lines hidden on bank cards and IDs; null: switched off
  analysis: { ready: boolean; device: string; embeddings: { ready: boolean } } | null
  retention: { enabled: boolean; max_age_minutes: number; deleted: number }
}

export type AskStatus = { enabled?: boolean; configured?: boolean; model?: string; speech?: { ready: boolean; device: string | null } }

export type QA = {
  id: number
  asked_at: string
  question: string
  language: 'en' | 'fr' | 'ar'
  answer: string
  confidence: 'high' | 'medium' | 'low'
  rules_applied: string[]
  frames: { id: number; image_url: string }[]
  timings: Record<string, number>
  source: 'voice' | 'text'
}

export async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url)
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new Error(body?.detail ?? `Server answered ${response.status}`)
  }
  return response.json()
}

// Re-fetches `url` every `ms`; keeps the last good data when a request fails. A null url pauses polling.
export function usePoll<T>(url: string | null, ms: number) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!url) return
    let alive = true
    let timer: ReturnType<typeof setTimeout>
    const load = async () => {
      try {
        const next = await getJson<T>(url)
        if (alive) {
          setData(next)
          setError(null)
        }
      } catch (e) {
        if (alive) setError(e instanceof Error ? e.message : String(e))
      }
      if (alive) timer = setTimeout(load, ms)
    }
    load()
    return () => {
      alive = false
      clearTimeout(timer)
    }
  }, [url, ms])

  return { data, error }
}

export function ago(seconds: number): string {
  if (seconds < 60) return `${Math.max(0, Math.round(seconds))} s ago`
  const minutes = Math.round(seconds / 60)
  return minutes < 60 ? `${minutes} min ago` : `${Math.round(minutes / 60)} h ago`
}
