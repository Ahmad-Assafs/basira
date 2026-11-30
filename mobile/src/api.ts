import { FileSystemUploadType, uploadAsync } from 'expo-file-system/legacy';

// One question and its answer, as returned by the server (POST /ask, POST /ask/voice)
export type QA = {
  id: number;
  question: string;
  language: 'en' | 'fr' | 'ar';
  answer: string; // Exactly what to speak: the server has already applied the safety rules
  confidence: 'high' | 'medium' | 'low';
  rules_applied: string[]; // no_safety_claims, not_sure, service_error
  frames: { id: number; image_url: string }[];
  timings: Record<string, number>;
  source: 'voice' | 'text';
};

export type ServerStatus = {
  reachable: boolean;
  cameraConnected: boolean;
  speechReady: boolean;
  configured: boolean;
  liveView: 'ok' | 'dark' | 'offline' | null; // What the server sees right now (null: older server)
  voiceReady: boolean; // Supertonic loaded: answers are spoken by the server's voice
};

async function getJson(url: string, timeoutMs = 4000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(url, { signal: controller.signal });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await response.json();
  } finally {
    clearTimeout(timer);
  }
}

export async function serverStatus(base: string): Promise<ServerStatus> {
  try {
    const [stream, ask] = await Promise.all([getJson(`${base}/stream/status`), getJson(`${base}/ask/status`)]);
    return {
      reachable: true,
      cameraConnected: !!stream.connected,
      speechReady: !!ask.speech?.ready,
      configured: !!ask.configured,
      liveView: ask.live_view ?? null,
      voiceReady: !!ask.voice_ready,
    };
  } catch {
    return { reachable: false, cameraConnected: false, speechReady: false, configured: false, liveView: null, voiceReady: false };
  }
}

function parseAnswer(status: number, body: string): QA {
  let data: any;
  try {
    data = JSON.parse(body);
  } catch {
    throw new Error(`Server answered ${status} without JSON`);
  }
  if (status < 200 || status >= 300) throw new Error(data?.detail || `Server error ${status}`);
  return data as QA;
}

// Sends the recording as the raw request body, which is what /ask/voice expects
export async function askVoice(base: string, fileUri: string, mimeType = 'audio/mp4'): Promise<QA> {
  const result = await uploadAsync(`${base}/ask/voice`, fileUri, {
    httpMethod: 'POST',
    uploadType: FileSystemUploadType.BINARY_CONTENT,
    headers: { 'Content-Type': mimeType },
  });
  return parseAnswer(result.status, result.body);
}

export async function askText(base: string, question: string): Promise<QA> {
  const response = await fetch(`${base}/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  });
  return parseAnswer(response.status, await response.text());
}

// Proactive obstacle warning from the server, already worded in each language
export type ObstacleWarning = {
  id: number;
  label: string;
  position: 'left' | 'center' | 'right';
  distance_m: number | null;
  distance_at_most: boolean; // Cut off by the frame (close): the obstacle is nearer than distance_m
  text: Record<'en' | 'fr' | 'ar', string>;
};

// Without `after`, the server returns only the latest id, so old warnings aren't read out on connect
export async function warningsSince(base: string, after: number | null): Promise<{ last_id: number; warnings: ObstacleWarning[] }> {
  return getJson(`${base}/ask/warnings${after === null ? '' : `?after=${after}`}`, 2000);
}

export async function recentAnswers(base: string, limit = 10): Promise<QA[]> {
  return getJson(`${base}/ask/history?limit=${limit}`);
}
