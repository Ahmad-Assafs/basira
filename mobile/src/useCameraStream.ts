import { useEffect, useRef, useState } from 'react';
import { MediaStream, mediaDevices } from 'react-native-webrtc';

import { publish, Publication } from './whip';

export type CameraState = 'starting' | 'live' | 'reconnecting' | 'error';

const RETRY_MS = 3000;

// Opens the back camera and keeps it published to MediaMTX, reconnecting when Wi-Fi or the server drops
export function useCameraStream(whipUrl: string | null) {
  const [state, setState] = useState<CameraState>('starting');
  const [error, setError] = useState<string | null>(null);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const publication = useRef<Publication | null>(null);

  useEffect(() => {
    if (!whipUrl) return;
    let cancelled = false;
    let retry: ReturnType<typeof setTimeout> | undefined;
    let local: MediaStream | null = null;

    const scheduleRetry = (message: string) => {
      if (cancelled) return;
      setError(message);
      setState('reconnecting');
      retry = setTimeout(connect, RETRY_MS);
    };

    async function connect() {
      if (cancelled) return;
      try {
        if (!local) {
          local = await mediaDevices.getUserMedia({
            audio: false, // The microphone stays free for questions
            video: { facingMode: 'environment', width: 1280, height: 720, frameRate: 15 }, // 15 fps: more bits per frame; the server samples 5
          });
          setStream(local);
        }
        await publication.current?.close();
        const pub = await publish(local, whipUrl!);
        if (cancelled) return void pub.close();
        publication.current = pub;
        pub.pc.addEventListener('connectionstatechange', () => {
          const s = pub.pc.connectionState;
          if (s === 'connected') {
            setState('live');
            setError(null);
          } else if ((s === 'failed' || s === 'disconnected') && publication.current === pub) {
            scheduleRetry('Video connection lost');
          }
        });
      } catch (e: any) {
        if (!local) {
          setState('error');
          setError(e?.message ?? 'Camera not available');
          return; // Permission denied: retrying won't help
        }
        scheduleRetry(e?.message ?? 'Could not start streaming');
      }
    }

    setState('starting');
    connect();
    return () => {
      cancelled = true;
      clearTimeout(retry);
      publication.current?.close();
      publication.current = null;
      local?.getTracks().forEach(t => t.stop());
      local?.release();
      setStream(null);
    };
  }, [whipUrl]);

  return { state, error, stream };
}
