// Publishes the camera to MediaMTX with WHIP (WebRTC-HTTP Ingestion Protocol): one HTTP POST carries
// our SDP offer, the response carries MediaMTX's answer, then video flows over WebRTC.
import { MediaStream, RTCPeerConnection, RTCRtpSender, RTCSessionDescription } from 'react-native-webrtc';

export type Publication = { pc: RTCPeerConnection; close: () => Promise<void> };

// The server decodes H.264 (not VP8/VP9/AV1 from every phone), and every phone encodes it in hardware
function preferH264(transceiver: { setCodecPreferences: (codecs: any[]) => void }) {
  try {
    const codecs = RTCRtpSender.getCapabilities('video')?.codecs ?? [];
    const h264 = codecs.filter(c => c.mimeType.toLowerCase() === 'video/h264');
    if (h264.length) transceiver.setCodecPreferences(h264);
  } catch {
    // Older devices without codec preferences: MediaMTX still accepts the offer, the server may not decode it
  }
}

// WebRTC's default drops the resolution first when bandwidth or CPU is short (we saw 352x640),
// which makes signs unreadable for OCR. The server samples only 5 frames a second, so give up
// frame rate instead, and allow enough bitrate for 720p.
async function keepResolution(sender: RTCRtpSender) {
  try {
    const params = sender.getParameters();
    params.degradationPreference = 'maintain-resolution';
    params.encodings.forEach(e => (e.maxBitrate = 2_500_000));
    await sender.setParameters(params);
  } catch {
    // Not supported on this device: the stream still works at whatever resolution WebRTC picks
  }
}

// MediaMTX's WHIP endpoint doesn't take trickled candidates, so send the offer once they're gathered
function iceGathered(pc: RTCPeerConnection, timeoutMs = 2500): Promise<void> {
  return new Promise(resolve => {
    if (pc.iceGatheringState === 'complete') return resolve();
    const timer = setTimeout(resolve, timeoutMs); // Host candidates on Wi-Fi come within milliseconds
    pc.addEventListener('icegatheringstatechange', () => {
      if (pc.iceGatheringState === 'complete') {
        clearTimeout(timer);
        resolve();
      }
    });
  });
}

function resolveLocation(whipUrl: string, location: string | null): string | null {
  if (!location) return null;
  if (/^https?:\/\//.test(location)) return location;
  const origin = whipUrl.match(/^https?:\/\/[^/]+/)?.[0] ?? '';
  return origin + (location.startsWith('/') ? location : `/${location}`);
}

export async function publish(stream: MediaStream, whipUrl: string): Promise<Publication> {
  const pc = new RTCPeerConnection({ iceServers: [] }); // Same Wi-Fi: no STUN/TURN needed
  const track = stream.getVideoTracks()[0];
  if (!track) throw new Error('No camera track');
  const transceiver = pc.addTransceiver(track, { direction: 'sendonly', streams: [stream] });
  preferH264(transceiver);

  const offer = await pc.createOffer({});
  await pc.setLocalDescription(offer);
  await iceGathered(pc);

  let response: Response;
  try {
    response = await fetch(whipUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/sdp' },
      body: pc.localDescription?.sdp ?? '',
    });
  } catch (error) {
    pc.close();
    throw new Error(`Can't reach the streaming server at ${whipUrl}`);
  }
  if (response.status !== 201) {
    pc.close();
    throw new Error(`Streaming server refused the camera (HTTP ${response.status})`);
  }
  const session = resolveLocation(whipUrl, response.headers.get('Location'));
  await pc.setRemoteDescription(new RTCSessionDescription({ type: 'answer', sdp: await response.text() }));
  await keepResolution(transceiver.sender);

  return {
    pc,
    close: async () => {
      pc.close();
      if (session) await fetch(session, { method: 'DELETE' }).catch(() => undefined); // Tell MediaMTX we left
    },
  };
}
