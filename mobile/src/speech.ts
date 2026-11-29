import { AudioPlayer, createAudioPlayer } from 'expo-audio';
import * as Speech from 'expo-speech';

const VOICES = { en: 'en-US', fr: 'fr-FR', ar: 'ar-SA' } as const;
type Language = keyof typeof VOICES;
// No sound from the server by then (network hiccup): the phone's own voice says it instead
const SERVER_VOICE_WAIT_MS = 6000;

let player: AudioPlayer | null = null;

function phoneVoice(text: string, language: Language) {
  Speech.speak(text, { language: VOICES[language], rate: 0.95 });
}

// Reads text aloud: with the server's Supertonic voice when `server` is given (the same voice on every
// phone, in English, French and Arabic), otherwise with the phone's own voice for the language
export function speak(text: string, language: Language | string, server?: string) {
  stopSpeaking();
  const lang: Language = language in VOICES ? (language as Language) : 'en';
  if (!server) {
    phoneVoice(text, lang);
    return;
  }
  const current = createAudioPlayer(`${server}/ask/speech?lang=${lang}&text=${encodeURIComponent(text)}`);
  player = current;
  const fallback = setTimeout(() => {
    if (player !== current) return;
    stopSpeaking();
    phoneVoice(text, lang);
  }, SERVER_VOICE_WAIT_MS);
  current.addListener('playbackStatusUpdate', status => {
    if (status.playing || status.didJustFinish) clearTimeout(fallback);
    if (status.didJustFinish && player === current) stopSpeaking();
  });
  current.play();
}

export function stopSpeaking() {
  Speech.stop();
  player?.remove();
  player = null;
}
