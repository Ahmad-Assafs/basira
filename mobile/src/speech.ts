import * as Speech from 'expo-speech';

const VOICES = { en: 'en-US', fr: 'fr-FR', ar: 'ar-SA' } as const;

// Reads an answer aloud with the phone's own voice for its language (Android ships English, French and Arabic)
export function speak(text: string, language: keyof typeof VOICES | string) {
  Speech.stop();
  Speech.speak(text, { language: VOICES[language as keyof typeof VOICES] ?? 'en-US', rate: 0.95 });
}

export function stopSpeaking() {
  Speech.stop();
}
