import { RecordingPresets, requestRecordingPermissionsAsync, setAudioModeAsync, useAudioRecorder } from 'expo-audio';
import { useCallback, useEffect, useState } from 'react';

// Records a spoken question while the talk button is held. The file is AAC in an .m4a container,
// which the server decodes with PyAV.
export function useQuestionRecorder() {
  const recorder = useAudioRecorder(RecordingPresets.HIGH_QUALITY);
  const [allowed, setAllowed] = useState<boolean | null>(null);
  const [recording, setRecording] = useState(false);

  useEffect(() => {
    requestRecordingPermissionsAsync().then(r => setAllowed(r.granted)).catch(() => setAllowed(false));
  }, []);

  const start = useCallback(async () => {
    await setAudioModeAsync({ allowsRecording: true, playsInSilentMode: true });
    await recorder.prepareToRecordAsync();
    recorder.record();
    setRecording(true);
  }, [recorder]);

  // Returns the recording's file URI, or null if it was too short to contain a question
  const stop = useCallback(async (): Promise<string | null> => {
    if (!recorder.isRecording) {
      setRecording(false);
      return null;
    }
    const duration = recorder.currentTime;
    await recorder.stop();
    setRecording(false);
    // Back to playback mode so the spoken answer comes out of the loudspeaker
    await setAudioModeAsync({ allowsRecording: false, playsInSilentMode: true });
    return duration < 0.4 ? null : recorder.uri;
  }, [recorder]);

  return { allowed, recording, start, stop };
}
