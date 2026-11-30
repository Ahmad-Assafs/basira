import { activateKeepAwakeAsync, deactivateKeepAwake } from 'expo-keep-awake';
import { useCallback, useEffect, useRef, useState } from 'react';
import { PermissionsAndroid, Platform, Pressable, ScrollView, StyleSheet, Text, TextInput, Vibration, View } from 'react-native';
import { RTCView } from 'react-native-webrtc';

import { askText, askVoice, QA, recentAnswers, serverStatus, ServerStatus, warningsSince } from '../api';
import { AnswerCard } from '../components/AnswerCard';
import { LogoMark } from '../components/Logo';
import { Pill } from '../components/Pill';
import { TalkButton, TalkState } from '../components/TalkButton';
import { Settings, serverUrl, whipUrl } from '../settings';
import { speak, stopSpeaking } from '../speech';
import { colors, radius, type } from '../theme';
import { useCameraStream } from '../useCameraStream';
import { useQuestionRecorder } from '../useQuestionRecorder';

const KEEP_AWAKE_TAG = 'basira-camera';
const WARNING_POLL_MS = 1000;

// The Figma screen "Ask — Mobile", plus the live camera that streams to the laptop
// Where the obstacle is, felt without listening: one short buzz left, one long ahead, two short right.
// 150 ms buzzes were easy to miss while the warning was being spoken
const BUZZ: Record<string, number[]> = { left: [0, 350], center: [0, 900], right: [0, 350, 200, 350] };
// Android needs VIBRATE in the manifest (app.json); an APK built before it was added just stays silent
const canVibrate =
  Platform.OS === 'android'
    ? PermissionsAndroid.check('android.permission.VIBRATE' as never).catch(() => false)
    : Promise.resolve(true);

export function AskScreen({ settings, onOpenSettings }: { settings: Settings; onOpenSettings: () => void }) {
  // The screen must stay on while the camera streams. Not the useKeepAwake hook: on Android its
  // promise rejects ("Call to function 'ExpoKeepAwake…' has been rejected") when the activity is
  // paused or gone, e.g. on opening Settings, which shows as an uncaught error
  useEffect(() => {
    activateKeepAwakeAsync(KEEP_AWAKE_TAG).catch(() => undefined);
    return () => {
      deactivateKeepAwake(KEEP_AWAKE_TAG).catch(() => undefined);
    };
  }, []);
  const base = serverUrl(settings);
  const camera = useCameraStream(whipUrl(settings));
  const recorder = useQuestionRecorder();
  const [talk, setTalk] = useState<TalkState>('idle');
  const [answers, setAnswers] = useState<QA[]>([]);
  const [message, setMessage] = useState<string | null>(null);
  const [text, setText] = useState('');
  const [status, setStatus] = useState<ServerStatus | null>(null);
  // Server voice once it has loaded; until then (or if it can't) the phone's own voices
  const voiceRef = useRef<string | undefined>(undefined);
  voiceRef.current = status?.voiceReady ? base : undefined;
  // Read by the warning poller without restarting it on every change
  const talkRef = useRef(talk);
  talkRef.current = talk;
  const languageRef = useRef<'en' | 'fr' | 'ar'>('en');
  languageRef.current = answers[0]?.language ?? 'en';

  // Proactive warnings (bonus): speak obstacles the server spots, without being asked
  useEffect(() => {
    let alive = true;
    let after: number | null = null;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const { last_id, warnings } = await warningsSince(base, after);
        after = last_id;
        const latest = warnings[warnings.length - 1];
        // Not while recording a question: the warning would end up in the recording
        if (alive && latest && talkRef.current !== 'listening') {
          const text = latest.text[languageRef.current];
          setMessage(text);
          speak(text, languageRef.current, voiceRef.current);
          // The card notice is not an obstacle: no buzz, whose patterns mean "something is in your way"
          if (latest.label !== 'card' && (await canVibrate)) Vibration.vibrate(BUZZ[latest.position] ?? BUZZ.center);
        }
      } catch {
        // Server unreachable: the status pill already says so
      }
      if (alive) timer = setTimeout(poll, WARNING_POLL_MS);
    };
    poll();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [base]);

  useEffect(() => {
    let alive = true;
    const refresh = () => serverStatus(base).then(s => alive && setStatus(s));
    refresh();
    const timer = setInterval(refresh, 5000);
    recentAnswers(base, 5).then(items => alive && setAnswers(items)).catch(() => undefined);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, [base]);

  const handle = useCallback(async (request: Promise<QA>) => {
    setTalk('thinking');
    setMessage(null);
    try {
      const qa = await request;
      setAnswers(previous => [qa, ...previous.filter(a => a.id !== qa.id)].slice(0, 20));
      speak(qa.answer, qa.language, voiceRef.current);
    } catch (e: any) {
      setMessage(e?.message ?? 'Something went wrong');
      speak("Sorry, I couldn't get an answer. Please try again.", 'en');
    } finally {
      setTalk('idle');
    }
  }, []);

  const onPressIn = useCallback(async () => {
    if (talk !== 'idle') return;
    stopSpeaking();
    try {
      await recorder.start();
      setTalk('listening');
    } catch (e: any) {
      setMessage(`Microphone not available: ${e?.message ?? e}`);
    }
  }, [talk, recorder]);

  const onPressOut = useCallback(async () => {
    if (talk !== 'listening') return;
    const uri = await recorder.stop();
    if (!uri) {
      setTalk('idle');
      setMessage('Hold the button while you speak.');
      return;
    }
    handle(askVoice(base, uri));
  }, [talk, recorder, base, handle]);

  const sendText = () => {
    const question = text.trim();
    if (!question || talk !== 'idle') return;
    setText('');
    handle(askText(base, question));
  };

  const cameraPill =
    camera.state === 'live' && status?.liveView === 'dark' ? <Pill tone="warn" label="Too dark to see" /> :
    camera.state === 'live' ? <Pill tone="live" label="Camera live" /> :
    camera.state === 'error' ? <Pill tone="warn" label="Camera off" /> :
    <Pill label={camera.state === 'starting' ? 'Starting camera' : 'Reconnecting…'} />;
  const serverPill = !status ? <Pill label="Checking server" /> :
    !status.reachable ? <Pill tone="warn" label="Server unreachable" /> :
    !status.configured ? <Pill tone="warn" label="No API key" /> :
    <Pill tone="success" label={status.speechReady ? 'Server ready' : 'Server loading'} />;

  return (
    <ScrollView style={styles.screen} contentContainerStyle={styles.content} keyboardShouldPersistTaps="handled">
      <View style={styles.header}>
        <View style={styles.brand}>
          <LogoMark size={36} />
          <Text style={[type.title, { color: colors.text }]}>Basira</Text>
        </View>
        <Pressable onPress={onOpenSettings} accessibilityRole="button" accessibilityLabel="Settings" hitSlop={12}>
          <Text style={[type.label, { color: colors.accent }]}>Settings</Text>
        </Pressable>
      </View>
      <View style={styles.pills}>{cameraPill}{serverPill}</View>

      <View style={styles.preview} accessible accessibilityLabel="Camera preview">
        {camera.stream ? (
          <RTCView streamURL={camera.stream.toURL()} objectFit="cover" style={StyleSheet.absoluteFill} />
        ) : (
          <Text style={[type.caption, styles.muted]}>{camera.error ?? 'Opening the camera…'}</Text>
        )}
      </View>
      {camera.error && camera.state !== 'live' && <Text style={[type.caption, { color: colors.warn }]}>{camera.error}</Text>}

      <View style={styles.hero}>
        <TalkButton state={talk} onPressIn={onPressIn} onPressOut={onPressOut} disabled={recorder.allowed === false} />
        <View style={styles.pills}>
          <Pill label="English" /><Pill label="Français" /><Pill label="العربية" />
        </View>
        {recorder.allowed === false && <Text style={[type.caption, { color: colors.warn }]}>Allow the microphone in Android settings to ask by voice.</Text>}
      </View>

      <View style={styles.bar}>
        <TextInput
          value={text}
          onChangeText={setText}
          onSubmitEditing={sendText}
          placeholder="…or type a question"
          placeholderTextColor={colors.textMuted}
          returnKeyType="send"
          style={[type.body, styles.input]}
          accessibilityLabel="Type a question"
        />
        <Pressable onPress={sendText} style={styles.send} accessibilityRole="button" accessibilityLabel="Ask">
          <Text style={{ color: colors.accentInk, fontSize: 20, fontWeight: '700' }}>→</Text>
        </Pressable>
      </View>
      {message && <Text style={[type.label, { color: colors.warn, textAlign: 'center' }]}>{message}</Text>}

      <Text style={[type.title, { color: colors.text, marginTop: 8 }]}>Latest answers</Text>
      {answers.length === 0 ? (
        <View style={styles.empty}><Text style={[type.body, styles.muted]}>No questions yet. Hold the button and ask.</Text></View>
      ) : (
        answers.map(qa => <AnswerCard key={qa.id} qa={qa} onPlay={() => speak(qa.answer, qa.language, voiceRef.current)} />)
      )}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.bg },
  content: { padding: 24, paddingTop: 56, gap: 20 },
  header: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' },
  brand: { flexDirection: 'row', alignItems: 'center', gap: 10 },
  pills: { flexDirection: 'row', flexWrap: 'wrap', gap: 8, justifyContent: 'center' },
  preview: {
    aspectRatio: 16 / 9, borderRadius: 14, overflow: 'hidden', backgroundColor: colors.surface2,
    borderWidth: 1, borderColor: colors.line, alignItems: 'center', justifyContent: 'center',
  },
  muted: { color: colors.textMuted },
  hero: { alignItems: 'center', gap: 16, paddingVertical: 8 },
  bar: {
    flexDirection: 'row', alignItems: 'center', gap: 12, paddingLeft: 20, padding: 8,
    borderRadius: radius.full, backgroundColor: colors.surface, borderWidth: 1, borderColor: colors.line,
  },
  input: { flex: 1, color: colors.text, paddingVertical: 8 },
  send: { width: 48, height: 48, borderRadius: 24, backgroundColor: colors.accent, alignItems: 'center', justifyContent: 'center' },
  empty: { backgroundColor: colors.surface, borderRadius: radius.r20, borderWidth: 1, borderColor: colors.line, padding: 24, alignItems: 'center' },
});
