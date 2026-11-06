import { useState } from 'react';
import { Pressable, ScrollView, StyleSheet, Text, TextInput, View } from 'react-native';

import { serverStatus } from '../api';
import { DEFAULT_SETTINGS, Settings, serverUrl } from '../settings';
import { colors, radius, type } from '../theme';

// Where the laptop is: its Wi-Fi IP and ports. Saved on the phone.
export function SettingsScreen({ settings, onSave, onBack }: {
  settings: Settings;
  onSave: (s: Settings) => Promise<void>;
  onBack: () => void;
}) {
  const [host, setHost] = useState(settings.host);
  const [serverPort, setServerPort] = useState(String(settings.serverPort));
  const [mediaPort, setMediaPort] = useState(String(settings.mediaPort));
  const [result, setResult] = useState<string | null>(null);

  const current = (): Settings => ({
    host: host.trim() || DEFAULT_SETTINGS.host,
    serverPort: Number(serverPort) || DEFAULT_SETTINGS.serverPort,
    mediaPort: Number(mediaPort) || DEFAULT_SETTINGS.mediaPort,
  });

  const test = async () => {
    setResult('Testing…');
    const s = await serverStatus(serverUrl(current()));
    setResult(
      !s.reachable
        ? `Can't reach ${serverUrl(current())}. Is the server running with --host 0.0.0.0, the phone on the same Wi-Fi, and port ${current().serverPort} allowed in the firewall?`
        : `Server reachable. Camera ${s.cameraConnected ? 'connected' : 'not connected yet'}; speech ${s.speechReady ? 'ready' : 'loading'}; ${s.configured ? 'API key set' : 'no API key'}.`,
    );
  };

  const field = (label: string, value: string, onChange: (v: string) => void, hint: string, numeric = false) => (
    <View style={styles.field}>
      <Text style={[type.label, { color: colors.text }]}>{label}</Text>
      <TextInput
        value={value}
        onChangeText={onChange}
        keyboardType={numeric ? 'number-pad' : 'url'}
        autoCapitalize="none"
        autoCorrect={false}
        style={[type.body, styles.input]}
        accessibilityLabel={label}
      />
      <Text style={[type.caption, { color: colors.textMuted }]}>{hint}</Text>
    </View>
  );

  return (
    <ScrollView style={styles.screen} contentContainerStyle={styles.content} keyboardShouldPersistTaps="handled">
      <Pressable onPress={onBack} accessibilityRole="button" accessibilityLabel="Back" hitSlop={12}>
        <Text style={[type.label, { color: colors.accent }]}>← Back</Text>
      </Pressable>
      <Text style={[type.heading, { color: colors.text }]}>Settings</Text>
      {field('Laptop address', host, setHost, 'The laptop\'s Wi-Fi IP: run ipconfig on the laptop and look for "IPv4 Address".')}
      {field('Server port', serverPort, setServerPort, 'Basira server, started with: uvicorn app.main:app --host 0.0.0.0 --port 8100', true)}
      {field('Video port', mediaPort, setMediaPort, 'MediaMTX WebRTC port (8889 in infra/docker-compose.yml).', true)}
      <View style={styles.buttons}>
        <Pressable onPress={test} style={[styles.button, styles.secondary]} accessibilityRole="button">
          <Text style={[type.label, { color: colors.accent }]}>Test connection</Text>
        </Pressable>
        <Pressable onPress={async () => { await onSave(current()); onBack(); }} style={styles.button} accessibilityRole="button">
          <Text style={[type.label, { color: colors.accentInk }]}>Save</Text>
        </Pressable>
      </View>
      {result && <Text style={[type.body, { color: colors.textMuted }]}>{result}</Text>}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.bg },
  content: { padding: 24, paddingTop: 56, gap: 20 },
  field: { gap: 6 },
  input: { color: colors.text, backgroundColor: colors.surface, borderColor: colors.line, borderWidth: 1, borderRadius: radius.r12, paddingHorizontal: 16, paddingVertical: 12 },
  buttons: { flexDirection: 'row', gap: 12 },
  button: { flex: 1, alignItems: 'center', paddingVertical: 14, borderRadius: radius.full, backgroundColor: colors.accent },
  secondary: { backgroundColor: 'transparent', borderWidth: 1, borderColor: colors.accent },
});
