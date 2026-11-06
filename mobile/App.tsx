import { StatusBar } from 'expo-status-bar';
import { useState } from 'react';
import { ActivityIndicator, View } from 'react-native';

import { AskScreen } from './src/screens/AskScreen';
import { SettingsScreen } from './src/screens/SettingsScreen';
import { useSettings } from './src/settings';
import { colors } from './src/theme';

export default function App() {
  const { settings, save } = useSettings();
  const [screen, setScreen] = useState<'ask' | 'settings'>('ask');

  return (
    <View style={{ flex: 1, backgroundColor: colors.bg }}>
      <StatusBar style="light" />
      {!settings ? (
        <ActivityIndicator style={{ flex: 1 }} color={colors.accent} />
      ) : screen === 'ask' ? (
        <AskScreen settings={settings} onOpenSettings={() => setScreen('settings')} />
      ) : (
        <SettingsScreen settings={settings} onSave={save} onBack={() => setScreen('ask')} />
      )}
    </View>
  );
}
