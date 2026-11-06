import AsyncStorage from '@react-native-async-storage/async-storage';
import { useCallback, useEffect, useState } from 'react';

// Where the laptop running Basira is. The phone must be on the same Wi-Fi.
export type Settings = {
  host: string; // The laptop's Wi-Fi IP, from `ipconfig`
  serverPort: number; // Basira server (uvicorn --host 0.0.0.0 --port 8100)
  mediaPort: number; // MediaMTX WebRTC (WHIP) port
};

export const DEFAULT_SETTINGS: Settings = { host: '192.168.10.137', serverPort: 8100, mediaPort: 8889 };
const KEY = 'basira.settings';

export const serverUrl = (s: Settings) => `http://${s.host}:${s.serverPort}`;
export const whipUrl = (s: Settings) => `http://${s.host}:${s.mediaPort}/live/whip`;

export function useSettings() {
  const [settings, setSettings] = useState<Settings | null>(null);

  useEffect(() => {
    AsyncStorage.getItem(KEY)
      .then(raw => setSettings(raw ? { ...DEFAULT_SETTINGS, ...JSON.parse(raw) } : DEFAULT_SETTINGS))
      .catch(() => setSettings(DEFAULT_SETTINGS));
  }, []);

  const save = useCallback(async (next: Settings) => {
    setSettings(next);
    await AsyncStorage.setItem(KEY, JSON.stringify(next));
  }, []);

  return { settings, save };
}
