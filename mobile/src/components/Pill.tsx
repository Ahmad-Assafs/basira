import { StyleSheet, Text, View } from 'react-native';

import { colors, radius, type } from '../theme';

export type Tone = 'neutral' | 'success' | 'warn' | 'info' | 'live';

const TONE: Record<Tone, string> = {
  neutral: colors.textMuted,
  success: colors.success,
  warn: colors.warn,
  info: colors.info,
  live: colors.record,
};

// Figma component "Pill"
export function Pill({ label, tone = 'neutral' }: { label: string; tone?: Tone }) {
  return (
    <View style={styles.pill} accessible accessibilityLabel={label}>
      <View style={[styles.dot, { backgroundColor: TONE[tone] }]} />
      <Text style={[type.label, { color: TONE[tone] }]}>{label}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  pill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: radius.full,
    backgroundColor: colors.surface2,
  },
  dot: { width: 8, height: 8, borderRadius: 4 },
});
