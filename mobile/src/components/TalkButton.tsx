import { ActivityIndicator, Pressable, StyleSheet, Text, View } from 'react-native';
import Svg, { Path } from 'react-native-svg';

import { colors, type } from '../theme';

export type TalkState = 'idle' | 'listening' | 'thinking';

const LABEL: Record<TalkState, string> = {
  idle: 'Hold to ask',
  listening: 'Listening… release to send',
  thinking: 'Thinking…',
};

function Mic({ color }: { color: string }) {
  return (
    <Svg width={64} height={64} viewBox="0 0 24 24" fill="none" stroke={color} strokeWidth={2} strokeLinecap="round" strokeLinejoin="round">
      <Path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" />
      <Path d="M19 10v2a7 7 0 0 1-14 0v-2" />
      <Path d="M12 19v3" />
    </Svg>
  );
}

// Figma component "Talk button": hold to record a question, release to send it
export function TalkButton({ state, onPressIn, onPressOut, disabled }: {
  state: TalkState;
  onPressIn: () => void;
  onPressOut: () => void;
  disabled?: boolean;
}) {
  const fill = state === 'listening' ? colors.record : state === 'thinking' ? colors.surface2 : colors.accent;
  return (
    <View style={styles.wrap}>
      <Pressable
        onPressIn={onPressIn}
        onPressOut={onPressOut}
        disabled={disabled || state === 'thinking'}
        accessibilityRole="button"
        accessibilityLabel={LABEL[state]}
        accessibilityHint="Hold, ask your question, then release"
        style={({ pressed }) => [
          styles.circle,
          { backgroundColor: fill, transform: [{ scale: pressed ? 0.96 : 1 }] },
          state === 'listening' && styles.listening,
          state === 'idle' && styles.glow,
          disabled && { opacity: 0.4 },
        ]}
      >
        {state === 'thinking' ? <ActivityIndicator size="large" color={colors.text} /> : <Mic color={state === 'idle' ? colors.accentInk : colors.text} />}
      </Pressable>
      <Text style={[type.title, { color: colors.text }]}>{LABEL[state]}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  wrap: { alignItems: 'center', gap: 16 },
  circle: { width: 168, height: 168, borderRadius: 84, alignItems: 'center', justifyContent: 'center' },
  glow: { shadowColor: colors.accent, shadowOpacity: 0.5, shadowRadius: 30, elevation: 12 },
  listening: { borderWidth: 12, borderColor: 'rgba(255, 92, 92, 0.35)' },
});
