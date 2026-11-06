import { Pressable, StyleSheet, Text, View } from 'react-native';

import type { QA } from '../api';
import { colors, radius, type } from '../theme';
import { Pill, Tone } from './Pill';

const CONFIDENCE: Record<QA['confidence'], [Tone, string]> = {
  high: ['success', 'High confidence'],
  medium: ['info', 'Medium confidence'],
  low: ['warn', 'Not sure'],
};

// Figma component "Answer card" (EN / EN + safety note / AR right-to-left)
export function AnswerCard({ qa, onPlay }: { qa: QA; onPlay: () => void }) {
  const rtl = qa.language === 'ar';
  const align = { textAlign: rtl ? ('right' as const) : ('left' as const), writingDirection: rtl ? ('rtl' as const) : ('ltr' as const) };
  const [tone, confidence] = CONFIDENCE[qa.confidence] ?? CONFIDENCE.low;
  const total = qa.timings?.total_ms ? ` · ${(qa.timings.total_ms / 1000).toFixed(1)} s` : '';
  return (
    <View style={styles.card} accessible accessibilityLabel={`${qa.question}. ${qa.answer}`}>
      <Text style={[type.body, styles.muted, align]}>{qa.question || '(nothing heard)'}</Text>
      <Text style={[rtl ? styles.answerAr : type.answer, { color: colors.text }, align]}>{qa.answer}</Text>
      <View style={[styles.row, rtl && { flexDirection: 'row-reverse' }]}>
        <Pill label={qa.language.toUpperCase()} />
        <Pill label={confidence} tone={tone} />
        <Pill label={`${qa.source}${total}`} />
        <Pressable onPress={onPlay} accessibilityRole="button" accessibilityLabel="Read this answer aloud" style={styles.play}>
          <Text style={[type.label, { color: colors.accent }]}>🔊 Play</Text>
        </Pressable>
      </View>
      {qa.rules_applied.includes('no_safety_claims') && (
        <View style={styles.note}>
          <Text style={[type.caption, { color: colors.warn }]}>⚠ Safety rule applied: Basira never says something is safe.</Text>
        </View>
      )}
      {qa.rules_applied.includes('service_error') && (
        <View style={styles.note}>
          <Text style={[type.caption, { color: colors.warn }]}>Couldn't reach the answer model. Ask again in a moment.</Text>
        </View>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  card: { backgroundColor: colors.surface, borderColor: colors.line, borderWidth: 1, borderRadius: radius.r20, padding: 20, gap: 12 },
  muted: { color: colors.textMuted },
  answerAr: { fontSize: 22, lineHeight: 36, fontWeight: '600' },
  row: { flexDirection: 'row', flexWrap: 'wrap', gap: 8, alignItems: 'center' },
  play: { paddingHorizontal: 12, paddingVertical: 4, borderRadius: radius.full, borderWidth: 1, borderColor: colors.line },
  note: { borderWidth: 1, borderColor: colors.warn, borderRadius: radius.r12, backgroundColor: colors.surface2, paddingHorizontal: 12, paddingVertical: 8 },
});
