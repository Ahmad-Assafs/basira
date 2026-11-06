// Basira design tokens, from the Figma file "Basira — Logo & UI" (same values as server/app/static/basira.css).
// Dark only on the phone: high contrast for low-vision users.
export const colors = {
  bg: '#0B1220',
  surface: '#131C2E',
  surface2: '#1B2740',
  line: '#2A3756',
  text: '#F4F6FB',
  textMuted: '#A7B1C8',
  accent: '#FFC23D',
  accentInk: '#1A1200',
  record: '#FF5C5C',
  warn: '#FF9F43',
  success: '#3DD68C',
  info: '#6AA7E8',
};

export const radius = { r12: 12, r20: 20, full: 999 };

export const type = {
  heading: { fontSize: 24, lineHeight: 32, fontWeight: '700' as const },
  title: { fontSize: 18, lineHeight: 26, fontWeight: '600' as const },
  answer: { fontSize: 22, lineHeight: 32, fontWeight: '500' as const },
  body: { fontSize: 16, lineHeight: 24 },
  label: { fontSize: 14, lineHeight: 20, fontWeight: '600' as const },
  caption: { fontSize: 13, lineHeight: 18 },
};
