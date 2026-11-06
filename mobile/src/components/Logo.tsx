import Svg, { Circle, Path, Rect } from 'react-native-svg';

// The Basira mark (Figma "Logo / Mark"): an eye whose iris is a warm light, on a navy tile
export function LogoMark({ size = 40 }: { size?: number }) {
  return (
    <Svg width={size} height={size} viewBox="0 0 64 64" accessibilityLabel="Basira">
      <Rect width={64} height={64} rx={16} fill="#0B1220" />
      <Path d="M8 32C16 17.5 48 17.5 56 32C48 46.5 16 46.5 8 32Z" stroke="#FFC23D" strokeWidth={4} strokeLinejoin="round" fill="none" />
      <Circle cx={32} cy={32} r={9} fill="#FFC23D" />
      <Circle cx={32} cy={32} r={4} fill="#0B1220" />
      <Circle cx={35.2} cy={28.8} r={1.6} fill="#FFF8E6" />
    </Svg>
  );
}
