import { BYTES_PER_GB } from './constants';

export function toGB(bytes: number): number {
  return bytes / BYTES_PER_GB;
}

export function fmtGB(bytes: number, digits = 1): string {
  const gb = toGB(bytes);
  if (gb >= 1000) return `${(gb / 1000).toFixed(2)} TB`;
  return `${gb.toFixed(digits)} GB`;
}

export function fmtNum(n: number, digits = 0): string {
  return n.toLocaleString('ko-KR', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function fmtKw(watts: number | null): string {
  if (watts == null) return '확인 필요';
  return `${(watts / 1000).toFixed(1)} kW`;
}
