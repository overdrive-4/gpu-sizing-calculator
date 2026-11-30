// 입력값 ↔ URL 쿼리 문자열 (공유 링크용). 기본값과 같은 항목은 생략한다.
import { DEFAULT_INPUT } from './defaults';
import type { SizingInput } from './types';
import { sanitizeInput } from './validate';

type Flat = Record<string, string | number | boolean | null>;

const CUSTOM_PREFIX = 'm_';

function flatten(input: SizingInput): Flat {
  const { custom, ...rest } = input;
  const flat: Flat = { ...rest };
  for (const [k, v] of Object.entries(custom)) flat[CUSTOM_PREFIX + k] = v;
  return flat;
}

export function inputToQuery(input: SizingInput): string {
  const flat = flatten(input);
  const def = flatten(DEFAULT_INPUT);
  const params = new URLSearchParams();
  for (const [k, v] of Object.entries(flat)) {
    if (v === def[k]) continue;
    params.set(k, v == null ? '' : String(v));
  }
  return params.toString();
}

function parseValue(raw: string, template: unknown): unknown {
  if (typeof template === 'number') {
    if (raw === '') return null; // 기본값이 숫자인 nullable 필드 (예: rackPowerKw)
    const n = Number(raw);
    return Number.isFinite(n) ? n : template;
  }
  if (typeof template === 'boolean') return raw === 'true';
  if (template === null) {
    if (raw === '') return null;
    const n = Number(raw);
    return Number.isFinite(n) ? n : raw;
  }
  return raw;
}

/** 숫자/문자 모두 가능한 nullable 필드 (null 템플릿으로는 타입을 알 수 없음) */
const NULLABLE_STRING_KEYS = new Set(['preferredGpuId']);

export function queryToInput(query: string): SizingInput {
  const params = new URLSearchParams(query);
  const out: SizingInput = structuredClone(DEFAULT_INPUT);
  const top = out as unknown as Record<string, unknown>;
  const custom = out.custom as unknown as Record<string, unknown>;
  for (const [k, raw] of params.entries()) {
    if (k.startsWith(CUSTOM_PREFIX)) {
      const key = k.slice(CUSTOM_PREFIX.length);
      if (key in custom) custom[key] = parseValue(raw, custom[key]);
    } else if (k in top && k !== 'custom') {
      top[k] = NULLABLE_STRING_KEYS.has(k) ? (raw === '' ? null : raw) : parseValue(raw, top[k]);
    }
  }
  return sanitizeInput(out);
}
