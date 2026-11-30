// 입력값 정규화: 폼 입력·URL 쿼리 어느 쪽에서 들어와도 계산에 쓰기 전에 범위를 맞춘다.
import { OPTIMIZER_LABEL, PRECISION_LABEL, USE_CASE_LABEL } from './constants';
import { DEFAULT_INPUT } from './defaults';
import type { SizingInput } from './types';

/** 숫자 필드별 최솟값. 0이나 음수가 들어가면 KV 캐시·속도가 음수/Infinity가 된다. */
export const INPUT_MIN = {
  contextLength: 1,
  concurrentUsers: 1,
  targetTokensPerSec: 0.1,
  batchSize: 1,
  seqLength: 1,
  loraRank: 1,
  hpcDataGb: 1,
  rackPowerKw: 0.1,
  custom: {
    params_b: 0.001,
    num_layers: 1,
    hidden_size: 1,
    num_attention_heads: 1,
    num_kv_heads: 1,
    active_params_b: 0.001,
  },
} as const;

/** 정수여야 하는 필드 */
const INTEGER_KEYS = new Set([
  'contextLength',
  'concurrentUsers',
  'batchSize',
  'seqLength',
  'loraRank',
  'num_layers',
  'hidden_size',
  'num_attention_heads',
  'num_kv_heads',
]);

function clampNum(key: string, v: unknown, min: number, fallback: number): number {
  const n = typeof v === 'number' && Number.isFinite(v) ? v : fallback;
  const rounded = INTEGER_KEYS.has(key) ? Math.round(n) : n;
  return Math.max(min, rounded);
}

/** 선택 입력: 0 이하나 숫자가 아닌 값은 "입력 안 함"(null)으로 본다. */
function clampNullable(key: string, v: unknown, min: number): number | null {
  if (typeof v !== 'number' || !Number.isFinite(v) || v <= 0) return null;
  return clampNum(key, v, min, min);
}

function oneOf<T extends string>(v: unknown, allowed: readonly T[], fallback: T): T {
  return allowed.includes(v as T) ? (v as T) : fallback;
}

export function sanitizeInput(input: SizingInput): SizingInput {
  const d = DEFAULT_INPUT;
  const c = input.custom ?? d.custom;
  const m = INPUT_MIN.custom;
  return {
    ...input,
    useCase: oneOf(input.useCase, Object.keys(USE_CASE_LABEL) as SizingInput['useCase'][], d.useCase),
    precision: oneOf(input.precision, Object.keys(PRECISION_LABEL) as SizingInput['precision'][], d.precision),
    kvPrecision: oneOf(input.kvPrecision, ['BF16', 'FP8', 'FP32'] as const, d.kvPrecision),
    optimizer: oneOf(input.optimizer, Object.keys(OPTIMIZER_LABEL) as SizingInput['optimizer'][], d.optimizer),
    formFactor: oneOf(input.formFactor, ['any', 'PCIe', 'SXM'] as const, d.formFactor),
    cooling: oneOf(input.cooling, ['air', 'liquid'] as const, d.cooling),
    budgetTier: input.budgetTier === 1 || input.budgetTier === 2 || input.budgetTier === 3 ? input.budgetTier : null,
    contextLength: clampNum('contextLength', input.contextLength, INPUT_MIN.contextLength, d.contextLength),
    concurrentUsers: clampNum('concurrentUsers', input.concurrentUsers, INPUT_MIN.concurrentUsers, d.concurrentUsers),
    targetTokensPerSec: clampNullable('targetTokensPerSec', input.targetTokensPerSec, INPUT_MIN.targetTokensPerSec),
    batchSize: clampNum('batchSize', input.batchSize, INPUT_MIN.batchSize, d.batchSize),
    seqLength: clampNum('seqLength', input.seqLength, INPUT_MIN.seqLength, d.seqLength),
    loraRank: clampNum('loraRank', input.loraRank, INPUT_MIN.loraRank, d.loraRank),
    hpcDataGb: clampNum('hpcDataGb', input.hpcDataGb, INPUT_MIN.hpcDataGb, d.hpcDataGb),
    rackPowerKw: clampNullable('rackPowerKw', input.rackPowerKw, INPUT_MIN.rackPowerKw),
    custom: {
      ...c,
      params_b: clampNum('params_b', c.params_b, m.params_b, d.custom.params_b),
      num_layers: clampNum('num_layers', c.num_layers, m.num_layers, d.custom.num_layers),
      hidden_size: clampNum('hidden_size', c.hidden_size, m.hidden_size, d.custom.hidden_size),
      num_attention_heads: clampNum('num_attention_heads', c.num_attention_heads, m.num_attention_heads, d.custom.num_attention_heads),
      num_kv_heads: clampNum('num_kv_heads', c.num_kv_heads, m.num_kv_heads, d.custom.num_kv_heads),
      is_moe: c.is_moe === true,
      active_params_b: (() => {
        // 활성 파라미터는 총 파라미터를 넘을 수 없다
        const total = clampNum('params_b', c.params_b, m.params_b, d.custom.params_b);
        const v = clampNullable('active_params_b', c.active_params_b, m.active_params_b);
        return v == null ? null : Math.min(v, total);
      })(),
    },
  };
}
