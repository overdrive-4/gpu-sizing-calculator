import { BYTES_PER_GB, INFERENCE_OVERHEAD_RATIO, KV_BYTES } from './constants';
import { fmtGB } from './format';
import { headDim } from './model';
import { bytesPerParam } from './precision';
import type { CalcStep, KvPrecision, MemoryBreakdown, ModelSpec, Precision } from './types';

/** 가중치 바이트 = 파라미터 수 × 정밀도 바이트 (MoE는 총 파라미터) */
export function weightBytes(paramsB: number, precision: Precision): number {
  return paramsB * BYTES_PER_GB * bytesPerParam(precision);
}

export interface KvCacheResult {
  bytes: number;
  /** 토큰 1개당 KV 바이트 (전 레이어 합, 사용자 1명) — 전체 어텐션 레이어 기준 */
  step: CalcStep;
  notes: string[];
}

/**
 * KV 캐시 바이트.
 *  - GQA/MHA: 2 × 레이어 × KV head × head_dim × KV 바이트 × 컨텍스트 × 동시 사용자
 *  - 슬라이딩 윈도우 레이어는 컨텍스트 대신 min(컨텍스트, 윈도우)를 사용
 *  - MLA(DeepSeek): 레이어 × (kv_lora_rank + qk_rope_head_dim) × KV 바이트 × 컨텍스트 × 사용자
 */
export function kvCacheBytes(
  model: ModelSpec,
  contextLength: number,
  concurrentUsers: number,
  kvPrecision: KvPrecision,
): KvCacheResult {
  const b = KV_BYTES[kvPrecision];
  const notes: string[] = [];
  const L = model.num_layers;
  if (L == null) {
    notes.push('레이어 수 정보가 없어 KV 캐시를 계산하지 못했습니다 (확인 필요).');
    return {
      bytes: 0,
      step: {
        title: 'KV 캐시',
        formula: '—',
        substitution: '레이어 수 미확인',
        result: '계산 불가',
      },
      notes,
    };
  }

  if (model.attention_type === 'MLA' && model.kv_lora_rank != null) {
    const dim = model.kv_lora_rank + (model.qk_rope_head_dim ?? 0);
    const bytes = L * dim * b * contextLength * concurrentUsers;
    notes.push('MLA 구조: 압축된 잠재 벡터(kv_lora_rank + RoPE 키)만 캐시한다고 계산했습니다.');
    return {
      bytes,
      step: {
        title: 'KV 캐시 (MLA)',
        formula: '레이어 × (kv_lora_rank + qk_rope_head_dim) × KV 바이트 × 컨텍스트 × 동시 사용자',
        substitution: `${L} × (${model.kv_lora_rank} + ${model.qk_rope_head_dim ?? 0}) × ${b} × ${contextLength} × ${concurrentUsers}`,
        result: fmtGB(bytes),
      },
      notes,
    };
  }

  const hd = headDim(model);
  const kvh = model.num_kv_heads ?? model.num_attention_heads;
  if (hd == null || kvh == null) {
    notes.push('head 정보가 없어 KV 캐시를 계산하지 못했습니다 (확인 필요).');
    return {
      bytes: 0,
      step: { title: 'KV 캐시', formula: '—', substitution: 'head 정보 미확인', result: '계산 불가' },
      notes,
    };
  }

  const slidingLayers =
    model.sliding_window != null && model.num_sliding_layers != null ? model.num_sliding_layers : 0;
  const fullLayers = L - slidingLayers;
  const gKvh = model.global_kv_heads ?? kvh;
  const gHd = model.global_head_dim ?? hd;

  const fullBytes = 2 * fullLayers * gKvh * gHd * b * contextLength * concurrentUsers;
  let slidingBytes = 0;
  let substitution = `2 × ${fullLayers} × ${gKvh} × ${gHd} × ${b} × ${contextLength} × ${concurrentUsers}`;
  let formula = '2 × 레이어 × KV head × head_dim × KV 바이트 × 컨텍스트 × 동시 사용자';

  if (slidingLayers > 0 && model.sliding_window != null) {
    const win = Math.min(contextLength, model.sliding_window);
    slidingBytes = 2 * slidingLayers * kvh * hd * b * win * concurrentUsers;
    formula += ' (전체 어텐션 레이어) + 슬라이딩 레이어는 컨텍스트 대신 min(컨텍스트, 윈도우)';
    substitution += ` + 2 × ${slidingLayers} × ${kvh} × ${hd} × ${b} × ${win} × ${concurrentUsers}`;
    notes.push(
      `슬라이딩/청크 어텐션 반영: ${slidingLayers}개 레이어는 최대 ${model.sliding_window} 토큰만 캐시한다고 계산했습니다.`,
    );
  }
  if (model.head_dim == null) {
    notes.push(`head_dim이 config에 없어 hidden_size ÷ attention heads = ${hd}로 계산했습니다.`);
  }

  const bytes = fullBytes + slidingBytes;
  return {
    bytes,
    step: { title: 'KV 캐시', formula, substitution, result: fmtGB(bytes) },
    notes,
  };
}

export interface InferenceParams {
  precision: Precision;
  kvPrecision: KvPrecision;
  contextLength: number;
  concurrentUsers: number;
}

export function inferenceMemory(model: ModelSpec, p: InferenceParams): MemoryBreakdown {
  const weights = weightBytes(model.params_b, p.precision);
  const kv = kvCacheBytes(model, p.contextLength, p.concurrentUsers, p.kvPrecision);
  const overhead = (weights + kv.bytes) * INFERENCE_OVERHEAD_RATIO;
  const total = weights + kv.bytes + overhead;

  const steps: CalcStep[] = [
    {
      title: '가중치',
      formula: `총 파라미터 × 정밀도 바이트${model.is_moe ? ' (MoE: 총 파라미터 사용)' : ''}`,
      substitution: `${model.params_b}B × ${bytesPerParam(p.precision)}`,
      result: fmtGB(weights),
    },
    kv.step,
    {
      title: '오버헤드',
      formula: `(가중치 + KV 캐시) × ${INFERENCE_OVERHEAD_RATIO}`,
      substitution: `(${fmtGB(weights)} + ${fmtGB(kv.bytes)}) × ${INFERENCE_OVERHEAD_RATIO}`,
      result: fmtGB(overhead),
    },
  ];

  return {
    components: [
      { key: 'weights', label: '가중치', bytes: weights },
      { key: 'kvCache', label: 'KV 캐시', bytes: kv.bytes },
      { key: 'overhead', label: '오버헤드', bytes: overhead },
    ],
    totalBytes: total,
    steps,
    notes: kv.notes,
  };
}
