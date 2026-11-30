import type { CustomModelInput, ModelSpec, SizingInput } from './types';

export const CUSTOM_MODEL_ID = 'custom';

export function customToModelSpec(c: CustomModelInput): ModelSpec {
  return {
    id: CUSTOM_MODEL_ID,
    name: `직접 입력 (${c.params_b}B${c.is_moe ? ' MoE' : ''})`,
    family: '직접 입력',
    params_b: c.params_b,
    active_params_b: c.is_moe ? c.active_params_b : null,
    is_moe: c.is_moe,
    num_layers: c.num_layers,
    hidden_size: c.hidden_size,
    num_attention_heads: c.num_attention_heads,
    num_kv_heads: c.num_kv_heads,
    head_dim: null,
    intermediate_size: null,
    attention_type: 'GQA',
    kv_lora_rank: null,
    qk_rope_head_dim: null,
    sliding_window: null,
    num_sliding_layers: null,
    global_kv_heads: null,
    global_head_dim: null,
    max_context: null,
    vocab_size: null,
    num_experts: null,
    experts_per_token: null,
    source_url: '',
    config_url: null,
    verified_date: '',
    notes: '사용자 직접 입력',
  };
}

export function resolveModel(input: SizingInput, presets: ModelSpec[]): ModelSpec {
  if (input.modelId !== CUSTOM_MODEL_ID) {
    const found = presets.find((m) => m.id === input.modelId);
    if (found) return found;
  }
  return customToModelSpec(input.custom);
}

/** head_dim이 config에 없으면 hidden_size / attention heads로 계산 */
export function headDim(model: ModelSpec): number | null {
  if (model.head_dim != null) return model.head_dim;
  if (model.hidden_size != null && model.num_attention_heads)
    return model.hidden_size / model.num_attention_heads;
  return null;
}

/**
 * 디코드 한 스텝에서 읽는 가중치(십억 파라미터).
 * dense: 토큰 수와 무관하게 전체.
 * MoE: 공통 파라미터 S는 항상, 라우팅 전문가 R은 토큰 B개가 고르는 전문가의 합집합만 읽는다.
 *   총 = S + R, 활성 = S + R·k/E  →  R = (총 − 활성) ÷ (1 − k/E)
 *   B개 토큰이 균등 라우팅된다고 보면 읽히는 전문가 비율 = 1 − (1 − k/E)^B
 * 전문가 수 정보가 없으면 활성 파라미터 고정(기존 방식)으로 계산한다.
 */
export function weightsReadPerStepB(model: ModelSpec, tokensPerStep: number): { value: number; moeScaled: boolean } {
  const active = paramsForSpeedB(model).value;
  const E = model.num_experts;
  const k = model.experts_per_token;
  if (!model.is_moe || model.active_params_b == null || E == null || k == null || E <= 0 || k >= E) {
    return { value: active, moeScaled: false };
  }
  const total = model.params_b;
  const ratio = k / E;
  const routed = Math.min(total, (total - model.active_params_b) / (1 - ratio));
  const shared = total - routed;
  const frac = 1 - Math.pow(1 - ratio, Math.max(1, tokensPerStep));
  return { value: shared + routed * frac, moeScaled: true };
}

/** 속도 추정용 파라미터 수: MoE면 활성, 아니면 총 */
export function paramsForSpeedB(model: ModelSpec): { value: number; isFallback: boolean } {
  if (model.is_moe) {
    if (model.active_params_b != null) return { value: model.active_params_b, isFallback: false };
    return { value: model.params_b, isFallback: true };
  }
  return { value: model.params_b, isFallback: false };
}
