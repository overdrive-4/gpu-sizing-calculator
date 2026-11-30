// 테스트 전용 가상 GPU/모델 (실제 데이터와 무관, 계산 검증용)
import { DEFAULT_INPUT } from './defaults';
import type { GpuSpec, ModelSpec, SizingInput } from './types';

export function fakeGpu(over: Partial<GpuSpec> = {}): GpuSpec {
  return {
    id: 'fake-80',
    name: 'Fake 80GB',
    vendor: 'Test',
    architecture: 'Test',
    vram_gb: 80,
    memory_type: 'HBM',
    mem_bandwidth_tbps: 2,
    form_factor: 'SXM',
    nvlink: true,
    nvlink_bandwidth: '600GB/s',
    nvlink_max_gpus: 8,
    supported_precisions: ['FP64', 'FP32', 'TF32', 'BF16', 'FP16', 'INT8'],
    fp64_tflops: 10,
    fp64_class: 'strong',
    tdp_w: 400,
    cooling: null,
    price_tier: 2,
    source_url: 'https://example.com',
    verified_date: '2026-11-30',
    notes: '',
    ...over,
  };
}

export function fakeModel(over: Partial<ModelSpec> = {}): ModelSpec {
  return {
    id: 'fake-70b',
    name: 'Fake 70B',
    family: 'Test',
    params_b: 70,
    active_params_b: null,
    is_moe: false,
    num_layers: 80,
    hidden_size: 8192,
    num_attention_heads: 64,
    num_kv_heads: 8,
    head_dim: 128,
    intermediate_size: 28672,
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
    notes: '',
    ...over,
  };
}

export function inputWith(over: Partial<SizingInput> = {}): SizingInput {
  return { ...structuredClone(DEFAULT_INPUT), modelId: 'fake-70b', ...over };
}
