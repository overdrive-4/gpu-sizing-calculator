import { DEFAULT_LORA_RANK } from './constants';
import type { SizingInput } from './types';

export const DEFAULT_INPUT: SizingInput = {
  useCase: 'inference',
  modelId: 'llama-3.1-70b',
  custom: {
    params_b: 70,
    num_layers: 80,
    hidden_size: 8192,
    num_attention_heads: 64,
    num_kv_heads: 8,
    is_moe: false,
    active_params_b: null,
  },
  precision: 'BF16',
  kvPrecision: 'BF16',
  contextLength: 8192,
  concurrentUsers: 8,
  targetTokensPerSec: null,
  batchSize: 4,
  seqLength: 4096,
  optimizer: 'adamw',
  gradientCheckpointing: true,
  loraRank: DEFAULT_LORA_RANK,
  hpcDataGb: 200,
  preferredGpuId: null,
  formFactor: 'any',
  rackPowerKw: 20,
  cooling: 'air',
  budgetTier: null,
};
