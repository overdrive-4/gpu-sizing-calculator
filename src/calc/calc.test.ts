import { describe, expect, it } from 'vitest';
import { BYTES_PER_GB, INFERENCE_OVERHEAD_RATIO } from './constants';
import { rawGpuCount, roundToParallelLayout } from './gpuCount';
import { inferenceMemory, kvCacheBytes, weightBytes } from './inference';
import { checkPrecisionSupport } from './precision';
import { computeSizing } from './recommend';
import { roundUpToSteps } from './server';
import { decodeThroughput, floorToLayout, nvlinkGroupSize } from './throughput';
import { fakeGpu, fakeModel, inputWith } from './testFixtures';
import { activationBytes, fullTrainingMemory, logitsBytes, loraAdapterParams, loraMemory } from './training';
import { inputToQuery, queryToInput } from './urlState';
import { DEFAULT_INPUT } from './defaults';
import { CUSTOM_MODEL_ID, weightsReadPerStepB } from './model';
import { sanitizeInput } from './validate';

const GB = BYTES_PER_GB;

describe('가중치 메모리', () => {
  it('70B, FP16(BF16) → 140GB', () => {
    expect(weightBytes(70, 'BF16')).toBe(140 * GB);
  });
  it('70B, INT4 → 35GB', () => {
    expect(weightBytes(70, 'INT4')).toBe(35 * GB);
  });
  it('FP32 4바이트, FP8 1바이트, FP4 0.5바이트', () => {
    expect(weightBytes(1, 'FP32')).toBe(4 * GB);
    expect(weightBytes(1, 'FP8')).toBe(1 * GB);
    expect(weightBytes(1, 'FP4')).toBe(0.5 * GB);
  });
  it('MoE는 VRAM에 총 파라미터를 쓴다', () => {
    const moe = fakeModel({ params_b: 100, active_params_b: 10, is_moe: true });
    const m = inferenceMemory(moe, { precision: 'BF16', kvPrecision: 'BF16', contextLength: 1, concurrentUsers: 1 });
    expect(m.components.find((c) => c.key === 'weights')!.bytes).toBe(200 * GB);
  });
});

describe('KV 캐시', () => {
  it('GQA 공식: 2 × L × kvh × head_dim × 바이트 × ctx × 사용자', () => {
    const r = kvCacheBytes(fakeModel(), 8192, 4, 'BF16');
    expect(r.bytes).toBe(2 * 80 * 8 * 128 * 2 * 8192 * 4);
  });
  it('head_dim이 없으면 hidden/heads로 계산', () => {
    const r = kvCacheBytes(fakeModel({ head_dim: null }), 1000, 1, 'BF16');
    expect(r.bytes).toBe(2 * 80 * 8 * 128 * 2 * 1000);
  });
  it('FP8 KV는 BF16의 절반', () => {
    const a = kvCacheBytes(fakeModel(), 4096, 2, 'BF16').bytes;
    const b = kvCacheBytes(fakeModel(), 4096, 2, 'FP8').bytes;
    expect(b).toBe(a / 2);
  });
  it('MLA는 (kv_lora_rank + rope dim) × 레이어', () => {
    const m = fakeModel({ attention_type: 'MLA', num_layers: 61, kv_lora_rank: 512, qk_rope_head_dim: 64 });
    expect(kvCacheBytes(m, 1000, 1, 'BF16').bytes).toBe(61 * 576 * 2 * 1000);
  });
  it('슬라이딩 윈도우 레이어는 min(ctx, window)만 캐시', () => {
    const m = fakeModel({ num_layers: 10, sliding_window: 100, num_sliding_layers: 8 });
    const bytes = kvCacheBytes(m, 1000, 1, 'BF16').bytes;
    expect(bytes).toBe(2 * 2 * 8 * 128 * 2 * 1000 + 2 * 8 * 8 * 128 * 2 * 100);
  });
  it('전체 어텐션 레이어의 KV head/head_dim이 다르면 그 값을 사용', () => {
    const m = fakeModel({
      num_layers: 6,
      num_kv_heads: 8,
      head_dim: 256,
      sliding_window: 1024,
      num_sliding_layers: 5,
      global_kv_heads: 2,
      global_head_dim: 512,
    });
    const bytes = kvCacheBytes(m, 4096, 1, 'BF16').bytes;
    expect(bytes).toBe(2 * 1 * 2 * 512 * 2 * 4096 + 2 * 5 * 8 * 256 * 2 * 1024);
  });
});

describe('추론 총 메모리', () => {
  it('오버헤드 = (가중치 + KV) × 15%', () => {
    const m = inferenceMemory(fakeModel(), { precision: 'BF16', kvPrecision: 'BF16', contextLength: 8192, concurrentUsers: 1 });
    const w = 140 * GB;
    const kv = 2 * 80 * 8 * 128 * 2 * 8192;
    expect(m.totalBytes).toBeCloseTo((w + kv) * (1 + INFERENCE_OVERHEAD_RATIO), -3);
  });
});

describe('학습 메모리', () => {
  const base = {
    precision: 'BF16' as const,
    batchSize: 1,
    seqLength: 2048,
    optimizer: 'adamw' as const,
    gradientCheckpointing: false,
    loraRank: 16,
  };
  const m8 = fakeModel({ params_b: 8, num_layers: 32, hidden_size: 4096, num_attention_heads: 32, num_kv_heads: 8, intermediate_size: 14336 });

  it('8B Full 파인튜닝 → 가중치+그래디언트+옵티마이저 = 128GB, 그 위에 활성값', () => {
    const r = fullTrainingMemory(m8, base);
    const state = r.components
      .filter((c) => ['weights', 'gradients', 'optimizer'].includes(c.key))
      .reduce((s, c) => s + c.bytes, 0);
    expect(state).toBe(128 * GB);
    const act = r.components.find((c) => c.key === 'activations')!.bytes;
    expect(act).toBe(1 * 2048 * 4096 * 32 * 34);
    expect(r.totalBytes).toBeGreaterThan(128 * GB + act);
  });

  it('gradient checkpointing은 활성값을 줄인다', () => {
    const a = activationBytes(m8, 4, 4096, false).bytes;
    const b = activationBytes(m8, 4, 4096, true).bytes;
    expect(b).toBeLessThan(a);
    expect(b).toBe(4 * 4096 * 4096 * 32 * 2);
  });

  it('FP32 학습도 16바이트/파라미터 (마스터 가중치 없음)', () => {
    const r = fullTrainingMemory(m8, { ...base, precision: 'FP32' });
    const state = r.components
      .filter((c) => ['weights', 'gradients', 'optimizer'].includes(c.key))
      .reduce((s, c) => s + c.bytes, 0);
    expect(state).toBe(128 * GB);
  });

  it('LoRA 어댑터 파라미터 (q,k,v,o + gate,up,down)', () => {
    const r = 16;
    const h = 4096, q = 32 * 128, kv = 8 * 128, I = 14336;
    const perLayer = r * (h + q) + 2 * r * (h + kv) + r * (q + h) + 2 * r * (h + I) + r * (I + h);
    expect(loraAdapterParams(m8, r).params).toBe(perLayer * 32);
  });

  it('QLoRA 기본 가중치는 0.5바이트/파라미터', () => {
    const r = loraMemory(m8, base, true);
    expect(r.components.find((c) => c.key === 'weights')!.bytes).toBe(4 * GB);
  });

  it('LoRA 기본 가중치는 선택 정밀도', () => {
    const r = loraMemory(m8, base, false);
    expect(r.components.find((c) => c.key === 'weights')!.bytes).toBe(16 * GB);
  });
});

describe('GPU 수량', () => {
  it('ceil(필요 ÷ (VRAM × 0.9))', () => {
    expect(rawGpuCount(72 * GB, 80)).toBe(1);
    expect(rawGpuCount(72.1 * GB, 80)).toBe(2);
  });
  it('1, 2, 4, 8 단위로 올림', () => {
    expect(roundToParallelLayout(1).gpus).toBe(1);
    expect(roundToParallelLayout(3).gpus).toBe(4);
    expect(roundToParallelLayout(5).gpus).toBe(8);
    expect(roundToParallelLayout(8)).toMatchObject({ gpus: 8, nodes: 1, multiNode: false });
  });
  it('8장 초과는 멀티 노드', () => {
    expect(roundToParallelLayout(9)).toMatchObject({ gpus: 16, nodes: 2, multiNode: true });
    expect(roundToParallelLayout(17)).toMatchObject({ gpus: 24, nodes: 3 });
  });
});

describe('정밀도 호환성', () => {
  const noFp8 = fakeGpu({ id: 'no-fp8', name: 'No FP8', supported_precisions: ['FP32', 'BF16', 'FP16', 'INT8'] });
  const fp8 = fakeGpu({ id: 'fp8', name: 'With FP8', supported_precisions: ['FP32', 'BF16', 'FP16', 'FP8', 'INT8'], price_tier: 3 });

  it('FP8 선택 시 미지원 GPU는 추천에서 제외', () => {
    const r = computeSizing(inputWith({ precision: 'FP8' }), [fakeModel()], [noFp8, fp8]);
    const c = r.candidates.find((x) => x.gpu.id === 'no-fp8')!;
    expect(c.eligible).toBe(false);
    expect(c.excludeReasons.join()).toContain('FP8');
    expect(r.recommended?.gpu.id).toBe('fp8');
    expect(r.warnings.some((w) => w.code === 'precision-excluded')).toBe(true);
  });

  it('INT4는 가중치 전용으로 보고 하드웨어 요구 없음', () => {
    expect(checkPrecisionSupport(noFp8, 'inference', 'INT4').supported).toBe(true);
  });

  it('HPC는 FP64가 강한 GPU만', () => {
    const weak = fakeGpu({ id: 'weak', fp64_class: 'weak' });
    const unknown = fakeGpu({ id: 'unk', fp64_class: null });
    expect(checkPrecisionSupport(weak, 'hpc', 'BF16').supported).toBe(false);
    expect(checkPrecisionSupport(unknown, 'hpc', 'BF16').supported).toBe(false);
    expect(checkPrecisionSupport(fakeGpu(), 'hpc', 'BF16').supported).toBe(true);
  });

  it('선호 GPU가 미지원이면 경고 후 대안 추천', () => {
    const r = computeSizing(inputWith({ precision: 'FP8', preferredGpuId: 'no-fp8' }), [fakeModel()], [noFp8, fp8]);
    expect(r.recommended?.gpu.id).toBe('fp8');
    expect(r.warnings.some((w) => w.code === 'preferred-excluded')).toBe(true);
  });
});

describe('멀티 노드 경고', () => {
  it('GPU 9장이 필요하면 멀티 노드 경고', () => {
    // 270B BF16 = 540GB, KV 소량, ×1.15 ≈ 621GB → 621 ÷ 72 = 8.6 → 9장
    const model = fakeModel({ params_b: 270 });
    const r = computeSizing(
      inputWith({ contextLength: 128, concurrentUsers: 1 }),
      [model],
      [fakeGpu()],
    );
    expect(r.recommended?.rawGpuCount).toBe(9);
    expect(r.recommended?.nodes).toBe(2);
    expect(r.warnings.some((w) => w.code === 'multi-node')).toBe(true);
    expect(r.server?.interNodeNetwork).toMatch(/InfiniBand|RoCE/);
  });

  it('8장 이하면 멀티 노드 경고 없음', () => {
    const r = computeSizing(inputWith({ contextLength: 128, concurrentUsers: 1 }), [fakeModel()], [fakeGpu()]);
    expect(r.warnings.some((w) => w.code === 'multi-node')).toBe(false);
  });
});

describe('서버 사양·전력', () => {
  it('RAM은 VRAM 합 × 2 이상, 표준 용량으로 올림', () => {
    expect(roundUpToSteps(640 * 2, [512, 1024, 1536, 2048])).toBe(1536);
    const r = computeSizing(inputWith({ contextLength: 128, concurrentUsers: 1 }), [fakeModel()], [fakeGpu()]);
    expect(r.server!.ramGbPerNode).toBeGreaterThanOrEqual(r.server!.gpusPerNode * 80 * 2);
  });

  it('랙 전력을 넘는 서버는 추천에서 제외', () => {
    const r = computeSizing(
      inputWith({ contextLength: 128, concurrentUsers: 1, rackPowerKw: 1 }),
      [fakeModel()],
      [fakeGpu()],
    );
    expect(r.candidates[0].eligible).toBe(false);
    expect(r.candidates[0].excludeReasons.some((s) => s.includes('랙 가용 전력'))).toBe(true);
    expect(r.warnings.some((w) => w.code === 'no-candidate')).toBe(true);
  });
  it('랙 전력이 넉넉한 GPU가 있으면 그쪽을 추천', () => {
    const hot = fakeGpu({ id: 'hot', tdp_w: 1000, price_tier: 1 });
    const cool = fakeGpu({ id: 'cool', tdp_w: 300, price_tier: 3 });
    const r = computeSizing(inputWith({ rackPowerKw: 4 }), [fakeModel()], [hot, cool]);
    expect(r.recommended?.gpu.id).toBe('cool');
  });

  it('TDP가 없으면 전력은 확인 필요(null)', () => {
    const r = computeSizing(inputWith({ contextLength: 128, concurrentUsers: 1 }), [fakeModel()], [fakeGpu({ tdp_w: null })]);
    expect(r.server!.powerWPerNode).toBeNull();
    expect(r.warnings.some((w) => w.code === 'power-unknown')).toBe(true);
  });

  it('VRAM 데이터가 없는 GPU는 제외', () => {
    const r = computeSizing(inputWith(), [fakeModel()], [fakeGpu({ vram_gb: null })]);
    expect(r.recommended).toBeNull();
    expect(r.warnings.some((w) => w.code === 'no-candidate')).toBe(true);
  });
});

describe('추론 속도 이론 상한', () => {
  it('대역폭 합 ÷ (활성 파라미터 × 바이트)', () => {
    const m = fakeModel({ params_b: 100, active_params_b: 10, is_moe: true });
    const t = decodeThroughput(m, 'BF16', 2, 2, 0, 1);
    expect(t.singleStreamTps).toBeCloseTo((2 * 2e12) / (10e9 * 2));
    expect(t.usedActiveParamsB).toBe(10);
  });
  it('목표 토큰/초를 넣으면 GPU 수가 늘 수 있다', () => {
    const base = computeSizing(inputWith({ contextLength: 128, concurrentUsers: 1 }), [fakeModel()], [fakeGpu()]);
    const fast = computeSizing(
      // 메모리 기준 4장(대역폭 8TB/s ÷ 140GB ≈ 57 tok/s) → 목표 100 tok/s는 7장 이상 필요
      inputWith({ contextLength: 128, concurrentUsers: 1, targetTokensPerSec: 100 }),
      [fakeModel()],
      [fakeGpu()],
    );
    expect(fast.recommended!.gpuCount!).toBeGreaterThan(base.recommended!.gpuCount!);
  });
});

describe('URL 공유', () => {
  it('기본값은 빈 쿼리', () => {
    expect(inputToQuery(DEFAULT_INPUT)).toBe('');
  });
  it('입력 → 쿼리 → 입력 왕복', () => {
    const input = inputWith({
      useCase: 'qlora',
      precision: 'FP8',
      gradientCheckpointing: false,
      preferredGpuId: 'h100-sxm',
      budgetTier: 2,
      rackPowerKw: null,
      targetTokensPerSec: 30,
      custom: { ...DEFAULT_INPUT.custom, params_b: 12, is_moe: true, active_params_b: 3 },
    });
    expect(queryToInput(inputToQuery(input))).toEqual(input);
  });
});

describe('입력값 정규화', () => {
  it('음수·0 동시 사용자는 1로 보정되어 KV 캐시와 속도가 음수가 되지 않음', () => {
    const r = computeSizing(inputWith({ concurrentUsers: -5 }), [fakeModel()], [fakeGpu()]);
    expect(r.input.concurrentUsers).toBe(1);
    expect(r.memory.components.every((c) => c.bytes >= 0)).toBe(true);
    const tp = r.candidates[0].throughput;
    expect(tp == null || tp.aggregateTps > 0).toBe(true);
  });
  it('URL로 들어온 음수 값도 보정', () => {
    expect(queryToInput('concurrentUsers=-5&contextLength=0').concurrentUsers).toBe(1);
    expect(queryToInput('contextLength=0').contextLength).toBe(1);
  });
  it('직접 입력 모델 파라미터 0 → 속도가 Infinity가 되지 않음', () => {
    const input = { ...inputWith({ modelId: CUSTOM_MODEL_ID }), custom: { ...DEFAULT_INPUT.custom, params_b: 0 } };
    const r = computeSizing(input, [fakeModel()], [fakeGpu()]);
    for (const c of r.candidates) if (c.throughput) expect(Number.isFinite(c.throughput.singleStreamTps)).toBe(true);
  });
  it('선택 입력의 0 이하 값은 입력 안 함(null)', () => {
    const s = sanitizeInput({ ...DEFAULT_INPUT, rackPowerKw: 0, targetTokensPerSec: -1 });
    expect(s.rackPowerKw).toBeNull();
    expect(s.targetTokensPerSec).toBeNull();
  });
  it('알 수 없는 용도·정밀도 값은 기본값으로', () => {
    const s = queryToInput('useCase=foo&precision=bar');
    expect(s.useCase).toBe(DEFAULT_INPUT.useCase);
    expect(s.precision).toBe(DEFAULT_INPUT.precision);
  });
});

describe('FP4 정밀도', () => {
  const noFp4 = fakeGpu({ id: 'no-fp4', supported_precisions: ['FP32', 'BF16', 'FP16', 'FP8', 'INT8'] });
  it('FP4 연산 미지원 GPU도 제외하지 않고 주의 문구만 붙임', () => {
    expect(checkPrecisionSupport(noFp4, 'inference', 'FP4').supported).toBe(true);
    expect(checkPrecisionSupport(noFp4, 'lora', 'FP4').supported).toBe(true);
    const r = computeSizing(inputWith({ precision: 'FP4' }), [fakeModel()], [noFp4]);
    expect(r.candidates[0].eligible).toBe(true);
    expect(r.candidates[0].cautions.some((c) => c.includes('FP4'))).toBe(true);
  });
});

describe('MoE 동시 사용자 가중치 읽기', () => {
  // 총 100B, 활성 10B, 전문가 64개 중 2개 → 공통 S, 라우팅 R 역산
  const moe = fakeModel({ is_moe: true, params_b: 100, active_params_b: 10, num_experts: 64, experts_per_token: 2 });
  it('사용자 1명이면 활성 파라미터와 같다', () => {
    expect(weightsReadPerStepB(moe, 1).value).toBeCloseTo(10, 6);
  });
  it('사용자가 늘면 읽는 양이 늘고 총 파라미터를 넘지 않는다', () => {
    const r8 = weightsReadPerStepB(moe, 8).value;
    const r1000 = weightsReadPerStepB(moe, 1000).value;
    expect(r8).toBeGreaterThan(10);
    expect(r1000).toBeLessThanOrEqual(100 + 1e-9);
    expect(r1000).toBeGreaterThan(99);
    // R = 90 / (1 − 1/32), S = 100 − R, 8명: S + R × (1 − (31/32)^8)
    const R = 90 / (1 - 1 / 32);
    expect(r8).toBeCloseTo(100 - R + R * (1 - Math.pow(31 / 32, 8)), 6);
  });
  it('전문가 수 정보가 없으면 활성 파라미터 고정', () => {
    expect(weightsReadPerStepB({ ...moe, num_experts: null }, 64).value).toBe(10);
  });
  it('동시 사용자 합계 속도는 활성만 읽는다고 볼 때보다 낮다', () => {
    const t = decodeThroughput(moe, 'BF16', 1, 2, 0, 32);
    const naive = (2e12 * 32) / (10 * GB * 2);
    expect(t.aggregateTps).toBeLessThan(naive);
  });
});

describe('텐서 병렬 상한·하한 (NVLink 연결 범위)', () => {
  it('NVLink 그룹 크기', () => {
    expect(nvlinkGroupSize(fakeGpu({ nvlink: true, nvlink_max_gpus: 8 }), 8)).toBe(8);
    expect(nvlinkGroupSize(fakeGpu({ nvlink: true, nvlink_max_gpus: 2 }), 4)).toBe(2);
    expect(nvlinkGroupSize(fakeGpu({ nvlink: false, nvlink_max_gpus: null }), 4)).toBe(1);
  });
  it('NVLink가 없어도 상한은 노드 내 GPU 전체, 하한은 NVLink 범위', () => {
    const t = decodeThroughput(fakeModel(), 'BF16', 4, 2, 0, 1, 4, 1);
    expect(t.singleStreamTps).toBeCloseTo((4 * 2e12) / (70 * GB * 2), 6);
    expect(t.singleStreamTpsNvlinkOnly).toBeCloseTo((1 * 2e12) / (70 * GB * 2), 6);
  });
  it('다중 노드여도 단일 스트림은 노드 1대까지만', () => {
    const t = decodeThroughput(fakeModel(), 'BF16', 16, 2, 0, 1, 8);
    expect(t.singleStreamTps).toBeCloseTo((8 * 2e12) / (70 * GB * 2), 6);
  });
  it('목표 속도로 늘린 GPU 수와 사용자당 상한이 같은 기준 (PCIe 카드)', () => {
    const pcie = fakeGpu({ id: 'pcie', nvlink: false, nvlink_max_gpus: null, vram_gb: 96, mem_bandwidth_tbps: 1.6 });
    const r = computeSizing(inputWith({ targetTokensPerSec: 30, concurrentUsers: 1 }), [fakeModel()], [pcie]);
    const c = r.recommended!;
    expect(c.throughputGpuCount).not.toBeNull();
    expect(c.throughput!.perUserTpsAtConcurrency).toBeGreaterThanOrEqual(30);
    expect(r.warnings.some((w) => w.code === 'tps-short')).toBe(false);
  });
  it('노드 1대 상한을 넘는 목표는 달성 불가 경고', () => {
    const r = computeSizing(inputWith({ targetTokensPerSec: 10000, concurrentUsers: 1 }), [fakeModel()], [fakeGpu()]);
    expect(r.warnings.some((w) => w.code === 'tps-unreachable')).toBe(true);
  });
  it('NVLink 범위를 넘으면 주의 문구', () => {
    const g = fakeGpu({ nvlink_max_gpus: 2 });
    const r = computeSizing(inputWith({}), [fakeModel()], [g]);
    expect(r.candidates[0].fullNvlink).toBe(false);
    expect(r.candidates[0].cautions.some((c) => c.includes('NVLink 연결 범위'))).toBe(true);
  });
});

describe('추천 순위: 냉각·연결', () => {
  it('공랭이면 공랭 한계를 넘는 서버를 뒤로, 수랭이면 가격 등급 순', () => {
    const hot = fakeGpu({ id: 'hot', tdp_w: 2000, price_tier: 1 }); // 4 × 2100 + 1500 = 9.9kW
    const cool = fakeGpu({ id: 'cool', tdp_w: 400, price_tier: 3 });
    const base = { rackPowerKw: null, concurrentUsers: 64, contextLength: 32768 };
    const air = computeSizing(inputWith({ ...base, cooling: 'air' }), [fakeModel()], [hot, cool]);
    const hotAir = air.candidates.find((c) => c.gpu.id === 'hot')!;
    expect(hotAir.overAirLimit).toBe(true);
    expect(air.recommended?.gpu.id).toBe('cool');
    const liquid = computeSizing(inputWith({ ...base, cooling: 'liquid' }), [fakeModel()], [hot, cool]);
    expect(liquid.recommended?.gpu.id).toBe('hot');
    expect(liquid.candidates.every((c) => !c.overAirLimit)).toBe(true);
  });
  it('가격 등급이 낮아도 NVLink 없는 다중 GPU는 NVLink 구성 뒤로', () => {
    const pcie = fakeGpu({ id: 'pcie', nvlink: false, nvlink_max_gpus: null, price_tier: 1 });
    const nv = fakeGpu({ id: 'nv', price_tier: 2 });
    const r = computeSizing(inputWith({}), [fakeModel()], [pcie, nv]);
    expect(r.recommended?.gpu.id).toBe('nv');
  });
});

describe('학습 logits 메모리', () => {
  it('배치 × 시퀀스 × 어휘 × 4바이트', () => {
    const m = fakeModel({ vocab_size: 128256 });
    expect(logitsBytes(m, 4, 4096).bytes).toBe(4 * 4096 * 128256 * 4);
    const r = fullTrainingMemory(m, { precision: 'BF16', batchSize: 4, seqLength: 4096, optimizer: 'adamw', gradientCheckpointing: true, loraRank: 16 });
    expect(r.components.find((c) => c.key === 'logits')!.bytes).toBe(4 * 4096 * 128256 * 4);
  });
  it('어휘 수 미확인이면 0과 안내 문구', () => {
    const r = loraMemory(fakeModel(), { precision: 'BF16', batchSize: 1, seqLength: 1024, optimizer: 'adamw', gradientCheckpointing: true, loraRank: 16 }, false);
    expect(r.components.find((c) => c.key === 'logits')!.bytes).toBe(0);
    expect(r.notes.some((n) => n.includes('logits'))).toBe(true);
  });
});

describe('목표 속도 달성 불가 시 GPU 수 상한', () => {
  it('상한에 닿는 장수에서 멈추고, 그보다 많이 늘리지 않는다', () => {
    const g = fakeGpu({ vram_gb: 180, mem_bandwidth_tbps: 8 });
    const r = computeSizing(inputWith({ targetTokensPerSec: 1000, concurrentUsers: 1, rackPowerKw: null }), [fakeModel()], [g]);
    const c = r.recommended!;
    expect(r.warnings.some((w) => w.code === 'tps-unreachable')).toBe(true);
    // 목표 1000 그대로면 1000 × 스텝 바이트 ÷ 8TB/s ≈ 20장 → 24장(3노드)이 됐을 것
    const max8 = (8 * 8e12) / (70 * GB * 2);
    expect(c.throughput!.perUserTpsAtConcurrency).toBeLessThanOrEqual(max8 + 1e-9);
    expect(c.throughput!.perUserTpsAtConcurrency).toBeGreaterThan(max8 * 0.95);
    expect(c.gpuCount).toBe(8);
    expect(c.nodes).toBe(1);
  });
});

describe('직접 입력 MoE 활성 파라미터', () => {
  it('총 파라미터보다 크면 총 파라미터로 제한', () => {
    const s = sanitizeInput({ ...DEFAULT_INPUT, custom: { ...DEFAULT_INPUT.custom, params_b: 10, is_moe: true, active_params_b: 50 } });
    expect(s.custom.active_params_b).toBe(10);
  });
});

describe("목표 속도 정렬", () => {
  it("모두 미달이면 사용자당 속도가 높은 GPU를 추천", () => {
    const slow = fakeGpu({ id: "slow", mem_bandwidth_tbps: 2, price_tier: 1 });
    const fast = fakeGpu({ id: "fast", mem_bandwidth_tbps: 8, price_tier: 3 });
    const r = computeSizing(inputWith({ targetTokensPerSec: 5000, concurrentUsers: 1, rackPowerKw: null }), [fakeModel()], [slow, fast]);
    expect(r.recommended?.gpu.id).toBe("fast");
  });
  it("목표를 맞추는 GPU가 있으면 그쪽을 먼저", () => {
    const slow = fakeGpu({ id: "slow", mem_bandwidth_tbps: 0.5, price_tier: 1 });
    const fast = fakeGpu({ id: "fast", mem_bandwidth_tbps: 8, price_tier: 3 });
    const r = computeSizing(inputWith({ targetTokensPerSec: 50, concurrentUsers: 1, rackPowerKw: null }), [fakeModel()], [slow, fast]);
    expect(r.recommended?.gpu.id).toBe("fast");
  });
  it("배치 단위 내림", () => {
    expect([1,3,5,9,17].map(floorToLayout)).toEqual([1,2,4,8,16]);
  });
});
