// 데이터 파일 무결성 검사: 출처 필수, 누락값은 notes에 "확인 필요"
import { describe, expect, it } from 'vitest';
import { computeSizing } from '../calc/recommend';
import { DEFAULT_INPUT } from '../calc/defaults';
import { GPUS, MODELS } from './index';

describe('gpus.json', () => {
  it('id가 고유하다', () => {
    expect(new Set(GPUS.map((g) => g.id)).size).toBe(GPUS.length);
  });
  it.each(GPUS.map((g) => [g.name, g] as const))('%s: 출처와 검증일이 있다', (_n, g) => {
    expect(g.source_url).toMatch(/^https:\/\//);
    expect(g.verified_date).toMatch(/^\d{4}-\d{2}-\d{2}$/);
  });
  it.each(GPUS.map((g) => [g.name, g] as const))('%s: 핵심값이 null이면 notes에 "확인 필요"', (_n, g) => {
    const missing = g.vram_gb == null || g.mem_bandwidth_tbps == null || g.tdp_w == null;
    if (missing) expect(g.notes).toContain('확인 필요');
  });
});

describe('models.json', () => {
  it('id가 고유하다', () => {
    expect(new Set(MODELS.map((m) => m.id)).size).toBe(MODELS.length);
  });
  it.each(MODELS.map((m) => [m.name, m] as const))('%s: 출처와 구조값이 있다', (_n, m) => {
    expect(m.source_url).toMatch(/^https:\/\/huggingface\.co\//);
    expect(m.params_b).toBeGreaterThan(0);
    expect(m.num_layers).not.toBeNull();
    expect(m.hidden_size).not.toBeNull();
    if (m.is_moe) expect(m.active_params_b).not.toBeNull();
    if (m.attention_type === 'MLA') expect(m.kv_lora_rank).not.toBeNull();
  });
  it('기본 입력의 모델 프리셋이 존재한다', () => {
    expect(MODELS.some((m) => m.id === DEFAULT_INPUT.modelId)).toBe(true);
  });
});

describe('실데이터 시나리오', () => {
  it('FP8 추론 시 A100(FP8 미지원)은 추천 후보에서 제외', () => {
    const r = computeSizing({ ...DEFAULT_INPUT, precision: 'FP8' }, MODELS, GPUS);
    for (const id of ['a100-80gb-sxm', 'a100-80gb-pcie']) {
      expect(r.candidates.find((c) => c.gpu.id === id)!.eligible).toBe(false);
    }
    expect(r.recommended).not.toBeNull();
  });
  it('HPC는 FP64 강한 GPU만 추천 (B300·L40S·L4·RTX PRO 제외)', () => {
    const r = computeSizing({ ...DEFAULT_INPUT, useCase: 'hpc' }, MODELS, GPUS);
    const eligible = r.candidates.filter((c) => c.eligible).map((c) => c.gpu.id);
    for (const id of ['b300', 'l40s', 'l4', 'rtx-pro-6000-server']) expect(eligible).not.toContain(id);
    expect(r.recommended?.gpu.fp64_class).toBe('strong');
  });
  it('모든 프리셋 × 용도 조합이 예외 없이 계산된다', () => {
    const uses = ['inference', 'full_ft', 'lora', 'qlora', 'pretrain', 'hpc'] as const;
    for (const m of MODELS)
      for (const u of uses) {
        const r = computeSizing({ ...DEFAULT_INPUT, modelId: m.id, useCase: u }, MODELS, GPUS);
        expect(Number.isFinite(r.memory.totalBytes)).toBe(true);
      }
  });
  it('DeepSeek-V3 FP8 추론 → 8장 초과로 멀티 노드 또는 대용량 GPU', () => {
    const r = computeSizing({ ...DEFAULT_INPUT, modelId: 'deepseek-v3', precision: 'FP8' }, MODELS, GPUS);
    expect(r.memory.totalBytes / 1e9).toBeGreaterThan(684);
    expect(r.recommended).not.toBeNull();
  });
});

describe('데이터 수정 회귀', () => {
  it('RTX PRO 6000은 NVLink 없음 → 다중 GPU 시 PCIe 병목 주의', () => {
    const r = computeSizing({ ...DEFAULT_INPUT, preferredGpuId: 'rtx-pro-6000-server' }, MODELS, GPUS);
    const c = r.candidates.find((x) => x.gpu.id === 'rtx-pro-6000-server')!;
    expect(c.gpu.nvlink).toBe(false);
    expect(c.cautions.some((s) => s.includes('NVLink 없음'))).toBe(true);
  });
  it('B300 8장 서버 전력은 공랭 경고 기준(12kW) 이하', () => {
    const b300 = GPUS.find((g) => g.id === 'b300')!;
    expect(b300.tdp_w).toBe(1100);
    const r = computeSizing({ ...DEFAULT_INPUT, modelId: 'llama-3.1-405b', preferredGpuId: 'b300' }, MODELS, GPUS);
    expect(r.recommended?.gpu.id).toBe('b300');
    expect(r.warnings.some((w) => w.code === 'air-cooling')).toBe(false);
  });
  it('Llama 3.1 405B 컨텍스트 200K → 최대 컨텍스트 초과 경고', () => {
    const r = computeSizing({ ...DEFAULT_INPUT, modelId: 'llama-3.1-405b', contextLength: 200000 }, MODELS, GPUS);
    expect(r.warnings.some((w) => w.code === 'context-exceeds')).toBe(true);
  });
  it('gpt-oss-120b FP4 → H100·H200도 후보에 남음', () => {
    const r = computeSizing({ ...DEFAULT_INPUT, modelId: 'gpt-oss-120b', precision: 'FP4' }, MODELS, GPUS);
    for (const id of ['h100-sxm', 'h200-sxm']) expect(r.candidates.find((c) => c.gpu.id === id)!.eligible).toBe(true);
  });
});

describe('목표 속도 달성 불가 (실데이터)', () => {
  it('70B 목표 1000 tok/s → B200을 24장까지 늘리지 않음', () => {
    const r = computeSizing({ ...DEFAULT_INPUT, targetTokensPerSec: 1000, concurrentUsers: 1, preferredGpuId: 'b200' }, MODELS, GPUS);
    expect(r.recommended?.gpu.id).toBe('b200');
    expect(r.recommended!.gpuCount!).toBeLessThan(24);
    expect(r.warnings.some((w) => w.code === 'tps-unreachable')).toBe(true);
  });
  it('L4는 NVLink 없음, B300은 공랭·수랭', () => {
    expect(GPUS.find((g) => g.id === 'l4')!.nvlink).toBe(false);
    expect(GPUS.find((g) => g.id === 'b300')!.cooling).toEqual(['air', 'liquid']);
  });
});
