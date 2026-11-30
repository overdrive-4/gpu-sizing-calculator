import { GPUS_PER_NODE, SERVER_RULES, USABLE_VRAM_RATIO } from './constants';
import { fmtGB, fmtNum } from './format';
import { rawGpuCount, roundToParallelLayout } from './gpuCount';
import { hpcMemory } from './hpc';
import { inferenceMemory } from './inference';
import { paramsForSpeedB, resolveModel } from './model';
import { checkPrecisionSupport } from './precision';
import { buildServerSpec, serverPowerW } from './server';
import { decodeThroughput, gpusForTargetTps, nvlinkGroupSize } from './throughput';
import { fullTrainingMemory, loraMemory } from './training';
import { sanitizeInput } from './validate';
import type {
  CandidateResult,
  GpuSpec,
  MemoryBreakdown,
  ModelSpec,
  SizingInput,
  SizingResult,
  Warning,
} from './types';

export function computeMemory(input: SizingInput, model: ModelSpec): MemoryBreakdown {
  const tp = {
    precision: input.precision,
    batchSize: input.batchSize,
    seqLength: input.seqLength,
    optimizer: input.optimizer,
    gradientCheckpointing: input.gradientCheckpointing,
    loraRank: input.loraRank,
  };
  switch (input.useCase) {
    case 'inference':
      return inferenceMemory(model, {
        precision: input.precision,
        kvPrecision: input.kvPrecision,
        contextLength: input.contextLength,
        concurrentUsers: input.concurrentUsers,
      });
    case 'full_ft':
      return fullTrainingMemory(model, tp, 'full_ft');
    case 'pretrain':
      return fullTrainingMemory(model, tp, 'pretrain');
    case 'lora':
      return loraMemory(model, tp, false);
    case 'qlora':
      return loraMemory(model, tp, true);
    case 'hpc':
      return hpcMemory(input.hpcDataGb);
  }
}

export function evaluateCandidate(
  input: SizingInput,
  model: ModelSpec,
  memory: MemoryBreakdown,
  gpu: GpuSpec,
): CandidateResult {
  const excludeReasons: string[] = [];
  const cautions: string[] = [];

  if (gpu.vram_gb == null) {
    excludeReasons.push('공식 데이터 없음 (확인 필요)');
  } else {
    const prec = checkPrecisionSupport(gpu, input.useCase, input.precision);
    if (!prec.supported && prec.reason) excludeReasons.push(prec.reason);
  }
  if (input.formFactor !== 'any' && gpu.form_factor !== input.formFactor)
    excludeReasons.push(`폼팩터 불일치 (${gpu.form_factor})`);
  if (input.budgetTier != null && gpu.price_tier > input.budgetTier)
    excludeReasons.push(`예산 등급 초과 (등급 ${gpu.price_tier})`);
  if (input.cooling === 'air' && gpu.cooling != null && !gpu.cooling.includes('air'))
    excludeReasons.push('공랭 미지원 (데이터시트 기준)');
  if (gpu.cooling == null) cautions.push('냉각 방식 데이터 없음');
  if (gpu.tdp_w == null) cautions.push('TDP 데이터 없음 — 전력 계산 불가');
  if (gpu.vram_gb != null && input.precision === 'FP4' && !gpu.supported_precisions.includes('FP4'))
    cautions.push('FP4 연산 미지원 — 가중치 전용(W4A16)으로 동작, 연산 속도 이점 없음');

  let rawCount: number | null = null;
  let memCount: number | null = null;
  let tpsCount: number | null = null;
  let layout = null as ReturnType<typeof roundToParallelLayout> | null;
  let throughput = null as CandidateResult['throughput'];

  if (gpu.vram_gb != null) {
    memCount = rawGpuCount(memory.totalBytes, gpu.vram_gb);
    rawCount = memCount;
    const kvBytes = memory.components.find((c) => c.key === 'kvCache')?.bytes ?? 0;
    if (
      input.useCase === 'inference' &&
      input.targetTokensPerSec != null &&
      input.targetTokensPerSec > 0 &&
      gpu.mem_bandwidth_tbps != null
    ) {
      tpsCount = gpusForTargetTps(
        model,
        input.precision,
        gpu.mem_bandwidth_tbps,
        kvBytes,
        input.targetTokensPerSec,
        input.concurrentUsers,
      ).gpus;
      rawCount = Math.max(memCount, tpsCount);
    }
    layout = roundToParallelLayout(rawCount);
    if (input.useCase === 'inference' && gpu.mem_bandwidth_tbps != null) {
      throughput = decodeThroughput(
        model,
        input.precision,
        layout.gpus,
        gpu.mem_bandwidth_tbps,
        kvBytes,
        input.concurrentUsers,
        layout.gpusPerNode,
        nvlinkGroupSize(gpu, layout.gpusPerNode),
      );
    }
    if (layout.gpusPerNode > 1) {
      // 단일 스트림 하한(NVLink 범위만 텐서 병렬)이 상한과 다를 때 함께 안내
      const lower =
        throughput && throughput.nvlinkGroupGpus < throughput.tensorParallelGpus
          ? ` (단일 스트림: PCIe 포함 텐서 병렬 상한 ${fmtNum(throughput.singleStreamTps)} tok/s, NVLink 범위만 쓰면 ${fmtNum(throughput.singleStreamTpsNvlinkOnly)} tok/s)`
          : '';
      if (gpu.nvlink === false)
        cautions.push(`NVLink 없음 — 텐서 병렬 통신이 PCIe를 거쳐 실제 속도는 상한보다 낮을 수 있음${lower}`);
      else if (gpu.nvlink === true && gpu.nvlink_max_gpus != null && layout.gpusPerNode > gpu.nvlink_max_gpus)
        cautions.push(
          `NVLink 연결 범위(${gpu.nvlink_max_gpus}장) 초과 — 그 밖은 PCIe 통신${lower}`,
        );
      else if (gpu.nvlink == null || gpu.nvlink_max_gpus == null)
        cautions.push(`NVLink 연결 범위 미확인 — 다중 GPU 병렬 효율 확인 필요${lower}`);
    }
  }
  const fullNvlink =
    layout == null ||
    layout.gpusPerNode <= 1 ||
    (gpu.nvlink === true && gpu.nvlink_max_gpus != null && gpu.nvlink_max_gpus >= layout.gpusPerNode);

  const sPower = layout ? serverPowerW(gpu, layout.gpusPerNode) : null;
  if (sPower != null && input.rackPowerKw != null && input.rackPowerKw > 0 && sPower > input.rackPowerKw * 1000)
    excludeReasons.push(`서버 1대 전력 ${(sPower / 1000).toFixed(1)} kW가 랙 가용 전력 ${input.rackPowerKw} kW 초과`);
  const overAirLimit =
    input.cooling === 'air' && sPower != null && sPower > SERVER_RULES.airCoolingWarnKwPerServer * 1000;
  if (overAirLimit)
    cautions.push(`서버당 ${(sPower! / 1000).toFixed(1)} kW — 공랭 한계(경험칙 ${SERVER_RULES.airCoolingWarnKwPerServer} kW) 초과, 추천 순위 낮춤`);

  return {
    gpu,
    eligible: excludeReasons.length === 0,
    excludeReasons,
    cautions,
    rawGpuCount: rawCount,
    memoryGpuCount: memCount,
    throughputGpuCount: tpsCount,
    gpuCount: layout?.gpus ?? null,
    nodes: layout?.nodes ?? null,
    gpusPerNode: layout?.gpusPerNode ?? null,
    serverPowerW: sPower,
    totalPowerW: sPower != null && layout ? sPower * layout.nodes : null,
    throughput,
    fullNvlink,
    overAirLimit,
    meetsTarget:
      input.useCase === 'inference' && input.targetTokensPerSec != null && throughput
        ? throughput.perUserTpsAtConcurrency >= input.targetTokensPerSec - 1e-9
        : null,
  };
}

/**
 * 정렬: 노드 수 → 공랭 한계 초과 여부(공랭 선택 시) → 노드 내 NVLink 완전 연결 여부
 *       → 가격 등급 → GPU 수 → 총 전력(미확인은 뒤로)
 */
export function compareCandidates(a: CandidateResult, b: CandidateResult): number {
  if (a.eligible !== b.eligible) return a.eligible ? -1 : 1;
  // 목표 토큰/초를 입력한 경우: 충족하는 후보 먼저, 둘 다 미달이면 사용자당 속도가 높은 쪽 먼저
  if (a.meetsTarget != null && b.meetsTarget != null) {
    if (a.meetsTarget !== b.meetsTarget) return a.meetsTarget ? -1 : 1;
    if (!a.meetsTarget) {
      const d = (b.throughput?.perUserTpsAtConcurrency ?? 0) - (a.throughput?.perUserTpsAtConcurrency ?? 0);
      if (Math.abs(d) > 1e-9) return d;
    }
  }
  const big = Number.MAX_SAFE_INTEGER;
  const d1 = (a.nodes ?? big) - (b.nodes ?? big);
  if (d1 !== 0) return d1;
  if (a.overAirLimit !== b.overAirLimit) return a.overAirLimit ? 1 : -1;
  if (a.fullNvlink !== b.fullNvlink) return a.fullNvlink ? -1 : 1;
  const d2 = a.gpu.price_tier - b.gpu.price_tier;
  if (d2 !== 0) return d2;
  const d3 = (a.gpuCount ?? big) - (b.gpuCount ?? big);
  if (d3 !== 0) return d3;
  return (a.totalPowerW ?? big) - (b.totalPowerW ?? big);
}

export function computeSizing(rawInput: SizingInput, models: ModelSpec[], gpus: GpuSpec[]): SizingResult {
  const input = sanitizeInput(rawInput);
  const model = resolveModel(input, models);
  const memory = computeMemory(input, model);
  const warnings: Warning[] = [];

  const candidates = gpus.map((g) => evaluateCandidate(input, model, memory, g)).sort(compareCandidates);
  const eligible = candidates.filter((c) => c.eligible);

  let recommended: CandidateResult | null = null;
  if (input.preferredGpuId) {
    const pref = candidates.find((c) => c.gpu.id === input.preferredGpuId);
    if (pref && pref.eligible) recommended = pref;
    else if (pref) {
      warnings.push({
        level: 'warn',
        code: 'preferred-excluded',
        message: `선호 GPU ${pref.gpu.name}는 조건에 맞지 않아 대안을 추천합니다: ${pref.excludeReasons.join(', ')}`,
      });
    }
  }
  if (!recommended) recommended = eligible[0] ?? null;

  // 정밀도 미지원으로 제외된 GPU 안내
  const precExcluded = candidates.filter(
    (c) => c.gpu.vram_gb != null && !checkPrecisionSupport(c.gpu, input.useCase, input.precision).supported,
  );
  if (precExcluded.length > 0) {
    warnings.push({
      level: 'info',
      code: 'precision-excluded',
      message: `선택한 정밀도/용도를 지원하지 않아 제외된 GPU: ${precExcluded.map((c) => c.gpu.name).join(', ')}`,
    });
  }
  const noData = candidates.filter((c) => c.gpu.vram_gb == null);
  if (noData.length > 0) {
    warnings.push({
      level: 'info',
      code: 'missing-data',
      message: `공식 데이터가 확인되지 않아 계산에서 제외된 GPU: ${noData.map((c) => c.gpu.name).join(', ')}`,
    });
  }

  let server = null as SizingResult['server'];
  if (!recommended) {
    warnings.push({
      level: 'error',
      code: 'no-candidate',
      message: '조건을 모두 만족하는 GPU가 없습니다. 정밀도·폼팩터·예산·냉각·랙 전력 조건을 완화해 보세요.',
    });
  } else {
    const r = recommended;
    const layout = roundToParallelLayout(r.rawGpuCount ?? 1);
    server = buildServerSpec(input, model, r.gpu, layout);

    if (layout.multiNode) {
      warnings.push({
        level: 'warn',
        code: 'multi-node',
        message: `GPU ${r.rawGpuCount}장이 필요해 노드당 ${GPUS_PER_NODE}장을 넘습니다 → ${layout.nodes}노드 구성. 노드 간 InfiniBand 또는 RoCE 고속 네트워크가 필요합니다.`,
      });
    }
    if (r.throughputGpuCount != null && r.memoryGpuCount != null && r.throughputGpuCount > r.memoryGpuCount) {
      warnings.push({
        level: 'info',
        code: 'throughput-bound',
        message: `목표 토큰/초 기준으로 메모리 기준(${r.memoryGpuCount}장)보다 많은 ${r.throughputGpuCount}장(올림 전)으로 계산했습니다.`,
      });
    }
    if (server.powerWPerNode == null) {
      warnings.push({
        level: 'warn',
        code: 'power-unknown',
        message: `${r.gpu.name}의 TDP가 공식 자료로 확인되지 않아 전력을 계산하지 못했습니다.`,
      });
    } else if (server.racksNeeded != null && server.racksNeeded > 1) {
      // 랙 전력을 넘는 서버는 evaluateCandidate에서 이미 제외됨
      warnings.push({
        level: 'warn',
        code: 'rack-split',
        message: `랙당 ${server.serversPerRack}대까지 수용 가능 → ${server.racksNeeded}개 랙으로 분산이 필요합니다.`,
      });
    }
    if (r.overAirLimit && server.powerWPerNode != null) {
      warnings.push({
        level: 'warn',
        code: 'air-cooling',
        message: `서버당 ${(server.powerWPerNode / 1000).toFixed(1)} kW는 공랭 한계(경험칙 ${SERVER_RULES.airCoolingWarnKwPerServer} kW)를 넘습니다. 공랭 한계 이내 후보가 없어 이 구성을 추천했습니다. 수랭 또는 고밀도 공랭 설비를 확인하세요.`,
      });
    }
    for (const c of r.cautions) {
      if (r.overAirLimit && c.includes('공랭 한계')) continue; // 위 air-cooling 경고와 중복
      warnings.push({ level: 'warn', code: 'caution', message: `${r.gpu.name}: ${c}` });
    }

    if (input.useCase === 'inference' && r.throughput && input.targetTokensPerSec && r.gpu.mem_bandwidth_tbps != null) {
      const target = input.targetTokensPerSec;
      const t = r.throughput;
      const kvBytes = memory.components.find((c) => c.key === 'kvCache')?.bytes ?? 0;
      const need = gpusForTargetTps(model, input.precision, r.gpu.mem_bandwidth_tbps, kvBytes, target, input.concurrentUsers);
      if (!need.reachable) {
        warnings.push({
          level: 'warn',
          code: 'tps-unreachable',
          message: `목표 ${target} tok/s는 ${r.gpu.name} ${GPUS_PER_NODE}장 텐서 병렬의 단일 스트림 상한 ${fmtNum(need.maxSingleStreamTps)} tok/s를 넘어, GPU를 늘려도(노드 추가는 단일 스트림 속도를 올리지 못함) 맞출 수 없습니다. 더 늘려도 빨라지지 않으므로 GPU 수는 상한에 거의 닿는 ${r.throughputGpuCount}장(배치 단위로 내림)에서 멈췄고, 사용자당 ${fmtNum(t.perUserTpsAtConcurrency, 1)} tok/s입니다. 더 빠른 GPU나 낮은 정밀도를 검토하세요.`,
        });
      } else if (t.perUserTpsAtConcurrency < target) {
        warnings.push({
          level: 'warn',
          code: 'tps-short',
          message: `사용자당 이론 상한 ${t.perUserTpsAtConcurrency.toFixed(1)} tok/s가 목표 ${target} tok/s에 못 미칩니다.`,
        });
      }
      if (t.perUserTpsAtConcurrency >= target && t.singleStreamTpsNvlinkOnly < target && t.nvlinkGroupGpus < t.tensorParallelGpus) {
        warnings.push({
          level: 'info',
          code: 'tps-pcie',
          message: `목표 ${target} tok/s는 노드 내 ${t.tensorParallelGpus}장을 PCIe 포함 텐서 병렬로 묶어야 맞출 수 있습니다. NVLink 범위(${t.nvlinkGroupGpus}장)만 텐서 병렬로 쓰는 구성으로는 미달합니다.`,
        });
      }
    }
  }

  if (model.is_moe && paramsForSpeedB(model).isFallback && input.useCase === 'inference') {
    warnings.push({
      level: 'info',
      code: 'moe-active-missing',
      message: 'MoE 활성 파라미터가 확인되지 않아 속도 추정에 총 파라미터를 사용했습니다 (보수적).',
    });
  }
  if (input.useCase === 'inference' && model.max_context != null && input.contextLength > model.max_context) {
    warnings.push({
      level: 'warn',
      code: 'context-exceeds',
      message: `입력한 컨텍스트(${input.contextLength})가 모델 최대 컨텍스트(${model.max_context})를 넘습니다.`,
    });
  }
  if (model.notes.includes('확인 필요')) {
    warnings.push({ level: 'info', code: 'model-unverified', message: `${model.name}: ${model.notes}` });
  }

  const steps = [
    ...memory.steps,
    {
      title: '총 필요 VRAM',
      formula: '구성 요소 합계',
      substitution: memory.components.map((c) => fmtGB(c.bytes)).join(' + '),
      result: fmtGB(memory.totalBytes),
    },
  ];
  if (recommended && recommended.gpu.vram_gb != null) {
    steps.push({
      title: `GPU 수 (${recommended.gpu.name})`,
      formula: `ceil(총 필요 VRAM ÷ (GPU VRAM × ${USABLE_VRAM_RATIO})) → 1·2·4·8 단위 올림, ${GPUS_PER_NODE}장 초과 시 노드 단위`,
      substitution: `ceil(${fmtGB(memory.totalBytes)} ÷ (${recommended.gpu.vram_gb}GB × ${USABLE_VRAM_RATIO})) = ${recommended.memoryGpuCount}${recommended.throughputGpuCount != null ? `, 목표 속도 기준 ${recommended.throughputGpuCount}` : ''}`,
      result: `${recommended.gpuCount}장 (${recommended.nodes}노드)`,
    });
    if (recommended.throughput) {
      const t = recommended.throughput;
      steps.push({
        title: '디코드 토큰/초 이론 상한 — 단일 스트림 (실측 아님)',
        formula:
          '노드 내 GPU 전체(PCIe 포함)를 텐서 병렬로 묶은 대역폭 ÷ (활성 파라미터 × 정밀도 바이트). 다른 노드는 파이프라인 단계라 더하지 않음',
        substitution: `${t.tensorParallelGpus} × ${recommended.gpu.mem_bandwidth_tbps} TB/s ÷ (${t.usedActiveParamsB}B × 바이트)`,
        result: `${t.singleStreamTps.toFixed(1)} tok/s`,
      });
      if (t.nvlinkGroupGpus < t.tensorParallelGpus) {
        steps.push({
          title: '디코드 토큰/초 — 단일 스트림 하한 (NVLink 범위만 텐서 병렬)',
          formula: 'NVLink로 묶인 GPU만 텐서 병렬, 나머지는 파이프라인 병렬로 구성했을 때. PCIe 텐서 병렬의 실제 속도는 보통 상한과 이 값 사이',
          substitution: `${t.nvlinkGroupGpus} × ${recommended.gpu.mem_bandwidth_tbps} TB/s ÷ (${t.usedActiveParamsB}B × 바이트)`,
          result: `${t.singleStreamTpsNvlinkOnly.toFixed(1)} tok/s`,
        });
      }
      steps.push({
        title: `디코드 토큰/초 이론 상한 — 동시 ${input.concurrentUsers}명 (실측 아님)`,
        formula: model.is_moe
          ? '전체 대역폭 ÷ (스텝당 읽는 가중치 + 전체 KV 캐시). MoE는 토큰 U개가 고르는 전문가 합집합을 읽음: 공통 + 전문가 × (1 − (1 − k/E)^U)'
          : '전체 대역폭 ÷ (가중치 + 전체 KV 캐시), 사용자당 값은 단일 스트림 상한 이하',
        substitution: `${recommended.gpuCount} × ${recommended.gpu.mem_bandwidth_tbps} TB/s ÷ (${fmtNum(t.weightsReadPerStepB)}B × 바이트 + KV)`,
        result: `사용자당 ${t.perUserTpsAtConcurrency.toFixed(1)} · 합계 ${fmtNum(t.aggregateTps)} tok/s`,
      });
    }
  }

  return { input, model, memory, candidates, recommended, server, warnings, steps };
}
