import { BYTES_PER_GB, GPUS_PER_NODE, TENSOR_PARALLEL_STEPS } from './constants';
import { paramsForSpeedB, weightsReadPerStepB } from './model';
import { bytesPerParam } from './precision';
import type { GpuSpec, ModelSpec, Precision, ThroughputEstimate } from './types';

/**
 * 노드 안에서 NVLink로 서로 직접 연결된 GPU 수.
 * NVLink가 없거나 미확인이면 1. 단일 스트림 하한(NVLink 범위만 텐서 병렬, 나머지는 파이프라인) 계산에 쓴다.
 */
export function nvlinkGroupSize(gpu: GpuSpec, gpusPerNode: number): number {
  if (gpusPerNode <= 1) return 1;
  if (gpu.nvlink !== true || gpu.nvlink_max_gpus == null) return 1;
  return Math.min(gpusPerNode, gpu.nvlink_max_gpus);
}

function singleStream(activeB: number, bpp: number, perGpuBw: number, gpus: number): number {
  return (gpus * perGpuBw) / (activeB * BYTES_PER_GB * bpp);
}

/**
 * 디코드 토큰/초 이론값 (실측 아님).
 *  - 단일 스트림 상한: 노드 내 GPU 전체를 텐서 병렬로 묶었을 때 (PCIe 연결 포함)
 *      = 노드 내 GPU 수 × GPU 대역폭 ÷ (활성 파라미터 × 정밀도 바이트)
 *    다른 노드는 파이프라인 단계라 단일 스트림 속도에 더하지 않는다.
 *  - 단일 스트림 하한: NVLink 범위만 텐서 병렬, 나머지는 파이프라인 병렬로 구성했을 때
 *      = NVLink 그룹 GPU 수 × GPU 대역폭 ÷ (…)
 *    노드 내 GPU가 모두 NVLink로 연결되어 있으면 상한과 같다.
 *  - 동시 사용자 U명: 합계 = 전체 대역폭 × U ÷ (스텝당 읽는 가중치 + 전체 KV),
 *    사용자당 = min(합계 ÷ U, 단일 스트림 상한). MoE는 model.ts weightsReadPerStepB.
 */
export function decodeThroughput(
  model: ModelSpec,
  precision: Precision,
  gpuCount: number,
  bandwidthTbps: number,
  kvCacheTotalBytes: number,
  concurrentUsers: number,
  gpusPerNode: number = Math.min(gpuCount, GPUS_PER_NODE),
  nvlinkGroupGpus: number = gpusPerNode,
): ThroughputEstimate {
  const { value: activeB } = paramsForSpeedB(model);
  const bpp = bytesPerParam(precision);
  const perGpuBw = bandwidthTbps * 1e12; // bytes/s
  const tp = Math.max(1, Math.min(gpusPerNode, gpuCount));
  const nvg = Math.max(1, Math.min(nvlinkGroupGpus, tp));
  const singleStreamTps = singleStream(activeB, bpp, perGpuBw, tp);
  const singleStreamTpsNvlinkOnly = singleStream(activeB, bpp, perGpuBw, nvg);
  const readB = weightsReadPerStepB(model, concurrentUsers).value;
  const stepBytes = readB * BYTES_PER_GB * bpp + kvCacheTotalBytes;
  const aggregateRaw = (gpuCount * perGpuBw * concurrentUsers) / stepBytes;
  const perUserTpsAtConcurrency = Math.min(aggregateRaw / concurrentUsers, singleStreamTps);
  return {
    singleStreamTps,
    singleStreamTpsNvlinkOnly,
    perUserTpsAtConcurrency,
    aggregateTps: perUserTpsAtConcurrency * concurrentUsers,
    usedActiveParamsB: activeB,
    tensorParallelGpus: tp,
    nvlinkGroupGpus: nvg,
    weightsReadPerStepB: readB,
  };
}

/**
 * 사용자당 목표 토큰/초를 만족하는 최소 GPU 수(이론, 올림 전).
 * decodeThroughput과 같은 기준: 사용자당 = min(전체 대역폭 ÷ 스텝 바이트, 단일 스트림 상한).
 * 스텝 바이트 ≥ 활성 가중치 바이트이므로 전체 대역폭 조건을 맞추면 노드 1대 안에서는 단일 스트림 조건도 맞는다.
 * 단, 단일 스트림은 노드 1대(GPUS_PER_NODE장)까지만 늘어나므로 그걸로도 모자라면 reachable = false.
 * 이때는 목표 대신 도달 가능한 최대치(노드 1대 단일 스트림 상한)를 기준으로 GPU 수를 정한다.
 * 그 이상 GPU를 늘려도 사용자당 속도는 오르지 않고 견적만 커지기 때문.
 */
export function gpusForTargetTps(
  model: ModelSpec,
  precision: Precision,
  bandwidthTbps: number,
  kvCacheTotalBytes: number,
  targetTps: number,
  concurrentUsers: number = 1,
): { gpus: number; reachable: boolean; maxSingleStreamTps: number } {
  const bpp = bytesPerParam(precision);
  const perGpuBw = bandwidthTbps * 1e12;
  const readB = weightsReadPerStepB(model, concurrentUsers).value;
  const stepBytes = readB * BYTES_PER_GB * bpp + kvCacheTotalBytes;
  const maxSingleStreamTps = singleStream(paramsForSpeedB(model).value, bpp, perGpuBw, GPUS_PER_NODE);
  const reachable = targetTps <= maxSingleStreamTps + 1e-9;
  if (reachable) {
    const gpus = Math.max(1, Math.ceil((targetTps * stepBytes) / perGpuBw - 1e-9));
    return { gpus, reachable, maxSingleStreamTps };
  }
  // 달성 불가: 상한에 닿는 장수를 구한 뒤 배치 단위(1·2·4·8, 이후 8의 배수)로 내림한다.
  // 올림하면 상한에 거의 닿은 상태에서 노드가 하나 더 붙어 견적만 커진다.
  const cap = Math.max(1, Math.ceil((maxSingleStreamTps * stepBytes) / perGpuBw - 1e-9));
  return { gpus: floorToLayout(cap), reachable, maxSingleStreamTps };
}

/** 병렬 배치 단위로 내림: 1·2·4·8, 8장 초과는 8의 배수 */
export function floorToLayout(n: number): number {
  if (n >= GPUS_PER_NODE) return Math.floor(n / GPUS_PER_NODE) * GPUS_PER_NODE;
  let best = 1;
  for (const s of TENSOR_PARALLEL_STEPS) if (s <= n) best = s;
  return best;
}
