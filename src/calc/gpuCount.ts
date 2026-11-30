import { BYTES_PER_GB, GPUS_PER_NODE, TENSOR_PARALLEL_STEPS, USABLE_VRAM_RATIO } from './constants';

/** 필요 GPU 수(올림 전) = ceil(총 필요 VRAM ÷ (GPU VRAM × 사용 가능 비율)) */
export function rawGpuCount(totalBytes: number, gpuVramGb: number, usableRatio = USABLE_VRAM_RATIO): number {
  const usable = gpuVramGb * BYTES_PER_GB * usableRatio;
  // 부동소수 오차로 정확히 나누어떨어질 때 1이 더해지지 않도록 보정
  return Math.max(1, Math.ceil(totalBytes / usable - 1e-9));
}

export interface ParallelLayout {
  gpus: number;
  nodes: number;
  gpusPerNode: number;
  multiNode: boolean;
}

/**
 * 텐서 병렬 단위(1, 2, 4, 8)로 올림. 노드당 GPU 수를 넘으면 멀티 노드:
 * 노드 수 = ceil(필요 수 ÷ 노드당 GPU), 노드마다 GPU를 꽉 채운다.
 */
export function roundToParallelLayout(raw: number, perNode = GPUS_PER_NODE): ParallelLayout {
  const n = Math.max(1, Math.ceil(raw));
  if (n <= perNode) {
    const step = TENSOR_PARALLEL_STEPS.find((s) => s >= n && s <= perNode) ?? perNode;
    return { gpus: step, nodes: 1, gpusPerNode: step, multiNode: false };
  }
  const nodes = Math.ceil(n / perNode);
  return { gpus: nodes * perNode, nodes, gpusPerNode: perNode, multiNode: true };
}
