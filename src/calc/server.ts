import {
  BYTES_PER_GB,
  BYTES_PER_PARAM,
  MASTER_WEIGHT_BYTES,
  NETWORK_RULES,
  OPTIMIZER_STATE_BYTES,
  SERVER_RULES,
} from './constants';
import { fmtNum } from './format';
import type { ParallelLayout } from './gpuCount';
import { trainingComputePrecision } from './precision';
import type { CalcStep, GpuSpec, ModelSpec, ServerSpec, SizingInput } from './types';

export function roundUpToSteps(value: number, steps: number[]): number {
  const found = steps.find((s) => s >= value);
  if (found != null) return found;
  // 표준 용량을 넘으면 가장 큰 단위의 배수로 올림
  const last = steps[steps.length - 1];
  return Math.ceil(value / last) * last;
}

/** 서버 1대 전력 = GPU 수 × (TDP + GPU당 주변 전력) + 기본 시스템 전력 */
export function serverPowerW(gpu: GpuSpec, gpusPerNode: number): number | null {
  if (gpu.tdp_w == null) return null;
  return gpusPerNode * (gpu.tdp_w + SERVER_RULES.perGpuAuxPowerW) + SERVER_RULES.baseSystemPowerW;
}

/** 서버당 로컬 NVMe 필요량 (TB, 올림 전) */
export function nvmeNeedTb(input: SizingInput, model: ModelSpec): { tb: number; desc: string } {
  const P = model.params_b * BYTES_PER_GB;
  const toTb = (bytes: number) => bytes / 1e12;
  switch (input.useCase) {
    case 'inference': {
      const original = P * BYTES_PER_PARAM.BF16;
      const serving =
        input.precision === 'BF16' || input.precision === 'FP32' ? 0 : P * BYTES_PER_PARAM[input.precision];
      const bytes = (original + serving) * SERVER_RULES.inferenceModelCopies;
      return {
        tb: toTb(bytes),
        desc: `(BF16 원본 + 서빙 정밀도본) × ${SERVER_RULES.inferenceModelCopies}벌`,
      };
    }
    case 'full_ft':
    case 'pretrain': {
      const prec = trainingComputePrecision(input.precision);
      const wb = BYTES_PER_PARAM[prec];
      const master = wb < MASTER_WEIGHT_BYTES ? MASTER_WEIGHT_BYTES : 0;
      const ckpt = P * (wb + master + OPTIMIZER_STATE_BYTES[input.optimizer]);
      return {
        tb: toTb(ckpt * SERVER_RULES.trainingCheckpointsKept) + SERVER_RULES.trainingScratchTb,
        desc: `체크포인트(가중치+옵티마이저) × ${SERVER_RULES.trainingCheckpointsKept}개 + 데이터 여유 ${SERVER_RULES.trainingScratchTb}TB`,
      };
    }
    case 'lora':
    case 'qlora': {
      const base = P * BYTES_PER_PARAM.BF16;
      return {
        tb: toTb(base * 2) + SERVER_RULES.trainingScratchTb,
        desc: `기본 모델(BF16) × 2벌 + 데이터·어댑터 여유 ${SERVER_RULES.trainingScratchTb}TB`,
      };
    }
    case 'hpc':
      return {
        tb: toTb(input.hpcDataGb * BYTES_PER_GB * 2) + SERVER_RULES.trainingScratchTb,
        desc: `작업 데이터 × 2 + 여유 ${SERVER_RULES.trainingScratchTb}TB`,
      };
  }
}

export function buildServerSpec(
  input: SizingInput,
  model: ModelSpec,
  gpu: GpuSpec,
  layout: ParallelLayout,
): ServerSpec {
  const steps: CalcStep[] = [];
  const g = layout.gpusPerNode;
  const vram = gpu.vram_gb ?? 0;

  const ramNeed = g * vram * SERVER_RULES.ramToVramRatio;
  const ram = roundUpToSteps(ramNeed, SERVER_RULES.ramStepsGb);
  steps.push({
    title: '시스템 RAM (경험칙)',
    formula: `노드 내 GPU VRAM 합 × ${SERVER_RULES.ramToVramRatio} → 표준 용량으로 올림`,
    substitution: `${g} × ${vram}GB × ${SERVER_RULES.ramToVramRatio} = ${fmtNum(ramNeed)}GB`,
    result: `${fmtNum(ram)} GB`,
  });

  const cores = Math.max(SERVER_RULES.minCpuCores, g * SERVER_RULES.cpuCoresPerGpu);
  steps.push({
    title: 'CPU 코어 (경험칙)',
    formula: `max(${SERVER_RULES.minCpuCores}, GPU 수 × ${SERVER_RULES.cpuCoresPerGpu})`,
    substitution: `max(${SERVER_RULES.minCpuCores}, ${g} × ${SERVER_RULES.cpuCoresPerGpu})`,
    result: `${cores} 코어`,
  });

  const nv = nvmeNeedTb(input, model);
  const nvme = Math.max(
    SERVER_RULES.minNvmeTb,
    Math.ceil(nv.tb / SERVER_RULES.nvmeDriveTb - 1e-9) * SERVER_RULES.nvmeDriveTb,
  );
  steps.push({
    title: '로컬 NVMe (경험칙)',
    formula: `${nv.desc} → ${SERVER_RULES.nvmeDriveTb}TB 드라이브 단위로 올림`,
    substitution: `${nv.tb.toFixed(2)} TB`,
    result: `${nvme.toFixed(2)} TB`,
  });

  const pw = serverPowerW(gpu, g);
  steps.push({
    title: '서버당 전력 (경험칙)',
    formula: `GPU 수 × (TDP + ${SERVER_RULES.perGpuAuxPowerW}W) + 기본 ${SERVER_RULES.baseSystemPowerW}W`,
    substitution:
      gpu.tdp_w == null
        ? 'GPU TDP 미확인'
        : `${g} × (${gpu.tdp_w} + ${SERVER_RULES.perGpuAuxPowerW}) + ${SERVER_RULES.baseSystemPowerW}`,
    result: pw == null ? '확인 필요' : `${fmtNum(pw)} W`,
  });

  let serversPerRack: number | null = null;
  let racksNeeded: number | null = null;
  if (input.rackPowerKw != null && input.rackPowerKw > 0 && pw != null) {
    serversPerRack = Math.floor((input.rackPowerKw * 1000) / pw);
    racksNeeded = serversPerRack > 0 ? Math.ceil(layout.nodes / serversPerRack) : null;
    steps.push({
      title: '랙 배치',
      formula: '랙당 서버 = floor(랙 가용 전력 ÷ 서버 전력), 필요 랙 = ceil(서버 대수 ÷ 랙당 서버)',
      substitution: `floor(${input.rackPowerKw * 1000} ÷ ${pw}) = ${serversPerRack}`,
      result: racksNeeded == null ? '서버 1대가 랙 한도 초과' : `${racksNeeded} 랙`,
    });
  }

  const intra =
    g <= 1
      ? '단일 GPU'
      : gpu.nvlink && gpu.nvlink_max_gpus != null && g > gpu.nvlink_max_gpus
        ? `NVLink ${gpu.nvlink_max_gpus}장 단위${gpu.nvlink_bandwidth ? ` (${gpu.nvlink_bandwidth})` : ''} + 그룹 간 PCIe`
        : gpu.nvlink
        ? `NVLink${gpu.nvlink_bandwidth ? ` (${gpu.nvlink_bandwidth})` : ''}`
        : gpu.nvlink === false
          ? 'PCIe (NVLink 없음 — 텐서 병렬 효율 낮음)'
          : 'PCIe (NVLink 지원 여부 확인 필요)';

  return {
    nodes: layout.nodes,
    gpusPerNode: g,
    ramGbPerNode: ram,
    cpuCoresPerNode: cores,
    nvmeTbPerNode: nvme,
    powerWPerNode: pw,
    totalPowerW: pw == null ? null : pw * layout.nodes,
    intraNodeInterconnect: intra,
    interNodeNetwork: layout.multiNode ? NETWORK_RULES.multiNode : null,
    frontendNetwork: layout.multiNode ? NETWORK_RULES.multiNodeFrontend : NETWORK_RULES.singleNodeFrontend,
    serversPerRack,
    racksNeeded,
    steps,
  };
}
