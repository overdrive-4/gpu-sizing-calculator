// =====================================================================
// 계산 계수 모음 — 이 파일만 고치면 계산 결과가 바뀝니다.
// "경험칙"으로 표시된 값은 공식 사양이 아니라 실무 관행에 근거한 기본값입니다.
// =====================================================================
import type { HwPrecision, KvPrecision, Optimizer, Precision } from './types';

/** 1 GB = 1e9 bytes (10진수). GPU 데이터시트 표기와 맞추기 위함 */
export const BYTES_PER_GB = 1e9;

/** 정밀도별 파라미터당 바이트 */
export const BYTES_PER_PARAM: Record<Precision, number> = {
  FP32: 4,
  BF16: 2,
  FP8: 1,
  INT8: 1,
  INT4: 0.5,
  FP4: 0.5,
};

export const KV_BYTES: Record<KvPrecision, number> = {
  FP32: 4,
  BF16: 2,
  FP8: 1,
};

/**
 * 선택 정밀도를 실행하려면 하드웨어가 지원해야 하는 정밀도.
 * null = 하드웨어 요구 없음. INT4는 GPTQ/AWQ 같은 가중치 전용 양자화로 보고
 * 연산은 BF16/FP16에서 수행된다고 가정한다(대부분의 GPU에서 소프트웨어로 동작).
 */
export const PRECISION_HW_REQUIREMENT: Record<Precision, HwPrecision | null> = {
  FP32: 'FP32',
  BF16: 'BF16',
  FP8: 'FP8',
  INT8: 'INT8',
  INT4: null,
  // FP4(MXFP4/NVFP4)도 INT4처럼 가중치 전용으로 Hopper·Ampere에서 동작하므로 하드웨어 요구 없음.
  // FP4 연산 미지원 GPU에는 recommend.ts에서 주의 문구만 붙인다.
  FP4: null,
};

// ---------------------------------------------------------------------
// 추론
// ---------------------------------------------------------------------
/** 추론 오버헤드 비율: (가중치 + KV 캐시) × 이 값 (활성값, CUDA 컨텍스트, 단편화 등) */
export const INFERENCE_OVERHEAD_RATIO = 0.15;

// ---------------------------------------------------------------------
// 학습
// ---------------------------------------------------------------------
/** 혼합정밀도 학습 시 FP32 마스터 가중치 바이트 (가중치가 FP32면 0) */
export const MASTER_WEIGHT_BYTES = 4;

/** 옵티마이저 상태 바이트/파라미터 (마스터 가중치 제외) */
export const OPTIMIZER_STATE_BYTES: Record<Optimizer, number> = {
  adamw: 8, // FP32 모멘트 m, v (4 + 4)
  adamw_8bit: 2, // 8bit m, v (1 + 1)
  sgd_momentum: 4, // FP32 모멘텀
};

export const OPTIMIZER_LABEL: Record<Optimizer, string> = {
  adamw: 'AdamW (FP32 상태)',
  adamw_8bit: 'AdamW 8-bit',
  sgd_momentum: 'SGD + Momentum',
};

/** LoRA/QLoRA 어댑터 파라미터당 바이트 (가중치 2 + 그래디언트 2 + 마스터·모멘트 12 = 16, AdamW 기준) */
export const ADAPTER_BYTES_PER_PARAM = 16;

/** QLoRA 기본 가중치 바이트/파라미터 (NF4) */
export const QLORA_BASE_BYTES_PER_PARAM = 0.5;

/** LoRA rank 기본값 */
export const DEFAULT_LORA_RANK = 16;

/**
 * 활성값 근사 계수 (바이트 / (토큰 × hidden × 레이어)).
 * Korthikanti et al. 2022 "Reducing Activation Recomputation in Large Transformer Models"의
 * 레이어당 s·b·h·(34 + 5·a·s/h) 바이트에서, FlashAttention 사용으로 어텐션 행렬 항(5as/h)을 제외한 값.
 */
export const ACTIVATION_BYTES_COEF = 34;

/** gradient checkpointing(레이어 단위 전체 재계산) 시: 레이어 입력만 BF16으로 저장 → 2바이트 */
export const ACTIVATION_BYTES_COEF_CHECKPOINTED = 2;

/**
 * 학습 시 출력 logits 메모리 = 배치 × 시퀀스 × 어휘 수 × 이 값(바이트).
 * 손실 계산을 위해 FP32로 올린 logits 1벌 기준. checkpointing으로 줄지 않는다.
 */
export const LOGITS_BYTES_PER_ELEMENT = 4;

/** 학습 오버헤드 비율 (CUDA 컨텍스트, 임시 버퍼, 단편화) — 경험칙 */
export const TRAINING_OVERHEAD_RATIO = 0.1;

// ---------------------------------------------------------------------
// HPC
// ---------------------------------------------------------------------
export const HPC_OVERHEAD_RATIO = 0.15;

// ---------------------------------------------------------------------
// GPU 수량
// ---------------------------------------------------------------------
/** GPU VRAM 중 실제로 쓸 수 있다고 보는 비율 */
export const USABLE_VRAM_RATIO = 0.9;

/** 텐서 병렬 단위 (노드 내) */
export const TENSOR_PARALLEL_STEPS = [1, 2, 4, 8];

/** 노드(서버)당 최대 GPU 수 — 8 초과 시 멀티 노드 */
export const GPUS_PER_NODE = 8;

// ---------------------------------------------------------------------
// 서버 기본 사양 (전부 경험칙)
// ---------------------------------------------------------------------
export const SERVER_RULES = {
  /** 시스템 RAM ≥ 노드 내 GPU VRAM 합 × 이 값 */
  ramToVramRatio: 2,
  /** RAM은 아래 표준 용량 중 하나로 올림 (GB) */
  ramStepsGb: [128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192],
  /** GPU 1장당 CPU 코어 수 */
  cpuCoresPerGpu: 16,
  /** 서버당 최소 CPU 코어 수 */
  minCpuCores: 32,
  /** NVMe 드라이브 1개 용량 (TB) — 이 단위로 올림 */
  nvmeDriveTb: 3.84,
  /** 서버당 최소 NVMe 용량 (TB) */
  minNvmeTb: 3.84,
  /** 추론: 모델 파일(BF16 원본 + 서빙 정밀도본)을 몇 벌 보관할지 */
  inferenceModelCopies: 2,
  /** 학습: 보관할 체크포인트 개수 */
  trainingCheckpointsKept: 3,
  /** 학습 데이터셋·로그 등 추가 여유 (TB) */
  trainingScratchTb: 2,
  /** GPU 외 서버 부품(CPU, 메모리, NIC, 팬, 스토리지) 전력 (W) */
  baseSystemPowerW: 1500,
  /** GPU 1장당 추가되는 주변 전력 (PCIe 스위치, NIC, 팬 증가분) (W) */
  perGpuAuxPowerW: 100,
  /** 공랭 서버 1대 전력이 이 값(kW)을 넘으면 냉각 경고 */
  airCoolingWarnKwPerServer: 12,
};

export const NETWORK_RULES = {
  multiNode: 'InfiniBand NDR 400Gb/s 또는 RoCE v2 400GbE, GPU당 1포트 (레일 최적화 구성 권장)',
  singleNodeFrontend: '25/100GbE × 2 (서비스·스토리지)',
  multiNodeFrontend: '100/200GbE × 2 (서비스·스토리지, 컴퓨트 패브릭과 분리)',
};

// ---------------------------------------------------------------------
// 표시용 라벨
// ---------------------------------------------------------------------
export const USE_CASE_LABEL = {
  inference: '추론',
  full_ft: 'Full 파인튜닝',
  lora: 'LoRA',
  qlora: 'QLoRA',
  pretrain: '사전학습',
  hpc: 'HPC (FP64)',
} as const;

export const PRECISION_LABEL: Record<Precision, string> = {
  FP32: 'FP32',
  BF16: 'BF16 / FP16',
  FP8: 'FP8',
  INT8: 'INT8',
  INT4: 'INT4',
  FP4: 'FP4',
};

export const RULE_OF_THUMB = '경험칙';
