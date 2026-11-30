// 계산 로직 전반에서 쓰는 타입 정의 (UI와 무관)

export type UseCase = 'inference' | 'full_ft' | 'lora' | 'qlora' | 'pretrain' | 'hpc';

/** 사용자가 고르는 정밀도. BF16은 BF16/FP16을 함께 의미한다. */
export type Precision = 'FP32' | 'BF16' | 'FP8' | 'INT8' | 'INT4' | 'FP4';

/** KV 캐시 정밀도 */
export type KvPrecision = 'FP32' | 'BF16' | 'FP8';

/** 하드웨어(데이터시트)에 표기되는 연산 정밀도 */
export type HwPrecision =
  | 'FP64'
  | 'FP32'
  | 'TF32'
  | 'BF16'
  | 'FP16'
  | 'FP8'
  | 'FP6'
  | 'INT8'
  | 'INT4'
  | 'FP4';

export type Optimizer = 'adamw' | 'adamw_8bit' | 'sgd_momentum';
export type FormFactor = 'PCIe' | 'SXM';
export type Cooling = 'air' | 'liquid';

export interface GpuSpec {
  id: string;
  name: string;
  vendor: string;
  architecture: string;
  vram_gb: number | null;
  memory_type: string | null;
  mem_bandwidth_tbps: number | null;
  form_factor: FormFactor;
  nvlink: boolean | null;
  nvlink_bandwidth: string | null;
  /** NVLink로 서로 직접 연결되는 최대 GPU 수 (SXM은 HGX 8장, PCIe는 브리지 범위). NVLink 없음·미확인이면 null */
  nvlink_max_gpus: number | null;
  supported_precisions: HwPrecision[];
  fp64_tflops: number | null;
  fp64_class: 'strong' | 'weak' | null;
  tdp_w: number | null;
  cooling: Cooling[] | null;
  /** 상대 가격 등급(1 낮음 ~ 3 높음). 데이터시트 값이 아니라 수동 설정한 참고값 */
  price_tier: 1 | 2 | 3;
  source_url: string;
  source_urls_extra?: string[];
  verified_date: string;
  notes: string;
}

export interface ModelSpec {
  id: string;
  name: string;
  family: string;
  /** 총 파라미터 수 (십억 단위) */
  params_b: number;
  /** MoE 활성 파라미터 수 (십억 단위). dense면 null */
  active_params_b: number | null;
  is_moe: boolean;
  num_layers: number | null;
  hidden_size: number | null;
  num_attention_heads: number | null;
  num_kv_heads: number | null;
  head_dim: number | null;
  intermediate_size: number | null;
  attention_type: 'GQA' | 'MLA';
  /** MLA 전용: 압축 KV 차원 */
  kv_lora_rank: number | null;
  /** MLA 전용: RoPE 키 차원 */
  qk_rope_head_dim: number | null;
  /** 슬라이딩 윈도우(또는 chunked) 어텐션 길이 */
  sliding_window: number | null;
  /** 슬라이딩 윈도우를 쓰는 레이어 수 (나머지는 전체 어텐션) */
  num_sliding_layers: number | null;
  /** 전체 어텐션 레이어의 KV head 수가 다를 때 (예: Gemma 4) */
  global_kv_heads: number | null;
  /** 전체 어텐션 레이어의 head_dim이 다를 때 (예: Gemma 4) */
  global_head_dim: number | null;
  max_context: number | null;
  /** 어휘 수 (학습 시 logits 메모리 계산용) */
  vocab_size: number | null;
  /** MoE 전문가 수(레이어당 라우팅 대상) / 토큰당 선택 전문가 수. dense면 null */
  num_experts: number | null;
  experts_per_token: number | null;
  source_url: string;
  config_url: string | null;
  verified_date: string;
  notes: string;
}

/** 직접 입력 모델 */
export interface CustomModelInput {
  params_b: number;
  num_layers: number;
  hidden_size: number;
  num_attention_heads: number;
  num_kv_heads: number;
  is_moe: boolean;
  active_params_b: number | null;
}

export interface SizingInput {
  useCase: UseCase;
  /** 프리셋 모델 id 또는 'custom' */
  modelId: string;
  custom: CustomModelInput;
  precision: Precision;
  kvPrecision: KvPrecision;
  // 추론 조건
  contextLength: number;
  concurrentUsers: number;
  /** 사용자당 목표 디코드 토큰/초 (선택) */
  targetTokensPerSec: number | null;
  // 학습 조건
  batchSize: number;
  seqLength: number;
  optimizer: Optimizer;
  gradientCheckpointing: boolean;
  loraRank: number;
  // HPC
  hpcDataGb: number;
  // 선호·제약
  preferredGpuId: string | null;
  formFactor: 'any' | FormFactor;
  rackPowerKw: number | null;
  cooling: Cooling;
  budgetTier: 1 | 2 | 3 | null;
}

export type MemoryKey =
  | 'weights'
  | 'adapter'
  | 'kvCache'
  | 'gradients'
  | 'optimizer'
  | 'activations'
  | 'logits'
  | 'data'
  | 'overhead';

export interface MemoryComponent {
  key: MemoryKey;
  label: string;
  bytes: number;
}

/** "계산 근거" 표시용 단계 */
export interface CalcStep {
  title: string;
  formula: string;
  substitution: string;
  result: string;
}

export interface MemoryBreakdown {
  components: MemoryComponent[];
  totalBytes: number;
  steps: CalcStep[];
  notes: string[];
}

export type WarningLevel = 'error' | 'warn' | 'info';

export interface Warning {
  level: WarningLevel;
  code: string;
  message: string;
}

export interface ThroughputEstimate {
  /** 단일 스트림 디코드 상한 (tokens/s) = 대역폭 합 ÷ (활성 파라미터 × 바이트) */
  singleStreamTps: number;
  /** 동시 사용자 전원이 컨텍스트를 꽉 채웠을 때 사용자당 상한 (KV 읽기 포함) */
  perUserTpsAtConcurrency: number;
  /** 위 조건의 시스템 전체 합계 상한 */
  aggregateTps: number;
  usedActiveParamsB: number;
  /** 단일 스트림 하한: NVLink 범위만 텐서 병렬, 나머지는 파이프라인 병렬일 때 */
  singleStreamTpsNvlinkOnly: number;
  /** 단일 스트림 상한에 쓴 텐서 병렬 GPU 수 (노드 내 GPU 전체, PCIe 포함) */
  tensorParallelGpus: number;
  /** 노드 내 NVLink로 직접 묶이는 GPU 수 (NVLink 없음이면 1) */
  nvlinkGroupGpus: number;
  /** 동시 사용자 기준 한 스텝에 읽는 가중치 (파라미터, 십억 단위). MoE는 사용자 수에 따라 늘어남 */
  weightsReadPerStepB: number;
}

export interface ServerSpec {
  nodes: number;
  gpusPerNode: number;
  ramGbPerNode: number;
  cpuCoresPerNode: number;
  nvmeTbPerNode: number;
  /** 서버 1대 전력(W). GPU TDP 미확인이면 null */
  powerWPerNode: number | null;
  totalPowerW: number | null;
  intraNodeInterconnect: string;
  interNodeNetwork: string | null;
  frontendNetwork: string;
  /** 랙 전력 한도 기준 랙당 서버 수 / 필요 랙 수 */
  serversPerRack: number | null;
  racksNeeded: number | null;
  steps: CalcStep[];
}

export interface CandidateResult {
  gpu: GpuSpec;
  eligible: boolean;
  /** 추천에서 제외된 이유 */
  excludeReasons: string[];
  /** 제외는 아니지만 주의할 점 */
  cautions: string[];
  rawGpuCount: number | null;
  memoryGpuCount: number | null;
  throughputGpuCount: number | null;
  gpuCount: number | null;
  nodes: number | null;
  gpusPerNode: number | null;
  serverPowerW: number | null;
  totalPowerW: number | null;
  throughput: ThroughputEstimate | null;
  /** 노드 내 GPU가 모두 NVLink 한 도메인 안에 있는지 (1장이면 true) */
  fullNvlink: boolean;
  /** 공랭 선택 시 서버 전력이 공랭 한계를 넘는지 */
  overAirLimit: boolean;
  /** 목표 토큰/초 충족 여부. 목표를 입력하지 않았거나 속도 계산이 불가하면 null */
  meetsTarget: boolean | null;
}

export interface SizingResult {
  input: SizingInput;
  model: ModelSpec;
  memory: MemoryBreakdown;
  candidates: CandidateResult[];
  recommended: CandidateResult | null;
  server: ServerSpec | null;
  warnings: Warning[];
  steps: CalcStep[];
}
