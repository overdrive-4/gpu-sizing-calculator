import {
  ACTIVATION_BYTES_COEF,
  ACTIVATION_BYTES_COEF_CHECKPOINTED,
  ADAPTER_BYTES_PER_PARAM,
  BYTES_PER_GB,
  BYTES_PER_PARAM,
  LOGITS_BYTES_PER_ELEMENT,
  MASTER_WEIGHT_BYTES,
  OPTIMIZER_LABEL,
  OPTIMIZER_STATE_BYTES,
  QLORA_BASE_BYTES_PER_PARAM,
  TRAINING_OVERHEAD_RATIO,
} from './constants';
import { fmtGB, fmtNum } from './format';
import { headDim } from './model';
import { trainingComputePrecision } from './precision';
import type {
  CalcStep,
  MemoryBreakdown,
  MemoryComponent,
  ModelSpec,
  Optimizer,
  Precision,
  UseCase,
} from './types';

export interface TrainingParams {
  precision: Precision;
  batchSize: number;
  seqLength: number;
  optimizer: Optimizer;
  gradientCheckpointing: boolean;
  loraRank: number;
}

/** 활성값 ≈ 배치 × 시퀀스 × hidden × 레이어 × 계수(바이트) */
export function activationBytes(
  model: ModelSpec,
  batchSize: number,
  seqLength: number,
  gradientCheckpointing: boolean,
): { bytes: number; step: CalcStep } {
  const coef = gradientCheckpointing ? ACTIVATION_BYTES_COEF_CHECKPOINTED : ACTIVATION_BYTES_COEF;
  const h = model.hidden_size;
  const L = model.num_layers;
  if (h == null || L == null) {
    return {
      bytes: 0,
      step: {
        title: '활성값',
        formula: '배치 × 시퀀스 × hidden × 레이어 × 계수',
        substitution: 'hidden_size 또는 레이어 수 미확인',
        result: '계산 불가 (확인 필요)',
      },
    };
  }
  const bytes = batchSize * seqLength * h * L * coef;
  return {
    bytes,
    step: {
      title: `활성값${gradientCheckpointing ? ' (gradient checkpointing)' : ''}`,
      formula: `배치 × 시퀀스 × hidden × 레이어 × ${coef}바이트${gradientCheckpointing ? ' (레이어 입력만 저장)' : ' (FlashAttention 가정)'}`,
      substitution: `${batchSize} × ${seqLength} × ${h} × ${L} × ${coef}`,
      result: fmtGB(bytes),
    },
  };
}

/** 출력 logits ≈ 배치 × 시퀀스 × 어휘 수 × 4바이트 (FP32) */
export function logitsBytes(
  model: ModelSpec,
  batchSize: number,
  seqLength: number,
): { bytes: number; step: CalcStep; note: string | null } {
  const V = model.vocab_size;
  if (V == null) {
    return {
      bytes: 0,
      step: {
        title: '출력 logits',
        formula: `배치 × 시퀀스 × 어휘 수 × ${LOGITS_BYTES_PER_ELEMENT}바이트`,
        substitution: '어휘 수 미확인',
        result: '0 (계산 제외)',
      },
      note: '어휘 수(vocab_size)를 몰라 출력 logits 메모리를 제외했습니다. 어휘가 큰 소형 모델은 과소 추정될 수 있습니다.',
    };
  }
  const bytes = batchSize * seqLength * V * LOGITS_BYTES_PER_ELEMENT;
  return {
    bytes,
    step: {
      title: '출력 logits',
      formula: `배치 × 시퀀스 × 어휘 수 × ${LOGITS_BYTES_PER_ELEMENT}바이트 (손실 계산용 FP32, checkpointing으로 줄지 않음)`,
      substitution: `${batchSize} × ${seqLength} × ${V} × ${LOGITS_BYTES_PER_ELEMENT}`,
      result: fmtGB(bytes),
    },
    note: null,
  };
}

/**
 * LoRA 어댑터 파라미터 수.
 * 대상: 어텐션 q, k, v, o + (dense 모델이고 intermediate_size가 있으면) MLP gate, up, down.
 * 선형층 하나당 rank × (입력 차원 + 출력 차원).
 * MoE 모델은 전문가 MLP를 제외하고 어텐션에만 적용한다고 가정.
 */
export function loraAdapterParams(model: ModelSpec, rank: number): { params: number; note: string } {
  const h = model.hidden_size;
  const L = model.num_layers;
  const hd = headDim(model);
  const heads = model.num_attention_heads;
  const kvh = model.num_kv_heads ?? heads;
  if (h == null || L == null || hd == null || heads == null || kvh == null) {
    return { params: 0, note: '모델 구조 정보가 부족해 어댑터 크기를 계산하지 못했습니다 (확인 필요).' };
  }
  const qOut = heads * hd;
  const kvOut = kvh * hd;
  let perLayer = rank * (h + qOut) + 2 * rank * (h + kvOut) + rank * (qOut + h);
  let targets = 'q, k, v, o';
  const I = model.intermediate_size;
  if (!model.is_moe && I != null) {
    perLayer += 2 * rank * (h + I) + rank * (I + h);
    targets += ', gate, up, down';
  }
  return {
    params: perLayer * L,
    note: `LoRA 대상 모듈: ${targets} (rank ${rank})${model.is_moe ? ' — MoE 전문가 MLP 제외' : ''}`,
  };
}

function overheadComponent(sum: number): MemoryComponent {
  return { key: 'overhead', label: '오버헤드', bytes: sum * TRAINING_OVERHEAD_RATIO };
}

function finish(components: MemoryComponent[], steps: CalcStep[], notes: string[]): MemoryBreakdown {
  const sum = components.reduce((s, c) => s + c.bytes, 0);
  const oh = overheadComponent(sum);
  steps.push({
    title: '오버헤드',
    formula: `위 합계 × ${TRAINING_OVERHEAD_RATIO} (CUDA 컨텍스트·임시 버퍼, 경험칙)`,
    substitution: `${fmtGB(sum)} × ${TRAINING_OVERHEAD_RATIO}`,
    result: fmtGB(oh.bytes),
  });
  const all = [...components, oh];
  return { components: all, totalBytes: sum + oh.bytes, steps, notes };
}

/** Full 파인튜닝 / 사전학습 (혼합정밀도) */
export function fullTrainingMemory(
  model: ModelSpec,
  p: TrainingParams,
  useCase: Extract<UseCase, 'full_ft' | 'pretrain'> = 'full_ft',
): MemoryBreakdown {
  const notes: string[] = [];
  const prec = trainingComputePrecision(p.precision);
  if (prec !== p.precision) {
    notes.push(
      `${p.precision} 선택: 전체 학습은 BF16 혼합정밀도 기준으로 계산했습니다 (FP8 학습은 프레임워크·하드웨어 의존).`,
    );
  }
  const P = model.params_b * BYTES_PER_GB; // 파라미터 개수
  const wb = BYTES_PER_PARAM[prec];
  const master = wb < MASTER_WEIGHT_BYTES ? MASTER_WEIGHT_BYTES : 0;
  const optState = OPTIMIZER_STATE_BYTES[p.optimizer];

  const weights = P * wb;
  const grads = P * wb;
  const optimizer = P * (master + optState);
  const act = activationBytes(model, p.batchSize, p.seqLength, p.gradientCheckpointing);
  const logits = logitsBytes(model, p.batchSize, p.seqLength);
  if (logits.note) notes.push(logits.note);
  const perParam = wb + wb + master + optState;

  const steps: CalcStep[] = [
    {
      title: '가중치 + 그래디언트 + 옵티마이저',
      formula: `파라미터 × (가중치 ${wb} + 그래디언트 ${wb} + 마스터 ${master} + ${OPTIMIZER_LABEL[p.optimizer]} 상태 ${optState}) = 파라미터 × ${perParam}바이트`,
      substitution: `${model.params_b}B × ${perParam}`,
      result: fmtGB(P * perParam),
    },
    act.step,
    logits.step,
  ];
  notes.push(
    '모델 상태(가중치·그래디언트·옵티마이저)는 ZeRO-3/FSDP처럼 전체 GPU에 균등 분산된다고 가정했습니다.',
  );
  if (useCase === 'pretrain') {
    notes.push('사전학습은 처리량 목표에 따라 메모리 하한보다 훨씬 많은 GPU가 필요할 수 있습니다.');
  }

  return finish(
    [
      { key: 'weights', label: '가중치', bytes: weights },
      { key: 'gradients', label: '그래디언트', bytes: grads },
      { key: 'optimizer', label: '옵티마이저', bytes: optimizer },
      { key: 'activations', label: '활성값', bytes: act.bytes },
      { key: 'logits', label: '출력 logits', bytes: logits.bytes },
    ],
    steps,
    notes,
  );
}

/** LoRA / QLoRA */
export function loraMemory(model: ModelSpec, p: TrainingParams, quantized: boolean): MemoryBreakdown {
  const notes: string[] = [];
  const P = model.params_b * BYTES_PER_GB;
  const baseBytesPerParam = quantized ? QLORA_BASE_BYTES_PER_PARAM : BYTES_PER_PARAM[p.precision];
  const base = P * baseBytesPerParam;
  const adapter = loraAdapterParams(model, p.loraRank);
  const adapterBytes = adapter.params * ADAPTER_BYTES_PER_PARAM;
  const act = activationBytes(model, p.batchSize, p.seqLength, p.gradientCheckpointing);
  const logits = logitsBytes(model, p.batchSize, p.seqLength);
  notes.push(adapter.note);
  if (logits.note) notes.push(logits.note);
  if (quantized) notes.push('QLoRA: 기본 가중치는 선택 정밀도와 무관하게 NF4(0.5바이트/파라미터)로 계산했습니다.');
  if (!quantized && (p.precision === 'INT4' || p.precision === 'FP4')) {
    notes.push('4비트 기본 가중치로 LoRA를 하려면 QLoRA 용도를 선택하는 것이 일반적입니다.');
  }

  const steps: CalcStep[] = [
    {
      title: quantized ? '기본 가중치 (NF4)' : '기본 가중치 (고정)',
      formula: `총 파라미터 × ${baseBytesPerParam}바이트`,
      substitution: `${model.params_b}B × ${baseBytesPerParam}`,
      result: fmtGB(base),
    },
    {
      title: '어댑터 (가중치·그래디언트·옵티마이저)',
      formula: `어댑터 파라미터 × ${ADAPTER_BYTES_PER_PARAM}바이트, 어댑터 = Σ rank × (입력 + 출력) × 레이어`,
      substitution: `${fmtNum(adapter.params)} × ${ADAPTER_BYTES_PER_PARAM}`,
      result: fmtGB(adapterBytes),
    },
    act.step,
    logits.step,
  ];

  return finish(
    [
      { key: 'weights', label: '가중치', bytes: base },
      { key: 'adapter', label: '어댑터', bytes: adapterBytes },
      { key: 'activations', label: '활성값', bytes: act.bytes },
      { key: 'logits', label: '출력 logits', bytes: logits.bytes },
    ],
    steps,
    notes,
  );
}
