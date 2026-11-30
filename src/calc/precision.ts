import { BYTES_PER_PARAM, PRECISION_HW_REQUIREMENT } from './constants';
import type { GpuSpec, HwPrecision, Precision, UseCase } from './types';

export function bytesPerParam(precision: Precision): number {
  return BYTES_PER_PARAM[precision];
}

/** 학습 용도는 가중치·그래디언트를 BF16(혼합정밀도) 또는 FP32로만 계산한다. */
export function trainingComputePrecision(precision: Precision): 'FP32' | 'BF16' {
  return precision === 'FP32' ? 'FP32' : 'BF16';
}

/** 용도와 정밀도 조합에서 GPU가 갖춰야 할 하드웨어 정밀도 */
export function requiredHwPrecision(useCase: UseCase, precision: Precision): HwPrecision | null {
  switch (useCase) {
    case 'hpc':
      return 'FP64';
    case 'full_ft':
    case 'pretrain':
      return trainingComputePrecision(precision);
    case 'qlora':
      // NF4 가중치는 BF16으로 역양자화 후 연산
      return 'BF16';
    case 'lora':
      // 기본 가중치를 FP8로 두는 경우 FP8 연산 지원 필요. INT4/FP4/INT8은 가중치 전용으로 보고 BF16 연산
      return precision === 'FP8' ? 'FP8' : 'BF16';
    case 'inference':
      return PRECISION_HW_REQUIREMENT[precision];
  }
}

export interface PrecisionCheck {
  supported: boolean;
  reason: string | null;
}

export function checkPrecisionSupport(
  gpu: GpuSpec,
  useCase: UseCase,
  precision: Precision,
): PrecisionCheck {
  const required = requiredHwPrecision(useCase, precision);
  if (useCase === 'hpc') {
    if (gpu.fp64_class === 'strong') return { supported: true, reason: null };
    if (gpu.fp64_class === 'weak')
      return { supported: false, reason: 'FP64 성능이 약한 GPU (HPC 부적합)' };
    return { supported: false, reason: 'FP64 성능 데이터 없음 (확인 필요)' };
  }
  if (required == null) return { supported: true, reason: null };
  const list = gpu.supported_precisions;
  const ok =
    list.includes(required) ||
    // BF16 선택은 FP16 지원으로도 충족 (UI에서 BF16/FP16을 하나로 묶음)
    (required === 'BF16' && list.includes('FP16'));
  return ok
    ? { supported: true, reason: null }
    : { supported: false, reason: `${required} 미지원 (데이터시트 기준)` };
}
