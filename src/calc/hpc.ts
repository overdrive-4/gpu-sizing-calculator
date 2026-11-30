import { BYTES_PER_GB, HPC_OVERHEAD_RATIO } from './constants';
import { fmtGB } from './format';
import type { MemoryBreakdown } from './types';

/** HPC(FP64): 사용자가 입력한 작업 데이터 크기 + 오버헤드 */
export function hpcMemory(dataGb: number): MemoryBreakdown {
  const data = dataGb * BYTES_PER_GB;
  const overhead = data * HPC_OVERHEAD_RATIO;
  return {
    components: [
      { key: 'data', label: '작업 데이터', bytes: data },
      { key: 'overhead', label: '오버헤드', bytes: overhead },
    ],
    totalBytes: data + overhead,
    steps: [
      {
        title: '작업 데이터',
        formula: '입력한 작업 데이터 크기 (GPU 메모리에 상주)',
        substitution: `${dataGb} GB`,
        result: fmtGB(data),
      },
      {
        title: '오버헤드',
        formula: `작업 데이터 × ${HPC_OVERHEAD_RATIO}`,
        substitution: `${fmtGB(data)} × ${HPC_OVERHEAD_RATIO}`,
        result: fmtGB(overhead),
      },
    ],
    notes: ['HPC는 모델이 아니라 작업 데이터 크기 기준으로 계산합니다. FP64 성능이 강한 GPU만 추천합니다.'],
  };
}
