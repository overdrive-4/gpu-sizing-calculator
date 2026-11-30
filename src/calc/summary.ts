import { OPTIMIZER_LABEL, PRECISION_LABEL, USE_CASE_LABEL } from './constants';
import { fmtGB, fmtKw, fmtNum } from './format';
import type { SizingResult } from './types';

/** 견적 메모용 요약 텍스트 */
export function buildSummaryText(r: SizingResult, shareUrl?: string): string {
  const { input, model, memory, recommended, server, warnings } = r;
  const lines: string[] = [];
  lines.push('[GPU 서버 사이징 요약]');
  lines.push(`- 용도: ${USE_CASE_LABEL[input.useCase]}`);
  if (input.useCase !== 'hpc') {
    lines.push(
      `- 모델: ${model.name} (${model.params_b}B${model.is_moe && model.active_params_b ? `, 활성 ${model.active_params_b}B` : ''})`,
    );
    lines.push(`- 정밀도: ${PRECISION_LABEL[input.precision]}`);
  } else {
    lines.push(`- 작업 데이터: ${input.hpcDataGb} GB (FP64)`);
  }
  if (input.useCase === 'inference') {
    lines.push(`- 조건: 컨텍스트 ${fmtNum(input.contextLength)} 토큰, 동시 사용자 ${input.concurrentUsers}명`);
  } else if (input.useCase !== 'hpc') {
    lines.push(
      `- 조건: 배치 ${input.batchSize}, 시퀀스 ${fmtNum(input.seqLength)}, ${OPTIMIZER_LABEL[input.optimizer]}, checkpointing ${input.gradientCheckpointing ? '사용' : '미사용'}`,
    );
  }
  lines.push(`- 총 필요 VRAM: ${fmtGB(memory.totalBytes)}`);
  lines.push(`  (${memory.components.map((c) => `${c.label} ${fmtGB(c.bytes)}`).join(', ')})`);
  if (recommended && server) {
    lines.push(`- 추천 GPU: ${recommended.gpu.name} × ${recommended.gpuCount}장`);
    lines.push(`- 서버: ${server.nodes}대 (서버당 GPU ${server.gpusPerNode}장)`);
    lines.push(
      `- 서버당 사양(경험칙): CPU ${server.cpuCoresPerNode}코어 이상, RAM ${fmtNum(server.ramGbPerNode)}GB, NVMe ${server.nvmeTbPerNode.toFixed(2)}TB, 전력 ${fmtKw(server.powerWPerNode)}`,
    );
    lines.push(`- 노드 내 연결: ${server.intraNodeInterconnect}`);
    if (server.interNodeNetwork) lines.push(`- 노드 간 네트워크: ${server.interNodeNetwork}`);
    lines.push(`- 총 전력: ${fmtKw(server.totalPowerW)}`);
    if (recommended.throughput) {
      const t = recommended.throughput;
      const lower =
        t.nvlinkGroupGpus < t.tensorParallelGpus
          ? ` (NVLink 범위만 텐서 병렬 시 ${t.singleStreamTpsNvlinkOnly.toFixed(0)} tok/s)`
          : '';
      lines.push(
        `- 디코드 속도 이론 상한(실측 아님): 단일 스트림 ${t.singleStreamTps.toFixed(0)} tok/s${lower}, 동시 ${input.concurrentUsers}명 시 사용자당 ${t.perUserTpsAtConcurrency.toFixed(0)} tok/s`,
      );
    }
  } else {
    lines.push('- 추천 GPU: 조건을 만족하는 GPU 없음');
  }
  const important = warnings.filter((w) => w.level !== 'info');
  if (important.length) {
    lines.push('- 주의:');
    for (const w of important) lines.push(`  · ${w.message}`);
  }
  lines.push('※ 메모리·서버 사양은 근사치이며, 서버 사양은 경험칙 기반입니다. 최종 견적 전 실측·벤더 확인 필요.');
  if (shareUrl) lines.push(`링크: ${shareUrl}`);
  return lines.join('\n');
}
