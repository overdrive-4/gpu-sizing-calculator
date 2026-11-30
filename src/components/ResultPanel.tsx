import { useEffect, useState } from 'react';
import { PRECISION_LABEL, RULE_OF_THUMB, USABLE_VRAM_RATIO, USE_CASE_LABEL } from '../calc/constants';
import { fmtGB, fmtKw, fmtNum, toGB } from '../calc/format';
import { buildSummaryText } from '../calc/summary';
import type { CandidateResult, MemoryKey, SizingResult, Warning } from '../calc/types';

const SEG_CLASS: Record<MemoryKey, string> = {
  weights: 'seg-weights',
  adapter: 'seg-adapter',
  kvCache: 'seg-kv',
  gradients: 'seg-grad',
  optimizer: 'seg-opt',
  activations: 'seg-act',
  // 학습에는 KV 캐시가 없으므로 같은 색을 logits에 쓴다
  logits: 'seg-kv',
  data: 'seg-weights',
  overhead: 'seg-overhead',
};

export default function ResultPanel({ result }: { result: SizingResult }) {
  const { input, model, memory, recommended, server, warnings } = result;
  const [copied, setCopied] = useState<string | null>(null);
  const [detailsOpen, setDetailsOpen] = useState(false);

  // 인쇄 시 "계산 근거"를 펼쳐서 함께 출력
  useEffect(() => {
    let wasOpen = false;
    const before = () => {
      setDetailsOpen((o) => {
        wasOpen = o;
        return true;
      });
    };
    const after = () => setDetailsOpen(wasOpen);
    window.addEventListener('beforeprint', before);
    window.addEventListener('afterprint', after);
    return () => {
      window.removeEventListener('beforeprint', before);
      window.removeEventListener('afterprint', after);
    };
  }, []);

  const copy = async (text: string, what: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(what);
    } catch {
      window.prompt('아래 내용을 복사하세요', text);
    }
    window.setTimeout(() => setCopied(null), 2000);
  };

  const headline =
    input.useCase === 'hpc'
      ? `HPC (FP64) · 데이터 ${input.hpcDataGb} GB`
      : `${USE_CASE_LABEL[input.useCase]} · ${model.name} · ${PRECISION_LABEL[input.precision]}`;

  return (
    <div className="results">
      <div className="result-head">
        <div>
          <h2>결과</h2>
          <p className="headline">{headline}</p>
        </div>
        <div className="actions no-print">
          <button type="button" className="btn" onClick={() => copy(buildSummaryText(result, window.location.href), 'summary')}>
            {copied === 'summary' ? '복사됨 ✓' : '요약 복사'}
          </button>
          <button type="button" className="btn ghost" onClick={() => copy(window.location.href, 'link')}>
            {copied === 'link' ? '복사됨 ✓' : '링크 복사'}
          </button>
          <button type="button" className="btn ghost" onClick={() => window.print()}>
            인쇄
          </button>
        </div>
      </div>

      {/* 1) 요약 카드 */}
      <div className="cards">
        <div className="card">
          <span className="card-label">총 필요 VRAM</span>
          <span className="card-value">{fmtGB(memory.totalBytes)}</span>
        </div>
        <div className="card">
          <span className="card-label">추천 GPU × 수량</span>
          <span className="card-value">
            {recommended ? (
              <>
                {recommended.gpu.name} <span className="times">×</span> {recommended.gpuCount}
              </>
            ) : (
              '해당 없음'
            )}
          </span>
        </div>
        <div className="card">
          <span className="card-label">서버 대수</span>
          <span className="card-value">
            {server ? `${server.nodes}대` : '—'}
            {server && <span className="card-sub"> (서버당 GPU {server.gpusPerNode}장)</span>}
          </span>
        </div>
      </div>

      {/* 5) 경고 — 눈에 띄도록 요약 바로 아래 */}
      <WarningList warnings={warnings} />

      {/* 2) VRAM 구성 */}
      <section className="block">
        <h3>VRAM 구성</h3>
        <div className="bar" role="img" aria-label="VRAM 구성 막대">
          {memory.components
            .filter((c) => c.bytes > 0)
            .map((c) => (
              <div
                key={c.key}
                className={`seg ${SEG_CLASS[c.key]}`}
                style={{ flexGrow: c.bytes }}
                title={`${c.label} ${fmtGB(c.bytes)}`}
              />
            ))}
        </div>
        <ul className="legend">
          {memory.components.map((c) => (
            <li key={c.key}>
              <span className={`swatch ${SEG_CLASS[c.key]}`} />
              {c.label} <b>{fmtGB(c.bytes)}</b>
              <span className="muted"> ({memory.totalBytes ? ((c.bytes / memory.totalBytes) * 100).toFixed(0) : 0}%)</span>
            </li>
          ))}
        </ul>
        {recommended?.gpu.vram_gb != null && recommended.gpuCount != null && (
          <p className="muted small">
            추천 구성 사용 가능 VRAM: {recommended.gpuCount} × {recommended.gpu.vram_gb}GB × {USABLE_VRAM_RATIO} ={' '}
            {fmtNum(recommended.gpuCount * recommended.gpu.vram_gb * USABLE_VRAM_RATIO)} GB (사용률{' '}
            {((toGB(memory.totalBytes) / (recommended.gpuCount * recommended.gpu.vram_gb * USABLE_VRAM_RATIO)) * 100).toFixed(0)}%)
          </p>
        )}
      </section>

      {/* 3) 대안 GPU 비교표 */}
      <section className="block">
        <h3>대안 GPU 비교</h3>
        <div className="table-wrap">
          <table className="compare">
            <thead>
              <tr>
                <th>GPU</th>
                <th className="num">VRAM</th>
                <th className="num">필요 수량</th>
                <th className="num">서버</th>
                <th className="num">총 전력</th>
                {input.useCase === 'inference' && <th className="num">디코드 상한*</th>}
                <th>상태</th>
              </tr>
            </thead>
            <tbody>
              {result.candidates.map((c) => (
                <CompareRow key={c.gpu.id} c={c} isRec={c === recommended} showTps={input.useCase === 'inference'} />
              ))}
            </tbody>
          </table>
        </div>
        {input.useCase === 'inference' && (
          <p className="muted small">
            * 단일 스트림 디코드 토큰/초 이론 상한 = 노드 내 GPU 대역폭 합(PCIe 텐서 병렬 포함) ÷ (활성 파라미터 × 정밀도 바이트). NVLink가 없거나 범위를 넘는 구성은 괄호 안에 NVLink 범위만 텐서 병렬로 쓸 때의 하한을 함께 표시. <b>이론값, 실측 아님.</b>
          </p>
        )}
      </section>

      {/* 4) 서버 기본 사양 */}
      {server && recommended && (
        <section className="block">
          <h3>
            서버 기본 사양 <span className="badge">{RULE_OF_THUMB}</span>
          </h3>
          <table className="spec">
            <tbody>
              <tr>
                <th>구성</th>
                <td>
                  {recommended.gpu.name} {server.gpusPerNode}장 × 서버 {server.nodes}대 (총 {recommended.gpuCount}장)
                </td>
              </tr>
              <tr>
                <th>CPU</th>
                <td>서버당 {server.cpuCoresPerNode}코어 이상</td>
              </tr>
              <tr>
                <th>시스템 RAM</th>
                <td>서버당 {fmtNum(server.ramGbPerNode)} GB 이상</td>
              </tr>
              <tr>
                <th>로컬 NVMe</th>
                <td>서버당 {server.nvmeTbPerNode.toFixed(2)} TB 이상</td>
              </tr>
              <tr>
                <th>GPU 간 연결</th>
                <td>{server.intraNodeInterconnect}</td>
              </tr>
              {server.interNodeNetwork && (
                <tr>
                  <th>노드 간 네트워크</th>
                  <td>{server.interNodeNetwork}</td>
                </tr>
              )}
              <tr>
                <th>프런트엔드 네트워크</th>
                <td>{server.frontendNetwork}</td>
              </tr>
              <tr>
                <th>서버당 전력</th>
                <td>{fmtKw(server.powerWPerNode)}</td>
              </tr>
              <tr>
                <th>총 전력</th>
                <td>{fmtKw(server.totalPowerW)}</td>
              </tr>
              {server.serversPerRack != null && (
                <tr>
                  <th>랙 배치</th>
                  <td>
                    랙당 {server.serversPerRack}대
                    {server.racksNeeded != null ? ` → ${server.racksNeeded}개 랙` : ' (랙 전력 한도 초과)'}
                  </td>
                </tr>
              )}
              {recommended.throughput && (
                <tr>
                  <th>디코드 속도 (이론 상한, 실측 아님)</th>
                  <td>
                    단일 스트림 {fmtNum(recommended.throughput.singleStreamTps)} tok/s
                    {recommended.throughput.nvlinkGroupGpus < recommended.throughput.tensorParallelGpus &&
                      ` (NVLink 범위만 텐서 병렬 시 ${fmtNum(recommended.throughput.singleStreamTpsNvlinkOnly)} tok/s)`}{' '}
                    · 동시 {input.concurrentUsers}명 시 사용자당{' '}
                    {fmtNum(recommended.throughput.perUserTpsAtConcurrency, 1)} tok/s (합계 {fmtNum(recommended.throughput.aggregateTps)}{' '}
                    tok/s, KV 읽기 포함)
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </section>
      )}

      {/* 6) 계산 근거 */}
      <details className="block details" open={detailsOpen}>
        <summary
          onClick={(e) => {
            e.preventDefault();
            setDetailsOpen((o) => !o);
          }}
        >
          계산 근거 (공식·대입값·출처)
        </summary>
        <table className="steps">
          <thead>
            <tr>
              <th>항목</th>
              <th>공식</th>
              <th>대입</th>
              <th className="num">결과</th>
            </tr>
          </thead>
          <tbody>
            {[...result.steps, ...(server?.steps ?? [])].map((s, i) => (
              <tr key={i}>
                <td>{s.title}</td>
                <td>{s.formula}</td>
                <td className="mono">{s.substitution}</td>
                <td className="num">{s.result}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {memory.notes.length > 0 && (
          <>
            <h4>가정</h4>
            <ul className="notes">
              {memory.notes.map((n, i) => (
                <li key={i}>{n}</li>
              ))}
            </ul>
          </>
        )}
        <h4>데이터 출처</h4>
        <ul className="notes">
          {input.useCase !== 'hpc' && model.source_url && (
            <li>
              모델: {model.name} —{' '}
              <a href={model.source_url} target="_blank" rel="noreferrer">
                모델 카드
              </a>
              {model.config_url && (
                <>
                  {' · '}
                  <a href={model.config_url} target="_blank" rel="noreferrer">
                    config.json
                  </a>
                </>
              )}{' '}
              <span className="muted">(확인일 {model.verified_date})</span>
              {model.notes && <div className="muted small">{model.notes}</div>}
            </li>
          )}
          {result.candidates.map((c) => (
            <li key={c.gpu.id}>
              {c.gpu.name} —{' '}
              <a href={c.gpu.source_url} target="_blank" rel="noreferrer">
                공식 자료
              </a>
              {c.gpu.source_urls_extra?.map((u, i) => (
                <span key={u}>
                  {' · '}
                  <a href={u} target="_blank" rel="noreferrer">
                    추가 {i + 1}
                  </a>
                </span>
              ))}{' '}
              <span className="muted">(확인일 {c.gpu.verified_date})</span>
              {c.gpu.notes && <div className="muted small">{c.gpu.notes}</div>}
            </li>
          ))}
        </ul>
        <p className="muted small">
          계수(오버헤드 비율, 사용 가능 VRAM 비율, 서버 경험칙 등)는 src/calc/constants.ts에서 조정할 수 있습니다.
        </p>
      </details>
    </div>
  );
}

function CompareRow({ c, isRec, showTps }: { c: CandidateResult; isRec: boolean; showTps: boolean }) {
  return (
    <tr className={`${isRec ? 'rec' : ''} ${c.eligible ? '' : 'excluded'}`}>
      <td>
        <b>{c.gpu.name}</b>
        <div className="muted small">
          {c.gpu.form_factor}
          {c.gpu.memory_type ? ` · ${c.gpu.memory_type}` : ''}
        </div>
      </td>
      <td className="num">{c.gpu.vram_gb != null ? `${c.gpu.vram_gb} GB` : '확인 필요'}</td>
      <td className="num">
        {c.gpuCount ?? '—'}
        {c.rawGpuCount != null && c.gpuCount != null && c.rawGpuCount !== c.gpuCount && (
          <div className="muted small">(최소 {c.rawGpuCount})</div>
        )}
      </td>
      <td className="num">{c.nodes ?? '—'}</td>
      <td className="num">{fmtKw(c.totalPowerW)}</td>
      {showTps && (
        <td className="num">
          {c.throughput ? `${fmtNum(c.throughput.singleStreamTps)} tok/s` : '—'}
          {c.throughput && c.throughput.nvlinkGroupGpus < c.throughput.tensorParallelGpus && (
            <div className="muted small">(하한 {fmtNum(c.throughput.singleStreamTpsNvlinkOnly)})</div>
          )}
        </td>
      )}
      <td>
        {isRec && <span className="badge rec-badge">추천</span>}
        {!c.eligible && <span className="badge ex-badge">제외</span>}
        {c.excludeReasons.length > 0 && <div className="small reason">{c.excludeReasons.join(' · ')}</div>}
        {c.eligible && c.cautions.length > 0 && <div className="small muted">{c.cautions.join(' · ')}</div>}
      </td>
    </tr>
  );
}

const LEVEL_LABEL = { error: '오류', warn: '주의', info: '참고' } as const;

function WarningList({ warnings }: { warnings: Warning[] }) {
  if (warnings.length === 0) return null;
  const order = { error: 0, warn: 1, info: 2 } as const;
  const sorted = [...warnings].sort((a, b) => order[a.level] - order[b.level]);
  return (
    <section className="block">
      <h3>경고</h3>
      <ul className="warnings">
        {sorted.map((w, i) => (
          <li key={i} className={`warn-${w.level}`}>
            <span className="warn-tag">{LEVEL_LABEL[w.level]}</span>
            <span>{w.message}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
