import { useEffect, useMemo, useState } from 'react';
import { computeSizing } from './calc/recommend';
import type { SizingInput } from './calc/types';
import { inputToQuery, queryToInput } from './calc/urlState';
import InputForm from './components/InputForm';
import ResultPanel from './components/ResultPanel';
import { GPUS, MODELS } from './data';

export default function App() {
  const [input, setInput] = useState<SizingInput>(() => queryToInput(window.location.search));

  // 입력값을 URL 쿼리에 저장 (공유 링크)
  useEffect(() => {
    const q = inputToQuery(input);
    const url = `${window.location.pathname}${q ? `?${q}` : ''}${window.location.hash}`;
    window.history.replaceState(null, '', url);
  }, [input]);

  const result = useMemo(() => computeSizing(input, MODELS, GPUS), [input]);

  return (
    <div className="app">
      <header className="app-header">
        <h1>GPU 서버 사이징 계산기</h1>
        <p className="subtitle">
          용도·모델·정밀도·사용 규모를 입력하면 필요 VRAM, 추천 GPU와 서버 기본 사양을 계산합니다. 결과는 상담·견적 초안용
          근사치입니다.
        </p>
      </header>
      <main className="layout">
        <section className="panel input-panel no-print" aria-label="입력">
          <InputForm input={input} onChange={setInput} models={MODELS} gpus={GPUS} />
        </section>
        <section className="panel result-panel" aria-label="결과">
          <ResultPanel result={result} />
        </section>
      </main>
      <footer className="app-footer">
        GPU·모델 수치는 제조사 공식 자료와 Hugging Face 모델 카드 기준이며, 출처는 '계산 근거'에서 확인할 수 있습니다.
      </footer>
    </div>
  );
}
