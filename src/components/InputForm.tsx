import { OPTIMIZER_LABEL, PRECISION_LABEL, USE_CASE_LABEL } from '../calc/constants';
import { DEFAULT_INPUT } from '../calc/defaults';
import { CUSTOM_MODEL_ID } from '../calc/model';
import type { GpuSpec, ModelSpec, Optimizer, Precision, SizingInput, UseCase } from '../calc/types';
import { Field, NumberField, Segmented, SelectField } from './fields';

interface Props {
  input: SizingInput;
  onChange: (next: SizingInput) => void;
  models: ModelSpec[];
  gpus: GpuSpec[];
}

const USE_CASES = Object.entries(USE_CASE_LABEL).map(([value, label]) => ({ value: value as UseCase, label }));
const PRECISIONS = (Object.keys(PRECISION_LABEL) as Precision[]).map((p) => ({ value: p, label: PRECISION_LABEL[p] }));
const TRAINING: UseCase[] = ['full_ft', 'lora', 'qlora', 'pretrain'];

export default function InputForm({ input, onChange, models, gpus }: Props) {
  const set = <K extends keyof SizingInput>(key: K, value: SizingInput[K]) => onChange({ ...input, [key]: value });
  const setCustom = <K extends keyof SizingInput['custom']>(key: K, value: SizingInput['custom'][K]) =>
    onChange({ ...input, custom: { ...input.custom, [key]: value } });

  const isTraining = TRAINING.includes(input.useCase);
  const isInference = input.useCase === 'inference';
  const isHpc = input.useCase === 'hpc';
  const preset = models.find((m) => m.id === input.modelId);
  const families = [...new Set(models.map((m) => m.family))];
  // 보이는 섹션만 차례로 번호를 매긴다 (용도별로 섹션 구성이 달라 고정 번호를 쓰면 건너뜀)
  let secNo = 0;
  const sec = () => ++secNo;

  return (
    <form className="input-form" onSubmit={(e) => e.preventDefault()}>
      <div className="form-head">
        <h2>입력</h2>
        <button type="button" className="btn ghost small" onClick={() => onChange(structuredClone(DEFAULT_INPUT))}>
          초기화
        </button>
      </div>

      <fieldset>
        <legend>{sec()}. 용도</legend>
        <div className="chip-grid" role="radiogroup" aria-label="용도">
          {USE_CASES.map((u) => (
            <button
              key={u.value}
              type="button"
              role="radio"
              aria-checked={input.useCase === u.value}
              className={`chip ${input.useCase === u.value ? 'active' : ''}`}
              onClick={() => set('useCase', u.value)}
            >
              {u.label}
            </button>
          ))}
        </div>
      </fieldset>

      {!isHpc && (
        <fieldset>
          <legend>{sec()}. 모델</legend>
          <Field label="모델 프리셋">
            <select value={input.modelId} onChange={(e) => set('modelId', e.target.value)}>
              {families.map((f) => (
                <optgroup key={f} label={f}>
                  {models
                    .filter((m) => m.family === f)
                    .map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.name} — {m.is_moe ? `총 ${m.params_b}B / 활성 ${m.active_params_b ?? '?'}B` : `${m.params_b}B`}
                      </option>
                    ))}
                </optgroup>
              ))}
              <option value={CUSTOM_MODEL_ID}>직접 입력…</option>
            </select>
          </Field>
          {preset && (
            <p className="model-meta">
              레이어 {preset.num_layers ?? '?'} · hidden {preset.hidden_size ?? '?'} · head {preset.num_attention_heads ?? '?'} / KV{' '}
              {preset.num_kv_heads ?? '?'}
              {preset.attention_type === 'MLA' && ' · MLA'}
              {preset.sliding_window != null && ` · 슬라이딩 ${preset.sliding_window}`}
              {' · '}
              <a href={preset.source_url} target="_blank" rel="noreferrer">
                모델 카드
              </a>
            </p>
          )}
          {input.modelId === CUSTOM_MODEL_ID && (
            <div className="grid-2">
              <NumberField label="파라미터 수 (B)" value={input.custom.params_b} min={0.1} step={0.1} onChange={(v) => setCustom('params_b', v ?? 0)} />
              <NumberField label="레이어 수" value={input.custom.num_layers} min={1} onChange={(v) => setCustom('num_layers', v ?? 0)} />
              <NumberField label="hidden size" value={input.custom.hidden_size} min={1} onChange={(v) => setCustom('hidden_size', v ?? 0)} />
              <NumberField
                label="attention head 수"
                value={input.custom.num_attention_heads}
                min={1}
                onChange={(v) => setCustom('num_attention_heads', v ?? 1)}
              />
              <NumberField label="KV head 수" value={input.custom.num_kv_heads} min={1} onChange={(v) => setCustom('num_kv_heads', v ?? 1)} />
              <label className="check">
                <input type="checkbox" checked={input.custom.is_moe} onChange={(e) => setCustom('is_moe', e.target.checked)} />
                MoE 모델
              </label>
              {input.custom.is_moe && (
                <NumberField
                  label="활성 파라미터 (B)"
                  value={input.custom.active_params_b}
                  step={0.1}
                  optional
                  onChange={(v) => setCustom('active_params_b', v)}
                  hint={
                    input.custom.active_params_b != null && input.custom.active_params_b > input.custom.params_b
                      ? `총 파라미터(${input.custom.params_b}B)보다 클 수 없어 ${input.custom.params_b}B로 계산합니다`
                      : '속도 추정에 사용. 위 파라미터 수는 총 파라미터'
                  }
                />
              )}
            </div>
          )}
        </fieldset>
      )}

      {!isHpc && (
        <fieldset>
          <legend>{sec()}. 정밀도</legend>
          <div className="grid-2">
            <SelectField
              label={input.useCase === 'qlora' ? '정밀도 (QLoRA 기본 가중치는 NF4 고정)' : '가중치 정밀도'}
              value={input.precision}
              options={PRECISIONS}
              onChange={(v) => set('precision', v)}
            />
            {isInference && (
              <SelectField
                label="KV 캐시 정밀도"
                value={input.kvPrecision}
                options={[
                  { value: 'BF16', label: 'BF16 / FP16' },
                  { value: 'FP8', label: 'FP8' },
                  { value: 'FP32', label: 'FP32' },
                ]}
                onChange={(v) => set('kvPrecision', v)}
              />
            )}
          </div>
        </fieldset>
      )}

      {isInference && (
        <fieldset>
          <legend>{sec()}. 추론 조건</legend>
          <div className="grid-2">
            <NumberField label="컨텍스트 길이 (토큰)" value={input.contextLength} min={1} step={1024} onChange={(v) => set('contextLength', v ?? 1)} />
            <NumberField label="동시 사용자 수" value={input.concurrentUsers} min={1} onChange={(v) => set('concurrentUsers', v ?? 1)} />
            <NumberField
              label="목표 토큰/초 (사용자당)"
              value={input.targetTokensPerSec}
              optional
              onChange={(v) => set('targetTokensPerSec', v)}
              hint="입력 시 대역폭 기준으로 GPU 수를 늘릴 수 있음"
            />
          </div>
        </fieldset>
      )}

      {isTraining && (
        <fieldset>
          <legend>{sec()}. 학습 조건</legend>
          <div className="grid-2">
            <NumberField label="배치 크기 (GPU 전체 합)" value={input.batchSize} min={1} onChange={(v) => set('batchSize', v ?? 1)} />
            <NumberField label="시퀀스 길이" value={input.seqLength} min={1} step={512} onChange={(v) => set('seqLength', v ?? 1)} />
            {(input.useCase === 'full_ft' || input.useCase === 'pretrain') && (
              <SelectField<Optimizer>
                label="옵티마이저"
                value={input.optimizer}
                options={(Object.keys(OPTIMIZER_LABEL) as Optimizer[]).map((o) => ({ value: o, label: OPTIMIZER_LABEL[o] }))}
                onChange={(v) => set('optimizer', v)}
              />
            )}
            {(input.useCase === 'lora' || input.useCase === 'qlora') && (
              <NumberField label="LoRA rank" value={input.loraRank} min={1} onChange={(v) => set('loraRank', v ?? 1)} />
            )}
            <label className="check">
              <input
                type="checkbox"
                checked={input.gradientCheckpointing}
                onChange={(e) => set('gradientCheckpointing', e.target.checked)}
              />
              Gradient checkpointing 사용
            </label>
          </div>
        </fieldset>
      )}

      {isHpc && (
        <fieldset>
          <legend>{sec()}. HPC 조건</legend>
          <NumberField
            label="작업 데이터 크기 (GB)"
            value={input.hpcDataGb}
            min={1}
            onChange={(v) => set('hpcDataGb', v ?? 1)}
            hint="GPU 메모리에 올라가야 하는 데이터 총량 (FP64 기준)"
          />
        </fieldset>
      )}

      <fieldset>
        <legend>{sec()}. 선호·제약</legend>
        <div className="grid-2">
          <Field label="선호 GPU">
            <select value={input.preferredGpuId ?? ''} onChange={(e) => set('preferredGpuId', e.target.value || null)}>
              <option value="">없음 (자동 추천)</option>
              {gpus.map((g) => (
                <option key={g.id} value={g.id}>
                  {g.name}
                  {g.vram_gb == null ? ' (데이터 확인 필요)' : ''}
                </option>
              ))}
            </select>
          </Field>
          <Segmented
            label="폼팩터"
            value={input.formFactor}
            options={[
              { value: 'any', label: '무관' },
              { value: 'PCIe', label: 'PCIe' },
              { value: 'SXM', label: 'SXM' },
            ]}
            onChange={(v) => set('formFactor', v)}
          />
          <NumberField
            label="랙당 가용 전력 (kW)"
            value={input.rackPowerKw}
            optional
            step={1}
            onChange={(v) => set('rackPowerKw', v)}
          />
          <Segmented
            label="냉각"
            value={input.cooling}
            options={[
              { value: 'air', label: '공랭' },
              { value: 'liquid', label: '수랭' },
            ]}
            onChange={(v) => set('cooling', v)}
          />
          <SelectField
            label="예산 등급"
            value={input.budgetTier == null ? '' : String(input.budgetTier)}
            options={[
              { value: '', label: '제한 없음' },
              { value: '1', label: '1 — 보급형 (L4, L40S, RTX PRO)' },
              { value: '2', label: '2 — 중급 (A100, H100/H200 PCIe·NVL)' },
              { value: '3', label: '3 — 고급 (H100/H200 SXM, B200, B300)' },
            ]}
            onChange={(v) => set('budgetTier', v === '' ? null : (Number(v) as 1 | 2 | 3))}
            hint="가격 등급은 수동 설정한 참고값"
          />
        </div>
      </fieldset>
    </form>
  );
}
