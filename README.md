# GPU 서버 Sizing 계산기

고객 요구사항(용도, 모델, 정밀도, 사용 규모)을 입력하면 필요 VRAM, 추천 GPU 모델·수량, 서버 기본 사양(대수, CPU, RAM, 스토리지, 네트워크, 전력)을 계산하는 정적 웹 계산기입니다. 영업·기술 담당자의 고객 상담과 견적 초안용이며, 결과는 **근사치**입니다.

- Vite + React + TypeScript, 백엔드 없음
- 계산 로직은 UI와 분리된 순수 함수(`src/calc/`), Vitest 단위 테스트
- GPU·모델 데이터는 JSON(`src/data/`)으로 분리, 모든 수치에 출처 URL 기록

## 실행 방법

Node.js 20 이상이 필요합니다.

```bash
npm install        # 의존성 설치
npm run dev        # 개발 서버 (http://localhost:5173)
npm run test       # 단위 테스트
npm run build      # 타입 검사 + 정적 빌드 → dist/
npm run preview    # 빌드 결과 미리보기
```

`dist/` 폴더를 아무 정적 호스팅(사내 웹서버, S3, GitHub Pages 등)에 올리면 됩니다. 상대 경로(`base: './'`)로 빌드되므로 하위 경로에 올려도 동작합니다.

## 사용법

- 왼쪽에서 입력하면 오른쪽 결과가 바로 갱신됩니다(모바일에서는 위아래 배치).
- **요약 복사**: 견적 메모용 텍스트(공유 링크 포함)를 클립보드에 복사합니다.
- **링크 복사**: 현재 입력값이 URL 쿼리에 저장되어 있어 그대로 공유할 수 있습니다. 기본값과 같은 항목은 URL에서 생략됩니다.
- **인쇄**: 입력 폼을 빼고 결과만 인쇄합니다. "계산 근거"는 자동으로 펼쳐지고 링크 주소도 함께 출력됩니다.

## 폴더 구조

```
src/
├─ calc/                 # 순수 계산 함수 (UI 의존 없음)
│  ├─ constants.ts       # ★ 모든 계수 — 여기만 고치면 계산이 바뀜
│  ├─ types.ts           # 입력·결과·데이터 타입
│  ├─ precision.ts       # 정밀도 바이트, GPU 정밀도 호환성 판정
│  ├─ inference.ts       # 가중치, KV 캐시(GQA/MLA/슬라이딩), 추론 메모리
│  ├─ training.ts        # Full/사전학습, LoRA/QLoRA, 활성값, logits, 어댑터 크기
│  ├─ hpc.ts             # HPC(FP64) 메모리
│  ├─ gpuCount.ts        # GPU 수, 1·2·4·8 올림, 멀티 노드 판정
│  ├─ throughput.ts      # 디코드 토큰/초 이론 상한·하한, 목표 속도 GPU 수
│  ├─ validate.ts        # 입력값 정규화 (폼·URL 공통)
│  ├─ server.ts          # 서버 기본 사양(경험칙), 전력·랙 배치
│  ├─ recommend.ts       # 후보 평가·정렬, 추천, 경고, 계산 근거 생성
│  ├─ summary.ts         # 견적 메모용 요약 텍스트
│  ├─ urlState.ts        # 입력값 ↔ URL 쿼리
│  ├─ model.ts           # 모델 해석, MoE 스텝당 가중치 읽기
│  ├─ defaults.ts / format.ts / testFixtures.ts
│  └─ calc.test.ts       # 계산 단위 테스트
├─ data/
│  ├─ gpus.json          # GPU 사양 (출처·확인일·비고 포함)
│  ├─ models.json        # 모델 아키텍처 (모델 카드·config 출처 포함)
│  └─ data.test.ts       # 데이터 무결성·실데이터 시나리오 테스트
└─ components/           # 입력 폼, 결과 패널
```

## 계산 방식 요약

| 항목 | 공식 |
|---|---|
| 가중치 | 총 파라미터 × 정밀도 바이트 (FP32 4, BF16/FP16 2, FP8/INT8 1, INT4/FP4 0.5). MoE도 **총** 파라미터 |
| KV 캐시 | 2 × 레이어 × KV head × head_dim × KV 바이트 × 컨텍스트 × 동시 사용자 |
| └ 슬라이딩/청크 어텐션 | 해당 레이어는 컨텍스트 대신 min(컨텍스트, 윈도우) (Gemma, gpt-oss, Llama 4) |
| └ MLA (DeepSeek) | 레이어 × (kv_lora_rank + qk_rope_head_dim) × KV 바이트 × 컨텍스트 × 사용자 |
| 추론 오버헤드 | (가중치 + KV) × 15% |
| Full 파인튜닝·사전학습 | 파라미터 × 16바이트 (BF16 가중치 2 + 그래디언트 2 + FP32 마스터 4 + Adam m·v 8) + 활성값 + logits + 오버헤드 10% |
| LoRA | 기본 가중치(선택 정밀도) + 어댑터 × 16바이트 + 활성값 + logits + 오버헤드 |
| QLoRA | 기본 가중치 0.5바이트/파라미터 + 어댑터 × 16바이트 + 활성값 + logits + 오버헤드 |
| 어댑터 크기 | Σ rank × (입력 + 출력) × 레이어, 대상 q·k·v·o(+ dense 모델은 gate·up·down) |
| 활성값 | 배치 × 시퀀스 × hidden × 레이어 × 34바이트 (checkpointing 시 2바이트) |
| 출력 logits (학습) | 배치 × 시퀀스 × 어휘 수 × 4바이트 (손실 계산용 FP32, checkpointing으로 줄지 않음). 어휘 수를 모르면 제외 |
| HPC | 입력한 작업 데이터 크기 × 1.15 |
| GPU 수 | ceil(총 VRAM ÷ (GPU VRAM × 0.9)) → 1·2·4·8로 올림, 8장 초과 시 8장 단위 노드 |
| 목표 토큰/초 (선택) | 사용자당 목표 × (스텝당 읽는 가중치 바이트 + KV 총량) ÷ GPU 대역폭으로 필요한 GPU 수를 구해 메모리 기준과 비교, 큰 쪽. 사용자당 상한과 같은 기준이라 GPU를 늘리면 목표를 맞춤. 목표가 노드 1대(8장) 단일 스트림 상한을 넘으면 "달성 불가" 경고를 띄우고, GPU 수는 사용자당 속도가 그 상한에 닿는 장수를 배치 단위(1·2·4·8, 8의 배수)로 내림한 값에서 멈춤. PCIe 텐서 병렬이 있어야만 맞으면 안내 문구 |
| 디코드 상한 — 단일 스트림 | 노드 내 GPU 전체(PCIe 포함)를 텐서 병렬로 묶은 대역폭 ÷ (활성 파라미터 × 정밀도 바이트) — **이론 상한, 실측 아님**. 다른 노드는 파이프라인 단계라 더하지 않음 |
| └ 단일 스트림 하한 | NVLink 범위(min(노드 내 GPU, `nvlink_max_gpus`), NVLink 없음·미확인이면 1)만 텐서 병렬, 나머지는 파이프라인 병렬일 때. 노드 내 GPU가 모두 NVLink로 연결되면 상한과 같아 표시하지 않음. PCIe 텐서 병렬의 실제 속도는 보통 상한과 하한 사이 |
| 디코드 상한 — 동시 사용자 U명 | 합계 = 전체 대역폭 × U ÷ (스텝당 읽는 가중치 + 전체 KV), 사용자당 = min(합계 ÷ U, 단일 스트림) |
| └ MoE 스텝당 가중치 | 공통 S + 전문가 R × (1 − (1 − k/E)^U). R = (총 − 활성) ÷ (1 − k/E), E·k는 config의 전문가 수·토큰당 전문가 수. 균등 라우팅 가정. 사용자 1명이면 활성 파라미터와 같고, 많아질수록 총 파라미터에 가까워짐 |

**추천 순서**: 조건을 통과한 GPU 중 아래 순서로 정렬해 첫 번째를 추천합니다.

0. (목표 토큰/초를 입력한 경우) 목표를 충족하는 구성 우선. 모두 미달이면 사용자당 속도가 높은 구성 우선
1. 노드 수
2. (공랭 선택 시) 서버 전력이 공랭 한계 12 kW 이내인 구성 우선. 수랭을 고르면 이 기준을 쓰지 않음
3. 노드 내 GPU가 모두 NVLink 한 도메인에 들어가는 구성 우선 (1장 구성 포함). NVLink 없는 PCIe 카드 여러 장이나 브리지 범위를 넘는 구성은 뒤로
4. 가격 등급 → 5. GPU 수 → 6. 총 전력

순서는 `src/calc/recommend.ts`의 `compareCandidates`에서 바꿀 수 있습니다. 선호 GPU를 지정했고 조건을 통과하면 그 GPU를 추천합니다.

**추천에서 빼는 경우**
- 선택한 정밀도를 하드웨어가 지원하지 않을 때(데이터시트 `supported_precisions` 기준)
  - FP8·INT8은 하드웨어 지원이 필요합니다.
  - INT4·FP4는 가중치 전용 양자화(GPTQ/AWQ, MXFP4 등)로 보고 하드웨어 요구 조건을 두지 않습니다. FP4 연산을 하드웨어로 지원하지 않는 GPU에는 "연산 속도 이점 없음" 주의 문구가 붙습니다.
  - 학습은 BF16(또는 FP32) 연산을 기준으로 판정합니다.
- HPC 용도인데 `fp64_class`가 `"strong"`이 아닐 때
- 폼팩터가 맞지 않거나, 예산 등급을 넘거나, 공랭을 선택했는데 데이터상 수랭 전용일 때
- 랙당 가용 전력을 입력했고 서버 1대 전력이 그보다 클 때
- 공식 데이터(VRAM)가 없을 때

## 계수 수정 방법

모든 계수는 [`src/calc/constants.ts`](src/calc/constants.ts)에 모여 있습니다. 값을 바꾸고 저장하면 개발 서버에 바로 반영되고, 배포하려면 `npm run build`를 다시 실행합니다.

| 상수 | 기본값 | 의미 |
|---|---|---|
| `INFERENCE_OVERHEAD_RATIO` | 0.15 | 추론 오버헤드 비율 |
| `TRAINING_OVERHEAD_RATIO` | 0.1 | 학습 오버헤드 비율 (경험칙) |
| `HPC_OVERHEAD_RATIO` | 0.15 | HPC 오버헤드 비율 |
| `USABLE_VRAM_RATIO` | 0.9 | GPU VRAM 중 사용 가능 비율 |
| `TENSOR_PARALLEL_STEPS` | [1,2,4,8] | 노드 내 GPU 수 올림 단위 |
| `GPUS_PER_NODE` | 8 | 노드당 최대 GPU (초과 시 멀티 노드) |
| `BYTES_PER_PARAM`, `KV_BYTES` | — | 정밀도별 바이트 |
| `PRECISION_HW_REQUIREMENT` | INT4·FP4 → null | 정밀도별 하드웨어 요구 조건 |
| `MASTER_WEIGHT_BYTES`, `OPTIMIZER_STATE_BYTES` | 4, Adam 8 | 학습 상태 바이트 |
| `ADAPTER_BYTES_PER_PARAM` | 16 | LoRA 어댑터 파라미터당 바이트 |
| `QLORA_BASE_BYTES_PER_PARAM` | 0.5 | QLoRA 기본 가중치 바이트 |
| `ACTIVATION_BYTES_COEF` / `_CHECKPOINTED` | 34 / 2 | 활성값 계수 |
| `SERVER_RULES.ramToVramRatio` | 2 | RAM ≥ VRAM 합 × 2 (경험칙) |
| `SERVER_RULES.cpuCoresPerGpu` / `minCpuCores` | 16 / 32 | CPU 코어 (경험칙) |
| `SERVER_RULES.nvmeDriveTb`, `inferenceModelCopies`, `trainingCheckpointsKept`, `trainingScratchTb` | 3.84, 2, 3, 2 | 로컬 NVMe (경험칙) |
| `SERVER_RULES.baseSystemPowerW` / `perGpuAuxPowerW` | 1500 / 100 | 서버 전력 = GPU 수 × (TDP + 100) + 1500 (경험칙) |
| `SERVER_RULES.airCoolingWarnKwPerServer` | 12 | 공랭 서버당 전력 한계 (경험칙). 넘으면 경고와 함께 추천 순위를 낮춤 |
| `LOGITS_BYTES_PER_ELEMENT` | 4 | 학습 logits 원소당 바이트 |
| `NETWORK_RULES` | — | 네트워크 추천 문구 |

계수를 바꾸면 일부 테스트(예: 8B Full 파인튜닝 = 128GB)가 기대값과 달라질 수 있습니다. 의도한 변경이면 `src/calc/calc.test.ts`의 기대값도 함께 고치세요.

## 데이터 추가·수정 방법

### GPU 추가 (`src/data/gpus.json`)

```json
{
  "id": "고유-id",
  "name": "표시 이름",
  "vendor": "NVIDIA",
  "architecture": "Hopper",
  "vram_gb": 80,
  "memory_type": "HBM3",
  "mem_bandwidth_tbps": 3.35,
  "form_factor": "SXM",                // "SXM" | "PCIe"
  "nvlink": true,                      // 모르면 null
  "nvlink_bandwidth": "900GB/s",
  "nvlink_max_gpus": 8,                // NVLink로 직접 묶이는 최대 GPU 수 (HGX 8, PCIe 브리지 2·4). NVLink 없음·모르면 null
  "supported_precisions": ["FP64","FP32","TF32","BF16","FP16","FP8","INT8"],
  "fp64_tflops": 34,
  "fp64_class": "strong",              // "strong" | "weak" | null
  "tdp_w": 700,
  "cooling": ["air"],                  // ["air","liquid"] 또는 null
  "price_tier": 3,                     // 1~3, 수동 설정 참고값
  "source_url": "https://공식 데이터시트",
  "source_urls_extra": ["https://..."],  // 선택
  "verified_date": "YYYY-MM-DD",
  "notes": "추정·파생값이나 확인 필요 사항"
}
```

데이터 작성 원칙:
- 수치는 제조사 공식 자료에서만 가져오고 `source_url`을 반드시 채웁니다.
- 확인되지 않은 값은 `null`로 두고 `notes`에 "확인 필요"라고 씁니다. `npm run test`가 이 규칙을 검사합니다.
- `vram_gb`가 `null`이면 그 GPU는 계산에서 제외되고 화면에 "데이터 확인 필요"로 표시됩니다.
- 시스템 합계를 GPU 수로 나눈 값처럼 계산해서 얻은 값은 `notes`에 계산 근거를 적습니다.

### 모델 추가 (`src/data/models.json`)

Hugging Face `config.json`과 모델 카드를 기준으로 채웁니다.

- `params_b`: HF API(`https://huggingface.co/api/models/{repo}`)의 `safetensors.total` ÷ 1e9
- `active_params_b`: MoE 모델만, 모델 카드에 적힌 값
- 슬라이딩 윈도우 모델: `sliding_window`와 `num_sliding_layers`(슬라이딩 레이어 수)
- 전체 어텐션 레이어의 KV 구조가 다를 때: `global_kv_heads`, `global_head_dim`
- MLA 모델: `attention_type: "MLA"`, `kv_lora_rank`, `qk_rope_head_dim`
- `vocab_size`: config의 `vocab_size` (학습 logits 계산용)
- MoE 모델: `num_experts`(레이어당 라우팅 전문가 수: `num_local_experts`·`num_experts`·`n_routed_experts`), `experts_per_token`(`num_experts_per_tok`). 공유 전문가는 세지 않습니다. dense는 `null`

## 현재 데이터의 한계 (2026-11-30 기준)

- **H100 PCIe**: 현재 NVIDIA 제품 페이지에 사양이 없고 데이터시트도 열리지 않아 모든 값을 `null`로 두었습니다. 계산에서 제외됩니다.
- **B200**: GPU당 값을 공식 자료에서 계산했습니다.
  - VRAM 180GB = DGX B200 총 1,440GB ÷ 8
  - 대역폭 8TB/s = 64TB/s ÷ 8
  - FP64 = HGX 표 ÷ 8
  - TDP 1,000W는 DGX B200 사용자 가이드의 GPU당 최대 전력입니다.
- **B300**: VRAM, 대역폭은 NVIDIA 기술 블로그의 Blackwell Ultra 표 기준입니다. TDP 1,100W는 HGX B300 서버 데이터시트(Supermicro) 기준이고, 블로그의 1,400W는 GB300 NVL72 등 수랭 상위 구성 값이라 쓰지 않았습니다. NVIDIA 자체 HGX B300 데이터시트 값은 확인이 필요합니다. FP64는 HGX 8-GPU 합계가 10 TFLOPS여서 "weak"로 분류했습니다.
- **RTX PRO 6000 Server**: 사양표에 INT8과 FP64 항목이 없어 INT8 추론과 HPC 추천에서 제외됩니다. NVLink 미지원은 NVIDIA 페이지가 아니라 PNY·Lenovo 제품 자료 기준입니다.
- **L4**: NVLink 미지원은 NVIDIA 사양표(연결 방식 PCIe Gen4 x16만 기재)와 Lenovo 제품 가이드 기준입니다.
- **B300 냉각**: NVIDIA 자료에 기재가 없어 Supermicro HGX B300 데이터시트(공랭·수랭 시스템 모두 제공) 기준으로 채웠습니다.
- **H100 NVL**: NVLink 연결 범위 2장은 PNY 데이터시트의 2-way 브리지 기준입니다. 4-way 브리지는 공식 자료로 확인되지 않았습니다.
- 디코드 속도는 메모리 대역폭만 본 **이론 상한**입니다. 커널 효율, 통신, 프리필, 스케줄링을 반영하지 않으므로 소형·MoE 모델의 단일 스트림 값은 실측보다 크게 나옵니다.
- **gated 모델(Llama, Gemma 3)**: config 값은 unsloth 미러에서 확인했습니다. Llama 3.1 405B 파라미터 수는 재확인을 권장합니다.
- 가격 등급(`price_tier`)은 공식 값이 아니라 수동으로 설정한 참고값입니다.
