# 경량 포트홀 검출 — 재현용 제출 패키지

**명령어 한 번**으로 우리 연구의 모든 실험을 재현하고, 최종 모델이 포트홀을 실시간으로
검출하는 과정을 확인할 수 있습니다. 재학습·데이터셋 내려받기 불필요, **CPU만으로도 동작**합니다.

```bash
python run.py
```

Windows에서는 **`run.bat`** 더블클릭, macOS/Linux에서는 **`./run.sh`** 를 쓰면 됩니다.

---

## 무엇을 하나요

이 명령은 격리된 가상환경을 만들고, 고정된 의존성을 설치한 뒤 다음을 수행합니다.

1. **캐시된 모델 예측으로 전체 실험 재채점** — 학습된 26개 run × 6개 테스트셋과
   비용 대응 앙상블까지. 채점 코드는 연구에서 쓴 코드 그대로라 보고서·슬라이드의 수치와 일치합니다.
2. **결과 표 생성** — 맑은 테스트셋 정확도, 효율(비용 대 정확도) 표, 비·도메인 강건성 표,
   앙상블 비교 표.
3. **효율 점수(PES)로 모든 후보 순위화.**
4. **그림 렌더링** — 정확도 대 비용 Pareto 곡선, 강건성 곡선.
5. **실시간 검출 데모** — 최종 모델의 가중치를 불러와 샘플 프레임에서 포트홀을 검출하고
   주석이 그려진 이미지를 저장하며, 합본 주행 데모 영상도 복사합니다.

생성물은 모두 **`report_out/`** 에 저장됩니다.

> **왜 "캐시된 예측"인가요?** 전체 추론을 다시 돌리려면 수 GB의 데이터셋과 GPU가 필요합니다.
> 대신 학습된 각 모델이 만든 예측을 번들(`outputs/eval/preds/`)해 두어, 어떤 노트북에서도 수 분 내에
> 재채점되며 결과는 동일합니다. 학습된 **가중치도 함께 번들**(`outputs/runs/*/weights/best.pt`)되어
> 실시간 데모에 사용됩니다.

---

## 요구 사항

- PATH에 **Python 3.10 이상** (`python --version`).
- 약 **1 GB 여유 디스크** (PyTorch 포함 `.venv`).
- **최초 1회 실행 시에만 인터넷 연결** 필요 (파이썬 패키지 설치).
- GPU는 선택 사항입니다. CUDA GPU가 있으면 자동 사용하고, 없으면 전부 CPU로 실행합니다.

시스템 파이썬은 건드리지 않으며 모든 의존성은 로컬 `.venv`에 설치됩니다.

---

## 실행 방법

```bash
# 전체 재현 + 실시간 데모 (권장)
python run.py

# 표·순위·그림만 (실시간 데모 생략)
python run.py --no-demo

# .venv를 만들지 않고 현재 파이썬으로 실행 (의존성 이미 설치된 경우)
python run.py --no-venv
```

Windows: `run.bat`  ·  macOS/Linux: `./run.sh` (인자 동일).

최초 실행은 PyTorch 내려받기로 수 분 걸리고, 이후 실행은 1분 이내입니다.

---

## 생성물 (`report_out/`)

```
report_out/
├── SUMMARY.txt                     실행 전체 콘솔 로그
├── tables/
│   ├── accuracy_A.csv              맑은 테스트셋(A) 정확도
│   ├── efficiency.csv              파라미터/GFLOPs/지연시간과 정확도
│   ├── robustness.csv              도메인별 mAP50 + 상대 하락폭
│   ├── ensembles.csv               비용 대응 앙상블 대 단일 모델
│   └── pes_ranking.csv             효율 점수 기준 전체 후보 순위
├── figures/
│   ├── fig_accuracy_vs_cost.png    Pareto 곡선 (mAP50 대 GFLOPs·CPU 시간)
│   ├── fig_robustness.png          비 강도·도메인별 정확도
│   └── fig_demo_detections.png     샘플 프레임에 대한 최종 모델 검출 결과
└── demo/
    ├── <frame>_detected.jpg        프레임별 검출 (노랑=정답, 빨강=예측)
    └── demo_combined.mp4           합본 주행 데모 (미국, 한국 주간, 한국 야간 우천)
```

---

## 효율 점수 (PES)

모델을 **효율 우선** 단일 점수로 순위화합니다.

```
PES = 0.50 · 정확도  +  0.25 · GFLOPs  +  0.25 · CPU 지연시간
```

- *정확도* = 맑은 테스트셋 mAP50 (높을수록 좋음),
- *GFLOPs* 와 *CPU 지연시간* 은 **반전**(저렴할수록 좋음),
- 각 축은 모든 후보에 대해 min-max 정규화되어 상대 점수입니다.

정확도가 절반의 가중치를, 연산량과 지연시간이 나머지 절반을 가집니다. 승자는 단순히 가장 정확한
모델이 아니라, **비용 대비 정확도**가 가장 좋은 모델입니다.

---

## 폴더 구조

```
.
├── run.py / run.bat / run.sh     한 번에 실행하는 진입점 (.venv 자동 생성)
├── requirements.txt              고정된 의존성
├── pothole/                      재현 패키지
│   ├── scoring.py                mAP / P-R-F1 / 크기별 AP, 앙상블 융합 (연구 코드)
│   ├── tables.py                 정확도/효율/강건성/앙상블 표 + PES
│   ├── rescore.py                캐시 예측으로 결과 재생성
│   ├── figures.py                Pareto·강건성 그림
│   ├── demo.py                   최종 모델 실시간 검출
│   ├── report.py                 깔끔한 콘솔 출력
│   └── pipeline.py               전체 단계 오케스트레이션
├── configs/eval.yaml             테스트셋·앙상블·채점 설정
├── assets/
│   ├── samples/                  데모용 샘플 프레임 + 라벨
│   └── demo/demo_combined.mp4    사전 렌더링 주행 데모
└── outputs/
    ├── eval/preds/<run>/*.npz    캐시된 예측 (재채점에 사용)
    ├── runs/<run>/weights/best.pt  학습된 가중치 (실시간 데모에 사용)
    └── results/speed.csv         측정된 지연시간 / GFLOPs
```

---

## 문제 해결

- **`python` 을 찾을 수 없음** — Python 3.10+ 설치 후 PATH에 등록하거나 `python3 run.py` 를 시도하세요.
- **최초 실행 중 패키지 설치 실패** — 인터넷 연결을 확인하고 `python run.py` 를 다시 실행하세요.
  가상환경은 한 번 만들어지면 재사용됩니다.
- **GPU 없음 / 데모 느림** — 노트북에서는 정상입니다. CPU로도 동작하며, `python run.py --no-demo` 로
  데모를 건너뛰고 표·그림만 받을 수 있습니다.
- **`pycocotools` 설치 문제** — 크기별 AP 열만 비게 되고, 그 외 모든 결과(mAP50, mAP50-95,
  P/R/F1, 순위, 그림)에는 영향이 없습니다.

영어 안내는 **`README.md`** 를 참고하세요.
