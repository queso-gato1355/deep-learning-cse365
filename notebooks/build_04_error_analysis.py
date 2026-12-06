"""Generate ``notebooks/04_error_analysis.ipynb`` (Korean error analysis and remaining experiments).

Run from the project root:
    deep_learning/Scripts/python notebooks/build_04_error_analysis.py
GPU cells (evaluation, training) are off by default; the rest reads saved results and predictions.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md(r"""# 04. 오류 분석과 남은 실험

**CSE36501 Deep Learning (UNIST, Fall 2026)** · 정영찬 (20221355), 조수민 (20221371)

03번 노트북의 평가 결과를 바탕으로 **포트홀을 왜, 얼마나 놓치는지** 분석하고, 남은 실험을 실행합니다.

| 번호 | 할 일 | GPU | 예상 시간 (RTX 3090) |
|---|---|---|---|
| 1 | seed 43 테스트셋 평가 | 필요 | 10~30분 |
| 2 | `yolo26n` 해상도 960 학습과 평가 | 필요 | 약 45분 + 평가 |
| 3 | 결과 불러오기 | 불필요 | 짧음 |
| 4 | mAP50 그래프 | 불필요 | 짧음 |
| 5 | 미탐률 표와 그래프 | 불필요 | 짧음 |
| 6 | 모든 모델이 놓친 포트홀 비율 | 불필요 | 짧음 |
| 7 | F1, F2 기준 비교 | 불필요 | 짧음 |
| 8 | 모든 모델이 놓친 포트홀 예시와 원인 (A, C) | 불필요 | 짧음 |
| 9 | 집계 다시 실행: 학습 곡선, FP16, 크기별 AP 그림 | 불필요 | 짧음 |
| 10 | 같은 비용의 앙상블 vs 단일 모델 | 불필요 | 수 분 |
| 11 | E6 강한 augmentation 학습과 평가 (결과는 따로 저장) | 필요 | 약 40분 + 평가 |

**사용 규칙**
- 위에서부터 순서대로 실행합니다. GPU가 필요한 1, 2, 11번은 `RUN_... = False`가 기본이라 그냥 실행하면 건너뜁니다.
- 실제 코드는 `src/`에 있고 노트북은 실행과 시각화만 합니다.
- 끝나면 `outputs/results`, `outputs/tables`, `outputs/figures`를 커밋하고 푸시합니다.
"""),
    md(r"""## 0. 준비
"""),
    code(r"""import json, os, subprocess, sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd, matplotlib.pyplot as plt, yaml
from matplotlib import font_manager
for name in ["Malgun Gothic", "AppleGothic", "NanumGothic"]:
    if name in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = name; break
plt.rcParams["axes.unicode_minus"] = False
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)

import torch
print("Python  :", sys.version.split()[0], "|", sys.executable)
print("PyTorch :", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "없음 (CPU)")
ECFG = yaml.safe_load((ROOT / "configs/eval.yaml").read_text(encoding="utf-8"))

def run(module, args=()):
    # src.eval.* 를 별도 프로세스로 실행하고 로그를 보여 줌 (진행 막대는 마지막 상태만)
    cmd = [sys.executable, "-m", module, *args]
    print("$", " ".join(cmd[1:]), flush=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", env=env)
    for chunk in proc.stdout:
        for part in chunk.split("\r"):
            if part.endswith("\n") and "it/s" not in part and "s/it" not in part:
                print(part, end="", flush=True)
    rc = proc.wait()
    print(f"[종료 코드 {rc}]", "✅" if rc == 0 else "❌ 위 로그의 마지막 오류를 확인하세요")
    return rc
"""),
    md(r"""## 1. seed 43 테스트셋 평가

seed 43 모델 10개는 학습을 마쳤고 평가만 남았습니다. 가중치가 없으면 GitHub 릴리즈(`weights-v1-s43`)에서 자동으로 받습니다 (79.6 MB).
- `results.csv`의 seed 42 결과는 남고 seed 43 결과가 **추가**됩니다.
- 집계 표와 그래프는 두 시드의 **평균**으로 갱신됩니다. 이름에 `_s42`가 붙은 파일은 바뀌지 않습니다.
- seed 42 예측이 저장되어 있지 않으면 그것도 함께 예측합니다.
"""),
    code(r"""RUN_S43 = False   # True로 바꾸고 실행

if RUN_S43:
    import hashlib, io, urllib.request, zipfile
    if len(list((ROOT / "outputs/runs").glob("*_s43/weights/best.pt"))) < 10:
        url = ("https://github.com/queso-gato1355/deep-learning-cse365/releases/download/"
               "weights-v1-s43/pothole_weights_s43.zip")
        data = urllib.request.urlopen(url).read()
        sha = "3677e258d29a2252b014457eb3aca60c4d7247bf3957fd3f7eb32728ac47fe23"
        assert hashlib.sha256(data).hexdigest() == sha, "다운로드한 파일이 손상되었습니다"
        zipfile.ZipFile(io.BytesIO(data)).extractall(ROOT)
        print("seed 43 가중치를 받았습니다.")
    _ = run("src.eval.evaluate") == 0 and run("src.eval.aggregate")
"""),
    md(r"""## 2. `yolo26n` 해상도 960 (seed 42)

입력을 키우면 멀고 작은 포트홀이 더 크게 보입니다. 연산량은 640의 약 2.25배입니다. 이미 학습한 480, 320은 건너뜁니다.
속도도 측정하므로 **다른 GPU 작업은 끄고** 실행하세요.
"""),
    code(r"""RUN_960 = False   # True로 바꾸고 실행

from src.train.train import plan_runs
if "yolo26n_rdd_960_s42" not in [r.run_id for r in plan_runs(["E2"], None, [42])]:
    print("⚠️ configs/experiments.yaml의 E2에 해상도 960이 없습니다. experiments 브랜치의 설정이 필요합니다.")
elif RUN_960:
    _ = (run("src.train.train", ["--exp", "E2", "--seeds", "42", "--yes"]) == 0
         and run("src.eval.evaluate", ["--runs", "yolo26n_rdd_960_s42"]) == 0
         and run("src.eval.speed", ["--configs", "yolo26n_rdd_960"]) == 0
         and run("src.eval.aggregate"))
"""),
    md(r"""## 3. 결과 불러오기

저장된 `results.csv`와 `speed.csv`를 읽습니다. 1, 2번을 실행했다면 이 셀부터 다시 실행합니다.
"""),
    code(r"""from src.eval import aggregate as agg

res, spd = agg.load()
eff = agg.efficiency_table(res, spd)
print("시드별 평가된 run 수:", res.groupby("seed")["run_id"].nunique().to_dict())
"""),
    md(r"""## 4. mAP50 그래프

03번 노트북 7번 그래프의 세로축은 mAP50-95(박스 위치까지 엄격하게 채점)입니다. 아래는 겹침 50% 이상이면 맞힌 것으로 보는 **mAP50** 기준입니다.
"""),
    code(r"""eff50 = eff.assign(**{"mAP50 (A)": agg.seed_stats(res, "mAP50", "A")["mean"]})
fig = agg.fig_pareto(eff50, metric="mAP50"); plt.show()
"""),
    md(r"""## 5. 미탐률 — 실제로 있는 포트홀을 없다고 판단한 비율

**미탐률 = 놓친 포트홀(FN) ÷ 실제 포트홀 전체 = 1 − Recall** (표의 `missed_pct`, %). 각 run의 고정 confidence 임계값에서, 정답과 50% 이상 겹치는 예측이 없으면 놓친 것으로 셉니다.
임계값이 낮은 모델은 덜 놓치는 대신 오탐이 늘 수 있으므로 Precision과 함께 봅니다. 시드가 여러 개면 평균입니다.
그래프는 테스트셋 A 기준이며 **왼쪽 아래**일수록 좋습니다 (가볍고 덜 놓침).
"""),
    code(r"""missed = agg.missed_table(res)
display(missed)
eff_miss = eff.assign(**{"Miss rate (%) (A)": missed["A_missed_pct"]})
fig = agg.fig_pareto(eff_miss, metric="Miss rate (%)", lower_better=True); plt.show()
"""),
    md(r"""## 6. 모든 모델이 놓친 포트홀 — 데이터가 어려운가, 모델 차이인가

포트홀마다 **몇 개 모델이 찾았는지** 셉니다 (`src/eval/common_misses.py`).
- **모두 놓침**이 많다 → 작거나 모호한 포트홀처럼 *데이터 자체가 어려움*
- **일부만 찾음**이 많다 → *모델마다 잘 찾는 포트홀이 다름* (학습·구조로 개선할 여지)

저장된 예측(`outputs/eval/preds`)을 쓰므로 GPU가 필요 없습니다. 예측이 없으면 이미 저장된 표를 보여 줍니다.
"""),
    code(r"""if any((ROOT / ECFG["paths"]["preds"]).glob("*/A.npz")):
    _ = run("src.eval.common_misses", ["--seed", "42"])
f = ROOT / ECFG["paths"]["tables"] / "tab_common_misses_s42.csv"
if not f.exists():
    print("예측 결과가 없어 계산할 수 없습니다. 1번에서 평가를 먼저 실행하세요.")
else:
    common = pd.read_csv(f)
    display(common)
    from src.eval.common_misses import fig_common_misses
    fig = fig_common_misses(common); plt.show()
"""),
    md(r"""## 7. 확신도 기준을 낮추면 — 덜 놓치는 대신 오탐이 얼마나 느나

지금 임계값은 검증셋에서 **F1**(정밀도와 재현율의 균형)이 최대인 값입니다. 여기서는 재현율을 더 중시하는 **F2** 기준과 비교합니다 (`src/eval/threshold.py`).
- 두 임계값 모두 **검증셋에서만** 정합니다. 모델은 그대로라서 mAP는 변하지 않습니다.
- `missed_pct` = 미탐률(%), `false_alarms` = 오탐 수, `precision_pct` = 정밀도(%)
- 그래프의 선 하나 = 모델 하나. 빈 점(F1)에서 채운 점(F2)으로 **아래로 갈수록** 덜 놓치고, **오른쪽으로 갈수록** 오탐이 늘어납니다.
- 결과는 `tab_threshold_s42.csv`와 `fig_threshold_s42.png`에만 저장되고, 다른 표와 그래프는 F1 기준 그대로입니다.

저장된 예측(`outputs/eval/preds`)을 쓰므로 GPU가 필요 없습니다. 예측이 없으면 이미 저장된 표를 보여 줍니다.
"""),
    code(r"""if any((ROOT / ECFG["paths"]["preds"]).glob("*/val.npz")):
    _ = run("src.eval.threshold", ["--seed", "42"])
f = ROOT / ECFG["paths"]["tables"] / "tab_threshold_s42.csv"
if not f.exists():
    print("예측 결과가 없어 계산할 수 없습니다. 1번에서 평가를 먼저 실행하세요.")
else:
    thr = pd.read_csv(f)
    print("테스트셋 A: F1 기준 → F2 기준")
    display(thr[thr["testset"] == "A"].pivot(
        index="config", columns="criterion", values=["conf_thr", "missed_pct", "false_alarms", "precision_pct"]))
    from src.eval.threshold import fig_threshold
    fig = fig_threshold(thr); plt.show()
"""),
    md(r"""## 8. 모든 모델이 놓친 포트홀 — 예시 이미지와 원인

6번에서 **모든 모델이 놓친** 포트홀을 테스트셋 A와 C에서 무작위로 골라(크기별로 고르게, 고정 seed), **모든 모델이 찾은** 포트홀과 나란히 보여 줍니다 (`src/eval/miss_examples.py`).
놓친 포트홀마다 12개 모델의 예측 중 가장 가까운 것을 보고 원인을 나눕니다. 위에서부터 먼저 해당하는 것 하나를 씁니다.

| 원인 | 판정 | 의미 |
|---|---|---|
| `merged` | 기준 이상 박스가 IoU ≥ 0.5인데 옆 포트홀에 이미 매칭됨 | 붙어 있거나 하나로 묶인 포트홀 |
| `low_conf` | IoU ≥ 0.5인 박스가 기준 미만이지만 기준의 절반 이상 | 보긴 했지만 확신이 낮음 (기준을 낮추면 회복 가능) |
| `mislocalized` | 기준 이상 박스가 IoU 0.1~0.5 | 박스가 어긋남 (라벨 경계가 모호할 가능성) |
| `no_detection` | 위에 해당 없음 | 어느 모델도 그 자리에서 아무것도 못 봄 |

- 그림: 노란 점선 = 놓친 정답, 빨간 박스 = 어느 모델이든 가장 가까운 확신 있는 예측, 초록 = 찾은 정답
- 화면 자르기 모델 2개는 위쪽 40%를 보지 못하므로, "모두 찾음" 예시는 화면 아래쪽 포트홀로 치우칩니다.
- 포트홀별 목록은 `tab_missed_by_all_{A,C}_s42.csv`에 저장되며, 빈 `note` 열에 직접 원인 태그를 달 수 있습니다.

저장된 예측(`outputs/eval/preds`)을 쓰므로 GPU가 필요 없습니다. 예측이 없으면 이미 저장된 표와 그림을 보여 줍니다.
"""),
    code(r"""from IPython.display import Image

if any((ROOT / ECFG["paths"]["preds"]).glob("*/A.npz")):
    _ = run("src.eval.miss_examples", ["--seed", "42", "--sets", "A", "C", "--force"])
f = ROOT / ECFG["paths"]["tables"] / "tab_miss_causes_s42.csv"
if not f.exists():
    print("예측 결과가 없어 계산할 수 없습니다. 1번에서 평가를 먼저 실행하세요.")
else:
    display(pd.read_csv(f))
    for s in ["A", "C"]:
        png = ROOT / ECFG["paths"]["figures"] / f"fig_missed_by_all_{s}_s42.png"
        if png.exists():
            display(Image(filename=str(png)))
"""),
    md(r"""## 9. 그림 추가 — 학습 곡선, FP16 효과, 크기별 AP

`src/eval/aggregate.py`를 다시 실행해 표와 그림을 모두 새로 쓰고, 그림이 없던 실험의 그림 3개를 만듭니다. **이 셀만 실행하면 됩니다** (1, 2번의 재학습·재평가는 일어나지 않습니다).

| 그림 | 보여 주는 것 | 데이터 |
|---|---|---|
| `fig_learning_curves` | 모델별 검증 mAP50-95, 기준 모델의 학습·검증 손실(과적합 확인), 지식 증류 학생 vs 단독 학습 vs 교사 | `outputs/runs/*/results.csv` |
| `fig_fp16` | FP32와 FP16의 mAP50-95 차이(×1000), GPU 지연 시간 비율(>1이면 FP16이 빠름) | `results.csv`, `speed.csv` |
| `fig_ap_by_size` | 작은·중간·큰 포트홀의 AP50-95 (seed 평균 ± 표준편차) | `results.csv` |

학습 곡선은 git에 없는 `outputs/runs`를 읽습니다. 학습한 환경에서 실행하세요. run 폴더가 없으면 이 그림만 건너뜁니다.
"""),
    code(r"""from IPython.display import Image

_ = run("src.eval.aggregate")
for name in ["fig_learning_curves", "fig_fp16", "fig_ap_by_size"]:
    png = ROOT / ECFG["paths"]["figures"] / f"{name}.png"
    if png.exists():
        print(name)
        display(Image(filename=str(png)))
    else:
        print(f"{name}: 없음 (위 로그 확인)")
"""),
    md(r"""## 10. 앙상블 — 작은 모델 2개가 큰 모델 1개보다 나은가

6번 분석에서 테스트셋 A 포트홀의 절반 이상은 **일부 모델만** 찾았습니다. 그렇다면 모델을 합치면 더 찾을까요? 다만 이 프로젝트의 주제는 경량화이므로, **비용을 맞춰** `yolo26s` 단독과 비교합니다 (`src/eval/ensemble.py`, 설정은 `configs/eval.yaml`의 `ensemble`).

| 앙상블 | 다양성의 원천 | 비용 (GFLOPs / CPU ms) |
|---|---|---|
| `yolo26n_s42+s43` | 초기값만 다름 | 11.7 / 23.1 |
| `yolo26n_640+480` | 해상도 | 9.1 / 20.1 |
| `yolo26n_480+320` | 해상도, 단일 `yolo26n`보다 가벼움 | 4.7 / 14.6 |
| `yolov8n+yolo26n` | 구조 | 14.5 / 22.2 |
| 비교: `yolo26s` 단독 | — | 22.4 / 22.9 |

- **융합:** 이미지마다 모든 멤버의 박스를 확신도 순으로 모아, IoU 0.55 이상인 박스끼리 확신도 가중 평균으로 합칩니다. 합친 박스의 점수는 규칙 세 가지로 각각 계산합니다.

| 규칙 | 점수 | 한 멤버만 찾은 박스 | 기대 |
|---|---|---|---|
| `or` | 멤버별 최고 확신도 중 최댓값 | 그대로 유지 | 미탐 감소, 오탐 증가 |
| `avg` | 멤버별 최고 확신도의 평균 | 확신도 절반 | 중간 |
| `and` | 평균, 단 모든 멤버가 찾은 박스만 | 버림 | 오탐 감소, 미탐 증가 |

- **그림:** 색 = 앙상블, 모양 = 규칙(▲ or, ★ avg, ▼ and), 회색 = 단일 모델. 세 번째 칸은 정밀도-재현율로, 규칙에 따른 교환 관계를 보여 줍니다.
- **공정성:** 확신도 기준은 단일 모델과 똑같이 **검증셋에서** 정합니다. 학습은 없고 저장된 예측만 씁니다.
- **비용:** 멤버를 차례로 돌린다고 보고 지연 시간을 더합니다. GPU에서는 앙상블이 `yolo26s`보다 약 2배 느립니다.
- **결과는 따로 저장:** `outputs/results/ensemble.csv`, `outputs/tables/tab_ensemble.csv`, `outputs/figures/fig_ensemble.png`. 기존 `results.csv`와 표에는 섞이지 않습니다.
"""),
    code(r"""from IPython.display import Image

if any((ROOT / ECFG["paths"]["preds"]).glob("*/val.npz")):
    _ = run("src.eval.ensemble", ["--force"])
f = ROOT / ECFG["paths"]["tables"] / "tab_ensemble.csv"
if not f.exists():
    print("예측 결과가 없어 계산할 수 없습니다. 1번에서 평가를 먼저 실행하세요.")
else:
    display(pd.read_csv(f, index_col=0))
    png = ROOT / ECFG["paths"]["figures"] / "fig_ensemble.png"
    if png.exists():
        display(Image(filename=str(png)))
"""),
    md(r"""## 11. E6 — 학습 augmentation을 강하게 하면 기준 모델이 좋아지나

기준 모델(`yolo26n_rdd_640`)과 **네트워크·입력·비용은 똑같고 학습 augmentation만** 바꿉니다. 추론 비용이 0이므로 오르면 그대로 이득이고, 같은 비용의 지식 증류(E5, mAP50-95 0.238)·4배 큰 `yolo26s`(0.235)와 비교할 수 있습니다.

| 설정 | 기본값 → E6 | 노리는 것 |
|---|---|---|
| `scale` | 0.5 → 0.9 | 포트홀이 더 다양한 크기로 보임 (작은 포트홀) |
| `hsv_v` | 0.4 → 0.6 | 그늘, 과노출, 해질녘 밝기 |
| `mixup` | 0 → 0.1 | 두 장을 겹쳐 과적합 억제 |
| `degrees` | 0 → 5 | 카메라 기울어짐 |
| `perspective` | 0 → 0.0005 | 카메라 높이·각도 차이 |

- **결과는 따로 저장:** run id에 `_aug`가 붙고(`yolo26n_rdd_640_aug_s42`), 평가 결과는 `outputs/results/results_aug.csv`에 들어갑니다. 기존 `results.csv`, 모든 표·그림, 6~10번 분석은 **바뀌지 않습니다.** 속도는 기준 모델과 같으므로 측정하지 않습니다.
- **비교:** `src/eval/variants.py`가 같은 seed끼리 짝지어 차이를 계산합니다 (`tab_aug.csv`, `fig_aug.png`). 판정은 보고서 규칙과 같습니다: 평균 차이 < 두 표준편차의 합이면 `n.s.`.
- **그림 셋째 칸:** augmentation이 강하면 학습 손실은 올라가고 학습·검증 손실의 간격은 줄어들 것으로 예상합니다 (과적합 감소). 그렇지 않다면 그것도 해석 거리입니다.
- **시간:** seed 2개 × 약 20분(RTX 3090) + 평가. 다른 GPU 작업이 없어도 됩니다 (속도 측정 없음).
"""),
    code(r"""RUN_E6 = False   # True로 바꾸고 실행
from IPython.display import Image

if RUN_E6:
    _ = (run("src.train.train", ["--exp", "E6", "--yes"]) == 0
         and run("src.eval.evaluate", ["--runs", "yolo26n_rdd_640_aug_s42", "yolo26n_rdd_640_aug_s43"]) == 0
         and run("src.eval.variants"))
f = ROOT / ECFG["paths"]["tables"] / "tab_aug.csv"
if not f.exists():
    print("E6 결과가 아직 없습니다. RUN_E6 = True로 실행하세요.")
else:
    display(pd.read_csv(f, index_col=0))
    png = ROOT / ECFG["paths"]["figures"] / "fig_aug.png"
    if png.exists():
        display(Image(filename=str(png)))
"""),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3.14 (deep_learning)", "language": "python",
                   "name": "deep_learning"},
    "language_info": {"name": "python"},
}
out = Path(__file__).with_name("04_error_analysis.ipynb")
nbf.write(nb, out)
print(f"Wrote {out}")
