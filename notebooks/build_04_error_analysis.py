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

**사용 규칙**
- 위에서부터 순서대로 실행합니다. GPU가 필요한 1, 2번은 `RUN_... = False`가 기본이라 그냥 실행하면 건너뜁니다.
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
