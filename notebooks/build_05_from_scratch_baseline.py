"""Generate ``notebooks/05_from_scratch_baseline.ipynb`` (Korean lower-bound baseline notebook).

Run from the project root:
    deep_learning/Scripts/python notebooks/build_05_from_scratch_baseline.py
The notebook is saved WITHOUT outputs; run it yourself (the training cell is off by default).

It covers the two lower bounds for the project:
  (A) non-learned data-prior detector  -> src/eval/baseline_prior.py  (no training, no GPU)
  (B) from-scratch yolo26n (E7)         -> src/train/train.py --exp E7 (random init, needs a GPU)
and puts prior -> from-scratch -> pretrained anchor -> RT-DETR ceiling on one accuracy/cost view.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md(r"""# 05. 하한 baseline — from-scratch 와 비학습 prior

**CSE36501 Deep Learning (UNIST, Fall 2026)** · 정영찬 (20221355), 조수민 (20221371)

학습된 탐지기의 mAP50 ≈ 0.55가 **정말 학습으로 얻은 것**인지 눈금을 세우기 위해 **바닥(하한선)** 을 둡니다.
이 노트북은 두 하한을 만들고, `prior → from-scratch → 사전학습 기준 → RT-DETR 상한`을 한 그림에 올립니다.

| 하한 | 무엇 | 학습 | 답하는 것 |
|---|---|---|---|
| **(A) 비학습 prior** | train 박스 분포만으로 모든 이미지에 같은 박스 출력 | 없음 (CPU, 수 초) | "위치·크기 prior만으로 공짜로 나오는 값" = 진짜 바닥 |
| **(B) from-scratch** | `yolo26n`, 같은 레시피, **COCO 사전학습 제거**(무작위 초기화) | 필요 (GPU) | "사전학습(전이학습)이 주는 이득" |

**사용 규칙** (02 학습 노트북과 동일)
- 위에서부터 순서대로 실행합니다.
- 오래 걸리는 셀은 `RUN_... = False`가 기본이라 *Run All* 로도 학습이 시작되지 않습니다. 직접 `True`로 바꾸세요.
- 실제 코드는 `src/`에 있고 노트북은 그것을 실행만 합니다 → 터미널에서도 똑같이 돌릴 수 있습니다.
- 모델 구조는 `01_model_overview.ipynb`, 본 학습은 `02_phase2_training.ipynb`, 최종 평가는 `03_phase3_evaluation.ipynb`를 보세요.
"""),
    md(r"""## 0. Colab 준비 (Colab에서만 실행됨, 로컬에서는 건너뜀)

Colab에서는 **새 세션마다** 아래 셀이 Drive 마운트 → 저장소 clone → `python -m src.data.colab_setup`을 실행합니다
(`MyDrive/<DRIVE_DIR>/data.zip` 압축 해제, `outputs/logs`·`outputs/runs`를 Drive에 연결, 데이터셋 YAML 경로 수정).
로컬에서는 아무것도 하지 않습니다.
"""),
    code(r"""import os, subprocess, sys
from pathlib import Path

if "google.colab" in sys.modules:
    DRIVE_DIR = "cse365_pothole"   # data.zip이 있는 MyDrive 아래 폴더
    REPO_URL = "https://github.com/queso-gato1355/deep-learning-cse365.git"

    def sh(*cmd):
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            print(line, end="")
        if p.wait():
            raise RuntimeError(f"`{' '.join(cmd)}` 실패 (exit {p.returncode}); 위 출력을 확인하세요.")

    from google.colab import drive
    drive.mount("/content/drive")
    repo = Path("/content/deep-learning-cse365")
    if (repo / ".git").exists():
        sh("git", "-C", str(repo), "pull", "--ff-only")
    else:
        sh("git", "clone", REPO_URL, str(repo))
    os.chdir(repo)
    sh(sys.executable, "-m", "src.data.colab_setup", "--drive-dir", DRIVE_DIR)
    subprocess.run("apt-get -qq install -y fonts-nanum > /dev/null", shell=True, check=True)
    from matplotlib import font_manager
    for f in Path("/usr/share/fonts/truetype/nanum").glob("*.ttf"):
        font_manager.fontManager.addfont(str(f))
    print("Colab 준비 완료:", Path.cwd())
else:
    print("로컬 실행: Colab 준비 단계 건너뜀")
"""),
    md(r"""## 1. 준비 — 경로, 라이브러리, 실행 도우미

학습/평가 코드는 **별도 프로세스**로 실행합니다 (Windows 멀티프로세싱 회피, 메모리 정리). `run(...)`이 로그를 그대로 보여 줍니다.
"""),
    code(r"""import os, sys, subprocess
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
pd.set_option("display.max_colwidth", 120)
for name in ["Malgun Gothic", "AppleGothic", "NanumGothic"]:
    if name in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = name; break
plt.rcParams["axes.unicode_minus"] = False

def run(*args):
    # [python -m <module> ...] 를 별도 프로세스로 실행하고 로그를 실시간으로 출력
    cmd = [sys.executable, *args]
    print("$", " ".join(cmd[1:]), flush=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", env=env)
    last = ""
    for chunk in proc.stdout:
        for part in chunk.split("\r"):      # 진행 막대(\r)는 마지막 상태만
            if part.endswith("\n"):
                print(part, end="", flush=True)
            else:
                last = part
    if last.strip():
        print(last)
    rc = proc.wait()
    print(f"\n[종료 코드 {rc}]", "✅" if rc == 0 else "❌ 위 로그의 마지막 오류를 확인하세요")
    return rc

# GPU 확인 (B 학습에만 필요; A 는 CPU로 충분)
try:
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}, VRAM {p.total_memory / 2**30:.1f} GB  → B(from-scratch) 학습 가능")
    else:
        print("GPU 없음 → A(비학습 prior)는 가능, B(학습)는 매우 느립니다.")
except ImportError:
    print("torch 미설치 — 02 노트북 1절의 설치 순서를 먼저 따르세요.")
"""),
    md(r"""## 2. (A) 비학습 prior 하한 — 진짜 "바닥"

train 스플릿의 포트홀 박스 (cx, cy, w, h)를 K개로 군집화해, **모든 테스트 이미지에 그 K개 박스를 그대로** 출력합니다
(확신도 = 군집 빈도). 이미지 내용을 전혀 안 보므로 params 0 / GFLOPs 0입니다. 채점은 학습된 run과 **같은 matcher·AP 코드·
val 고정 F1 기준**을 재사용합니다 (`src/eval/baseline_prior.py`). 결과는 메인을 오염시키지 않도록
`outputs/results/results_baseline.csv`에 따로 저장됩니다. 학습이 없어 **CPU로 수 초**면 끝납니다.
"""),
    code(r"""RUN_PRIOR = True    # 비학습 + 빠름이라 기본 True

if RUN_PRIOR:
    run("-m", "src.eval.baseline_prior", "--k", "20")   # 단일 mean-box 는 --k 1
    print("\n--- 어떤 prior 박스가 fit 됐는지 ---")
    run("-m", "src.eval.baseline_prior", "--k", "20", "--dry-run")
"""),
    code(r"""# prior 결과 확인
pb = ROOT / "outputs/results/results_baseline.csv"
if pb.exists():
    d = pd.read_csv(pb)
    d = d[d["precision"] == "fp32"][["run_id", "testset", "mAP50", "mAP50_95", "R", "n_gt"]]
    display(d.rename(columns={"R": "재현율"}).round(4).set_index(["run_id", "testset"]))
    print("읽을 점: 위치 prior만으로는 mAP50 ≈ 0, 재현율 ~4%. 학습된 0.55는 prior 공짜분이 아니라 실제 학습 성과.")
    print("B1~B3가 A와 동일한 것은 prior가 이미지를 안 보기 때문 → '비에서 모델이 무너지는 건 모델이 노면을 본다는 증거'.")
else:
    print("아직 없습니다. 위 RUN_PRIOR 셀을 먼저 실행하세요.")
"""),
    md(r"""## 3. (B) from-scratch 설정 확인 — 무엇을 뺐나

E7은 `yolo26n`과 **구조·레시피가 완전히 같고** COCO 사전학습 가중치만 뺀 것입니다
(`configs/experiments.yaml`의 모델 `yolo26n-scratch`가 `weights: null` → `train.py`가 `model.load()`를 건너뛰고 `pretrained=False`).
기준(`yolo26n_rdd_640`)과의 차이가 곧 **전이학습의 이득**입니다. 아래 표로 "사전학습이 몇 개의 층을 채워 주는지"를 확인합니다.
"""),
    code(r"""import yaml
exp = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text(encoding="utf-8"))
e7 = exp["experiments"]["E7"]
print("E7:", e7["desc"])
print("model yolo26n-scratch:", exp["models"]["yolo26n-scratch"], "  (weights=None → 무작위 초기화)")
print("model yolo26n (기준)  :", exp["models"]["yolo26n"], "  (COCO 가중치 사용)\n")

os.chdir(ROOT / "outputs/weights")       # 가중치가 노트북 폴더에 흩어지지 않게
(ROOT / "outputs/weights").mkdir(parents=True, exist_ok=True)
try:
    from ultralytics import settings
    settings.update({"sync": False})
    from src.train.train import transferred_items
    loaded, total = transferred_items("yolo26n.yaml", "yolo26n.pt")
    display(pd.DataFrame([
        {"설정": "yolo26n (기준)", "COCO에서 불러온 텐서": loaded, "무작위 시작": total - loaded, "전체": total},
        {"설정": "yolo26n-scratch (E7)", "COCO에서 불러온 텐서": 0, "무작위 시작": total, "전체": total},
    ]).set_index("설정"))
    print("→ from-scratch 는 이 모든 층을 3,160장만으로 처음부터 배워야 합니다.")
except Exception as ex:
    print("가중치 텐서 수 확인 생략:", repr(ex)[:100])
finally:
    os.chdir(ROOT)
"""),
    md(r"""## 4. 계획과 예상 시간

학습을 시작하지 않고 계획만 봅니다 (`--list`). 예상 시간은 **이 컴퓨터에서 끝난 run의 실제 속도**로 계산됩니다
(RTX 3090 기준 seed당 약 0.42 h). early stopping으로 보통 더 짧습니다.
"""),
    code(r"""_ = run("-m", "src.train.train", "--exp", "E7", "--list")
"""),
    md(r"""## 5. (B) from-scratch 학습

seed 42·43 두 번(평균 ± 표준편차)입니다. 몇 시간짜리는 아니지만(seed당 ~25분) **터미널에서 돌려도 됩니다**:
```bash
python -m src.train.train --exp E7 --yes          # 두 시드 모두
python -m src.train.train --exp E7 --seeds 42 --yes  # 한 시드만 먼저
```
- 결과: `outputs/runs/yolo26n-scratch_rdd_640_s{42,43}/weights/best.pt`, `run_meta.json`, `results.csv`, `results.png`
- 이미 끝난 run은 자동으로 건너뜁니다. `CUDA out of memory` 면 `configs/train.yaml`의 `batch`를 `16 → 8`로 낮추세요.
"""),
    code(r"""RUN_SCRATCH = False      # True로 바꾸고 실행 (GPU 필요)
SEEDS = []               # 예: ["42"] 면 한 시드만. [] 면 configs의 시드 전부(42, 43)

if RUN_SCRATCH:
    _ = run("-m", "src.train.train", "--exp", "E7", *(["--seeds", *SEEDS] if SEEDS else []), "--yes")
else:
    print("RUN_SCRATCH=False — 학습을 건너뜁니다. 위 설명대로 터미널에서 돌려도 됩니다.")
"""),
    md(r"""## 6. (B) 테스트셋 평가

학습이 끝나면 두 scratch run을 테스트셋(A~D)으로 채점해 **메인** `outputs/results/results.csv`에 기록합니다
(예측은 캐시되므로 재실행은 빠릅니다). 전체 표·그림까지 다시 만들려면 터미널에서 `make eval` 하나면 됩니다.
"""),
    code(r"""RUN_EVAL_SCRATCH = False     # 학습이 끝난 뒤 True

runs = ["yolo26n-scratch_rdd_640_s42", "yolo26n-scratch_rdd_640_s43"]
have = [r for r in runs if (ROOT / "outputs/runs" / r / "weights/best.pt").exists()]
print("학습된 scratch run:", have or "아직 없음")
if RUN_EVAL_SCRATCH and have:
    _ = run("-m", "src.eval.evaluate", "--runs", *have)
elif RUN_EVAL_SCRATCH:
    print("먼저 5절에서 학습하세요 (best.pt 가 없습니다).")
"""),
    md(r"""## 7. 바닥 → 천장 한눈에 보기

`prior(비학습) → from-scratch → yolo26n 사전학습(기준) → RT-DETR-L(상한 참고)` 를 테스트셋 A에서 모읍니다.
from-scratch 가 아직 없으면 그 줄만 빠지고 나머지는 그대로 보입니다. 숫자는 시드 평균입니다.
"""),
    code(r"""import re

def load_A(path, precision="fp32"):
    if not Path(path).exists():
        return pd.DataFrame()
    d = pd.read_csv(path)
    d = d[(d["testset"] == "A") & (d["precision"] == precision)].copy()
    d["config"] = d["run_id"].str.replace(r"_s\d+$", "", regex=True)
    return d

allA = pd.concat([load_A(ROOT / "outputs/results/results.csv"),
                  load_A(ROOT / "outputs/results/results_baseline.csv")], ignore_index=True)

order = ["prior_kmeans20", "yolo26n-scratch_rdd_640", "yolo26n_rdd_640", "rtdetr-l_rdd_640"]
label = {"prior_kmeans20": "prior (비학습 하한)",
         "yolo26n-scratch_rdd_640": "yolo26n from-scratch (E7)",
         "yolo26n_rdd_640": "yolo26n 사전학습 (기준)",
         "rtdetr-l_rdd_640": "RT-DETR-L (상한 참고)"}

if allA.empty:
    print("결과가 없습니다. 2절(prior)과 5·6절(from-scratch)을 먼저 실행하세요.")
else:
    sub = allA[allA["config"].isin(order)]
    g = (sub.groupby("config")
            .agg(시드수=("run_id", "nunique"), mAP50=("mAP50", "mean"), mAP50_95=("mAP50_95", "mean"),
                 재현율=("R", "mean"), params_M=("params_M", "first"), GFLOPs=("gflops_train_input", "first"))
            .reindex([c for c in order if c in sub["config"].unique()]))
    g.index = [label[c] for c in g.index]
    display(g.round(3))

    anchor = "yolo26n_rdd_640"
    if "yolo26n-scratch_rdd_640" in sub["config"].values and anchor in sub["config"].values:
        gap = (sub[sub.config == anchor]["mAP50_95"].mean()
               - sub[sub.config == "yolo26n-scratch_rdd_640"]["mAP50_95"].mean())
        print(f"전이학습 이득 (mAP50-95): 사전학습 − from-scratch = {gap:+.3f}")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    for name, r in g.iterrows():
        ax.scatter(r["GFLOPs"], r["mAP50_95"], s=40 + 25 * (r["params_M"] or 0) ** 0.5, zorder=3)
        ax.annotate(name, (r["GFLOPs"], r["mAP50_95"]), xytext=(6, 5), textcoords="offset points", fontsize=9)
    ax.set_xlabel("GFLOPs (학습 입력 기준, 작을수록 가벼움)")
    ax.set_ylabel("테스트셋 A mAP50-95")
    ax.set_title("하한 → 천장: 정확도 vs 비용 (시드 평균)")
    ax.grid(alpha=0.3); ax.set_ylim(bottom=-0.01)
    plt.tight_layout(); plt.show()
    print("읽을 점: prior 는 비용 0·정확도 ≈ 0 의 바닥. 가장 작은 yolo26n(사전학습)이 이미 RT-DETR 상한 근처.")
    print("        from-scratch 가 채워지면, 정확도를 만든 것이 '모델 크기'가 아니라 '(사전학습) 표현 + 데이터'임이 드러남.")
"""),
    md(r"""## 8. 정리

- **prior(비학습 하한)**: mAP50 ≈ 0 — 학습된 모델의 정확도가 데이터 prior 공짜분이 아님을 못박습니다 (RQ1 도입).
- **from-scratch(E7)**: 기준과의 차이 = 전이학습 이득. 3,160장만으로 처음부터 배우면 사전학습 모델보다 낮게 나올 것으로 예상합니다.
- 발표에서는 `fig_pareto` 좌하단에 prior 점을, (학습 후) from-scratch 점을 함께 찍어 **바닥 → 천장**을 한 장에 보입니다.
- 제안서의 baseline 계획을 "파인튜닝 안 한 off-the-shelf YOLO"에서 **두 하한(prior + from-scratch)** 으로 바꾼 이유:
  COCO에는 pothole 클래스가 없어 off-the-shelf YOLO는 mAP ≡ 0 (구조적으로 포트홀을 예측할 수 없음)이라 비교로서 무의미합니다.
"""),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3.14 (deep_learning)", "language": "python",
                   "name": "deep_learning"},
    "language_info": {"name": "python"},
}
out = Path(__file__).with_name("05_from_scratch_baseline.ipynb")
nbf.write(nb, out)
print(f"Wrote {out}")
