"""Per-factor comparison against the yolo26n@640 baseline (one panel per changed factor)."""

import sys

import matplotlib.pyplot as plt
import numpy as np

# (mean, std or None) for mAP50 A, mAP50-95 A, recall A, mAP50 C, mAP50 D
R = {
    "base": [(.5512, .0154), (.2315, .0018), (.4967, .0453), (.2643, .0052), (.2475, .0161)],
    "s": [(.5673, .0133), (.2346, .0088), (.522, .0014), (.2193, .011), (.2043, .0043)],
    "v8n": [(.5274, .0026), (.217, .0013), (.4986, .025), (.2074, .0054), (.2323, .0155)],
    "rt": [(.5719, None), (.2344, None), (.5315, None), (.2741, None), (.2312, None)],
    "r320": [(.4738, .0009), (.1898, .0034), (.4713, .0203), (.2409, .0166), (.2657, .0062)],
    "r480": [(.5336, .0179), (.2203, .0138), (.5172, .0406), (.2567, .0276), (.2408, .021)],
    "r960": [(.5669, None), (.2358, None), (.544, None), (.2114, None), (.2351, None)],
    "crop": [(.4771, .011), (.1892, .0052), (.4565, .0385), (.1663, .0046), (.1446, .005)],
    "p2": [(.5469, .0133), (.2284, .0105), (.5038, .0068), (.2289, .0024), (.2277, .0043)],
    "scr": [(.4689, .006), (.1891, .0001), (.4144, .0155), (.1448, .0018), (.1642, .0003)],
    "kd": [(.5577, .0007), (.2385, .002), (.4976, .0074), (.225, .0012), (.244, .0003)],
    "aug": [(.5693, .0021), (.2291, .0041), (.5038, .0176), (.2642, .0149), (.227, .0003)],
    "e43": [(.5667, .0115), (.2275, .0062), (.5258, .0162), (.2955, .0298), (.3058, .0093)],
    "e64": [(.5948, .0206), (.2451, .0067), (.5406, .0061), (.3025, .0131), (.2938, .0021)],
    "ev8": [(.5973, .0128), (.2474, .0033), (.5392, .0406), (.2804, .004), (.2906, .003)],
}
GROUPS = ["mAP50\n(A)", "mAP50-95\n(A)", "Recall\n(A)", "mAP50\n(C, other data)", "mAP50\n(D, real rain)"]
# panel title -> [(key, label incl. cost relative to baseline: GFLOPs x, CPU ms x)]
PANELS = [
    ("Model size (yolo26, input 640)", [("s", "yolo26s  [3.8× GFLOPs, 2.0× CPU]")]),
    ("Architecture", [("v8n", "yolov8n  [1.5× GFLOPs, 0.9× CPU]"),
                      ("rt", "RT-DETR-L  [18.6× GFLOPs, 10× CPU]  1 seed")]),
    ("Input resolution", [("r320", "320  [0.24× GFLOPs, 0.53× CPU]"),
                          ("r480", "480  [0.56× GFLOPs, 0.73× CPU]"),
                          ("r960", "960  [2.3× GFLOPs, 2.7× CPU]  1 seed")]),
    ("Road crop (bottom 60%)", [("crop", "crop60  [0.6× GFLOPs, 0.73× CPU]")]),
    ("Small-object layer", [("p2", "+P2 head  [1.45× GFLOPs, 1.5× CPU]")]),
    ("Pretraining (removed)", [("scr", "from scratch  [same cost]")]),
    ("Knowledge distillation", [("kd", "KD, teacher yolo26s  [same cost]")]),
    ("Training augmentation (E6)", [("aug", "strong aug  [same cost]")]),
    ("Ensemble of two models (avg)", [("e43", "n@480 + n@320  [0.8× GFLOPs, 1.3× CPU]"),
                                      ("e64", "n@640 + n@480  [1.55× GFLOPs, 1.7× CPU]"),
                                      ("ev8", "v8n + 26n  [2.5× GFLOPs, 1.9× CPU]")]),
]
COLORS = ["#257de0", "#f47230", "#00b894"]
BETTER, WORSE = "#257de0", "#ec4647"


def main(out: str) -> None:
    """Draw the 3x3 grid and save it as PNG and PDF.

    Args:
        out: Output path without extension.
    """
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 3, figsize=(18, 14), sharey=True)
    x = np.arange(len(GROUPS))
    for ax, (title, variants) in zip(axes.flat, PANELS):
        n = len(variants)
        w = 0.8 / n
        for i, (key, label) in enumerate(variants):
            pos = x - 0.4 + w * (i + 0.5)
            for g in range(len(GROUPS)):
                m, sd = R[key][g]
                bm, bsd = R["base"][g]
                d = m - bm
                one = sd is None
                thr = None if one else sd + bsd
                verdict = "1 seed" if one else ("better" if d > thr else "worse" if -d > thr else "n.s.")
                face = COLORS[i] if verdict in ("better", "worse") else "white"
                ax.bar(pos[g], d, w * 0.9, color=face, edgecolor=COLORS[i], linewidth=1.2,
                       hatch="///" if one else None, label=label if g == 0 else None)
                if thr is not None:
                    ax.errorbar(pos[g], d, yerr=thr, color="#555", capsize=2, lw=0.8)
                tag = {"better": "▲", "worse": "▼", "n.s.": "n.s.", "1 seed": "1s"}[verdict]
                col = {"better": BETTER, "worse": WORSE}.get(verdict, "#777")
                top = d + (thr or 0) if d >= 0 else d - (thr or 0)
                rot = 90 if n == 3 else 0
                txt = f"{d:+.3f} {verdict}" if rot else f"{d:+.3f}\n{tag}"
                ax.text(pos[g], top + (0.004 if d >= 0 else -0.004), txt, rotation=rot,
                        ha="center", va="bottom" if d >= 0 else "top", fontsize=7, color=col)
        ax.axhline(0, color="#333", lw=1)
        ax.set_title(title, fontsize=11, loc="left", fontweight="medium", pad=8 + 11 * n)
        ax.set_xticks(x, GROUPS, fontsize=7.5)
        ax.grid(axis="y", color="#e7e7e7", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.175, 0.15)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, frameon=False,
                  borderaxespad=0.1, handlelength=1.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("Δ vs baseline yolo26n@640")
    base = R["base"]
    fig.suptitle(
        "Each factor changed alone vs the baseline yolo26n@640 "
        f"(mAP50 {base[0][0]:.3f}, mAP50-95 {base[1][0]:.3f}, recall {base[2][0]:.3f}, "
        f"C {base[3][0]:.3f}, D {base[4][0]:.3f}; 5.9 GFLOPs, 11.6 ms CPU)",
        fontsize=12, y=0.995)
    fig.text(0.5, 0.005,
             "Mean of seeds 42/43. Whisker = sum of both seed stds (the significance threshold): "
             "filled bar + ▲/▼ = significant; hollow = n.s.; hatched = 1 seed, cannot judge. "
             "Cost in brackets relative to the baseline (CPU = FP32, batch 1).",
             ha="center", fontsize=9, color="#555")
    fig.tight_layout(rect=(0, 0.015, 1, 0.98))
    fig.savefig(out + ".png", dpi=160)
    fig.savefig(out + ".pdf")


if __name__ == "__main__":
    main(sys.argv[1])
