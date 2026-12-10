# Presentation scripts — Lightweight Pothole Detection

Built around the professor's five questions
(*What problem? · Why interesting? · Why hard? · Key to your approach? · How well did it work?*).
The same narration is embedded in each slide's **speaker notes**.

- `15min_pothole_presentation.pptx` — **31 slides**, every slide ≤ 30 s, one large figure per graph,
  **all experiments** + RQ3 weather/domain + the confidence trade-off.
- `5min_pothole_presentation.pptx` — 3 slides.

Pacing: keep each slide ≤ 30 s (31 × ~25 s ≈ 13 min, leaving ~2 min buffer). Dividers and number
slides are fast (~10–15 s); figure slides ~25–30 s. Read the **bold amber line** on each slide as the
take-home sentence.

---

## 15-minute talk (31 slides)

**1 · Title (~15s)** — We're Jung Young-chan and Jo Sumin. The question: how small and cheap can a pothole detector be and still be useful on a car.

**2 · Problem (~30s)** — Potholes are found manually today, so small ones are fixed late. Every car's camera could auto-report them for free — but the car's computer is busy driving, so the detector must be tiny. That makes this an *efficiency* question.

**3 · Why hard (~30s)** — Five difficulties: tiny distant targets, fuzzy labels, domain shift, very little data (overfits fast), and a tight compute budget. Three of these are data/robustness problems, not size problems — a theme that returns.

**4 · Approach (~30s)** — Our key move: map the accuracy–efficiency trade-off instead of chasing one number. Baseline yolo26n, one lever at a time, anchored with lower bounds, cost measured as real latency.

**5 · Architecture (~20s)** — The detector: backbone → PAN neck → three NMS-free heads, one class. Nano scale and end-to-end — a good fit for a vehicle budget.

**6 · Experiment map (~25s)** — Here's every experiment we ran, grouped by research question. This slide is the index for the rest of the talk.

### RQ1 — How small is enough?
**7 · Divider (~8s)** — RQ1: how small can the model be — and first, what is the accuracy made of?

**8 · Lower-bound ladder (~30s)** — A location prior scores zero, an untrained net scores zero, from scratch 0.47, pretrained 0.55, an 18× model only 0.57. Accuracy is made by **training + data, not size**. Transfer learning alone is +0.082 mAP50 — our biggest single factor.

**9 · Model family table (~25s)** — YOLO26 beats YOLOv8 at equal size, mostly by being more precise. Going 4× bigger (yolo26s) or 13× (RT-DETR) adds almost nothing.

**10 · Pareto (~25s)** — On all three cost axes, yolo26n is top-left; yolo26s moves far right and barely up. The smallest model is enough.

**11 · Overfitting curves (~25s)** — Validation plateaus around epoch 40 while training loss keeps falling — overfitting on 3,160 images. Extra capacity just overfits.

### RQ2 — Which efficiency lever costs least?
**12 · Divider (~8s)** — RQ2: of all the ways to save compute, which costs the least accuracy?

**13 · Master lever table (~30s)** — Resolution 480 is nearly free; 320 and cropping hurt; P2 and 960 cost a lot for little; FP16 is free but not faster; distillation (green row) is the only lever that *raises* accuracy at zero inference cost.

**14 · Resolution / AP by size (~25s)** — Dropping to 480 is almost free, but 320 collapses the small-pothole bar. You lose the small, distant potholes first.

**15 · Levers that don't pay off (~25s)** — Cropping throws away distant potholes (−19% mAP). A P2 small-object layer costs +44% compute for no gain — small potholes aren't what we miss most.

**16 · Knowledge distillation (~30s)** — The one free win: the student copies the teacher's features where it sees objects — a regularizing signal against the tiny dataset. +0.006 mAP (both seeds +0.007), zero inference cost, and the 2.5M student ties its 4× teacher. But it only sharpens boxes; it doesn't cut the 50% miss rate.

**17 · FP16 (~25s)** — Half precision costs <0.002 mAP, but on our GPU only RT-DETR sped up — small models are launch-bound at batch 1. Free, but not a speed win here.

**18 · Augmentation (~20s)** — Stronger augmentation didn't beat the baseline on clear data. A negative result, kept as a side experiment.

**19 · Ensembles (~25s)** — Different models miss different potholes, so fusing two recovers some recall — but at 2× cost the gain rarely beats one good model.

### Qualitative
**20 · Divider (~8s)** — Let's see detections, not just numbers.

**21 · Ladder grid (~30s)** — Yellow is ground truth, red is prediction. As resolution drops the red boxes vanish first, and every row leaves yellow boxes unmatched — the miss problem, made visible.

### RQ3 — Does it survive the real world?
**22 · Divider (~8s)** — RQ3: robustness to rain and new domains.

**23 · Rain stress tests (~25s)** — We overlaid synthetic rain at three levels. Honest caveat: even "drizzle" lays thick white streaks over the frame — unrealistic — so read B1–B3 as a worst case.

**24 · Collapse (~25s)** — Accuracy collapses off clear data: 0.53 → 0.17 (drizzle) → 0.22 (other dataset). The ranking from clear data doesn't transfer.

**25 · Domain table (~25s)** — Real rain (D 0.25) ≈ other-dataset normal weather (C 0.26): the real drop is **domain shift, not rain itself**. Synthetic rain just destroys the image.

**26 · Domain detections — NEW (~30s)** — The baseline across four domains. Top two rows are the same scenes clear vs heavy rain — add rain and detections drop to zero. On the new dataset it finds big close-up potholes but is inconsistent. The domain-shift collapse, made visual.

**27 · Miss analysis (~25s)** — Even on clear data we miss ~half the potholes. 24% are missed by *every* one of our 12 models; only 20% are found by all. The hardest cases are shared — a data problem, not a size problem.

**28 · Hard cases (~25s)** — The potholes everyone misses are faint, shadowed, or look like patched asphalt — ambiguous even to a human. Better data would help more than a bigger model.

### The confidence trade-off
**29 · Confidence trade-off (~30s)** — Accuracy is an *operating point*. Loosen the threshold toward recall: misses 54% → 39%, but false alarms triple and precision 69% → 47%. For an inspection vehicle a human reviews, misses cost more — but this knob can't fix domain shift (C/D still 66–87% missed).

### Conclusion
**30 · Takeaways (~30s)** — RQ1: smallest model wins; accuracy = training + data. RQ2: 480, distillation and FP16 are free; avoid 320, cropping, P2. RQ3: robustness is the open problem, and it's about data.

**31 · Next / closing (~25s)** — Next: real-rain + more data, INT8 / on-vehicle timing, attack the miss rate. The vision: every car as a road sensor — if the detector is cheap enough. It can be; making it reliable is the next problem. Thank you.

*Running total ≈ 13 min + ~2 min buffer for questions.*

---

## 5-minute talk (3 slides)

**1 · Problem · interesting · hard (~1:40)** — We built a pothole detector light enough for a car. Potholes are found manually, so small ones are fixed late — but every car's camera could auto-report them, turning each car into a road sensor. It's hard: small distant targets, noisy labels, little data, and rain breaks it. The core question is efficiency.

**2 · Approach & result (~1:50)** — We mapped the accuracy–efficiency trade-off across 12 experiments. Headline: the smallest model is enough — our 2.5M yolo26n ties models 4–18× bigger, because data, not capacity, is the bottleneck. Resolution 480, FP16 and distillation save compute for free. And we anchored it: untrained and prior score zero, so accuracy comes from training and data.

**3 · How well & limits (~1:30)** — A 12-ms detector matches models far bigger — cheap enough for a car. The grid shows it across domains: clear scenes work, add rain and detections vanish. Honestly it misses ~half the potholes, and rain or a new domain collapses it 0.53 → 0.17. We can trade misses for false alarms with the threshold, but that can't cross domains. It's a data problem — cheap enough, not yet reliable enough. Thank you.

*Running total ≈ 5:00.*
