# Presentation scripts — Lightweight Pothole Detection

Built around the professor's five questions
(*What problem? · Why interesting? · Why hard? · Key to your approach? · How well did it work?*).
The 15-minute deck's **speaker notes** hold exactly the narration below (synced 2026-12-10); if you edit one, update the other.

- `15min_pothole_presentation.pptx` — **38 slides**. The section numbers below are the deck's slide
  numbers.
- `5min_pothole_presentation.pptx` — 3 slides.

Pacing: time is set by the **narration**, not the slide count. Section dividers (12, 16, 24, 32) get one
sentence each. The times in brackets are estimates from the word count (~145 words per minute); the
total is about 13.6 minutes (1966 words) — under the 15-minute limit by ~86 seconds. Read the **bold amber line** on each slide
as the take-home sentence.

**Open TODOs** — full checklist in `slides/TODO.md` (red "TODO" box on the slide, `> TODO` lines below): slide 34 (candidate models in the image to be changed), slide 36 (recording hardware to fill in). The 5-minute talk at the end has not been updated yet. Slides 9, 10 and 33 come from the teammate's commit e5f8333 (numbers on 10 and 33 re-checked against `outputs/results`).

Headline metric: **mAP50 on test set A** (IoU 0.5); recall is quoted only as "share of potholes found".
All other test sets are also reported as mAP50. Significance rule used throughout: a difference counts
only if it is larger than the sum of both runs' seed standard deviations (2 seeds, 42/43). "n.s." means
two seeds cannot tell them apart. Pothole-size AP exists only as AP50-95 (slide 18, right panel).

---

## 15-minute talk (38 slides)

### Problem

**1 · Title (~10s)** — Hello, we are Jung Young-chan and Jo Sumin. Our question: how small and cheap can an on-vehicle pothole detector be, and still be useful?

**2 · Problem (~35s)** — Today potholes are found by road inspections or citizen complaints. That is slow, so small potholes and rural roads are fixed late, and meanwhile they damage cars and cause accidents. But almost every car already has a camera. If the car could detect potholes and report where they are, every car would become a free road sensor. The catch is that the car's computer is busy driving, so the detector only gets leftover compute. That makes this an efficiency problem.

**3 · Why hard (~35s)** — Five things make it hard. Potholes are small and often far away, so at low resolution they blend into the asphalt. Their edges are fuzzy, so even human labels disagree. A model trained in one place fails in another place or in rain. We have little data, about three thousand training images, so models overfit fast. And the compute budget is tight. Only the last one is about model size; the other four are about data and robustness. That theme returns in every result.

### Data, model and approach

**4 · Data sources (~40s)** — We train on RDD2022, a public dashcam road-damage dataset from six countries. It is a car's view, exactly our setting, so we drop its drone subset. Only 3,610 of its 36,000 images contain potholes, class D40, the one class we keep: 3,160 for training, 638 for validation and 708 for test set A. Neighbouring frames look almost the same, so we split in blocks of 50 frames to avoid leakage. The second dataset, MWPD, is web images in normal and rainy weather, close-ups with watermarks and puddles; we only test on it.

**5 · Data analysis (~30s)** — Three findings shape the talk. 81 percent of the pothole images come from Japan and India, so the model sees little of the world. A quarter of RDD potholes are under 32 by 32 pixels, while MWPD is mostly close-ups, so resolution matters and MWPD is a real domain shift. And we test on six sets: A clear, B1 to B3 with synthetic rain, C and D from MWPD in normal weather and real rain.

**6 · Approach (~20s)** — Our key move is to map the accuracy–efficiency trade-off instead of chasing one number. Starting from YOLO26-nano at 640 pixels, pretrained and fine-tuned on RDD, we change one lever at a time, anchor everything with lower bounds, and measure cost both as GFLOPs and as real CPU latency.

**7 · Architecture, layer by layer (~35s)** — This is YOLO26-n at a 640 by 640 input. The backbone is a stack of convolution stages; each halves the image, from 320 down to a 20 by 20 map, ending in SPPF pooling and a small attention block. The neck fuses three scales: an FPN path sends deep features down to the fine grids, and a PAN path sends location back up. Three heads then predict boxes on 80, 40 and 20 cell grids, one class: pothole. The red numbers are the reasons we chose it.

**8 · Why YOLO (~45s)** — Why this model for this problem? One: convolutions look for local edges and texture, which is what a pothole is, and COCO pretraining makes 3,160 images enough. Two: potholes range from a few pixels to the whole frame, and the three-scale neck and heads cover that range. Three: the finest grid has stride 8, so even a small pothole covers several cells. Four: it is one-stage and NMS-free: no proposal stage like Faster R-CNN and no post-processing, so the CPU latency is just the network. Five: one design comes in several sizes, so RQ1 changes only the size, and the nano fits leftover compute.

**9 · KD diagram (~15s)** — Two techniques need a picture first. In knowledge distillation the frozen teacher, YOLO26-s, guides the student, YOLO26-n, which learns the ground-truth boxes and also copies the teacher's neck features. Only the student is deployed, so it costs nothing at inference.

**10 · Ensemble diagram (~15s)** — An ensemble trains nothing: the same frame goes to YOLO26-n at 640 and at 480, and their boxes are clustered by overlap and averaged by confidence. Both run on every frame, so it costs more time.

**11 · Experiment map (~15s)** — Here is every experiment and the question it answers. Everything runs in PyTorch with Ultralytics on one RTX 3090: up to 100 epochs with early stopping, two seeds each, and CPU latency at batch size one.

### RQ1 — How small is enough?

**12 · Divider (~5s)** — RQ1: how small can the model be? First, what is the accuracy made of?

**13 · Lower-bound ladder (~35s)** — The first four bars all cost the same 5.9 GFLOPs. An untrained network scores zero, and so does a location prior that just guesses where potholes usually are. The same network trained from scratch reaches 0.469 mAP50. Starting from pretrained weights gives 0.551, +0.082, our biggest single factor. A model with 18 times the compute, RT-DETR-L, reaches only 0.572. So the accuracy comes from training and data, not from size.

**14 · Model family and cost (~25s)** — Now the model family, against real CPU time. At the same cost YOLO26-n beats YOLOv8-n, 0.551 against 0.527, with fewer false boxes. YOLO26-s has four times the parameters and doubles the CPU time, but its 0.567 is inside the noise band, and RT-DETR-L needs ten times the time for 0.572. So yolo26n sits on the frontier.

**15 · Overfitting curves (~25s)** — Why does size not help? Validation accuracy stops improving around epoch 40 while training loss keeps falling: the model starts memorising 3,160 images. A bigger model only memorises faster. RQ1's answer: the smallest model is enough, and the bottleneck is data, not capacity.

### RQ2 — Which lever costs the least accuracy?

**16 · Divider (~8s)** — RQ2: which efficiency lever costs the least accuracy? Some levers cut the cost, others try to raise the accuracy.

**17 · All levers (~20s)** — This table has every lever on the same baseline. Green rows are significantly better on mAP50; for the rest, what matters is how much cost they save. In short: only resolution 480 cuts the cost without losing accuracy, and only augmentation and ensembles raise the accuracy. The next slides show why.

**18 · Resolution (~25s)** — Only resolution changes here. From 640 to 480 the drop to 0.534 is inside noise. At 320 it falls to 0.474, and the right panel shows why: small-pothole AP drops by 24 percent. A pothole 20 pixels wide at 640 is 10 pixels at 320, too few to tell from a crack. A quarter of our potholes are small, so 480 is the safe limit.

**19 · Road crop and P2 (~30s)** — Two levers cost more than they give. The crop keeps the bottom 60 percent of the frame, because potholes are on the road, but the far road sits near the top: here the crop cuts away a distant pothole, and mAP50 drops from 0.551 to 0.477. The P2 head for small objects adds 44 percent more GFLOPs but no accuracy, 0.547: it only re-finds what P3 already finds.

**20 · Knowledge distillation (~25s)** — Now the distillation from slide 9. It is free at inference, but mAP50 moves from 0.551 to just 0.558, inside noise, because the teacher, yolo26s, was barely better itself. Off-domain it is worse, and the student follows it: on C it drops from 0.264 to 0.225. KD needs a clearly better teacher.

**21 · FP16 (~20s)** — Half precision changes mAP50 by less than 0.002, so it is free. But on our RTX 3090 small models did not get faster: at batch size one the GPU waits on overhead, not arithmetic. Edge hardware may differ; we did not measure it.

**22 · Augmentation (~30s)** — E6 trains with stronger zoom, brightness, rotation, perspective and mixup, at no inference cost. On test set A, mAP50 goes from 0.551 to 0.569, just beyond our noise threshold. The big change is synthetic drizzle, B1: 0.182 to 0.314. But on real rain, D, it slips from 0.248 to 0.227. It made the model robust to our synthetic rain, not to real rain.

**23 · Ensembles (~30s)** — Next, the ensembles from slide 10. They work because different models miss different potholes. On test set A the 640 plus 480 pair reaches 0.595 and YOLOv8-n plus YOLO26-n 0.597, both clearly above the baseline; the cheaper 480 plus 320 pair stays within noise. The price is time: the two models run one after the other, about 20 milliseconds on CPU, as long as yolo26s.

### RQ3 — Does it hold in other domains?

**24 · Divider (~5s)** — RQ3: does it survive the real world — rain and a different dataset?

**25 · Stress tests (~20s)** — B1 to B3 add synthetic rain to the clear test images. An honest caveat: even our drizzle covers the frame in thick white streaks, so read B as a worst case, not as real weather.

**26 · Collapse (~15s)** — Across every model, accuracy collapses as soon as we leave clear, in-domain data. And the ranking from test set A does not hold elsewhere: models that win on A are not the ones that win on C or D.

**27 · Baseline numbers (~20s)** — Here is the baseline in every domain. Clear 0.551 falls to 0.182 with synthetic drizzle. But real rain, 0.248, is about as hard as normal weather on the new dataset, 0.264, so the main drop is domain shift, not rain itself; synthetic rain just destroys the image.

**28 · Domain detections (~20s)** — The top rows are the same scenes clear and with heavy synthetic rain: add rain and the detections drop to almost zero. On the new dataset it finds big close-up potholes but misses the rest.

**29 · Misses (~25s)** — Even on clear data we miss about half the potholes. 24 percent are missed by all twelve models; only 20 percent are found by all. When every model misses the same pothole, a different model will not help.

**30 · Hard cases (~10s)** — These are the potholes everyone misses: faint, shadowed, or close to patched asphalt, hard even for a person to label.

**31 · Confidence trade-off (~15s)** — Accuracy also depends on the confidence threshold. Lowering it cuts the miss rate from 54 to 39 percent, but triples false alarms. For an inspection car whose reports a human checks, that is the right trade, but no threshold fixes domain shift.

### Conclusion

**32 · Divider (~5s)** — So, which model goes in the car?

**33 · One efficiency score (~35s)** — First, to rank everything at once we combine mAP50, GFLOPs and CPU time into one efficiency-first score, with half the weight on accuracy. The two nano ensembles come out on top, then distillation, with yolo26s and the baseline tied behind it, and RT-DETR last because of its cost. The weights are our choice, so we read the score as a summary, not as the decision.

> **TODO (slide 34) — to be revised:** the candidate models in the image will change; update the names and numbers here.

**34 · The candidates (~30s)** — These are our candidates on the same eight scenes; yellow is ground truth, red is prediction. Distillation and resolution 960 find almost the same boxes as the baseline, so their small gains do not show in practice. At 480 the boxes barely change; at 320 the distant potholes vanish first, because they shrink to a few pixels. And every row leaves yellow boxes unmatched: that is the miss problem we just saw.

**35 · Final model choice (~35s)** — We choose the winner of that score: the YOLO26-n ensemble of 640 and 480. It is clearly better than one YOLO26-n, 0.595 against 0.551. At about the CPU time of YOLO26-s, it also holds up best off-domain: 0.302 on the other dataset and 0.294 in real rain. It works because the two resolutions miss different potholes, and it needs no new training. With a tighter budget, a single YOLO26-n runs in 12 milliseconds.

> **TODO (slide 36) — to be revised:** fill in the recording hardware on the slide; the embedded video is `demo_combined.mp4` (27.6 s), so this narration is timed to it.

**36 · Real-time demo (~10s, video)** — Here is our pick, the 640 plus 480 ensemble, on real dashcam video: a US highway, a Korean street by day, and a Korean road at night in the rain.

**37 · Takeaways (~25s)** — RQ1: the smallest model is enough, because data, not capacity, limits us. RQ2: cut the cost with resolution 480; raise the accuracy with strong augmentation for free, or with an ensemble for more time; FP16 and distillation gain nothing here. RQ3: off-domain everything collapses, mostly from domain shift, so the fix is data, not a bigger model.

**38 · Next / closing (~30s)** — Our limits: synthetic rain is harsher than real rain, two seeds cannot resolve small differences, and we never measured on edge hardware. Next, we would train with real rain and data from more countries, measure INT8 latency on real vehicle hardware, and attack the miss rate with cleaner labels and recall-first thresholds. Every car could be a road sensor, if the detector is cheap enough. It is cheap enough; making it reliable is the next problem. Thank you.

---

## 5-minute talk (3 slides)

> **TODO — not yet updated:** still uses the old numbers (4–18×, 0.53 → 0.17, "FP16 and distillation save compute"); align it with the 15-minute talk.

**1 · Problem · interesting · hard (~1:40)** — We built a pothole detector light enough for a car. Potholes are found manually, so small ones are fixed late — but every car's camera could auto-report them, turning each car into a road sensor. It's hard: small distant targets, noisy labels, little data, and rain breaks it. The core question is efficiency.

**2 · Approach & result (~1:50)** — We mapped the accuracy–efficiency trade-off across 12 experiments. Headline: the smallest model is enough — our 2.5M yolo26n ties models 4–18× bigger, because data, not capacity, is the bottleneck. Resolution 480, FP16 and distillation save compute for free. And we anchored it: untrained and prior score zero, so accuracy comes from training and data.

**3 · How well & limits (~1:30)** — A 12-ms detector matches models far bigger — cheap enough for a car. The grid shows it across domains: clear scenes work, add rain and detections vanish. Honestly it misses ~half the potholes, and rain or a new domain collapses it 0.53 → 0.17. We can trade misses for false alarms with the threshold, but that can't cross domains. It's a data problem — cheap enough, not yet reliable enough. Thank you.

*Running total ≈ 5:00.*
