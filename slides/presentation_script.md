# Presentation scripts — Lightweight Pothole Detection

Built around the professor's five questions
(*What problem? · Why interesting? · Why hard? · Key to your approach? · How well did it work?*).
The 15-minute deck's **speaker notes** hold exactly the narration below (synced 2026-12-10); if you edit one, update the other.

- `15min_pothole_presentation.pptx` — **38 slides**. The section numbers below are the deck's slide
  numbers.
- `5min_pothole_presentation.pptx` — 3 slides.

Pacing: time is set by the **narration**, not the slide count. Section dividers (12, 16, 24, 32) get one
sentence each. The times in brackets are estimates from the word count (~145 words per minute); the total is about 12.8 minutes (1861 words) — under the 15-minute limit by about 129 seconds. Read the **bold amber line** on each slide
as the take-home sentence.

**Open TODOs** — none outstanding on the slides; full checklist in `slides/TODO.md`. Slides 9, 10 and 33 come from the teammate's commit e5f8333 (numbers on 10 and 33 re-checked against `outputs/results`); slide 34's candidate grid now shows the final-selection ladder (base, 640+480, 480+320, @480, @320).

Headline metric: **mAP50 on test set A** (IoU 0.5); recall is quoted only as "share of potholes found".
All other test sets are also reported as mAP50. Significance rule used throughout: a difference counts
only if it is larger than the sum of both runs' seed standard deviations (2 seeds, 42/43). "n.s." means
two seeds cannot tell them apart. Pothole-size AP exists only as AP50-95 (slide 18, right panel).

---

## 15-minute talk (38 slides)

### Problem

**1 · Title (~10s)** — Hello, we are Jung Young-chan and Jo Sumin. Our question: how small and cheap can an on-vehicle pothole detector be, and still be useful?

**2 · Problem (~28s)** — Today potholes are found by road inspections or citizen complaints. That is slow, so small potholes and rural roads get fixed late while they damage cars. But almost every car already has a camera. If the car could spot and report them, every car becomes a free road sensor. The catch: the car's computer is busy driving, so the detector gets only leftover compute. That makes this an efficiency problem.

**3 · Why hard (~30s)** — Five things make it hard. Potholes are small and often far away, so at low resolution they blend into the asphalt. Their edges are fuzzy, so even human labels disagree. A model trained in one place fails in another, or in rain. Data is scarce, so models overfit fast. And compute is tight. Only the first is about model size. The other four are about data and robustness, the theme of every result.

### Data, model and approach

**4 · Data sources (~30s)** — We train on RDD2022, a public dashcam dataset from six countries — a car's view, exactly our setting, so we drop its drone subset. Only about one image in ten has a pothole, the class we keep, split into train, validation and our test set A. Neighbouring frames look alike, so we split in blocks to avoid leakage. The second dataset, MWPD, is rainy and clear web close-ups. We only test on it.

**5 · Data analysis (~28s)** — Three findings shape the talk. Most pothole images come from just two countries, Japan and India, so the model sees little of the world. A quarter of RDD potholes are tiny, while MWPD is mostly close-ups, so resolution matters and MWPD is a real domain shift. And we test on six sets: clear, three with synthetic rain, and two from MWPD in normal weather and real rain.

**6 · Approach (~20s)** — Our key move is to map the accuracy–efficiency trade-off instead of chasing one number. Starting from YOLO26-nano at 640 pixels, pretrained and fine-tuned on RDD, we change one lever at a time, anchor everything with lower bounds, and measure cost both as GFLOPs and as real CPU latency.

**7 · Architecture, layer by layer (~29s)** — This is YOLO26-n. The backbone is a stack of convolution stages, each halving the image down to a small, deep map, ending in pooling and attention. The neck fuses three scales: an FPN path carries deep features to the fine grids, a PAN path carries location back up. Three heads then predict boxes at three grid scales, for one class — pothole. The red numbers say why we chose it.

**8 · Why YOLO (~29s)** — Why this model? Convolutions look for local edges and texture — exactly what a pothole is — and COCO pretraining makes our small dataset enough. Potholes range from a few pixels to the whole frame, and the three-scale neck covers that. It is one-stage and NMS-free, with no proposal stage or post-processing, so CPU latency is just the network. And one design comes in several sizes, so the nano fits leftover compute.

**9 · KD diagram (~15s)** — Two techniques need a picture first. In knowledge distillation the frozen teacher, YOLO26-s, guides the student, YOLO26-n, which learns the ground-truth boxes and also copies the teacher's neck features. Only the student is deployed, so it costs nothing at inference.

**10 · Ensemble diagram (~15s)** — An ensemble trains nothing: the same frame goes to YOLO26-n at 640 and at 480, and their boxes are clustered by overlap and averaged by confidence. Both run on every frame, so it costs more time.

**11 · Experiment map (~15s)** — Here is every experiment and the question it answers. Everything runs in PyTorch with Ultralytics on one RTX 3090: up to 100 epochs with early stopping, two seeds each, and CPU latency at batch size one.

### RQ1 — How small is enough?

**12 · Divider (~5s)** — RQ1: how small can the model be? First, what is the accuracy made of?

**13 · Lower-bound ladder (~30s)** — The first four bars all cost the same. An untrained network scores zero, and so does a prior that just guesses where potholes usually sit. Trained from scratch, the network gets most of the way. Starting from pretrained weights adds the single biggest gain on top of that, our largest factor by far. And a model with eighteen times the compute barely does better. So accuracy comes from training and data, not from size.

**14 · Model family and cost (~28s)** — Now the model family, against real CPU time. At the same cost, YOLO26-n beats YOLOv8-n, with fewer false boxes. YOLO26-s has four times the parameters and twice the CPU time, but its gain stays inside the noise band. And RT-DETR needs about ten times the time for a lead we can't trust. So the nano sits right on the efficiency frontier.

**15 · Overfitting curves (~24s)** — Why does size not help? Validation accuracy stops improving while the training loss keeps falling — the model starts memorising its few thousand images. A bigger model only memorises faster. So RQ1's answer: the smallest model is enough, and the bottleneck is data, not capacity.

### RQ2 — Which lever costs the least accuracy?

**16 · Divider (~8s)** — RQ2: which efficiency lever costs the least accuracy? Some levers cut the cost, others try to raise the accuracy.

**17 · All levers (~24s)** — This table puts every lever on the same baseline. Green rows are significantly more accurate. For the rest, what matters is how much cost they save. In short, only resolution 480 cuts the cost without losing accuracy, and only augmentation and ensembles raise it. The next slides show why.

**18 · Resolution (~30s)** — Only resolution changes here. From 640 to 480 the accuracy barely moves, inside the noise. At 320 it drops clearly, and the right panel shows why: accuracy on small potholes falls by about a quarter. A pothole twenty pixels wide at full resolution is only ten at 320, too few to tell from a crack. A quarter of our potholes are small, so 480 is the safe limit.

**19 · Road crop and P2 (~28s)** — Two levers cost more than they give. The crop keeps the lower part of the frame, because potholes are on the road — but the far road sits near the top, so the crop can cut away a distant pothole, and accuracy drops sharply. The P2 head for small objects adds almost half again as much compute for no gain. It only re-finds what the main head already finds.

**20 · Knowledge distillation (~22s)** — Now the distillation from earlier. It is free at inference, but the accuracy barely moves, inside the noise, because the teacher itself was only a little better. Off-domain it is actually worse, and the student follows it down. Distillation needs a clearly stronger teacher to help.

**21 · FP16 (~22s)** — Half precision changes the accuracy by almost nothing, so it is effectively free. But on our GPU the small models did not get faster: at one frame at a time, the GPU waits on overhead, not arithmetic. Edge hardware may differ, and we did not measure it.

**22 · Augmentation (~26s)** — This run trains with stronger zoom, brightness, rotation and mixup, at no inference cost. On clear data the accuracy rises just past our noise threshold. The big change is on synthetic drizzle, where it nearly doubles. But on real rain it slips a little. So it made the model robust to our synthetic rain, not to real rain.

**23 · Ensembles (~26s)** — Next, the ensembles. They work because different models miss different potholes. On clear data, the 640-plus-480 pair and the YOLOv8-plus-YOLO26 pair both land clearly above the baseline. The cheaper 480-plus-320 pair stays within noise. The price is time: the two models run one after the other, about as long as YOLO26-s on CPU.

### RQ3 — Does it hold in other domains?

**24 · Divider (~5s)** — RQ3: does it survive the real world — rain and a different dataset?

**25 · Stress tests (~20s)** — B1 to B3 add synthetic rain to the clear test images. An honest caveat: even our drizzle covers the frame in thick white streaks, so read B as a worst case, not as real weather.

**26 · Collapse (~15s)** — Across every model, accuracy collapses as soon as we leave clear, in-domain data. And the ranking from test set A does not hold elsewhere: models that win on A are not the ones that win on C or D.

**27 · Baseline numbers (~20s)** — Here is the baseline across every domain. Clear accuracy collapses under synthetic drizzle. But real rain is about as hard as normal weather on the new dataset, so the main drop is domain shift, not rain itself. Synthetic rain just destroys the image on top of that.

**28 · Domain detections (~20s)** — The top rows are the same scenes clear and with heavy synthetic rain: add rain and the detections drop to almost zero. On the new dataset it finds big close-up potholes but misses the rest.

**29 · Misses (~22s)** — Even on clear data we miss about half the potholes. A quarter are missed by all twelve models, and only a fifth are found by all. When every model misses the same pothole, a different model will not help.

**30 · Hard cases (~10s)** — These are the potholes everyone misses: faint, shadowed, or close to patched asphalt, hard even for a person to label.

**31 · Confidence trade-off (~15s)** — Accuracy also depends on the confidence threshold. Lowering it cuts the miss rate from 54 to 39 percent, but triples false alarms. For an inspection car whose reports a human checks, that is the right trade, but no threshold fixes domain shift.

### Conclusion

**32 · Divider (~5s)** — So, which model goes in the car?

**33 · One efficiency score (~28s)** — To rank everything at once, we combine accuracy, compute and CPU time into one efficiency-first score, with half the weight on accuracy. The two nano ensembles come out on top, then distillation, with YOLO26-s and the baseline tied behind them, and RT-DETR last because of its cost. The weights are our choice, so we read the score as a summary, not as the decision.

**34 · The candidates (~29s)** — These are our candidates on the same eight scenes: yellow is ground truth, red is prediction. The 640-plus-480 ensemble catches the most potholes, at about the CPU cost of YOLO26-s, while 480-plus-320 is the cheaper ensemble. At 480 the boxes barely change. At 320 the distant potholes vanish first, because they shrink to a few pixels. And every row still leaves yellow boxes unmatched — the miss problem we just saw.

**35 · Final model choice (~30s)** — We choose the winner of that score: the YOLO26-n ensemble of 640 and 480. It is clearly better than a single YOLO26-n, and at about the CPU time of YOLO26-s it also holds up best off-domain, on both the new dataset and real rain. It works because the two resolutions miss different potholes, and it needs no new training. With a tighter budget, a single YOLO26-n still runs in about twelve milliseconds.

**36 · Real-time demo (~10s, video)** — Here is our pick, the 640 plus 480 ensemble, on real dashcam video: a US highway, a Korean street by day, and a Korean road at night in the rain.

**37 · Takeaways (~27s)** — RQ1: the smallest model is enough, because data, not capacity, limits us. RQ2: cut the cost with resolution 480, and raise the accuracy for free with strong augmentation, or with an ensemble if you can spend the time. FP16 and distillation gain nothing here. RQ3: off-domain everything collapses, mostly from domain shift, so the fix is data, not a bigger model.

**38 · Next / closing (~29s)** — Our limits: synthetic rain is harsher than real rain, two seeds cannot resolve small differences, and we never tested on edge hardware. Next, we would train with real rain and more countries, measure INT8 latency on real hardware, and cut the miss rate with cleaner labels and recall-first thresholds. Every car could be a road sensor, if the detector is cheap enough. It is — making it reliable is the next problem. Thank you.

---

## 5-minute talk (3 slides)

**1 · Problem · interesting · hard (~1:40)** — We built a pothole detector light enough for a car. Potholes are found manually, so small ones are fixed late — but every car's camera could auto-report them, turning each car into a road sensor. It's hard: small distant targets, noisy labels, little data, and rain breaks it. The core question is efficiency.

**2 · Approach & result (~1:50)** — We mapped the accuracy–efficiency trade-off across 12 experiments. Headline: the smallest model is enough — our 2.5M yolo26n ties models 4–18× bigger, because data, not capacity, is the bottleneck. Resolution 480, FP16 and distillation save compute for free. And we anchored it: untrained and prior score zero, so accuracy comes from training and data.

**3 · How well & limits (~1:30)** — A 12-ms detector matches models far bigger — cheap enough for a car. The grid shows it across domains: clear scenes work, add rain and detections vanish. Honestly it misses ~half the potholes, and rain or a new domain collapses it 0.53 → 0.17. We can trade misses for false alarms with the threshold, but that can't cross domains. It's a data problem — cheap enough, not yet reliable enough. Thank you.

*Running total ≈ 5:00.*
