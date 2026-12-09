# Presentation scripts — Lightweight Pothole Detection

Two decks, both built around the professor's five questions
(*What problem? · Why interesting? · Why hard? · Key to your approach? · How well did it work?*).
The same narration is also embedded in each slide's **speaker notes**.

- `15min_pothole_presentation.pptx` — 10 slides, ~15-minute talk
- `5min_pothole_presentation.pptx` — 3 slides, ~5-minute talk

Delivery tips: speak ~130 words/min, pause on each figure, and read the one **bold amber line** on each
slide as your "take-home" sentence. Times below leave a buffer for questions.

---

## 15-minute talk (10 slides)

### Slide 1 — Title · ~0:30
> Hi, we're Jung Young-chan and Jo Sumin. Our project asks a very practical question: how small and cheap
> can a pothole detector be, and still be useful enough to put on a car. I'll walk through the problem,
> why it's hard, our approach, and how well it worked — and honestly where it didn't.

### Slide 2 — What problem / why it matters · ~1:20
> Potholes today are found manually — by inspections or citizen reports — so small and outlying ones are
> fixed late. Cars already drive everywhere with cameras, so in principle every car could detect and
> auto-report potholes for free. The catch: the car's computer is busy driving, so the detector only gets
> the leftovers — it must be tiny and fast. That reframes the whole project: it's an **efficiency** question,
> not an accuracy race.

### Slide 3 — Why it's hard · ~1:20
> Five things fight us. Potholes are small and distant, so they blur at low resolution. The labels
> themselves are fuzzy — even people disagree on the box. The model breaks under rain and in new domains.
> We only have about 3,000 training images, so it overfits by ~40 epochs — bigger models don't help. And it
> has to run cheaply alongside the driving system. Notice three of these are **data or robustness** problems,
> not model-size problems — that theme comes back.

### Slide 4 — Key to our approach · ~1:40
> Our key move was to stop chasing one number and instead map the accuracy–efficiency trade-off. We take
> YOLO26-n as the baseline, then pull one efficiency lever at a time — model size, input resolution,
> cropping, a small-object layer, FP16, and knowledge distillation. Crucially we anchor everything with
> lower-bound baselines, so a gain actually means something, and we report accuracy against **measured
> latency**, not just FLOPs. On the right is the detector itself: a backbone, a PAN neck, and three NMS-free
> heads for one class — pothole.

### Slide 5 — What is accuracy made of? (lower bounds) · ~1:40
> Before comparing models, we asked what the 0.55 mAP is actually *made of*. A location prior — always
> guessing a box in the usual spot — scores basically zero. The untrained network scores zero. From scratch
> gets 0.469, pretrained 0.551, and an eighteen-times-bigger model only 0.572. So at the same compute,
> accuracy comes from **training, pretrained features and data — not model size**. Transfer learning alone is
> +0.082 mAP50, the single biggest factor we measured. This reframes every result that follows.

### Slide 6 — How well: RQ1 · ~1:40
> Here's the main efficiency result. The Pareto plot shows accuracy against three cost axes. Our
> 2.5-million-parameter yolo26n ties a four-times-bigger yolo26s — the difference is not statistically
> significant. So **the smallest model is enough**. Why? Data is the bottleneck: validation loss plateaus
> around 40 epochs, so extra capacity just overfits. One subtlety: GFLOPs don't equal latency at batch 1,
> so we always report measured device time.

### Slide 7 — How well: RQ2 · ~1:40
> Now, which way to save compute? Dropping resolution to 480 is almost free — about half the FLOPs, no real
> accuracy loss. But going to 320, or cropping the image, hurts — and the size chart on the left shows why:
> you lose the small, distant potholes first. A small-object layer or a bigger input costs more for little
> gain. The one genuinely free win is **knowledge distillation**: zero extra inference cost, and the small
> student matches its four-times-bigger teacher. But it only sharpens boxes — it does not fix the fact that
> we miss half the potholes.

### Slide 8 — How well: qualitative · ~1:10
> This is the same story, qualitatively. Yellow boxes are ground truth, red are predictions. Rows are the
> efficiency ladder; columns are eight road scenes. Two things to see: as resolution drops, the red boxes
> disappear first — that's the small-pothole loss again. And in every row there are yellow boxes with no red
> match. That's the miss problem we keep hitting, and it's the same across model sizes.

### Slide 9 — ...or where it did NOT work · ~1:30
> Now the honest part. First, we miss about half of all potholes — and 24% are missed by every one of our
> twelve models, which again points at the data, not the model. Second, robustness collapses: clear weather
> 0.53 drops to 0.17 under synthetic drizzle and 0.22 on another dataset — and our synthetic rain isn't even
> realistic. Third, study limits: only two seeds, a learning-rate bug in the RT-DETR reference, and no INT8
> or real on-vehicle timing yet. We'd rather state these plainly than oversell.

### Slide 10 — Takeaways · ~1:10
> To wrap up. RQ1: the smallest model wins — size isn't the lever. RQ2: save compute smartly — resolution
> 480 is free, distillation is a free accuracy bump, avoid 320 and cropping. RQ3: robustness to rain and new
> domains is the real open problem, and it's a data problem. Next we'd train with real rain and more data,
> measure edge latency, and attack the miss rate. The vision: **every car as a road sensor — if the detector
> is cheap enough. It can be; making it reliable is the next problem.** Thank you.

*Running total ≈ 13:30, leaving ~1.5 min for questions.*

---

## 5-minute talk (3 slides)

### Slide 1 — Problem · why interesting · why hard · ~1:40
> We built a pothole detector light enough to ride on a car. The problem: potholes are found manually today,
> so small ones are fixed late — but every car has a camera that could auto-report them. That's what makes
> it interesting: every car becomes a road sensor. It's hard because potholes are small and distant, labels
> are noisy, we have very little data, and rain breaks the model. The core question is efficiency: **how
> small and cheap can the detector be and still be useful?**

### Slide 2 — Approach & main result · ~1:50
> Our approach was to map the accuracy–efficiency trade-off instead of chasing one number. The headline:
> **the smallest model is already enough** — our 2.5-million-parameter yolo26n ties a four-times-bigger
> model, because data, not capacity, is the bottleneck. You can save compute for free by dropping to
> resolution 480, and knowledge distillation adds accuracy at zero inference cost. And we anchored it: an
> untrained model and a location prior both score zero, so the accuracy genuinely comes from training and
> data, not size.

### Slide 3 — How well it worked & the limits · ~1:30
> How well did it work? On the plus side, a tiny 2.5-million-parameter detector running in about 12
> milliseconds on CPU reaches the same accuracy as models four to eighteen times bigger — cheap enough for a
> car. The grid shows yellow ground truth versus red predictions across the model ladder. But honestly, it
> misses about half the potholes — 24% are missed by every model — and rain or a new domain collapses it
> from 0.53 to 0.17. That's a data problem. So: **cheap enough, not yet reliable enough — and that's the next
> problem.** Thank you.

*Running total ≈ 5:00.*
