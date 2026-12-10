# ChatGPT prompts — architecture diagrams (knowledge distillation & ensemble)

Paste each prompt into ChatGPT (GPT-4o / image generation or a diagram tool).
**Attach the two real images named in each prompt** so they appear at the INPUT and OUTPUT nodes.

**Ready-made attachment pair (already generated — use these):**
- **Input:** `slides/diagram_assets/input.jpg` — a real RDD2022 dashcam frame (water-filled pothole + truck)
- **Output:** `slides/diagram_assets/output.jpg` — the same frame with the trained yolo26n's
  real predicted box ("pothole 0.80")
- Alternate cleaner-road pair if you prefer: `input_alt.jpg` / `output_alt.jpg` (box "pothole 0.81")

These were produced by running the actual `outputs/runs/yolo26n_rdd_640_s42/weights/best.pt`
on a real test frame, so the output box is a genuine model prediction, not a mock-up.

Shared color legend both diagrams must use:
- 🟦 **Blue** = "Pretraining (COCO)" — weights initialised by transfer learning
- 🟩 **Green** = "Active / trainable" — weights updated by back-propagation
- 🟥 **Red + 🔒 lock** = "Frozen" — forward pass only, no gradient update
- 🟨 **Yellow** = loss / supervision signal
- 🖼️ photo = real dataset image (the attached files)

---

## PROMPT 1 — Knowledge distillation (training time)

> Create a clean, professional **left-to-right technical schematic** of a **knowledge-distillation training setup** for a one-class pothole object detector. Vector/flat style, white background, rounded blocks, clear arrows, a legend box in a corner. Use this exact colour code: **blue = "Pretraining (COCO)" initialisation, green = "Active / trainable", red with a padlock = "Frozen (no gradient)", yellow = loss signal.** Label every block.
>
> **Attached images:** I am attaching two photos. Use **image 1** (a raw dashcam road photo) as the shared **INPUT** on the far left. Use **image 2** (the same road with coloured pothole bounding boxes) as the **OUTPUT** on the far right. If you cannot embed the photos, draw labelled placeholder frames that say "INPUT: real RDD2022 road frame" and "OUTPUT: predicted pothole boxes".
>
> **Layout — two parallel networks sharing one input:**
>
> **Top row = TEACHER (yolo26s, 9.9M params) — draw its whole body with a red tint and a 🔒 padlock, labelled "FROZEN during distillation (forward pass only)".** Pipeline: Input image → **Backbone (CNN feature extractor)** → **PAN neck (multi-scale feature fusion)** → three neck feature maps **P3 (80×80, small), P4 (40×40, medium), P5 (20×20, large)** → NMS-free detection head. Add a small blue badge on the backbone reading "init: COCO-pretrained, then fine-tuned on RDD2022".
>
> **Bottom row = STUDENT (yolo26n, 2.5M params) — draw its whole body with a green tint, labelled "ACTIVE / trainable (weights updated)".** Same pipeline: Input image → Backbone → PAN neck → feature maps **P3 / P4 / P5** → NMS-free head → predicted pothole boxes (→ OUTPUT image). Add a small blue badge on the student backbone reading "init: COCO-pretrained (transfer learning — the single biggest accuracy factor)".
>
> **Distillation connections (the key part):**
> 1. Draw **yellow dashed arrows** from the TEACHER's P3/P4/P5 feature maps DOWN to a yellow box labelled **"Distillation loss — feature mimicry (student copies teacher neck features, spatially weighted toward where the teacher sees objects), weight dis = 6.0"**. A matching yellow arrow comes from the STUDENT's P3/P4/P5 maps into the same box.
> 2. Draw a second yellow box labelled **"Detection loss (vs ground-truth pothole boxes)"** fed by the student's head and by a small "Ground-truth labels" chip.
> 3. Both yellow boxes merge into **"Total loss = detection loss + 6.0 × distillation loss"**.
> 4. Draw a bold **green back-propagation arrow** from Total loss going **only into the STUDENT** (gradients update the student). Explicitly show **NO gradient arrow into the teacher** (reinforce the padlock).
>
> **Footnote block:** "Both networks start from COCO pretraining (blue). The teacher is frozen; only the student learns. After training the teacher is discarded and only the 2.5M student is deployed." Keep text concise and the diagram uncluttered.

---

## PROMPT 2 — Two-model ensemble (inference time)

> Create a clean, professional **left-to-right technical schematic** of a **two-model inference-time ensemble** for a one-class pothole detector. Vector/flat style, white background, rounded blocks, clear arrows, a legend box in a corner. Use the colour code: **blue = "Pretraining (COCO)" initialisation, red with a padlock = "Frozen — inference only, no training", yellow = fusion/scoring step.** There is **no green/trainable block in this diagram — nothing is being trained** (state this in the legend). Label every block.
>
> **Attached images:** I am attaching two photos. Use **image 1** (a raw dashcam road photo) as the single **INPUT** on the far left. Use **image 2** (the same road with coloured pothole bounding boxes) as the final **OUTPUT** on the far right. If you cannot embed the photos, draw labelled placeholder frames reading "INPUT: real RDD2022 road frame" and "OUTPUT: fused pothole boxes".
>
> **Layout — one input splitting into two parallel detectors, then merging:**
>
> From the INPUT image draw two arrows into two **resize** chips: **"resize → 640×640"** (top) and **"resize → 480×480"** (bottom).
>
> **Top branch = Model A: yolo26n @ 640 (2.5M params)** — red tint + 🔒 padlock, label "FROZEN (inference only)". Internals: Backbone → PAN neck → P3/P4/P5 → NMS-free head → **Detections A (pothole boxes + confidences)**. Small blue badge: "init COCO-pretrained → fine-tuned on RDD2022".
>
> **Bottom branch = Model B: yolo26n @ 480 (2.5M params)** — red tint + 🔒 padlock, label "FROZEN (inference only)". Same internals → **Detections B (pothole boxes + confidences)**. Same blue badge.
>
> **Fusion module (centre-right):** both detection sets flow into a yellow box labelled **"Weighted Boxes Fusion (avg rule)"** with these sub-bullets: "• cluster boxes across both models by IoU ≥ threshold • fused box = confidence-weighted mean of its cluster • fused score = mean confidence (avg rule) • keep top max_det boxes". Output arrow → the OUTPUT image with fused pothole boxes.
>
> **Cost callout chip** near the fusion: **"Cost ≈ 2× a single model (both run every frame): 9.1 GFLOPs, 20 ms CPU for 640+480"**.
>
> **Footnote block:** "Both detectors were COCO-pretrained then fine-tuned on RDD2022 (blue); at inference both are frozen and run in parallel — the ensemble only fuses their outputs, it trains nothing. Accuracy: mAP50 0.609 (640+480) vs 0.551 for one model, for ~2× compute." Keep it uncluttered.
