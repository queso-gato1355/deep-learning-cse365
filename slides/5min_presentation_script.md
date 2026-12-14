# 5-minute talk — Lightweight Pothole Detection (15 slides)

Deck: `5min_pothole_presentation.pptx` (15 slides); each slide's speaker notes hold its timing line and exactly this narration. Structure follows the professor's five questions: problem (1–2), why interesting (2), why hard (3), key to the approach (3–5), how well it worked (6–15).

Written to be spoken: short sentences, rounded numbers (exact values are on the slides). 518 words ≈ 3:54 at ~145 words per minute, including the 27.6-s demo video; target is under 4:00 to leave room for pauses. Timing lines show [duration · start → end].

**1 · Title** [~10s · 0:00 → 0:10] — Hi, we're Jung Young-chan and Jo Sumin. Our question is simple. How small can a pothole detector in a car get, and still be useful?  
*(15-min slide 1)*

**2 · Problem** [~22s · 0:10 → 0:33] — Potholes are found by inspections and complaints, so many get fixed late. But almost every car has a camera. If it could spot potholes, every car would be a free road sensor. The catch is that the car's computer is busy driving, so we only get leftover compute. That makes this an efficiency problem.  
*(15-min slide 2)*

**3 · Why hard, data and approach** [~31s · 0:33 → 1:04] — So why is it hard? Potholes are small and blurry, data is scarce, and models break in new places or in rain. We train on about three thousand dashcam images from six countries, mostly Japan and India, and a quarter of the potholes are tiny. We test on clear images, synthetic rain, and a second dataset with real rain. Our plan is to start small, change one thing at a time, and measure real CPU time.  
*(15-min slide 5)*

**4 · Architecture** [~13s · 1:04 → 1:17] — Our baseline is YOLO26-nano. It looks at the image once. The backbone pulls out features, the neck mixes three scales, and the heads predict boxes on three grids, from fine to coarse.  
*(15-min slide 7)*

**5 · Why YOLO** [~10s · 1:17 → 1:27] — Why YOLO? It's pretrained, so three thousand images are enough. And its most detailed grid, eighty by eighty cells, keeps even small potholes visible.  
*(15-min slide 8)*

**6 · RQ1 · Model family** [~19s · 1:27 → 1:46] — First question. How small can the model be? YOLO26-nano beats YOLOv8-nano at the same cost. The small version is four times bigger, but not really better. And RT-DETR is ten times slower. So the smallest model is enough. Our limit is data, not model size.  
*(15-min slide 14)*

**7 · RQ2 · All levers** [~11s · 1:46 → 1:57] — Second question. Which shortcut costs the least accuracy? Three things worked. Lower resolution, stronger augmentation, and ensembles. The rest, like distillation or half precision, didn't pay off.  
*(15-min slide 17)*

**8 · RQ2 · Resolution** [~11s · 1:57 → 2:08] — Going from 640 to 480 pixels cuts compute by almost half, and accuracy barely moves. But at 320, small potholes start to vanish, and accuracy drops clearly.  
*(15-min slide 18)*

**9 · RQ2 · Ensembles** [~15s · 2:08 → 2:24] — An ensemble runs two nano models on the same frame and averages their boxes. Using 640 and 480 together clearly beats a single model, because each one misses different potholes. It costs about twenty milliseconds on CPU.  
*(15-min slide 23)*

**10 · RQ3 · Other domains** [~14s · 2:24 → 2:38] — Third question. Does it hold up in the real world? Not really. On the other dataset, accuracy drops by half, even in normal weather. So the main problem is the new domain, not the rain.  
*(15-min slide 26)*

**11 · RQ3 · Missed by all** [~8s · 2:38 → 2:46] — And a quarter of the potholes are missed by every model. They're faint or shadowed, hard even for a person.  
*(15-min slide 30)*

**12 · Efficiency score** [~9s · 2:46 → 2:55] — To pick one model, we combine accuracy, compute and speed into one score. The two nano ensembles come out on top.  
*(15-min slide 33)*

**13 · Final choice** [~15s · 2:55 → 3:10] — So our pick is the 640 plus 480 ensemble. It scores best, runs at about fifty frames per second, and holds up best on new data. On a tighter budget, one nano model takes twelve milliseconds.  
*(15-min slide 35)*

**14 · Demo** [~28s · 3:10 → 3:38] (video 27.6 s; speak over the first ~8 s) — Here it is on real dashcam video. A US highway, a Korean street, and a rainy night in Korea.  
*(15-min slide 36)*

**15 · Closing** [~17s · 3:38 → 3:54] — To wrap up. Our synthetic rain is harsher than real rain, and we didn't test on car hardware. Next, we'd train with real rain and more countries. The detector is cheap enough. Now it needs to be reliable. Thank you.  
*(15-min slide 38)*

*Running total ≈ 3:54.*
