# Stage 1 diagnostics

Generated: `2026-12-11T13:43:26+00:00`

This report is generated automatically. It exists so training decisions do not depend on manual image review.

## 1. Dataset

- Images: **5852** (train 4097, val 921, test 834)
- Split integrity: **PASS**
- Cross-split near-duplicate pairs: **0**
- Malformed lines: 0; invalid boxes: 0
- Raw -> built reconciliation: **PASS** (16503/16503 boxes)

### Native class composition of the training split

| Native class | Boxes | Images |
|---|---|---|
| longitudinal | 3312 | 2108 |
| lateral | 2204 | 1313 |
| alligator | 2310 | 1375 |
| pothole | 3714 | 1744 |
| others | 28 | 25 |

### Recoverable images

**1219** annotation-complete images are excluded only because the two-class target cannot express their `others` boxes. They become valid training data in a five-class variant.

## 2. Current model error analysis (validation split)

- Model: `best.pt`
- Images evaluated: 921
- Ground-truth instances: 2626
- Predictions at conf >= 0.001: 104979

| Outcome | Count |
|---|---|
| tp | 2184 |
| localization | 25701 |
| class_confusion | 617 |
| duplicate | 2174 |
| background | 74303 |
| fn | 442 |

| Class | TP | Localization | Class confusion | Duplicate | Background | FN |
|---|---|---|---|---|---|---|
| crack | 1556 | 22422 | 375 | 1729 | 50161 | 237 |
| pothole | 628 | 3279 | 242 | 445 | 24142 | 205 |

Read the outcome table as *all predictions at a 0.001 confidence floor*, not at an application threshold. At that floor the model emits roughly 114 boxes per image, so most of them are near-misses by construction. `localization` therefore dominates and must be compared with the confidence breakdown, not read as a defect rate.

Above an application-style threshold (confidence ≥ 0.25) the picture is cleaner: 993 predictions, 516 correct (precision ≈ 0.52), 279 localization, 13 class confusion, 10 duplicate, 175 background. Localisation still outweighs class confusion by a wide margin, which is the signal that drives the A1–A3 screen.

Best F1 on validation: **0.355** at confidence **0.12** (P=0.362, R=0.348).

Proposal recall at IoU 0.5 (any class, up to 300 detections per image): **2283/2626 = 86.9%**. The model usually finds the damage; ranking and localisation are what cost AP.

## 3. Taxonomy hypothesis test

| Mapping | Native classes | Target | Reason |
|---|---|---|---|
| Crack | longitudinal, lateral, alligator | crack | Three crack morphologies merged at inference |
| Pothole | pothole | pothole | Unchanged |
| Auxiliary | others | dropped | Trained but never emitted |

Predictions that hit a real object but named the wrong class: **617** (2.2% of matched predictions).

This share is small, so class confusion is **not** the main error source. The taxonomy experiment stays justified as a controlled test, but localisation and ranking should get the budget first.

## 4. Decisions this report supports

1. The dataset is internally consistent and leakage-controlled, so training experiments can proceed without manual label review.
2. The two-class target merges three crack morphologies. Whether that hurts is a controlled experiment (`T1` in `docs/EXPERIMENTS.md`), not an assumption.
3. Recoverable images must be tested as a **separate** change from taxonomy, so the two effects are not confounded.
4. Selection uses validation only; the held-out test split stays sealed until the final model is frozen.
5. Above confidence 0.25, localisation errors outnumber class-confusion errors by more than 5x. Resolution and box-regression capacity are the first levers, ahead of taxonomy and augmentation tweaks.

