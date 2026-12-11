# Automated dataset and annotation audit

Generated: `2026-12-11T13:38:58+00:00`

- Dataset: `C:/MyProjects/roadwatch/datasets/rddc-id2024/yolo-rddc2024id`
- Splits: `C:/MyProjects/roadwatch/splits/rddc2024id/p1_dhash`
- Ground truth is never modified by this audit. Every finding is advisory.

## 1. Split integrity

| Check | Value |
|---|---|
| Images across splits | 5852 |
| Images appearing in more than one split | 0 |
| Duplicate list entries inside a split | 0 |
| Verdict | PASS |

## 2. Two-class composition

| Split | Images | Boxes | Crack boxes | Pothole boxes | Crack images | Pothole images |
|---|---|---|---|---|---|---|
| train | 4097 | 11540 | 7826 | 3714 | 3429 | 1744 |
| val | 921 | 2626 | 1793 | 833 | 771 | 392 |
| test | 834 | 2337 | 1577 | 760 | 698 | 355 |

## 3. Native five-class composition (taxonomy head-room)

These counts come from the raw annotations of the images in each split. They show how much class information the two-class target currently merges.

| Split | longitudinal | lateral | alligator | pothole | others |
|---|---|---|---|---|---|
| train | 3312 | 2204 | 2310 | 3714 | 28 |
| val | 718 | 555 | 520 | 833 | 4 |
| test | 637 | 417 | 523 | 760 | 4 |

Training crack boxes are 3 native subtypes merged into one: longitudinal 3312, lateral 2204, alligator 2310 (total 7826).

## 4. Box geometry (pixels at the native 960 px resolution)

| Split | Class | Boxes | Median area % | p90 area % | Median w x h (px) | p90 aspect | < 1% area | Side < 32 px |
|---|---|---|---|---|---|---|---|---|
| train | crack | 7826 | 3.7% | 21.8% | 218 x 148 | 7.066 | 21.7% | 10.1% |
| train | pothole | 3714 | 0.7% | 5.4% | 96 x 57 | 2.978 | 60.5% | 25.5% |
| val | crack | 1793 | 3.3% | 22.0% | 216 x 139 | 7.104 | 23.1% | 12.2% |
| val | pothole | 833 | 0.6% | 4.4% | 88 x 52 | 2.948 | 64.0% | 29.4% |
| test | crack | 1577 | 4.0% | 24.8% | 235 x 152 | 7.120 | 21.1% | 8.5% |
| test | pothole | 760 | 0.7% | 5.4% | 102 x 58 | 3.000 | 57.2% | 23.2% |

`area %` is the box area divided by the image area. `p90 aspect` is the 90th percentile of max(w,h)/min(w,h); values above 12 are thread-like.

## 5. Automated annotation flags

Suspicious-geometry thresholds: area < 0.0200%, area > 80%, aspect > 12.0, same-class IoU > 0.9, cross-class IoU > 0.7.

| Flag | Images |
|---|---|
| Malformed label lines | 0 |
| Invalid / out-of-bounds boxes | 0 |
| tiny area | 16 |
| huge area | 157 |
| extreme aspect | 290 |
| same class duplicate | 0 |
| cross class overlap | 15 |

Flagged stems are listed in the JSON report. No annotation was edited.

## 6. Duplicate images

| Check | Value |
|---|---|
| Exact duplicate groups (SHA-256) | 2 |
| Redundant exact copies | 2 |
| Exact groups spanning splits | 0 |
| Near-duplicate pairs (dHash <= 6) | 556 |
| Near-duplicate pairs spanning splits | 0 |

No perceptual near-duplicate pair crosses the train/val/test boundary, which is what the `p1_dhash` protocol was designed to guarantee.

## 7. Raw -> built reconciliation

- Built boxes checked against the mapped raw annotation: **16503**
- Exact matches: **16503**
- Images with a mismatch: **0**
- Verdict: **PASS**

## 8. Images a five-class variant can reuse

- Currently excluded but annotation-complete: **1249**
- Usable for training after a near-duplicate check against val/test: **1219**
- Blocked because they are near-duplicates of a val/test image: 30

| Exclusion reason | Images |
|---|---|
| exclude_excluded_box_disjoint | 489 |
| exclude_excluded_box_pending_review | 248 |
| exclude_excluded_class_only | 512 |

These images are excluded from the two-class dataset because they contain `others` boxes. In a five-class variant `others` is a real class, so they become valid training images and must be added to train only.

These images must be added to **train only**. Val and test stay unchanged, so the taxonomy and data-size effects remain separable.

## 9. What this audit does and does not prove

- It proves the built labels are internally consistent, in bounds, and reproducible from the raw annotations.
- It cannot prove the annotations are complete. Missing boxes are probed separately with the trained model (`missing_label_probe.py`), because a model prediction is evidence of interest, not of ground truth.
- It does not authorise any automatic change to the dataset.

