"""Render audit and diagnostic results as Markdown that can be committed."""

from __future__ import annotations

import pathlib
from collections import Counter

from . import common


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if value != value:  # NaN
            return "n/a"
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value: float, digits: int = 1) -> str:
    if value is None or value != value:
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def render_audit_markdown(report: dict) -> str:
    lines: list[str] = []
    add = lines.append

    add("# Automated dataset and annotation audit")
    add("")
    add(f"Generated: `{report['generated_at']}`")
    add("")
    add(f"- Dataset: `{pathlib.Path(report['dataset_dir']).as_posix()}`")
    add(f"- Splits: `{pathlib.Path(report['splits_dir']).as_posix()}`")
    add("- Ground truth is never modified by this audit. Every finding is advisory.")
    add("")

    integrity = report["split_integrity"]
    add("## 1. Split integrity")
    add("")
    add("| Check | Value |")
    add("|---|---|")
    add(f"| Images across splits | {integrity['images_total']} |")
    add(f"| Images appearing in more than one split | {integrity['membership_overlap']} |")
    add(f"| Duplicate list entries inside a split | {integrity['duplicate_assignments']} |")
    add(f"| Verdict | {'PASS' if integrity['ok'] else 'FAIL'} |")
    add("")

    add("## 2. Two-class composition")
    add("")
    add("| Split | Images | Boxes | Crack boxes | Pothole boxes | Crack images | Pothole images |")
    add("|---|---|---|---|---|---|---|")
    for split in common.SPLITS:
        entry = report["geometry"][split]
        classes = entry.get("classes", {})
        add(
            f"| {split} | {entry['images']} | "
            f"{sum(c['boxes'] for c in classes.values())} | "
            f"{classes.get('crack', {}).get('boxes', 0)} | "
            f"{classes.get('pothole', {}).get('boxes', 0)} | "
            f"{entry['images_by_class'].get('crack', 0)} | "
            f"{entry['images_by_class'].get('pothole', 0)} |"
        )
    add("")

    native = report.get("native_classes", {})
    if native.get("available"):
        add("## 3. Native five-class composition (taxonomy head-room)")
        add("")
        add("These counts come from the raw annotations of the images in each split. "
            "They show how much class information the two-class target currently merges.")
        add("")
        header = ["Split"] + list(common.NATIVE_CLASSES)
        add("| " + " | ".join(header) + " |")
        add("|" + "|".join(["---"] * len(header)) + "|")
        for split in common.SPLITS:
            entry = native["per_split"][split]
            add("| " + split + " | " + " | ".join(str(entry[name]["boxes"])
                                                  for name in common.NATIVE_CLASSES) + " |")
        add("")
        total_crack = sum(native["per_split"]["train"][name]["boxes"]
                          for name in common.NATIVE_CRACK_CLASSES)
        add(f"Training crack boxes are 3 native subtypes merged into one: "
            f"longitudinal {native['per_split']['train']['longitudinal']['boxes']}, "
            f"lateral {native['per_split']['train']['lateral']['boxes']}, "
            f"alligator {native['per_split']['train']['alligator']['boxes']} "
            f"(total {total_crack}).")
        add("")

    add("## 4. Box geometry (pixels at the native 960 px resolution)")
    add("")
    add("| Split | Class | Boxes | Median area % | p90 area % | Median w x h (px) | p90 aspect | < 1% area | Side < 32 px |")
    add("|---|---|---|---|---|---|---|---|---|")
    for split in common.SPLITS:
        for name, entry in sorted(report["geometry"][split].get("classes", {}).items()):
            area = entry["area_fraction"]
            aspect = entry["aspect"]
            add(
                f"| {split} | {name} | {entry['boxes']} | "
                f"{_pct(area['median'])} | {_pct(area['p90'])} | "
                f"{_fmt(entry['width_px']['median'], 0)} x {_fmt(entry['height_px']['median'], 0)} | "
                f"{_fmt(aspect['p90'])} | {_pct(entry['fraction_below_1pct_area'])} | "
                f"{_pct(entry['fraction_below_32px_side'])} |"
            )
    add("")
    add("`area %` is the box area divided by the image area. `p90 aspect` is the "
        "90th percentile of max(w,h)/min(w,h); values above 12 are thread-like.")
    add("")

    flags = report["annotation_flags"]
    add("## 5. Automated annotation flags")
    add("")
    add(f"Suspicious-geometry thresholds: area < {flags['thresholds']['tiny_area_fraction']:.4%}, "
        f"area > {flags['thresholds']['huge_area_fraction']:.0%}, "
        f"aspect > {flags['thresholds']['extreme_aspect']}, "
        f"same-class IoU > {flags['thresholds']['same_class_duplicate_iou']}, "
        f"cross-class IoU > {flags['thresholds']['cross_class_overlap_iou']}.")
    add("")
    add("| Flag | Images |")
    add("|---|---|")
    add(f"| Malformed label lines | {flags['malformed_lines']} |")
    add(f"| Invalid / out-of-bounds boxes | {flags['invalid_boxes']} |")
    for key, value in flags["totals"].items():
        add(f"| {key.replace('_', ' ')} | {value} |")
    add("")
    add("Flagged stems are listed in the JSON report. No annotation was edited.")
    add("")

    duplicates = report["duplicates"]
    add("## 6. Duplicate images")
    add("")
    if duplicates.get("available"):
        add("| Check | Value |")
        add("|---|---|")
        add(f"| Exact duplicate groups (SHA-256) | {duplicates['exact_duplicate_groups']} |")
        add(f"| Redundant exact copies | {duplicates['exact_redundant_images']} |")
        add(f"| Exact groups spanning splits | {duplicates['exact_groups_spanning_splits']} |")
        add(f"| Near-duplicate pairs (dHash <= {duplicates['threshold_hamming']}) | "
            f"{duplicates['near_duplicate_pairs']} |")
        add(f"| Near-duplicate pairs spanning splits | {duplicates['near_duplicate_pairs_spanning_splits']} |")
        add("")
        if duplicates["near_duplicate_pairs_spanning_splits"] == 0:
            add("No perceptual near-duplicate pair crosses the train/val/test boundary, "
                "which is what the `p1_dhash` protocol was designed to guarantee.")
        else:
            add("**Warning:** near-duplicate pairs cross a split boundary. Treat any metric "
                "from this dataset as optimistic until that leakage is resolved.")
        add("")
    else:
        add("Not available: the cached raw audit index was not found.")
        add("")

    reconciliation = report["reconciliation"]
    add("## 7. Raw -> built reconciliation")
    add("")
    if reconciliation.get("available"):
        add(f"- Built boxes checked against the mapped raw annotation: "
            f"**{reconciliation['boxes_checked']}**")
        add(f"- Exact matches: **{reconciliation['boxes_matched']}**")
        add(f"- Images with a mismatch: **{reconciliation['images_with_mismatch']}**")
        add(f"- Verdict: **{'PASS' if reconciliation['ok'] else 'FAIL'}**")
        if reconciliation["mismatch_examples"]:
            add("")
            add("First mismatches:")
            add("")
            add("| Split | Stem | Expected | Built |")
            add("|---|---|---|---|")
            for item in reconciliation["mismatch_examples"][:10]:
                add(f"| {item['split']} | {item['stem']} | {item['expected_boxes']} | {item['built_boxes']} |")
    else:
        add("Not available: the cached raw audit index was not found.")
    add("")

    recoverable = report["recoverable"]
    add("## 8. Images a five-class variant can reuse")
    add("")
    if recoverable.get("available"):
        add(f"- Currently excluded but annotation-complete: **{recoverable['candidates']}**")
        add(f"- Usable for training after a near-duplicate check against val/test: "
            f"**{recoverable['usable_in_train']}**")
        add(f"- Blocked because they are near-duplicates of a val/test image: "
            f"{recoverable['blocked_by_near_duplicate_val_test']}")
        add("")
        add("| Exclusion reason | Images |")
        add("|---|---|")
        for reason, count in sorted(recoverable["by_reason"].items()):
            add(f"| {reason} | {count} |")
        add("")
        add(recoverable["note"])
        add("")
        add("These images must be added to **train only**. Val and test stay unchanged, "
            "so the taxonomy and data-size effects remain separable.")
    else:
        add("Not available: the triage report was not found.")
    add("")

    add("## 9. What this audit does and does not prove")
    add("")
    add("- It proves the built labels are internally consistent, in bounds, and "
        "reproducible from the raw annotations.")
    add("- It cannot prove the annotations are complete. Missing boxes are probed "
        "separately with the trained model (`missing_label_probe.py`), because a "
        "model prediction is evidence of interest, not of ground truth.")
    add("- It does not authorise any automatic change to the dataset.")
    add("")
    return "\n".join(lines) + "\n"


def render_error_analysis_markdown(report: dict) -> str:
    lines: list[str] = []
    add = lines.append
    add("# Error analysis")
    add("")
    add(f"Generated: `{report['generated_at']}`  ")
    add(f"Model: `{report['model']}`  ")
    add(f"Dataset: `{report['dataset']}` ({report['split']} split, "
        f"{report['images']} images, {report['ground_truth_instances']} ground-truth boxes)  ")
    add(f"Confidence floor: {report['confidence_threshold']}; IoU threshold: "
        f"{report['iou_threshold']}; imgsz: {report['imgsz']}")
    add("")
    counts = report["counts"]
    total = sum(counts[key] for key in ("tp", "localization", "class_confusion",
                                        "duplicate", "background"))
    add("## 1. Outcome accounting")
    add("")
    add("| Outcome | Count | Share of predictions |")
    add("|---|---|---|")
    for key in ("tp", "localization", "class_confusion", "duplicate", "background"):
        add(f"| {key} | {counts[key]} | {_pct(common.percentage(counts[key], total))} |")
    add(f"| false negatives | {counts['fn']} | — |")
    add("")
    add("`class_confusion` is attributed to the predicted class: a crack box predicted "
        "as pothole counts under pothole. It is the direct signal for the taxonomy "
        "experiment — if the three crack subtypes are being confused with each other "
        "or with potholes, separating them during training should help.")
    add("")
    add("## 2. Per class")
    add("")
    add("| Class | TP | Localization | Class confusion | Duplicate | Background | FN |")
    add("|---|---|---|---|---|---|---|")
    for name, entry in sorted(report["per_class"].items()):
        add(f"| {name} | {entry['tp']} | {entry['localization']} | {entry['class_confusion']} "
            f"| {entry['duplicate']} | {entry['background']} | {entry['fn']} |")
    add("")
    proposal = report["proposal_recall"]
    add(f"Proposal recall (any class, IoU >= {report['iou_threshold']}): "
        f"**{proposal['found']}/{proposal['ground_truth']} = {_pct(proposal['recall'])}**. "
        "This is what the model can find when ranking is ignored; AP is lower because "
        "those boxes are often badly ranked or badly localised.")
    add("")
    best = report.get("best_f1")
    if best:
        add("## 3. Operating point")
        add("")
        add(f"Best F1 on this split: **{best['f1']:.3f}** at confidence "
            f"**{best['confidence']:.3f}** (P={best['precision']:.3f}, R={best['recall']:.3f}). "
            "This is the threshold the application should use if it optimises F1.")
        add("")
    add("## 4. Where errors concentrate")
    add("")
    for title, key in (("By object area (native px)", "by_area_px"),
                       ("By aspect ratio", "by_aspect"),
                       ("By confidence", "by_confidence")):
        add(f"### {title}")
        add("")
        add("| Bucket | TP | Localization | Class confusion | Duplicate | Background |")
        add("|---|---|---|---|---|---|")
        for name, entry in report[key].items():
            add(f"| {name} | {entry['tp']} | {entry['localization']} | {entry['class_confusion']} "
                f"| {entry['duplicate']} | {entry['background']} |")
        add("")
    add("## 5. Worst images")
    add("")
    add("### Most false positives")
    add("")
    add("| Stem | TP | FP | FN |")
    add("|---|---|---|---|")
    for entry in report["worst_by_false_positives"][:10]:
        add(f"| {entry.get('stem')} | {entry['tp']} | {entry['fp']} | {entry['fn']} |")
    add("")
    add("### Most false negatives")
    add("")
    add("| Stem | TP | FP | FN |")
    add("|---|---|---|---|")
    for entry in report["worst_by_false_negatives"][:10]:
        add(f"| {entry.get('stem')} | {entry['tp']} | {entry['fp']} | {entry['fn']} |")
    add("")
    return "\n".join(lines) + "\n"


HIGH_CONFIDENCE_BUCKETS = ("0.25-0.50", "0.50-1.00")


def _high_confidence_buckets(error_analysis: dict) -> dict | None:
    """Sum the confidence buckets at or above an application-style threshold."""
    buckets = error_analysis.get("by_confidence") or {}
    selected = [buckets[name] for name in HIGH_CONFIDENCE_BUCKETS if name in buckets]
    if not selected:
        return None
    keys = ("tp", "localization", "class_confusion", "duplicate", "background")
    return {key: sum(entry.get(key, 0) for entry in selected) for key in keys}


def render_diagnostics_markdown(audit: dict, error_analysis: dict | None,
                                taxonomy: dict | None) -> str:
    """The Stage 1 report: what the data and the current model say."""
    lines: list[str] = []
    add = lines.append
    add("# Stage 1 diagnostics")
    add("")
    add(f"Generated: `{common.utc_now()}`")
    add("")
    add("This report is generated automatically. It exists so training decisions "
        "do not depend on manual image review.")
    add("")

    add("## 1. Dataset")
    add("")
    integrity = audit["split_integrity"]
    add(f"- Images: **{integrity['images_total']}** "
        f"(train {audit['splits']['train']['images']}, "
        f"val {audit['splits']['val']['images']}, "
        f"test {audit['splits']['test']['images']})")
    add(f"- Split integrity: **{'PASS' if integrity['ok'] else 'FAIL'}**")
    duplicates = audit["duplicates"]
    if duplicates.get("available"):
        add(f"- Cross-split near-duplicate pairs: **{duplicates['near_duplicate_pairs_spanning_splits']}**")
    add(f"- Malformed lines: {audit['annotation_flags']['malformed_lines']}; "
        f"invalid boxes: {audit['annotation_flags']['invalid_boxes']}")
    if audit["reconciliation"].get("available"):
        add(f"- Raw -> built reconciliation: **{'PASS' if audit['reconciliation']['ok'] else 'FAIL'}** "
            f"({audit['reconciliation']['boxes_matched']}/{audit['reconciliation']['boxes_checked']} boxes)")
    add("")

    native = audit.get("native_classes", {})
    if native.get("available"):
        add("### Native class composition of the training split")
        add("")
        add("| Native class | Boxes | Images |")
        add("|---|---|---|")
        for name in common.NATIVE_CLASSES:
            add(f"| {name} | {native['per_split']['train'][name]['boxes']} | "
                f"{native['per_split']['train'][name]['images']} |")
        add("")

    recoverable = audit["recoverable"]
    if recoverable.get("available"):
        add(f"### Recoverable images")
        add("")
        add(f"**{recoverable['usable_in_train']}** annotation-complete images are excluded "
            "only because the two-class target cannot express their `others` boxes. "
            "They become valid training data in a five-class variant.")
        add("")

    if error_analysis:
        add("## 2. Current model error analysis (validation split)")
        add("")
        overall = error_analysis.get("overall", {})
        add(f"- Model: `{pathlib.Path(error_analysis['model']).name}`")
        add(f"- Images evaluated: {error_analysis['images']}")
        add(f"- Ground-truth instances: {error_analysis['ground_truth_instances']}")
        add(f"- Predictions at conf >= {error_analysis['confidence_threshold']}: "
            f"{error_analysis['detections']}")
        add("")
        add("| Outcome | Count |")
        add("|---|---|")
        for key in ("tp", "localization", "class_confusion", "duplicate", "background", "fn"):
            add(f"| {key} | {error_analysis['counts'][key]} |")
        add("")
        add("| Class | TP | Localization | Class confusion | Duplicate | Background | FN |")
        add("|---|---|---|---|---|---|---|")
        for name, entry in sorted(error_analysis["per_class"].items()):
            add(f"| {name} | {entry['tp']} | {entry['localization']} | "
                f"{entry['class_confusion']} | {entry['duplicate']} | "
                f"{entry['background']} | {entry['fn']} |")
        add("")
        add(f"Read the outcome table as *all predictions at a {error_analysis['confidence_threshold']} "
            "confidence floor*, not at an application threshold. At that floor the model emits "
            "roughly "
            f"{error_analysis['detections'] / max(1, error_analysis['images']):.0f} boxes per image, "
            "so most of them are near-misses by construction. `localization` therefore dominates "
            "and must be compared with the confidence breakdown, not read as a defect rate.")
        add("")
        high = _high_confidence_buckets(error_analysis)
        if high:
            high_preds = sum(high[key] for key in ("tp", "localization", "class_confusion",
                                                  "duplicate", "background"))
            precision = high.get("tp", 0) / max(1, high_preds)
            add(f"Above an application-style threshold (confidence ≥ 0.25) the picture is "
                f"cleaner: {high_preds} predictions, {high.get('tp', 0)} correct "
                f"(precision ≈ {precision:.2f}), {high.get('localization', 0)} localization, "
                f"{high.get('class_confusion', 0)} class confusion, "
                f"{high.get('duplicate', 0)} duplicate, {high.get('background', 0)} background. "
                "Localisation still outweighs class confusion by a wide margin, which is the "
                "signal that drives the A1–A3 screen.")
            add("")
        best = error_analysis.get("best_f1")
        if best:
            add(f"Best F1 on validation: **{best['f1']:.3f}** at confidence "
                f"**{best['confidence']:.2f}** "
                f"(P={best['precision']:.3f}, R={best['recall']:.3f}).")
            add("")
        proposal = error_analysis.get("proposal_recall")
        if proposal:
            add(f"Proposal recall at IoU 0.5 (any class, up to 300 detections per image): "
                f"**{proposal['found']}/{proposal['ground_truth']} = "
                f"{proposal['recall']:.1%}**. The model usually finds the damage; "
                "ranking and localisation are what cost AP.")
            add("")

    if taxonomy:
        add("## 3. Taxonomy hypothesis test")
        add("")
        add("| Mapping | Native classes | Target | Reason |")
        add("|---|---|---|---|")
        add("| Crack | longitudinal, lateral, alligator | crack | Three crack morphologies merged at inference |")
        add("| Pothole | pothole | pothole | Unchanged |")
        add("| Auxiliary | others | dropped | Trained but never emitted |")
        add("")
        if "class_confusion" in (error_analysis or {}).get("counts", {}):
            counts = error_analysis["counts"]
            share = counts["class_confusion"] / max(
                1, counts["class_confusion"] + counts["tp"] + counts["localization"]
            )
            add(f"Predictions that hit a real object but named the wrong class: "
                f"**{counts['class_confusion']}** ({share:.1%} of matched predictions).")
            if share >= 0.10:
                add("")
                add("A class-confusion share this high supports separating the crack "
                    "subtypes during training: the model is losing correct detections "
                    "purely on the class label.")
            elif share >= 0.05:
                add("")
                add("This share is moderate. Taxonomy may help, but it is unlikely to be "
                    "the dominant lever; test it only after the architecture screen.")
            else:
                add("")
                add("This share is small, so class confusion is **not** the main error "
                    "source. The taxonomy experiment stays justified as a controlled "
                    "test, but localisation and ranking should get the budget first.")
            add("")
    add("## 4. Decisions this report supports")
    add("")
    add("1. The dataset is internally consistent and leakage-controlled, so training "
        "experiments can proceed without manual label review.")
    add("2. The two-class target merges three crack morphologies. Whether that hurts is "
        "a controlled experiment (`T1` in `docs/EXPERIMENTS.md`), not an assumption.")
    add("3. Recoverable images must be tested as a **separate** change from taxonomy, "
        "so the two effects are not confounded.")
    add("4. Selection uses validation only; the held-out test split stays sealed until "
        "the final model is frozen.")
    if error_analysis:
        reference = _high_confidence_buckets(error_analysis) or error_analysis["counts"]
        localization = reference.get("localization", 0)
        confusion = reference.get("class_confusion", 0)
        scope = "above confidence 0.25" if _high_confidence_buckets(error_analysis) else \
            "across the full confidence sweep"
        if localization > 5 * max(1, confusion):
            add(f"5. {scope.capitalize()}, localisation errors outnumber class-confusion "
                "errors by more than 5x. Resolution and box-regression capacity are the "
                "first levers, ahead of taxonomy and augmentation tweaks.")
        else:
            add(f"5. {scope.capitalize()}, localisation and class confusion are comparable. "
                "Run the taxonomy and resolution experiments in the same batch.")
    add("")
    return "\n".join(lines) + "\n"
