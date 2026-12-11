"""Command-line entry point for the experiment tooling.

Run from the repository root, for example::

    python -m tools.experiments.cli audit --sheets
    python -m tools.experiments.cli variant --recover
    python -m tools.experiments.cli error-analysis --model backend/models/best.pt
    python -m tools.experiments.cli taxonomy-eval --model experiments/runs/A2/weights/best.pt
    python -m tools.experiments.cli train --config experiments/configs/A2.yaml --resume
    python -m tools.experiments.cli diagnostics
    python -m tools.experiments.cli summary

Everything writes under ``reports/`` unless noted; that directory is ignored by
Git. Only ``experiments/records/*.json``, ``experiments/summary.csv``, and the
generated Markdown documents in ``docs/`` are committed.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

from . import (
    audit_dataset,
    common,
    error_analysis,
    missing_label_probe,
    reports,
    run_experiment,
    taxonomy_eval,
)


def _write_report(name: str, payload: dict) -> pathlib.Path:
    return common.write_json(common.REPORTS_DIR / name, common.round_floats(payload))


def cmd_audit(args) -> int:
    result = audit_dataset.run(
        dataset_dir=pathlib.Path(args.dataset),
        splits_dir=pathlib.Path(args.splits),
        raw_audit_path=pathlib.Path(args.raw_audit) if args.raw_audit else None,
        triage_path=pathlib.Path(args.triage) if args.triage else None,
        with_sheets=args.sheets,
    )
    _write_report("audit/rddc2024id.json", result)
    markdown = reports.render_audit_markdown(result)
    doc = pathlib.Path(args.doc)
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(markdown, encoding="utf-8")
    print(f"images={result['split_integrity']['images_total']} "
          f"integrity={'PASS' if result['split_integrity']['ok'] else 'FAIL'} "
          f"missing={result['annotation_flags']['malformed_lines']} "
          f"reconciliation={'PASS' if result['reconciliation'].get('ok') else 'n/a'}")
    print(f"recoverable_in_train={result['recoverable'].get('usable_in_train', 0)}")
    print(f"report: {doc}")
    return 0


def cmd_variant(args) -> int:
    from tools.dataset_pipeline.policy import Policy
    from . import variant

    policy = Policy.load(args.config)
    source = policy.active_source()
    recover: list[str] = []
    if args.recover:
        audit_path = common.REPORTS_DIR / "audit" / "rddc2024id.json"
        if audit_path.is_file():
            audit = common.read_json(audit_path)
        else:
            print("audit report missing; generating it first")
            audit = audit_dataset.run()
            _write_report("audit/rddc2024id.json", audit)
        recover = audit["recoverable"]["usable_stems"]
        print(f"recovering {len(recover)} vetted images into train only")
    result = variant.build(
        policy, source,
        source_dataset=pathlib.Path(args.base_dataset),
        split_lists=pathlib.Path(args.splits),
        output_dir=pathlib.Path(args.out) if args.out else None,
        recover_stems=recover,
    )
    print(f"built {result.dataset_dir}")
    print("images:", {split: result.counts[split]["images"] for split in common.SPLITS})
    print(f"recovered_in_train={result.recovered_in_train}")
    print(f"manifest: {result.manifest}")
    return 0


def cmd_error_analysis(args) -> int:
    result = error_analysis.run(
        args.model,
        dataset_dir=pathlib.Path(args.dataset),
        split=args.split,
        imgsz=args.imgsz,
        device=args.device,
        limit=args.limit,
    )
    stem = pathlib.Path(args.model).stem
    path = _write_report(f"error_analysis/{stem}_{args.split}.json", result)
    markdown_path = path.with_suffix(".md")
    markdown_path.write_text(reports.render_error_analysis_markdown(result), encoding="utf-8")
    print(f"images={result['images']} counts={result['counts']}")
    print(f"proposal_recall={result['proposal_recall']['recall']:.3f} "
          f"best_f1={result['best_f1']['f1']:.3f}@{result['best_f1']['confidence']:.3f}")
    print(f"report: {markdown_path}")
    return 0


def cmd_missing_labels(args) -> int:
    result = missing_label_probe.run(
        args.model,
        dataset_dir=pathlib.Path(args.dataset),
        split=args.split,
        imgsz=args.imgsz,
        probe_confidence=args.conf,
        device=args.device,
        limit=args.limit,
    )
    path = _write_report(f"missing_labels/{args.split}.json", result)
    print(f"images_with_candidates={result['images_with_candidates']} "
          f"detections={result['candidate_detections']} by_class={result['by_class']}")
    if args.sheets:
        written = missing_label_probe.write_contact_sheets(
            result, pathlib.Path(args.dataset), args.split
        )
        print(f"sheets={len(written)}")
    print(f"report: {path}")
    return 0


def cmd_taxonomy_eval(args) -> int:
    result = taxonomy_eval.run(
        args.model,
        gt_dataset=pathlib.Path(args.gt_dataset),
        split=args.split,
        imgsz=args.imgsz,
        device=args.device,
        limit=args.limit,
    )
    stem = pathlib.Path(args.model).stem
    path = _write_report(f"taxonomy/{stem}_{args.split}.json", result)
    print(f"mAP50={result['map50']:.4f} mAP50-95={result['map50_95']:.4f} "
          f"P={result['precision_at_best_f1']:.3f} R={result['recall_at_best_f1']:.3f} "
          f"F1={result['f1_at_best_f1']:.3f}")
    print(f"report: {path}")
    return 0


def cmd_train(args) -> int:
    record = run_experiment.run(pathlib.Path(args.config), resume=args.resume)
    metrics = record.get("metrics") or {}
    print(f"{record['id']}: {record['status']}")
    if metrics:
        print(f"  mAP50={metrics.get('map50'):.4f} mAP50-95={metrics.get('map50_95'):.4f} "
              f"P={metrics.get('precision_at_best_f1'):.3f} "
              f"R={metrics.get('recall_at_best_f1'):.3f}")
    if record.get("error"):
        print(f"  error: {record['error']}", file=sys.stderr)
    print(f"record: {run_experiment.record_path(record['id'])}")
    return 0 if record["status"] == "completed" else 1


def cmd_evaluate(args) -> int:
    record = run_experiment.evaluate_only(
        pathlib.Path(args.config),
        best=args.best,
        last=args.last,
        device=args.device,
    )
    metrics = record.get("metrics") or {}
    print(f"{record['id']}: {record['status']} "
          f"(evaluated without retraining, weights={metrics.get('selected_weights')})")
    print(f"  mAP50={metrics.get('map50'):.4f} mAP50-95={metrics.get('map50_95'):.4f} "
          f"P={metrics.get('precision_at_best_f1'):.3f} "
          f"R={metrics.get('recall_at_best_f1'):.3f}")
    print(f"record: {run_experiment.record_path(record['id'])}")
    return 0


def cmd_diagnostics(args) -> int:
    audit = audit_dataset.run(
        dataset_dir=pathlib.Path(args.dataset),
        splits_dir=pathlib.Path(args.splits),
    )
    _write_report("audit/rddc2024id.json", audit)

    error_path = common.REPORTS_DIR / "error_analysis" / f"{args.error_stem}.json"
    analysis = common.read_json(error_path) if error_path.is_file() else None
    taxonomy = {"mapping": "native 5 -> 2"} if args.taxonomy else None

    doc = pathlib.Path(args.doc)
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(reports.render_diagnostics_markdown(audit, analysis, taxonomy),
                   encoding="utf-8")
    print(f"wrote {doc}")
    if analysis is None:
        print(f"note: {error_path} not found; model section omitted")
    return 0


def cmd_summary(args) -> int:
    path = run_experiment.rebuild_summary()
    print(f"wrote {path}")
    return 0


def cmd_package(args) -> int:
    from . import package_dataset

    if args.remap:
        path = package_dataset.remap(pathlib.Path(args.dataset))
        print(f"remapped {path}")
        return 0
    result = package_dataset.build(pathlib.Path(args.dataset), pathlib.Path(args.out))
    print(f"archive: {result['archive']}")
    print(f"bytes:   {result['bytes']:,} ({result['bytes'] / 1e9:.2f} GB)")
    print(f"sha256:  {result['sha256']}")
    print(f"images:  {result['counts']['images']}")
    print(f"labels:  {result['counts']['labels']}")
    return 0


def cmd_smoke(args) -> int:
    from . import smoke_test

    record = smoke_test.run(epochs=args.epochs, imgsz=args.imgsz, device=args.device)
    metrics = record.get("metrics") or {}
    print(f"status={record['status']}")
    if record.get("error"):
        print(f"error: {record['error']}")
        print((record.get("traceback") or "")[-1500:])
        return 1
    print(f"map50={metrics.get('map50')} map50_95={metrics.get('map50_95')} "
          f"images={metrics.get('images')} selected_weights={metrics.get('selected_weights')}")
    print(f"record: {record.get('config_path')}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RoadWatch experiment tooling")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("audit", help="automated dataset and annotation audit")
    p.add_argument("--dataset", default=str(common.DEFAULT_DATASET_DIR))
    p.add_argument("--splits", default=str(common.DEFAULT_SPLITS_DIR))
    p.add_argument("--raw-audit", default=str(common.DEFAULT_RAW_AUDIT))
    p.add_argument("--triage", default=str(common.DEFAULT_TRIAGE))
    p.add_argument("--doc", default=str(common.REPO_ROOT / "docs" / "DATASET_AUDIT.md"))
    p.add_argument("--sheets", action="store_true", help="write flagged-image contact sheets")
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("variant", help="build the native five-class dataset variant")
    p.add_argument("--config", default=str(common.REPO_ROOT / "configs" / "dataset_policy_5class.yaml"))
    p.add_argument("--base-dataset", default=str(common.DEFAULT_DATASET_DIR))
    p.add_argument("--splits", default=str(common.DEFAULT_SPLITS_DIR))
    p.add_argument("--out", default=None)
    p.add_argument("--recover", action="store_true",
                   help="append vetted `others`-only images to train only")
    p.set_defaults(func=cmd_variant)

    p = sub.add_parser("error-analysis", help="FP/FN analysis of a checkpoint")
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", default=str(common.DEFAULT_DATASET_DIR))
    p.add_argument("--split", default="val")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_error_analysis)

    p = sub.add_parser("missing-labels", help="advisory missing-label probe")
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", default=str(common.DEFAULT_DATASET_DIR))
    p.add_argument("--split", default="val")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.7)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--sheets", action="store_true")
    p.set_defaults(func=cmd_missing_labels)

    p = sub.add_parser("taxonomy-eval", help="two-class COCO evaluation of any checkpoint")
    p.add_argument("--model", required=True)
    p.add_argument("--gt-dataset", default=str(common.DEFAULT_DATASET_DIR))
    p.add_argument("--split", default="val")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_taxonomy_eval)

    p = sub.add_parser("train", help="run one configured training experiment")
    p.add_argument("--config", required=True)
    p.add_argument("--resume", action="store_true")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="score an existing checkpoint and write its record")
    p.add_argument("--config", required=True)
    p.add_argument("--best", default=None)
    p.add_argument("--last", default=None)
    p.add_argument("--device", default=None,
                   help="override the evaluation device, e.g. cpu when the GPU is busy")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("diagnostics", help="compose docs/DIAGNOSTICS.md")
    p.add_argument("--dataset", default=str(common.DEFAULT_DATASET_DIR))
    p.add_argument("--splits", default=str(common.DEFAULT_SPLITS_DIR))
    p.add_argument("--error-stem", default="best_val")
    p.add_argument("--taxonomy", action="store_true")
    p.add_argument("--doc", default=str(common.REPO_ROOT / "docs" / "DIAGNOSTICS.md"))
    p.set_defaults(func=cmd_diagnostics)

    p = sub.add_parser("summary", help="rebuild experiments/summary.csv")
    p.set_defaults(func=cmd_summary)

    p = sub.add_parser("package", help="archive a built dataset for transfer")
    p.add_argument("--dataset", default=str(common.DEFAULT_DATASET_DIR))
    p.add_argument("--out", default=str(common.REPO_ROOT / "dist" / "rddc2024id-yolo-2class.zip"))
    p.add_argument("--remap", action="store_true",
                   help="rewrite dataset.yaml `path:` to the local directory and exit")
    p.set_defaults(func=cmd_package)

    p = sub.add_parser("smoke", help="train 2 epochs on a 56-image subset (CPU)")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--device", default="cpu")
    p.set_defaults(func=cmd_smoke)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
