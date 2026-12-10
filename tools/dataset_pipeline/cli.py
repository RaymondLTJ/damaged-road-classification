"""Command-line entry point for the dataset pipeline.

Examples (run from the repository root)::

    python -m tools.dataset_pipeline.cli audit
    python -m tools.dataset_pipeline.cli triage --sheets
    python -m tools.dataset_pipeline.cli split
    python -m tools.dataset_pipeline.cli build
    python -m tools.dataset_pipeline.cli verify
    python -m tools.dataset_pipeline.cli report
    python -m tools.dataset_pipeline.cli all

``all`` runs the full chain for every protocol, builds the default one, verifies
it, and regenerates the report. Nothing here trains a model.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

from . import audit as audit_mod
from . import builder as builder_mod
from . import grouping as grouping_mod
from . import report as report_mod
from . import splitting as splitting_mod
from . import triage as triage_mod
from . import verify as verify_mod
from .policy import Policy, PolicyError
from .verify import VerifyResult


def _paths(policy: Policy, source_key: str) -> dict[str, pathlib.Path]:
    work = policy.outputs.work_dir
    return {
        "audit": work / "audit" / f"{source_key}.json",
        "triage_json": work / "triage" / f"{source_key}.json",
        "triage_csv": work / "triage" / f"{source_key}_others.csv",
        "review": work / "triage" / f"{source_key}_review_template.csv",
        "sheets": work / "triage" / "sheets" / source_key,
        "stats": work / "splits",
        "verify": work / "verify",
    }


def _load_audit(policy: Policy, source, paths: dict):
    if paths["audit"].is_file():
        summary, records = audit_mod.load(paths["audit"])
        return summary, records
    result = audit_mod.scan(source)
    audit_mod.save(result, paths["audit"])
    return result.summary, result.records


def _run_triage(policy: Policy, source, records, paths, review_path, sheets: bool):
    review = triage_mod._read_review(review_path) if review_path else {}
    result = triage_mod.classify(records, policy, source, review)
    paths["triage_json"].parent.mkdir(parents=True, exist_ok=True)
    triage_mod.save(result, paths["triage_json"])
    triage_mod.write_csv(result, paths["triage_csv"])
    triage_mod.write_review_template(result, paths["review"])
    if sheets:
        written = triage_mod.write_contact_sheets(result, records, paths["sheets"])
        if written:
            print(f"review sheets: {len(written)} -> {paths['sheets']}")
    return result


def _run_protocol(policy: Policy, source, records, keep, protocol: str):
    grouping = grouping_mod.build(list(keep.keep), {s: r.dhash for s, r in records.items()}, policy, protocol)
    result = splitting_mod.split(grouping, keep, policy, protocol)
    return grouping, result


def _save_stats(policy: Policy, source, paths, result) -> pathlib.Path:
    path = paths["stats"] / f"{source.key}-{result.protocol}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.stats, indent=1), encoding="utf-8")
    return path


def _save_failure(policy: Policy, source, paths, protocol: str, exc: Exception) -> pathlib.Path:
    """Persist why a protocol could not be split, so the report can cite it."""
    path = paths["stats"] / f"{source.key}-{protocol}.error.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "protocol": protocol,
                "error": str(exc),
                "diagnostics": getattr(exc, "info", {}),
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return path


def _write_lists(policy: Policy, source, records, keep, result) -> pathlib.Path:
    """Persist the split lists for a protocol without materialising its dataset."""
    contents = builder_mod.collect_contents(policy, source, records, keep, result)
    splits_dir, _ = builder_mod.write_split_lists(
        policy, source, result, contents, keep.stats()
    )
    return splits_dir


def _protocol_names(policy: Policy, requested: str | None) -> list[str]:
    return [requested] if requested else list(policy.leakage.protocols)


def cmd_audit(policy: Policy, source, paths, args) -> int:
    result = audit_mod.scan(source)
    audit_mod.save(result, paths["audit"])
    summary = result.summary
    print(f"images={summary['counts']['images']} annotations={summary['counts']['annotation_files']}")
    for name, stats in summary["classes"].items():
        print(f"  {name:<14} boxes={stats['boxes']:<6} images={stats['images']:<6} only={stats['images_only_this_class']}")
    print(f"  missing_annotation={summary['counts']['images_missing_annotation']} "
          f"malformed_lines={summary['counts']['malformed_lines']} "
          f"invalid_boxes={summary['counts']['invalid_boxes']} "
          f"clamped={summary['counts']['clamped_border_boxes']}")
    print(f"index: {paths['audit']}")
    return 0


def cmd_triage(policy: Policy, source, paths, args) -> int:
    summary, records = _load_audit(policy, source, paths)
    result = _run_triage(policy, source, records, paths, args.review, not args.no_sheets)
    stats = result.stats()
    print(f"kept={stats['kept']} excluded={stats['excluded']} pending_review={stats['review_pending']}")
    for reason, count in stats["reasons"].items():
        print(f"  {reason:<38} {count}")
    return 0


def cmd_split(policy: Policy, source, paths, args) -> int:
    summary, records = _load_audit(policy, source, paths)
    keep = _run_triage(policy, source, records, paths, args.review, False)
    exit_code = 0
    for protocol in _protocol_names(policy, args.protocol):
        try:
            _, result = _run_protocol(policy, source, records, keep, protocol)
        except (grouping_mod.GroupingError, splitting_mod.SplitError) as exc:
            print(f"{protocol}: FAILED - {exc}")
            _save_failure(policy, source, paths, protocol, exc)
            if protocol == policy.leakage.default_protocol:
                exit_code = 2
            continue
        _save_stats(policy, source, paths, result)
        lists = _write_lists(policy, source, records, keep, result)
        _print_split(result)
        print(f"  lists: {lists}")
    return exit_code


def _print_split(result) -> None:
    print(f"{result.protocol}:")
    for split, entry in result.stats["splits"].items():
        print(
            f"  {split:<5} images={entry['images']:<6} ratio={entry['achieved_ratio']*100:5.1f}% "
            f"(err {entry['ratio_error']*100:4.1f}%) "
            f"crack_img={entry['crack_image_share']*100:5.1f}% "
            f"pothole_img={entry['pothole_image_share']*100:5.1f}%"
        )


def cmd_build(policy: Policy, source, paths, args) -> int:
    summary, records = _load_audit(policy, source, paths)
    keep = _run_triage(policy, source, records, paths, args.review, False)
    protocol = args.protocol or policy.leakage.default_protocol
    grouping, result = _run_protocol(policy, source, records, keep, protocol)
    _save_stats(policy, source, paths, result)
    build = builder_mod.build(policy, source, records, keep, result, summary)
    print(f"built {build.dataset_dir}  images={sum(c['images'] for c in build.counts.values())}")
    print(f"splits: {build.splits_dir}")
    print(f"fingerprint: {build.fingerprint[:16]}")
    return 0


def cmd_verify(policy: Policy, source, paths, args) -> int:
    summary, records = _load_audit(policy, source, paths)
    keep = _run_triage(policy, source, records, paths, args.review, False)
    protocol = args.protocol or policy.leakage.default_protocol
    grouping, result = _run_protocol(policy, source, records, keep, protocol)
    verdict = verify_mod.verify(policy, source, records, result.assignment, grouping,
                                policy.outputs.dataset_dir)
    path = paths["verify"] / f"{source.key}-{protocol}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(verdict.to_json(), indent=1), encoding="utf-8")
    _print_verify(verdict)
    print(f"report: {path}")
    return 0 if verdict.ok else 1


def _print_verify(verdict: VerifyResult) -> None:
    leak = verdict.checks.get("leak_audit", {})
    print(f"ok={verdict.ok} images={verdict.checks.get('images_total')} "
          f"invalid_label_lines={verdict.checks.get('invalid_label_lines')} "
          f"spanning_groups={verdict.checks.get('leakage_groups_spanning_splits')} "
          f"leak_pairs={leak.get('pairs_at_or_below_threshold')}")
    for failure in verdict.failures:
        print(f"  FAIL: {failure}")


def cmd_report(policy: Policy, source, paths, args) -> int:
    summary, records = _load_audit(policy, source, paths)
    triage_json = json.loads(paths["triage_json"].read_text(encoding="utf-8"))
    protocols = {}
    failures = {}
    for name in policy.leakage.protocols:
        path = paths["stats"] / f"{source.key}-{name}.json"
        if path.is_file():
            protocols[name] = json.loads(path.read_text(encoding="utf-8"))
        error_path = paths["stats"] / f"{source.key}-{name}.error.json"
        if error_path.is_file():
            failures[name] = json.loads(error_path.read_text(encoding="utf-8"))
    if not protocols:
        print("no split statistics found; run `split` or `all` first")
        return 2

    manifest_path = policy.outputs.dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        print("no built dataset manifest found; run `build` first")
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    protocol = manifest["protocol"]
    verdict_path = paths["verify"] / f"{source.key}-{protocol}.json"
    if verdict_path.is_file():
        payload = json.loads(verdict_path.read_text(encoding="utf-8"))
        verdict = VerifyResult(ok=payload["ok"], checks=payload["checks"], failures=payload["failures"])
    else:
        verdict = VerifyResult(ok=False, checks={}, failures=["verification was not run"])

    build = builder_mod.BuildResult(
        dataset_dir=policy.outputs.dataset_dir,
        dataset_yaml=policy.outputs.dataset_dir / "dataset.yaml",
        manifest=manifest_path,
        splits_dir=policy.outputs.splits_dir / source.key / protocol,
        fingerprint=manifest["dataset_fingerprint"],
        counts=manifest["counts"],
    )
    text = report_mod.render(
        policy, source, summary, triage_json["stats"], protocols, failures, build, verdict,
        paths["triage_csv"], paths["review"],
    )
    print(f"wrote {policy.outputs.docs} ({len(text.splitlines())} lines)")
    return 0


def cmd_all(policy: Policy, source, paths, args) -> int:
    print(f"source={source.key}  policy={policy.fingerprint()[:16]}")
    summary, records = _load_audit(policy, source, paths)
    print(f"audit: images={summary['counts']['images']} "
          f"missing={summary['counts']['images_missing_annotation']} "
          f"malformed={summary['counts']['malformed_lines']} "
          f"invalid={summary['counts']['invalid_boxes']}")
    keep = _run_triage(policy, source, records, paths, args.review, not args.no_sheets)
    stats = keep.stats()
    print(f"triage: kept={stats['kept']} excluded={stats['excluded']} "
          f"pending={stats['review_pending']}")
    for reason, count in stats["reasons"].items():
        print(f"  {reason:<40} {count}")

    exit_code = 0
    for protocol in _protocol_names(policy, args.protocol):
        try:
            grouping, result = _run_protocol(policy, source, records, keep, protocol)
        except (grouping_mod.GroupingError, splitting_mod.SplitError) as exc:
            print(f"{protocol}: FAILED - {exc}")
            _save_failure(policy, source, paths, protocol, exc)
            if protocol == policy.leakage.default_protocol:
                return 2
            continue
        _save_stats(policy, source, paths, result)
        _write_lists(policy, source, records, keep, result)
        _print_split(result)

    default = policy.leakage.default_protocol
    grouping, result = _run_protocol(policy, source, records, keep, default)
    build = builder_mod.build(policy, source, records, keep, result, summary)
    print(f"built: {build.dataset_dir}  fingerprint={build.fingerprint[:16]}")
    print(f"splits: {build.splits_dir}")

    verdict = verify_mod.verify(policy, source, records, result.assignment, grouping,
                                policy.outputs.dataset_dir)
    verdict_path = paths["verify"] / f"{source.key}-{default}.json"
    verdict_path.parent.mkdir(parents=True, exist_ok=True)
    verdict_path.write_text(json.dumps(verdict.to_json(), indent=1), encoding="utf-8")
    _print_verify(verdict)
    if not verdict.ok:
        exit_code = 1

    cmd_report(policy, source, paths, args)
    return exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Road-damage dataset preparation pipeline")
    parser.add_argument("--config", type=pathlib.Path, default=None, help="policy YAML")
    parser.add_argument("--source", default=None, help="dataset source key (default: the enabled one)")
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("audit", "triage", "split", "build", "verify", "report", "all"):
        p = sub.add_parser(name)
        p.add_argument("--protocol", default=None, help="restrict to one split protocol")
        p.add_argument("--review", type=pathlib.Path, default=None,
                       help="CSV with stem,decision columns overriding pending review images")
        p.add_argument("--no-sheets", action="store_true", help="skip review contact sheets")
    return parser


COMMANDS = {
    "audit": cmd_audit,
    "triage": cmd_triage,
    "split": cmd_split,
    "build": cmd_build,
    "verify": cmd_verify,
    "report": cmd_report,
    "all": cmd_all,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        policy = Policy.load(args.config)
        source = policy.active_source(args.source)
    except PolicyError as exc:
        print(f"policy error: {exc}", file=sys.stderr)
        return 2
    paths = _paths(policy, source.key)
    try:
        return COMMANDS[args.command](policy, source, paths, args)
    except (audit_mod.AuditError, builder_mod.BuildError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
