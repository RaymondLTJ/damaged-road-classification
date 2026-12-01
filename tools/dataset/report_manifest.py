"""Print a readable summary of a conversion manifest.json.

Usage: python tools/dataset/report_manifest.py datasets/yolo-rdd2022/manifest.json

Shows per-country box/split counts, the split policy, and every class that was
excluded, so the numbers in docs/DATASET_RDD2022.md can be re-checked without
reading the raw JSON. Standard library only.
"""
import json
import pathlib
import sys

m = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))

for country, stats in m["per_country"].items():
    print(f"{country:18} xml={stats['xml_files']:6}  {stats['counts']}")

print("totals           :", m["totals"])
print("skipped_countries:", m["skipped_countries"])
print("split_policy     :", m["split_policy"])

odd = [
    (country, key, value)
    for country, stats in m["per_country"].items()
    for key, value in stats["counts"].items()
    if key.startswith("skipped_unknown") or key in ("missing_image", "xml_parse_error")
]
print("unknown/missing  :", odd or "none")

placement = {
    country: stats["placement"] for country, stats in m["per_country"].items()
}
print("placement        :", placement)
