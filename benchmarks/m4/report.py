"""Check the M4 desktop evidence and report medians (Python 3.10+)."""
import json
from pathlib import Path
from statistics import median
import sys

root = Path(__file__).resolve().parent
data = Path(sys.argv[1]) if len(sys.argv) == 2 else root
fixtures = root.parents[1] / "fixtures"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


limits = read(fixtures / "m4.json")
blocked = {"qwen": set(), "tied": set()}
for case, thresholds in limits.items():
    report = read(data / f"{case}-sweep.json")
    cuts = [12] if case == "long" else range(1, 24)
    runs = report["runs"]
    assert len(runs) == len(cuts) * 3
    assert {(r["cut"], r["order"]) for r in runs} == {
        (cut, order) for cut in cuts for order in ("cv", "vc", "vv")
    }
    for run in runs:
        ok = all(run[k] >= v if "top5" in k else run[k] <= v
                 for k, v in thresholds.items())
        assert ok == run["accepted"]
        if run["order"] == "vv":
            assert max(run["same_hidden"], run["same_logits"]) <= 1e-5
        if not ok:
            assert run["order"] == "vc", "new failing device order"
            blocked["tied" if case == "shared" else "qwen"].add(run["cut"])
    assert sum(not r["accepted"] for r in runs) == report["rejected"]
    print(case, len(runs), "tested,", report["rejected"], "rejected")

assert {k: sorted(v) for k, v in blocked.items()} == read(
    fixtures / "m4-rejected.json")["vulkan_to_cpu"]

runs = read(data / "times.json")["runs"]
print("Order / worker startup ms / load ms / prefill ms / warm total ms / decode tokens per second")
for order in ("c", "v", "cv", "vc", "vv"):
    group = [r for r in runs if r["order"] == order]
    warm = [p["steps_us"] for r in group for p in r["passes"][1:]]
    assert len(group) == 3 and len(warm) == 12
    assert all(len(p) == 32 for p in warm)
    values = [
        median(sum(r["start_us"]) for r in group) / 1000,
        median(sum(r["load_us"]) for r in group) / 1000,
        median(p[0][1] for p in warm) / 1000,
        median(sum(t for _, t in p) for p in warm) / 1000,
        median(31e6 / sum(t for _, t in p[1:]) for p in warm),
    ]
    print(order, *(round(v, 2) for v in values))

print("Rows / median Vulkan upload and readback in microseconds")
for rows, pairs in read(data / "stage.json").items():
    assert len(pairs) == 100
    print(rows, *(median(v) / 1000 for v in zip(*pairs, strict=True)))
