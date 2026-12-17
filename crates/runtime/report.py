"""Summarize paired timing captures. Values are microseconds except for overhead."""
import json
import sys
from pathlib import Path
from statistics import median, quantiles


def percentiles(values):
    points = quantiles(values, n=100, method="inclusive")
    return [round(points[p-1]/1000, 2) for p in (50, 95, 99)]


def paired(label, pairs):
    left, right = zip(*pairs)
    diff = [b-a for a, b in pairs]
    print(label, len(pairs), percentiles(left), percentiles(right),
          percentiles(diff), "overhead %", round(100*(median(right)/median(left)-1), 2))


for path in sys.argv[1:]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    print(data["platform"], "FFI / worker / paired delta (p50 p95 p99, us)")
    if "transfers" in data:
        for size, pairs in data["transfers"].items():
            paired(size, pairs)
        continue
    rounds = data["rounds"]
    paired("start", [[s["start"][i] for s in r["startup"]]
                     for r in rounds for i in range(2)])
    paired("load", [[s["load"] for s in r["startup"]] for r in rounds])
    for warm in (False, True):
        samples = [t["ns"] for r in rounds for i, t in enumerate(r["trials"])
                   if bool(i) == warm]
        print("warm" if warm else "first pass")
        paired("chunk", [[a[0][1], b[0][1]] for a, b in samples])
        paired("token", [[x[1], y[1]] for a, b in samples
                         for x, y in zip(a[1:], b[1:], strict=True)])
        paired("completion", [[sum(x[1] for x in s) for s in trial] for trial in samples])
