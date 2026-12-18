"""Audit desktop controls or pass one or more m6-{role}-physical.jsonl reports."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys


def audit(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    paired = "role" in rows[0]
    header = rows.pop(0) if paired else {}
    smoke = header.get("loopback", False)
    recheck = header.get("recheck", False)
    checks = [r["qualification"] for r in rows if "qualification" in r]
    if recheck:
        assert not checks
    elif paired and header["role"] == "desktop":
        assert len(checks) == (4 if smoke else 3)
        assert all(c["accepted"] for c in checks)
    samples = [r for r in rows if "arm" in r]
    expected = (6 if smoke else 39) if recheck else (8 if smoke else 45)
    assert len(samples) == expected
    print(path.name, "loopback smoke" if smoke else "milliseconds")
    for warm in [False, True]:
        n = 1 if smoke else 10 if warm else 3
        group = [r for r in samples if r["warm"] == warm]
        arms = ["desktop", "laptop"] if paired else ["cpu", "gpu"]
        if not warm and not recheck:
            arms += ["dl", "ld"] if paired else ["cv", "vc"]
        times = {}
        for arm in arms + ["auto"]:
            batch = [r for r in group if r["arm"] == arm]
            assert sorted(r["round"] for r in batch) == list(range(n))
            times[arm] = median(r["wall"] for r in batch)
            for row in batch:
                r = row["report"]
                assert r["prompt_tokens"] == 39 and r["generated"] == 32
                assert 0 < r["first_us"] <= r["elapsed_us"] <= row["wall"]
                stages = r["stages"]
                assert stages[0]["begin"] == 0 and stages[-1]["end"] == 24
                assert all(s["reused"] == warm and s["positions"] == 70 for s in stages)
                if recheck:
                    assert row["cut"] is None and row["selected"] in arms
                if row["cut"] is not None:
                    assert len(stages) == 2 and stages[0]["end"] == row["cut"] == stages[1]["begin"]
                    assert stages[0]["activation_out"] == stages[1]["activation_in"] == 250880
                else:
                    assert len(stages) == 1
                if arm != "auto":
                    assert row["selected"] == arm and row["costs"] is None
                else:
                    c = row["costs"]
                    assert c["candidates"] >= 2 and not c.get("fallbacks") and not c.get("truncated")
                    assert 0 <= row["wall"] - c["plan"] - c["prediction"] - c["error"]
        auto = [r for r in group if r["arm"] == "auto"]
        plan = median(r["costs"]["plan"] for r in auto)
        if recheck or any("phases" in r["costs"] for r in auto):
            phases = [r["costs"]["phases"] for r in auto]
            for r, parts in zip(auto, phases):
                assert sum(parts.values()) <= r["costs"]["plan"]
            print("phase medians ms", {k.removesuffix("_us"): round(median(p[k] for p in phases)/1000, 2)
                                       for k in phases[0]})
        error = median(abs(r["costs"]["error"]) for r in auto)
        best = min(arms, key=times.get)
        delta = times["auto"] / times[best] - 1
        print("warm" if warm else "cold", {a: round(t/1000, 2) for a, t in times.items()})
        print("choices", dict(Counter((r["selected"], r["cut"]) for r in auto)),
              f"vs {best} {delta:+.1%}, planning {plan/1000:.1f}, absolute error {error/1000:.1f}")


for filename in sys.argv[1:] or ["competition-before.jsonl", "competition-after.jsonl"]:
    audit(Path(filename) if sys.argv[1:] else Path(__file__).with_name(filename))
