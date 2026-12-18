"""Validate the paired CPU controls and sustained sessions, then print medians."""
import json
from pathlib import Path
from statistics import median


def samples(name, expected):
    rows = [json.loads(s) for s in Path(__file__).with_name(name + ".jsonl").read_text().splitlines()]
    assert len(rows) == expected
    for row in rows:
        r, c = row["report"], row["costs"]
        assert (r["prompt_tokens"], r["generated"]) == (39, 32)
        assert row["wall_us"] >= r["elapsed_us"] >= r["first_us"] > 0
        stages = r["stages"]
        split = row["case"] == "split"
        assert len(stages) == 1 + split
        assert stages[0]["begin"] == 0 and stages[-1]["end"] == 24
        if split:
            assert stages[0]["end"] == stages[1]["begin"]
            assert stages[0]["activation_out"] == stages[1]["activation_in"] == 250880
        for s in stages:
            assert s["begin"] < s["end"] and s["reused"] == row["warm"]
            assert (s["calls"], s["positions"]) == (32, 70)
            assert min(s["prefill_us"], s["decode_us"]) > 0
        assert bool(c) == row["automatic"]
        if c:
            assert not c["fallbacks"] and not c["truncated"] and c["candidates"]
            assert c["planning_us"] + c["predicted_us"] + c["error_us"] <= row["wall_us"]
    return rows


base = samples("baseline", 78)
session = samples("session", 30)
print("mode state n manual_ms auto_ms difference planning_ms absolute_prediction_error_ms")
for mode in ("local", "remote", "split"):
    for state in ("cold", "warm", "session"):
        data = session if state == "session" else base
        group = [r for r in data if r["case"] == mode and r["warm"] == (state != "cold")]
        auto = [r for r in group if r["automatic"]]
        manual = [r for r in group if not r["automatic"]]
        n = 3 if state == "cold" else 10
        for batch in (auto, manual):
            expected = 0 if batch is manual and data is session else n
            assert sorted(r["round"] for r in batch) == list(range(expected))
        a = median(r["wall_us"] for r in auto)
        m = median(r["wall_us"] for r in manual) if manual else None
        plan = median(r["costs"]["planning_us"] for r in auto)
        error = median(abs(r["costs"]["error_us"]) for r in auto)
        delta = f"{a / m - 1:+.1%}" if m else "-"
        print(mode, state, n, f"{m/1000:.1f}" if m else "-", f"{a/1000:.1f}",
              delta, f"{plan/1000:.1f}", f"{error/1000:.1f}")
