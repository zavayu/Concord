"""Validate CUDA qualification evidence and summarize single-host measurements."""
import json
from pathlib import Path
from statistics import median
import sys

root = Path(__file__).resolve().parent
repository = root.parents[1]
data = Path(sys.argv[1]) if len(sys.argv) == 2 else root
limits = json.loads((repository / "fixtures/m4-cuda.json").read_text())

def read(name):
    return json.loads((data / name).read_text(encoding="utf-8-sig"))

def accepted(metrics, thresholds):
    return all(metrics[k] >= v if "top5" in k else metrics[k] <= v
               for k, v in thresholds.items())

def placement(stage, gpu):
    assert stage["kv_count"] == 2 * (stage["end"] - stage["begin"])
    if not gpu:
        assert "allocated_cpu" in stage and "backend" not in stage
        return
    backend = stage["backend"]
    assert backend.startswith("CUDA")
    assert stage["operations"]
    assert all(key.startswith(backend + "/") for key in stage["operations"])
    for pool, sizes in stage["pools"].items():
        assert pool == backend or (sizes["weights"] == sizes["kv"] == 0)

rejected = {"qwen": {"cg": [], "gc": [], "gg": []},
            "tied": {"cg": [], "gc": [], "gg": []}}
for case, thresholds in limits.items():
    baseline = read(f"{case}-base.json")
    report = read(f"{case}-sweep.json")
    assert baseline["accelerator"] == report["accelerator"] == "CUDA"
    assert baseline["case"] == report["case"] == case
    placement(baseline["full"], True)
    placement(report["full"], True)
    assert accepted(baseline["baseline"], thresholds)
    assert accepted(report["baseline"], thresholds)
    cuts = [12] if case == "long" else range(1, 24)
    expected = {(cut, order) for cut in cuts for order in ("gg", "cg", "gc")}
    assert len(report["runs"]) == len(expected)
    assert {(r["cut"], r["order"]) for r in report["runs"]} == expected
    for run in report["runs"]:
        assert run["left"]["begin"] == 0 and run["left"]["end"] == run["cut"]
        assert run["right"]["begin"] == run["cut"] and run["right"]["end"] == 24
        placement(run["left"], run["order"][0] == "g")
        placement(run["right"], run["order"][1] == "g")
        assert accepted(run, thresholds) == run["accepted"]
        if run["order"] == "gg":
            assert max(run["same_hidden"], run["same_logits"]) <= 1e-5
        if not run["accepted"]:
            rejected["tied" if case == "shared" else "qwen"][run["order"]].append(run["cut"])
    assert sum(not r["accepted"] for r in report["runs"]) == report["rejected"]
    print(case, len(report["runs"]), "tested,", report["rejected"], "rejected")
for orders in rejected.values():
    for order, cuts in orders.items():
        orders[order] = sorted(set(cuts))
assert rejected == json.loads((repository / "fixtures/m4-cuda-rejected.json").read_text())["orders"]

for prefix, label in (("", "AC"), ("battery/", "Battery")):
    if not (data / (prefix + "times.json")).exists():
        continue
    runs = read(prefix + "times.json")["runs"]
    print(label, "order / cut / startup ms / load ms / prefill ms / total ms / decode tokens per second")
    for order in ("c", "g", "cg", "gc", "gg"):
        group = [r for r in runs if r["order"] == order]
        warm = [p["steps_us"] for r in group for p in r["passes"][1:]]
        assert len(group) == 3 and len(warm) == 12
        assert all(len(p) == 32 for p in warm)
        cut = None
        if len(order) == 2:
            cuts = {r["cut"] for r in group}
            assert len(cuts) == 1
            cut = cuts.pop()
            assert cut not in rejected["qwen"][order]
        metrics = [median(sum(r["start_us"]) for r in group) / 1000,
                   median(sum(r["load_us"]) for r in group) / 1000,
                   median(p[0][1] for p in warm) / 1000,
                   median(sum(t for _, t in p) for p in warm) / 1000,
                   median(31e6 / sum(t for _, t in p[1:]) for p in warm)]
        print(order, cut, *(round(v, 2) for v in metrics))
for prefix, label in (("", "AC"), ("battery/", "Battery")):
    if not (data / (prefix + "stage.json")).exists():
        continue
    print(label, "rows / median CUDA upload and readback in microseconds")
    for rows, pairs in read(prefix + "stage.json").items():
        assert len(pairs) == 100
        print(rows, *(median(v) / 1000 for v in zip(*pairs, strict=True)))

if (data / "peer-final.json").exists():
    peers = read("peer-final.json")
    assert set(peers) == {"g", "remote", "gg", "cg", "gc"}
    for order, result in peers.items():
        assert result["report"]["generated"] == 32
        assert all(stage["positions"] == 70 for stage in result["report"]["stages"])
        if order in ("g", "remote", "gg"):
            assert result["same_as_cuda"]
        if len(result["report"]["stages"]) == 2:
            assert result["report"]["stages"][0]["end"] not in rejected["qwen"][order]
    print("Five GPU worker/peer cases passed; 160 generated tokens checked")

if (data / "tied-peer.json").exists():
    tied = read("tied-peer.json")
    assert tied["artifact"] == "Tied" and tied["transport"] == "loopback"
    assert set(tied["runs"]) == {"local", "remote", "split"}
    for result in tied["runs"].values():
        assert result["same_as_local_cuda"] and result["report"]["generated"] == 32
        assert all(s["positions"] == 70 and s["pool"] == "Cuda" for s in result["report"]["stages"])
    print("Three independent-process tied GPU cases passed; 96 generated tokens checked")

for names, expected in ((["ac-start.json", "ac-end.json"], 1),
                        (["battery/power-start.json", "battery/power-end.json"], 0)):
    if any((data / name).exists() for name in names):
        assert all(read(name)["ACLineStatus"] == expected for name in names)
