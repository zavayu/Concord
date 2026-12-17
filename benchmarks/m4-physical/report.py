"""Audit a paired desktop capture against the frozen gates. Standard library only."""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIMITS = json.loads((HERE.parents[1] / "fixtures/m4-cross.json").read_text())


def check(ok, context):
    if not ok:
        raise ValueError(context)


def speed(name, report):
    check((report["generated"], report["prompt_tokens"]) == (32, 39), name)
    first, total = report["first_us"], report["elapsed_us"]
    check(0 < first < total, name)
    print(f"{name}: first {first/1e6:.3f}s, total {total/1e6:.3f}s, "
          f"decode {31e6/(total-first):.1f} tokens/s")


def audit(path):
    header, *rows, vg, gv, end = map(json.loads, path.read_text().splitlines())
    check(header["loopback"] is False and header["pools"] == ["Vulkan", "Cuda"], "hosts")
    results = {}
    for row in rows:
        q = row["qualification"]
        order, case, cut = q["order"], q["case"], q["cut"]
        key = order, case, cut
        check(key not in results and row["desktop_first"] is (order == "vg"), key)
        m = q["metrics"]
        n = {"ocean": 79, "shared": 78, "long": 1257}[case]
        check(m["positions"] == n and q["activation_bytes"] == n * 896 * 4, key)
        check(m["targets"] == (128 if case == "long" else 32) and m["suffix"] == 9, key)
        check(m["calls"] == (139 if case == "long" else 41), key)
        check(all(math.isfinite(x) and x >= 0 for x in m.values()), key)
        check(m["min_top5"] <= m["mean_top5"] <= 1, key)
        ok = all(m[k] >= limit if k in ("mean_top5", "min_top5") else m[k] <= limit
                 for k, limit in LIMITS[order][case].items())
        check(q["accepted"] is ok, key)
        results[key] = ok
    check(len(results) == 94, "incomplete sweep")
    a, b = end["local"], end["remote"]
    check(end["matched"] and a["outputs"] == b["outputs"] and a["cuts"] == b["cuts"], "origins")
    speed("single Vulkan control", json.loads((HERE / "single.json").read_text()))
    for i, (order, sample) in enumerate([("vg", vg), ("gv", gv)]):
        for case in ("ocean", "shared", "long"):
            cuts = [12] if case == "long" else range(1, 24)
            failures = [c for c in cuts if not results[order, case, c]]
            print(order, case, len(cuts) - len(failures), "/", len(cuts), "rejected", failures)
        valid = [c for c in range(1, 24) if results[order, "ocean", c]
                 and (c != 12 or results[order, "long", c])]
        cut = min(valid, key=lambda c: abs(c - 12))
        check(cut == sample["cut"] == a["cuts"][i] and sample["desktop_first"] is (i == 0), order)
        report = sample["generation"]
        first, last = report["stages"]
        check([first["pool"], last["pool"]] == header["pools"][::1-2*i], order)
        check((first["begin"], first["end"], last["begin"], last["end"]) == (0, cut, cut, 24), order)
        check(first["activation_out"] == last["activation_in"] == 70 * 896 * 4, order)
        check(report["elapsed_us"] == a["elapsed_us"][i] and b["elapsed_us"][i] > 0, order)
        check(len(bytes(a["outputs"][i])) == 32 and any(a["outputs"][i]), order)
        speed(order, report)
        print("laptop total", b["elapsed_us"][i] / 1e6)


if __name__ == "__main__":
    audit(Path(sys.argv[1]) if len(sys.argv) == 2 else HERE / "desktop.jsonl")
