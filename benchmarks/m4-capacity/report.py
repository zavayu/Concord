"""Check the measured capacity envelope and independently replay the 32B gate."""
import json
from pathlib import Path
import math
import sys

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parents[1] / "fixtures"
MIB = 1 << 20


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def audit(row, expected_cut):
    r = row.get("head", row.get("result"))
    check(r["cut"] == expected_cut and r["positions"] == 79, "unexpected trajectory")
    m = r["metrics"]
    check([m[k] for k in ("calls", "positions", "targets", "suffix")] == [41, 79, 32, 9], "counts")
    check(all(math.isfinite(v) and v >= 0 for v in m.values()), "nonfinite or negative metric")
    check(m["min_top5"] <= m["mean_top5"] <= 1, "overlap")
    limits = read(FIXTURES / "m4-capacity-gates.json")["limits"]
    failed = [k for k, v in limits.items() if
              (m[k] < v if k in ("mean_top5", "min_top5") else m[k] > v)]
    check(r["accepted"] is (not failed), "decision differs from frozen limits")
    check(("generation" in r) == r["accepted"], "generation policy")
    print("rejected by " + ", ".join(failed) if failed else "accepted")
    if not failed:
        g = r["generation"]
        if expected_cut == 27:
            gold = read(FIXTURES / "m4-capacity-reference.json")
            check(g["ids"] == gold["targets"] == row["prefix"]["generation"]["ids"], "tokens")
            check(m["boundary"] == m["logit"] == 0, "desktop parity")
        n = len(g["ids"])
        check(1 < n <= 32 and g["elapsed_us"] > g["first_us"] > 0, "generation")
        print(f"{n} tokens, warm decode {(n-1)*1e6/(g['elapsed_us']-g['first_us']):.2f} tokens/s")


def main():
    x = read(HERE / "desktop-inspection.json")["inspection"]
    w = x["weights"]
    check(len(w) == 64 and sum(w) == x["total"] > 16 * 1024 * MIB, "weights")
    check(x["kv"] == 512 * MIB, "KV")
    for cut, a, b in ((27, 10240, 11776), (22, 7328, 13200)):
        need = [sum(part) / MIB + len(part)*8 + 512 for part in (w[:cut], w[cut:])]
        check(need[0] <= a and need[1] <= b, "budget exceeded")
        print(f"cut {cut} estimates in MiB: {need[0]:.1f}, {need[1]:.1f}")
    audit(read(HERE / "auto-rejected.json"), 27)
    audit(read(HERE / "repack-rejected.json"), 27)
    audit(read(HERE / "desktop-control.json"), 27)
    audit(read(HERE / "cuda-vulkan-22-rejected.json"), 22)
    if len(sys.argv) == 2:
        physical = read(Path(sys.argv[1]))
        check(physical["loopback"] is False, "expected physical trial")
        audit(physical, 22)


if __name__ == "__main__":
    main()
