"""Check the measured capacity envelope and independently replay the 32B gate."""
import json
from pathlib import Path
import math
import statistics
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
    if "first" in r:
        early = r["prefix_metrics"]
        for k in ("boundary", "relative"):
            check(0 <= early[k] < math.inf, "invalid prefix error")
            if early[k] > limits[k]:
                failed.append("prefix " + k)
    check(r["accepted"] is (not failed), "decision differs from frozen limits")
    check(("generation" in r) == r["accepted"], "generation policy")
    print("rejected by " + ", ".join(failed) if failed else "accepted")
    if not failed:
        g = r["generation"]
        if r.get("middle") == "Cpu":
            check(g["ids"] == read(FIXTURES / "m4-capacity-reference.json")["targets"], "control IDs")
            check(m["boundary"] == m["logit"] == r["prefix_metrics"]["boundary"] == 0, "CPU control parity")
        if expected_cut == 27 and "first" not in r:
            gold = read(FIXTURES / "m4-capacity-reference.json")
            check(g["ids"] == gold["targets"] == row["prefix"]["generation"]["ids"], "tokens")
            check(m["boundary"] == m["logit"] == 0, "desktop parity")
        n = len(g["ids"])
        check(1 < n <= 32 and g["elapsed_us"] > g["first_us"] > 0, "generation")
        print(f"{n} tokens, warm decode {(n-1)*1e6/(g['elapsed_us']-g['first_us']):.2f} tokens/s")


def hybrid(path, weights, local=False):
    header, *trials = map(json.loads, path.read_text().splitlines())
    check(header["loopback"] is local and header["mode"] == "hybrid-v1", "trial mode")
    order = [("Cpu", 24)] if local else [("Cpu", 24), ("Cuda", 19), ("Cuda", 22), ("Cuda", 24)]
    check(0 < len(trials) <= len(order), "unexpected trial count")
    for i, r in enumerate(trials):
        device, first = order[i]
        check((r["middle"], r["first"]) == (device, first), "route order")
        stages = [(r["prefix"]["allocations"], weights[:first], 8192),
                  (r["other_allocations"], weights[first:27], 3072),
                  (r["allocations"], weights[27:], 11776)]
        for allocation, span, cap in stages:
            model, kv, compute = allocation
            check(sum(span) <= model <= sum(span) + MIB and kv == len(span)*8*MIB
                  and compute > 0 and sum(allocation) <= cap*MIB, "span allocation")
        print(device, first, "to 27")
        audit({"result": r}, 27)
        if device == "Cuda" and r["accepted"]:
            check(i == len(trials)-1, "continued after acceptance")
            return
    check(len(trials) == len(order), "incomplete sweep")


def screen(weights):
    rows = read(HERE / "vulkan-prefix.json")
    limits = read(FIXTURES / "m4-capacity-gates.json")["limits"]
    check([r["cut"] for r in rows] == list(range(40, 46)), "prefix cuts")
    for row in rows:
        cut = row["cut"]
        left, right = weights[:cut], weights[cut:]
        a, b = [sum(v) + (512 + 8*len(v))*MIB for v in (left, right)]
        check((row["estimate"], row["head"]) == (a, b), "prefix estimates")
        skip = a > row["budget"] or b > 8192*MIB
        check(row.get("skipped", False) is skip, "prefix admission")
        if skip:
            check("prefill_passed" not in row, "skipped with result")
            continue
        check(row["positions"] == 39 and 0 <= row["worst_row"] < 39, "prefill extent")
        actual, kv, compute = row["allocations"]
        check(sum(left) <= actual <= sum(left)+MIB and kv == cut*8*MIB and compute > 0
              and actual+kv+compute <= row["budget"], "Vulkan allocation")
        passed = all(row[k] <= limits[k] for k in ("boundary", "relative"))
        check(row["prefill_passed"] is passed, "prefill gate")
        print("Vulkan prefix", cut, "passed" if passed else "rejected")


def desktop_threads(weights):
    records = read(HERE / "desktop-threads.json")
    reference = read(FIXTURES / "m4-capacity-reference.json")
    check(records["threads"] == 8 and len(records["runs"]) == 3, "load count")
    rates, firsts = [], []
    for i, run in enumerate(records["runs"]):
        head, prefix = run["head"], run["prefix"]
        audit(run, 27)
        check(head["accepted"] and prefix["accepted"], "unqualified thread count")
        for participant, partner, span, budget in (
            (head, prefix, weights[27:], 11776),
            (prefix, head, weights[:27], 10240),
        ):
            sizes = participant["allocations"]
            check(sizes == partner["other_allocations"] and sum(sizes) <= budget * MIB, "allocation")
            check(sum(span) <= sizes[0] <= sum(span) + MIB and sizes[1] == len(span)*8*MIB, "ownership")
            check(participant["load_us"] == partner["other_load_us"] > 0, "load time")
        if i == 0:  # Initial single request, outside the repeat benchmark.
            continue
        check(len(head["warm_trials"]) == len(prefix["warm_trials"]) == 5, "repeat count")
        for h, p in zip(head["warm_trials"], prefix["warm_trials"]):
            check(h["ids"] == p["ids"] == reference["targets"], "repeat IDs")
            check(h["elapsed_us"] > h["first_us"] > 0, "repeat timing")
            rates.append(31e6 / (h["elapsed_us"] - h["first_us"]))
            firsts.append(h["first_us"] / 1e6)
    print(f"8 threads, {len(rates)} warm requests, median {statistics.median(rates):.2f} "
          f"tokens/s (range {min(rates):.2f} to {max(rates):.2f}), "
          f"median first token {statistics.median(firsts):.3f}s")


def main():
    x = read(HERE / "desktop-inspection.json")["inspection"]
    w = x["weights"]
    check(len(w) == 64 and sum(w) == x["total"] > 16 * 1024 * MIB, "weights")
    check(x["kv"] == 512 * MIB, "KV")
    for cut, a, b in ((27, 10240, 11776), (22, 7328, 13200)):
        need = [sum(part) / MIB + len(part)*8 + 512 for part in (w[:cut], w[cut:])]
        check(need[0] <= a and need[1] <= b, "budget exceeded")
        print(f"cut {cut} estimates in MiB: {need[0]:.1f}, {need[1]:.1f}")
    screen(w)
    audit(read(HERE / "auto-rejected.json"), 27)
    audit(read(HERE / "repack-rejected.json"), 27)
    audit(read(HERE / "desktop-control.json"), 27)
    audit(read(HERE / "cuda-vulkan-22-rejected.json"), 22)
    hybrid(HERE / "hybrid-loopback.jsonl", w, local=True)
    hybrid(HERE / "hybrid-physical.jsonl", w)
    desktop_threads(w)
    if len(sys.argv) == 2:
        if sys.argv[1].endswith(".jsonl"):
            return hybrid(Path(sys.argv[1]), w)
        physical = read(Path(sys.argv[1]))
        check(physical["loopback"] is False, "expected physical trial")
        audit(physical, 22)


if __name__ == "__main__":
    main()
