"""Audit the compact desktop evidence or rebuild it from private probe outputs."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIMITS = json.loads((HERE.parents[1] / "fixtures/m4-capacity-gates.json").read_bytes())["limits"]
OUTPUT = HERE / "desktop.json"


def load(path):
    return json.loads(path.read_bytes())


def summarize(folder):
    d = load(folder / "trace-Vulkan.json")
    middle = load(folder / "middle-Vulkan.json")
    layers = []
    for rows in d["layers"]:
        assert len(rows) == 39
        peak = max(range(len(rows)), key=lambda k: rows[k]["max_abs"])
        layers.append(dict(row=peak, channel=rows[peak]["index"], peak=rows[peak]["max_abs"],
                           relative=max(x["relative"] for x in rows)))
    names = ["embd", "attn_norm-0", "Qcur-0", "ffn_inp-5", "ffn_swiglu-5", "ffn_out-5"]
    controls = {}
    for key in ["F16", "COOPMAT", "INTEGER_DOT_PRODUCT", "FUSION", "MMVQ"]:
        v = load(folder / f"trace-{key}.json")
        assert v["backend"] == "Vulkan" and v["blocks"] == 6
        assert v["gpu_probe_effect"]["max_abs"] == v["cpu_probe_effect"]["max_abs"] == 0
        controls[key] = dict(isolated=v["block5_same_input"]["max_abs"],
                             cumulative=v["signals"]["l_out-5"]["max_abs"])
    return dict(layers=layers, signals={k: d["signals"][k] for k in names},
                disabled=controls, middle=middle,
                **{k: d[k] for k in ("cpu_probe_effect", "gpu_probe_effect", "backend", "tokens",
                                     "block5_same_input", "prefix_interventions", "replay")})


def audit(d):
    assert d["backend"] == "Vulkan" and d["tokens"] == 39
    assert d["cpu_probe_effect"]["max_abs"] == d["gpu_probe_effect"]["max_abs"] == 0
    assert d["signals"]["embd"]["max_abs"] == 0
    layers = d["layers"]
    assert len(layers) == 27
    assert next(i for i, v in enumerate(layers) if v["relative"] > LIMITS["relative"]) == 2
    assert next(i for i, v in enumerate(layers) if v["peak"] > LIMITS["boundary"]) == 3
    assert layers[5]["row"] == 1 and layers[5]["channel"] == 3094
    up = d["replay"]["blk.5.ffn_up.weight"]
    assert up["fp64_vs_gpu"]["max_abs"] > 100 * up["fp64_vs_gpu_f32acc"]["max_abs"]
    down = d["replay"]["blk.5.ffn_down.weight"]
    assert abs(down["channel_cpu"] - down["channel_gpu"]) < 1
    assert abs(down["channel_cpu"] - down["channel_gpu_own_input"]) > 160
    m = d["middle"]
    assert m["backend"] == "Vulkan" and m["oracle_checks"] == 287
    assert m["control"]["logit"] == 0 and m["control"]["calls"] == 41
    for k in ("23", "26"):
        for v in m["ffn"][k]["replay"].values():
            assert v["row"] == m["ffn"][k]["row"]
    for start in map(str, range(19, 27)):
        scores = m["scores"][start]
        assert all(v["calls"] == 41 and v["targets"] == 32 for v in scores.values())
        assert scores["all"]["boundary"] == max(m["tails"][start][k] for k in ("prefill", "decode"))
        assert any(scores["all"][k] > LIMITS[k] for k in ("boundary", "trajectory"))
    print("Verified 27 blocks, 287 oracle batches and eight Vulkan middle spans.")


def audit_cuda():
    cuda = load(HERE / "cuda.json")
    errors = cuda["peak_error_vs_double_default_and_f32_request"]
    assert len(errors) == 10 and all(a == b for a, b in errors.values())
    path = HERE.parent / "m4-capacity/hybrid-physical.jsonl"
    runs = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert runs[0]["loopback"] is False
    starts = []
    for run in runs[1:]:
        if run["middle"] != "Cuda":
            continue
        assert run["cut"] == 27 and run["accepted"] is False
        starts.append(run["first"])
        local = cuda["tails_to_cut_27"][str(run["first"])]
        physical = run["metrics"]
        assert max(local["prefill"], local["decode"]) == physical["boundary"]
        assert local["relative"] == physical["relative"]
        assert physical["trajectory"] > LIMITS["trajectory"]
    assert sorted(starts) == [19, 22, 24]
    print("Offline CUDA reproduces both boundary maxima for all three physical middle spans.")


if __name__ == "__main__":
    report = summarize(Path(sys.argv[1])) if len(sys.argv) > 1 else load(OUTPUT)
    audit(report)
    audit_cuda()
    if len(sys.argv) > 1:
        OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
