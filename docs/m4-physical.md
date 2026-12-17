# M4 two-machine qualification

The desktop CPU golden check passed and the Vulkan rerun reproduced all 141 saved comparisons, including 14 Vulkan-to-CPU exclusions. The laptop checkpoint is documented in [M4 CUDA](m4-laptop.md). Both physical orders ran successfully on 2026-12-17. Larger-model capacity remains open.

## Physical results

Run `python benchmarks/m4-physical/report.py` to recompute all 94 decisions, validate coordinator summaries and reproduce timings from the [desktop capture](../benchmarks/m4-physical/desktop.jsonl) and [single Vulkan control](../benchmarks/m4-physical/single.json).

| Pipeline | Ocean passed | Shared passed | Long passed | Selected cut |
|---|---:|---:|---:|---:|
| Vulkan → CUDA | 6/23 | 8/23 | 1/1 | 14 |
| CUDA → Vulkan | 23/23 | 18/23 | 1/1 | 12 |

Frozen rules rejected 37 comparisons. At Vulkan → CUDA cut 12, ocean held-out loss delta was 0.02278 against a 0.015 ceiling. Long passed there but could not qualify that Qwen cut alone. The reverse order passed every ocean cut, with five held-out loss failures on shared. Session grants expire when peers exit.

| Pipeline | Desktop first token | Desktop total | Desktop decode tokens/s | Laptop coordinator total |
|---|---:|---:|---:|---:|
| Desktop Vulkan alone | 1.461 s | 1.612 s | 204.6 | — |
| Vulkan → CUDA | 3.148 s | 3.665 s | 60.0 | 3.708 s |
| CUDA → Vulkan | 3.261 s | 3.681 s | 73.8 | 3.622 s |

All runs used the same 39-token prompt and generated 32 tokens. Decode rate uses the 31 intervals after the first token. First-token time includes setup. The desktop measured a 3.046 ms median ping and 14.682 ms for an acknowledged 64 KiB upload. Each split transferred 250,880 activation bytes. The laptop returned overall timings and output digests. Its first-token times and reverse probe remain in its local capture.

Changing coordinators preserved the token and text digest for each order. The two orders produced different digests. The desktop alone won this single sample. Cuts were chosen for proximity to the midpoint without a timing sweep. These fixtures fit on either GPU, leaving combined capacity untested.

## Run

Use the existing M4 working directories with their local models, CMake caches, Visual Studio 2022 and Rust. Plug in the laptop and keep both systems awake on the same trusted LAN. From PowerShell in each checkout, fetch the test branch and switch to it. If the branch already exists locally, fast-forward it to the fetched tip.

```powershell
git fetch origin codex/m4-physical
git switch codex/m4-physical
git merge --ff-only origin/codex/m4-physical
```

1. On the desktop run `powershell -NoProfile -File scripts/physical.ps1 -Role desktop`. With multiple routes, add `-Endpoint` followed by the private IPv4 address and port separated by a colon.
2. On the laptop run `powershell -NoProfile -File scripts/physical.ps1`. Enter the desktop endpoint when prompted. The laptop uses the same listening port on its outbound interface.
3. Compare all eight groups of the pairing code across screens. If they match, type `PAIR` on each. Otherwise close both programs. Each launch generates fresh identities. The desktop waits up to 30 minutes for the first connection.
4. Leave both windows open until both report success or an error. The desktop prints the diagnostics. The laptop waits during this step, then coordinates its own generation runs. A failed connection may require a narrowly scoped inbound TCP rule for the partner on each machine. The launcher leaves network profiles and firewall settings untouched.

The laptop launcher finds the toolkit through `CMAKE_CUDA_COMPILER` in `target/m4-cuda/CMakeCache.txt`. The original laptop checkpoint used `private/m4/cuda`, while the setup script defaults to `private/toolchains/cuda-12.9.1`. Keep the toolkit where the build expects it, or reconfigure the CUDA build if it moved. Use `-BuildOnly` to verify setup without starting pairing.

The initial socket exchanges public certificates and listening ports only. The displayed code is the first 128 bits of SHA-256 over the desktop and laptop certificate fingerprints in that order. After local confirmation, both peers use mutually authenticated TLS. This test shares the two fixtures with the enrolled peer for the lifetime of the process. No shell or remote administration is needed.

## Interpretation

The desktop runs 23 cuts each on ocean and shared plus long at cut 12 in both orders. The producer compares every residual row with its own CPU prefix. The head compares full logits against its local unsplit CPU, using the golden trajectory and held-out suffix. Full logits remain local. [Frozen gates](../fixtures/m4-cross.json) use the producer's existing boundary limits and the head's existing output limits. Each endpoint enforces its own in-memory grants. At cut 12 Qwen requires both ocean and long.

For each order, both coordinators generate up to 32 tokens at the accepted Qwen cut closest to 12. This selection exercises the pipeline without claiming optimal placement. The programs compare hashes of token IDs and length-prefixed pieces across coordinators for each order separately. A missing order or mismatch fails the run. Inspect individual rejections even when both orders match.

Each run replaces the corresponding role's `private/cross/*-physical.jsonl`. Preserve these ignored files before repeating. They include link probes, timing, bytes and output hashes. Desktop records also include numerical diagnostics. A loopback endpoint instead runs two Vulkan processes at cut 12 and writes separate loopback reports. It cannot establish physical performance, CUDA correctness or aggregate capacity.
