# M4 two-machine qualification

The desktop CPU golden check passed and the Vulkan rerun reproduced all 141 saved comparisons, including 14 Vulkan-to-CPU exclusions. The laptop checkpoint is documented in [M4 CUDA](m4-laptop.md). Physical results and larger-model capacity are still pending.

## Run

Use the existing M4 working directories with their local models, CMake caches, Visual Studio 2022 and Rust. Plug in the laptop and keep both systems awake on the same trusted LAN. From PowerShell in each checkout, fetch the test branch and switch to it. If the branch already exists locally, fast-forward it to the fetched tip.

```powershell
git fetch origin codex/m4-physical
git switch codex/m4-physical
git merge --ff-only origin/codex/m4-physical
```

1. On the desktop run `powershell -NoProfile -File scripts/physical.ps1 -Role desktop`. With multiple routes, add `-Endpoint` followed by the private IPv4 address and port separated by a colon.
2. On the laptop run `powershell -NoProfile -File scripts/physical.ps1`. Enter the desktop endpoint when prompted. The laptop uses the same listening port on its outbound interface.
3. Compare all four groups of the pairing code across screens. If they match, type `PAIR` on each. Otherwise close both programs. Each launch generates fresh identities. The desktop waits up to 30 minutes for the first connection.
4. Leave both windows open until both report success or an error. The desktop prints the diagnostics. The laptop waits during this step, then coordinates its own generation runs. A failed connection may require a narrowly scoped inbound TCP rule for the partner on each machine. The launcher leaves network profiles and firewall settings untouched.

The laptop launcher finds the toolkit through `CMAKE_CUDA_COMPILER` in `target/m4-cuda/CMakeCache.txt`. The original laptop checkpoint used `private/m4/cuda`, while the setup script defaults to `private/toolchains/cuda-12.9.1`. Keep the toolkit where the build expects it, or reconfigure the CUDA build if it moved. Use `-BuildOnly` to verify setup without starting pairing.

The initial socket exchanges public certificates and listening ports only. The displayed code is the first 128 bits of SHA-256 over the desktop and laptop certificate fingerprints in that order. After local confirmation, both peers use mutually authenticated TLS. This test shares the two fixtures with the enrolled peer for the lifetime of the process. No shell or remote administration is needed.

## Interpretation

The desktop runs 23 cuts each on ocean and shared plus long at cut 12 in both orders. The producer compares every residual row with its own CPU prefix. The head compares full logits against its local unsplit CPU, using the golden trajectory and held-out suffix. Full logits remain local. [Frozen gates](../fixtures/m4-cross.json) use the producer's existing boundary limits and the head's existing output limits. Each endpoint enforces its own in-memory grants. At cut 12 Qwen requires both ocean and long.

For each order, both coordinators generate up to 32 tokens at the accepted Qwen cut closest to 12. This selection exercises the pipeline without claiming optimal placement. The programs compare hashes of token IDs and length-prefixed pieces across coordinators for each order separately. A missing order or mismatch fails the run. Inspect individual rejections even when both orders match.

Each run replaces the corresponding role's `private/cross/*-physical.jsonl`. Preserve these ignored files before repeating. They include link probes, timing, bytes and output hashes. Desktop records also include numerical diagnostics. A loopback endpoint instead runs two Vulkan processes at cut 12 and writes separate loopback reports. It cannot establish physical performance, CUDA correctness or aggregate capacity.
