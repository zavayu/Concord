# M4 · Laptop CUDA qualification

**Laptop checkpoint, 2026-12-17. M4 remains open.** This run continues the [desktop checkpoint](m4.md) on the laptop. Physical Vulkan–CUDA decoding and physical capacity remain separate gates.

## Scope and environment

The laptop reports an Intel Core i9-12900H (14 cores, 20 logical processors), 16,855,977,984 bytes of physical RAM, and an NVIDIA GeForce RTX 3070 Ti Laptop GPU with 8,192 MiB VRAM and compute capability 8.6. The installed NVIDIA driver is 555.97. Initial qualification runs on AC power. Model files are acquired locally and checked against `fixtures/m0.json`.

The local toolchain uses Rust 1.98.1, MSVC 19.44.35222, CMake and Ninja bundled with Visual Studio 2022, and NVIDIA CUDA 12.9 Update 1 redistributables. Exact component URLs, sizes and SHA-256 hashes are in [the toolchain manifest](../fixtures/cuda-toolkit.json). The local extraction does not install a driver or change system configuration. Keep NVIDIA component licenses with the extraction.

CUDA targets `86-real`, so this qualification does not depend on JIT-compiling newer PTX with the older driver. NVIDIA documents the restrictions of [CUDA minor-version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html). A build is not runtime evidence: every operator and placement still needs the tests below. Flash attention is disabled, matching the reference context settings.

## Reproduce

Use a VS 2022 x64 Native Tools prompt. Build the CPU targets and fetch models following [M0](m0.md), [M1](m1.md), and [M2](m2.md). Keep CPU and accelerator trees separate.

```powershell
./scripts/cuda-toolkit.ps1
$env:CUDA_PATH = (Resolve-Path private/toolchains/cuda-12.9.1).Path
$env:PATH = "$env:CUDA_PATH\bin;" + $env:PATH
$env:CUDA_DISABLE_PTX_JIT = '1'
cmake -S native/ranges -B target/m4-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86-real -DGGML_CUDA_FA=OFF -DCUDAToolkit_ROOT="$env:CUDA_PATH" -DCMAKE_CUDA_COMPILER="$env:CUDA_PATH/bin/nvcc.exe"
cmake --build target/m4-cuda --target concord-m4 --parallel 4
New-Item -ItemType Directory -Force captures/m4-laptop | Out-Null
foreach ($case in 'ocean','shared','long') {
    & target/m4-cuda/concord-ranges.exe calibrate $case CUDA > "captures/m4-laptop/$case-base.json"
    if ($LASTEXITCODE) { throw "Calibration failed: $case" }
}
```

Inspect all three unsplit reports before freezing `fixtures/m4-cuda.json`. Never derive acceptance limits from split results. CUDA acceleration sweeps require an explicit limit file and do not default to the desktop Vulkan limits.

```powershell
foreach ($case in 'ocean','shared','long') {
    & target/m4-cuda/concord-ranges.exe accelerate $case CUDA fixtures/m4-cuda.json > "captures/m4-laptop/$case-sweep.json"
    if ($LASTEXITCODE -notin 0,2) { throw "Sweep failed: $case" }
}
python benchmarks/m4-laptop/power.py > captures/m4-laptop/ac-start.json
target/m4-cuda/concord-staging.exe cuda > captures/m4-laptop/stage.json
cargo run --release --locked -p concord-runtime --example desktop -- --cuda > captures/m4-laptop/times.json
cargo run --release --locked -p concord-peer --example vulkan -- captures/m4-laptop/ocean-sweep.json --cuda > captures/m4-laptop/peer-final.json
cargo build --release --locked -p concord-peer --example physical
python benchmarks/m4-laptop/peer-smoke.py > captures/m4-laptop/tied-peer.json
python benchmarks/m4-laptop/power.py > captures/m4-laptop/ac-end.json
python benchmarks/m4-laptop/report.py captures/m4-laptop
```

Order codes are `c` for CPU and `g` for CUDA. The existing desktop Vulkan codes and default invocations are preserved. The native worker uses a distinct CUDA load operation and Rust launches it from `target/m4-cuda`. Forced CUDA rejects unified-memory overrides, selects exactly one discrete CUDA device, and checks model tensors, KV buffers and compute outputs against that device's buffer type. This does not prove physical residency under OS pressure.

The timing harness uses the same fixed ocean prompt and teacher-forced targets as the desktop: three randomized rounds, fresh workers, one first pass and four warm passes per plan. Do not run compilation or other qualification jobs during timing. Results are single-host measurements, exclude networking, and compare against a single-thread CPU control.

## CPU regression

The laptop passed the existing Windows golden comparison. Teacher-forced replay measured zero maximum selected-logit difference on ocean, tied and long fixtures. All four range integration tests passed, including every supported cut, long prefill, isolated residency, invalid models and three-stage recovery. The four runtime tests passed, including fault injection, fencing, native equivalence and 100 lifecycle iterations. The eight peer tests passed, including explicit private-route validation, certificate pins and revocation.

## Unsplit CUDA calibration

The complete CUDA graph passed tensor, KV and operation placement audits on all three fixtures with PTX JIT disabled. Ocean and long use 291 weight tensors, and tied uses 290. All use 48 KV tensors. The explicit-head graph allocated 485,478,784 weight bytes, 25,165,824 KV bytes and 81,031,328 compute bytes across the reported pools. Device buffer placement does not establish physical residency under pressure.

| Fixture | Maximum logit difference | Greedy ID differences | Absolute trajectory log-perplexity drift | Held-out drift |
|---|---:|---:|---:|---:|
| Ocean | 0.70857 | 1/32 | 0.004361 | 0.011487 |
| Tied | 0.82898 | 0/32 | 0.001505 | 0.070887 |
| Long | 0.70019 | 3/128 | 0.001303 | 0.047196 |

[CUDA limits](../fixtures/m4-cuda.json) were frozen in Git before split measurements. Ceilings use the unsplit values with approximately 25% margin rounded upward. Trajectory drift has a 0.002 floor. Mean top-five floors allow approximately two percentage points below the baseline; the worst-step floor allows one additional missing top-five ID. Greedy differences allow two more than the unsplit count. These are empirical fixture limits for this CPU/CUDA pair, not universal CUDA accuracy guarantees. Do not widen them in response to split failures.

The three archived `*-base.json` files contain the full unsplit metric vectors and compact placement maps. The standalone report script verifies both the calibration and split acceptance against the frozen manifest.

## Split results and worker checks

| First stage → last stage | Passed | Tested |
|---|---:|---:|
| CUDA → CUDA | 47 | 47 |
| CPU → CUDA | 23 | 47 |
| CUDA → CPU | 7 | 47 |

Every CUDA-only split reproduced unsplit CUDA boundaries and logits exactly. Ocean passed 15 CPU→CUDA and three CUDA→CPU cuts; tied passed eight and four. The long fixture passed CUDA→CUDA at cut 12. CPU→CUDA at that cut differed on seven greedy targets against the frozen maximum of five; CUDA→CPU had held-out drift 0.060696 against the 0.06 ceiling. The thresholds were retained.

The [rejection manifest](../fixtures/m4-cuda-rejected.json) blocks 62 distinct two-stage placements at both origin and executor. There were 64 failed comparisons because two already-blocked Qwen cuts were tested again on the long fixture. A rejected placement cannot load through the peer API. Native diagnostics remain able to measure it. CUDA chains beyond two stages and Vulkan/CUDA pairs remain unqualified and are rejected. These fixture-specific safeguards need device-specific profiles before broader use.

The Qwen worker matrix uses accepted cuts nearest block 12: CPU→CUDA at 14, CUDA→CPU at 17 and CUDA→CUDA at 12. All five cases generated 32 tokens. Local CUDA, remote CUDA and two CUDA workers agreed exactly in free generation. Mixed-backend output may differ despite passing teacher-forced limits. Three additional tied-artifact cases used independent Rust processes on loopback and matched local CUDA in local, remote and two-stage execution, totaling another 96 tokens. The tied worker smoke uses the fixed ocean prompt; the numerical tied fixture is the separate shared case.

The nine CPU peer tests passed with the new admission checks. A CUDA worker-loss test also passed: killing the head after three emitted tokens ended that stream at three; a fresh eight-token request reproduced the prefix. Callback cancellation reclaimed both stages. Run the CPU and CUDA loss checks explicitly with:

```powershell
cargo test --release --locked -p concord-peer --features cuda-tests --lib worker_loss -- --ignored --test-threads=1
```

The CUDA test feature is opt-in so CPU CI does not require an accelerator. Rust formatting, Clippy with all features and warnings denied, and native clang-format checks passed. Hosted CI remains unverified.

## AC measurements

Three randomized rounds used fresh workers and five passes per plan, with four warm passes. Only qualified ocean placements were timed. Both CUDA workers use the same physical GPU. The medians below include IPC, host copies and placement checks; they exclude networking and tokenization. The CPU control uses one thread and OS-selected cores. CPU core-class and thread tuning, OS caches, background applications and power modes were not controlled.

| Plan | Cut | Startup ms | Load ms | Warm prefill ms | Warm total ms | Decode tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| CPU | — | 22.89 | 809.11 | 1,138.05 | 3,054.97 | 16.04 |
| CUDA | — | 229.89 | 971.24 | 22.32 | 230.47 | 149.40 |
| CPU → CUDA | 14 | 260.42 | 1,372.58 | 770.73 | 1,858.79 | 28.86 |
| CUDA → CPU | 17 | 274.72 | 1,461.48 | 366.85 | 1,534.98 | 26.56 |
| CUDA → CUDA | 12 | 377.73 | 1,281.35 | 25.95 | 253.44 | 135.95 |

A single CUDA worker won this local comparison. Different cuts and kernels prevent treating the mixed rows as matched hardware comparisons with the desktop's cut-12 Vulkan rows. The small fixture fits on either GPU and needs no combined capacity.

CUDA upload/readback medians were 10.10/10.85 µs for one row, 31.40/35.40 µs for 39 rows and 228.55/262.80 µs for 512 rows. Each size used ten warmups and 100 checked pairs. The timings include driver synchronization and pageable host-buffer handling.

## Battery measurements

The same transfer probe and qualified timing matrix run after physically unplugging AC. Record Windows `GetSystemPowerStatus` before and after each power condition: `ACLineStatus` must be 1 for AC and 0 for battery. The report checker validates captured states when supplied. Unknown lifetime values remain raw Windows sentinels and are not battery-life predictions.

```powershell
New-Item -ItemType Directory -Force captures/m4-laptop/battery | Out-Null
python benchmarks/m4-laptop/power.py > captures/m4-laptop/battery/power-start.json
target/m4-cuda/concord-staging.exe cuda > captures/m4-laptop/battery/stage.json
cargo run --release --locked -p concord-runtime --example desktop -- --cuda > captures/m4-laptop/battery/times.json
python benchmarks/m4-laptop/power.py > captures/m4-laptop/battery/power-end.json
python benchmarks/m4-laptop/report.py captures/m4-laptop
```

These are forced diagnostic executions. Production battery-sharing admission policy remains M5 work. A timing result does not establish safe long-term power or thermal limits.

Battery start and end states both reported `ACLineStatus=0`, with 99% and 97% charge and Windows battery saver off. AC start and end both reported `ACLineStatus=1`. The battery medians were:

| Plan | Cut | Warm total ms | Decode tokens/s |
|---|---:|---:|---:|
| CPU | — | 3,171.56 | 15.79 |
| CUDA | — | 230.54 | 149.18 |
| CPU → CUDA | 14 | 1,769.91 | 29.92 |
| CUDA → CPU | 17 | 1,435.93 | 28.43 |
| CUDA → CUDA | 12 | 259.43 | 134.44 |

The two single-CUDA decode medians were within 0.2% in these short runs. Mixed-plan variation includes uncontrolled scheduler and cache effects. Battery upload/readback medians were 11.90/13.50 µs for one row, 38.50/45.35 µs for 39 rows and 265.90/306.00 µs for 512 rows. These probes were slower than their AC counterparts.

The [telemetry summary](../benchmarks/m4-laptop/telemetry-summary.json) covers qualification and both power conditions, including idle time: 2,021 one-second samples, 45–57°C, sampled SM clocks of 210–510 MHz and peak reported GPU draw of 35.61 W. The driver did not report a power limit. These results describe the observed Windows/OEM settings; larger workloads and performance tuning need separate profiles.

## Physical-network harness

`cargo build --release --locked -p concord-peer --example physical` builds an explicit diagnostic endpoint. Start it separately on each computer:

```text
target/release/examples/physical PRIVATE_IP:PORT cuda
target/release/examples/physical PRIVATE_IP:PORT vulkan
```

Use `cpu` for a CPU endpoint or `origin` for an origin with no model inventory. The first stdout line contains an ephemeral public contact and full certificate fingerprint. Private keys remain in memory. Input is local newline-delimited JSON; no control command is accepted outside the authenticated peer protocol. IPv4 RFC1918, loopback, carrier-grade NAT overlay addresses and IPv6 unique-local addresses are accepted. Wildcard and public addresses are rejected. No discovery or firewall modification is performed.

Exchange public contacts over an already trusted channel and independently verify full pins before enrollment on both endpoints:

```json
{"op":"enroll","pin":"VERIFIED_PEER_FINGERPRINT","contact":["PRIVATE_IP:PORT",["CERTIFICATE_DER_BYTES_AS_INTEGERS"]]}
{"op":"profile","pin":"VERIFIED_PEER_FINGERPRINT"}
{"op":"generate","artifact":"Qwen","stages":[{"peer":"FIRST_PIN","pool":"Vulkan","begin":0,"end":12},{"peer":"SECOND_PIN","pool":"Cuda","begin":12,"end":24}]}
{"op":"revoke","pin":"VERIFIED_PEER_FINGERPRINT"}
{"op":"shutdown"}
```

The certificate array shown above is schematic: use the actual integer array from the contact output. All generated prompts are the fixed synthetic ocean fixture; the harness returns sampled IDs and counters without printing generated text. Pool values are `Cpu`, `Vulkan` and `Cuda`. Each participant must have the same verified artifact; an independent origin may have neither artifact. Restarting an endpoint creates a new identity and requires new pin verification and enrollment. Do not infer persistent pairing from this harness.

The cross-GPU generate example above is currently rejected until the pair is qualified. Physical testing must first calibrate unsplit Vulkan and CUDA on each host, add physical teacher-forced numerical checks, and freeze cross-backend tolerances. The diagnostic harness alone does not qualify a new backend pair, and readable free generation is insufficient evidence of numerical correctness. Record both origin directions, both GPU orders, loss/recovery, directional link profiles and staging. Keep addresses, certificates and local controls under `private/`; sanitize reports before copying them into `benchmarks/`.

## Remaining gates

AC and battery measurements are now recorded separately. Physical interoperability and teacher-forced Vulkan/CUDA numerical tests require both hosts. GPU-capacity and aggregate-memory tests still require larger verified models and generalizing the fixture-specific loader, runtime geometry and worker limits. CPU thread/core-class profiling and production power admission remain open. The current small fixtures fit on either GPU and establish no combined-capacity claim. See the [implementation plan](implementation.md) for the mandatory physical evidence and artifact-selection rules.

## Transfer this checkpoint to the desktop

The qualification work is on `codex/m4-laptop`. A local Git bundle under ignored `private/m4/laptop-m4.bundle` contains the new commits, with `020d811` as its prerequisite. Transfer that file through an existing trusted local channel; models, build trees, keys and private logs are excluded. On a clean desktop checkout containing that prerequisite:

```powershell
git bundle verify PATH_TO_BUNDLE
git fetch PATH_TO_BUNDLE codex/m4-laptop:codex/m4-laptop
git switch codex/m4-laptop
```

Rebuild the desktop CPU/Vulkan targets using the existing runbooks. Keep the laptop powered on and return it to AC for the physical tests. The next step needs an authenticated way to operate both computers and exchange independently verified contacts. The cross-GPU execution path remains blocked until its numerical qualification is implemented and passes; larger-model capacity also needs the geometry generalization described above.
