# M4 · Laptop CUDA qualification

M4 remains open. This run continues the [desktop checkpoint](m4.md) on the laptop. Physical Vulkan–CUDA decoding and physical capacity remain separate gates.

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
target/m4-cuda/concord-staging.exe cuda > captures/m4-laptop/stage.json
cargo run --release --locked -p concord-runtime --example desktop -- --cuda > captures/m4-laptop/times.json
cargo run --release --locked -p concord-peer --example vulkan -- captures/m4-laptop/ocean-sweep.json --cuda > captures/m4-laptop/peer-final.json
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

Physical testing must first calibrate unsplit Vulkan and CUDA on each host and freeze cross-backend tolerances. The diagnostic harness alone does not qualify a new backend pair, and readable free generation is insufficient evidence of numerical correctness. Record both origin directions, both GPU orders, loss/recovery, directional link profiles and staging. Keep addresses, certificates and local controls under `private/`; sanitize reports before copying them into `benchmarks/`.

## Remaining gates

AC and battery measurements must be labeled independently; no battery result can be inferred from AC. Physical GPU-capacity and aggregate-memory tests still require a larger model and generalizing the fixture-specific loader. The current small fixtures fit on either GPU and establish no combined-capacity claim. See the [implementation plan](implementation.md) for the mandatory physical evidence and artifact-selection rules.


