# M4 GPU capacity trial

The [32B artifact](https://huggingface.co/bartowski/Qwen2.5-32B-Instruct-GGUF/tree/2116cbb385b8ce3a4d28cf3bf1cd2039a55821a6) is an opt-in, pinned Q4_K_M quantization of [Qwen2.5-32B-Instruct](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct). The 19,851,336,576-byte file stays in the ignored models directory on both machines. Its 19,845,357,568 bytes of weights exceed 16 GiB before KV and compute allocations. It does fit the desktop's combined VRAM and RAM. It cannot prove the aggregate-memory case.

## Desktop result

The [qualified control](../benchmarks/m4-capacity/desktop-control.json) repeated with zero maximum residual and logit errors. All 32 free tokens matched the full graph. With one CPU thread and 37 Vulkan blocks, the separate timing run took 8.254 s to the first token after reset and 24.091 s for 32 tokens, giving 1.96 tokens/s over the remaining 31 intervals. This single sample is a correctness baseline. It does not establish the fastest single-host plan. Physical CUDA/Vulkan capacity is pending.

## Desktop thread sweep

The capacity benchmark accepts one through eight CPU threads for the large CPU worker. The default remains one. The full-graph reference, GPU workers and small fixtures retain their original settings. Rebuild the native CPU worker after updating the branch. Run `powershell -NoProfile -File scripts/capacity-desktop.ps1 -Threads 8 -Repeat` twice to collect two groups of five requests. Each launch verifies the model and qualifies newly loaded workers. It resets KV before every request and requires all output IDs to match the reference. The clock starts after both reset acknowledgements and excludes verification, loading and teacher forcing.

All three loads produced zero maximum residual and logit errors. Across ten warm requests the median was 5.91 tokens/s (range 5.75–5.95) with a median first token at 1.492 s. Each generated 32 matching tokens.

The [raw results](../benchmarks/m4-capacity/desktop-threads.json) keep the initial eight-thread sample separate from the ten repeats. Use `python benchmarks/m4-capacity/report.py` to verify the counts, allocations, gates, tokens and rates. OS file caching, background load and thermals were uncontrolled. Only the desktop was retested with eight threads. The single-thread physical result is a separate control and cannot establish the speed of a tuned two-machine plan.

## Physical GPU result

The [CUDA to Vulkan trial](../benchmarks/m4-capacity/cuda-vulkan-22-rejected.json) loaded all 64 layers and completed 41 teacher-forced calls over the LAN. All 32 greedy choices matched. Three frozen limits failed, so generation was blocked. This proves that both assigned ranges could be loaded and exercised. Sustained resident decoding remains unproven.

| Metric | Observed | Maximum |
|---|---:|---:|
| Absolute residual error | 99.18945 | 1.45 |
| Relative row error | 0.064705 | 0.038 |
| Absolute mean trajectory loss difference | 0.00048271 | 0.00018 |

The other five checks passed. A matching top token does not bound the rest of the distribution. The reference runs its first 27 blocks on CPU, while this placement runs the first 22 on CUDA. The measurements alone cannot isolate a particular kernel or position.

## Reverse-order screening

The [Vulkan prefix measurements](../benchmarks/m4-capacity/vulkan-prefix.json) rule out cuts 40–43 for this trajectory before the CUDA stage. The maximum absolute error was 178.22–178.32 at prompt row 1 (zero-based) and relative error was 0.110–0.121. Both exceeded their respective limits. The error was present on the desktop before any network transfer. Cuts 44 and 45 exceeded the available test budget and remain unmeasured. These local tests cannot qualify a two-machine route.

Use `cargo run --release --locked -p concord-peer --example capacity -- vulkan-prefix 13128` with the verified model and pinned reference. The argument is an explicit MiB budget. Recheck free VRAM first. The second run used `vulkan-prefix 13216 43` to start at cut 43 when additional VRAM was available. This diagnostic compares only the 39 prefill rows. It never grants permission to generate.

## CPU-assisted physical results

The [physical capture](../benchmarks/m4-capacity/hybrid-physical.jsonl) shows exact agreement at both boundaries and in the full logits with the laptop CPU running blocks 24–26. All 32 output IDs matched. After reset, first token took 9.507 s and generation took 25.947 s total. Warm decode was 1.89 tokens/s against the desktop control’s 1.96. These are single samples. The desktop measured 3.468 ms median ping and 17.904 ms for a 64 KiB upload with acknowledgement.

| Laptop middle span | Absolute boundary error | Relative error | Greedy differences | Trajectory loss delta | Result |
|---|---:|---:|---:|---:|---|
| CPU 24–26 | 0 | 0 | 0 | 0 | Passed |
| CUDA 19–26 | 0.9375 | 0.01948 | 1 | 0.000456 | Rejected |
| CUDA 22–26 | 0.4121 | 0.01593 | 0 | 0.003961 | Rejected |
| CUDA 24–26 | 0.3470 | 0.01313 | 1 | 0.001772 | Rejected |

The desktop CPU output matched the reference at every first cut. Each CUDA span passed both boundary checks and all projection checks except the trajectory loss ceiling of 0.00018. Shortening the CUDA range decreased boundary error without consistently improving trajectory loss. Keep these placements excluded. This is physical 32B decoding with both CPUs and one GPU. It leaves two-GPU qualification and the aggregate-memory requirement open.

## CPU-assisted reproduction

Use the existing model. Update both checkouts to the same test branch tip. On the desktop run `powershell -NoProfile -File scripts/physical.ps1 -Role desktop -Hybrid`. On the laptop run `powershell -NoProfile -File scripts/physical.ps1 -Hybrid`. Confirm the new pairing code once. This mode uses a distinct handshake and refuses a peer running the two-stage helper.

The desktop CPU runs the prefix, then sends its residuals to the laptop. The laptop sends its outputs back to the desktop Vulkan worker for blocks 27–63 and projection. The first route uses the laptop CPU for blocks 24–26. It controls for the network and the extra split. Subsequent routes try CUDA starting at block 19, 22, then 24, ending before block 27. The first passing CUDA route stops the search. Selecting the longest CUDA span first is a test order, not a performance prediction. This experiment uses system RAM for weights and cannot qualify a GPU-only placement.

Every attempt loads fresh workers. The desktop checks both boundaries against their own recorded slices, then checks the logits. All original bounds apply independently. Only a passing attempt generates free tokens. A CPU success never authorizes CUDA. If all CUDA attempts fail, a passing CPU control is still retained. If a worker fails, keep the partial log.

The [three-stage loopback control](../benchmarks/m4-capacity/hybrid-loopback.jsonl) matched both boundaries and the full logits exactly, with the same 32 output IDs on both processes. This control used two CPU workers and Vulkan on the desktop. Audit a completed physical sweep with `python benchmarks/m4-capacity/report.py private/capacity/desktop-hybrid-physical.jsonl`. The timestamped Windows samples and role-specific JSONL reports stay local.

## Geometry and admission

Only the original Qwen2 fixtures and this reviewed dense profile are supported. The loader checks GGUF metadata and the entire tensor directory before selective loading. The large profile has 64 blocks, hidden width 5,120, intermediate width 27,648, 40 query heads, eight KV heads and vocabulary 152,064. The 2,048-position FP16 KV cache uses 8 MiB per layer. The worker protocol now uses a 10 MiB shared slot for a full 512-row FP32 batch. Rebuild both workers and Rust clients together.

The [inspection](../benchmarks/m4-capacity/desktop-inspection.json) records each layer's bytes with the input embedding assigned to the first layer and output projection to the last. Each stage also reserves 512 MiB beyond weights and KV. Allocation reports list weights, KV and compute bytes in that order. The worker independently checks backend allocations and placement. Windows counters are samples and include driver overhead. Shared GPU memory can include staging buffers. These counters alone cannot rule out paging.

| Trial | Prefix | Head | Prefix cap | Head cap |
|---|---|---|---:|---:|
| Desktop control | CPU 0–26 | Vulkan 27–63 | 10,240 MiB | 11,776 MiB |
| Physical candidate | CUDA 0–21 | Vulkan 22–63 | 7,328 MiB | 13,200 MiB |

The candidate leaves the projection on the desktop with the full-graph reference. Only activations and token decisions cross the paired connection. The laptop needs no copy of the reference. This fixed test does not enroll the model for general serving.

## Reproduction on the Windows testbed

Run `powershell -NoProfile -File scripts/capacity-model.ps1` in the repository on each host, or let the paired launcher fetch a missing file automatically. It resumes a partial download and checks SHA-256 before installation. The helper checks the digest again before loading. Keep enough disk space for the file and close other GPU workloads.

On the desktop use the existing M4 Vulkan build environment to rebuild `concord-m4` in `target/m4`. Run the following from the repository root with at least 13 GiB available RAM and 12 GiB available VRAM.

```powershell
powershell -NoProfile -File scripts/physical.ps1 -Role desktop -BuildOnly
target/m4/concord-ranges.exe capacity-reference
powershell -NoProfile -File scripts/capacity-desktop.ps1
```

The native reference generates about 46 MB of logits and residuals in `private/capacity/reference.bin`. Only the recorded desktop reference hash is accepted. Reproduction on different kernels or devices may fail that check. Preserve the original file before rerunning. For inspection without loading weights, run `cargo run --release --locked -p concord-peer --example capacity -- inspect 7328 13200`.

For the physical test run `powershell -NoProfile -File scripts/physical.ps1 -Role desktop -Capacity` on the desktop and `powershell -NoProfile -File scripts/physical.ps1 -Capacity` on the laptop. Follow the [pairing instructions](m4-physical.md). In capacity mode the desktop waits up to two hours for the initial connection. Both machines launch their own workers. The Windows launcher assumes this testbed's 16 GiB desktop and checks available NVIDIA memory on the laptop. Review `private/capacity/*-physical.json` and the timestamped `samples.csv` on both hosts. A missing result, numerical rejection or unverified residency leaves physical capacity open.

## Troubleshooting the data link

Update both checkouts before retrying. The first physical attempt held the Vulkan allocation for about five minutes without starting a forward pass. The v1 handshake hashed raw JSON bytes. Desktop files had mixed line endings, yielding a different digest from either a uniform LF or CRLF checkout. The v2 handshake normalizes CRLF to LF and checks the three manifests and cut over pinned TLS before loading. A different numerical literal, artifact pin or reference digest still fails. Only an explicit waiting response retries the data link.

On each console look for the manifest confirmation followed by the layer-load confirmation. The role-specific JSON file records probe failures as well as completed comparisons. If a peer exits unexpectedly, check both consoles and keep the existing local model. An EOF message on its own does not identify the original failure.

## Numerical checks

The original small-model limits are untouched. The [32B limits](../fixtures/m4-capacity-gates.json) were frozen using two unsplit llama.cpp graphs with 37 and 32 transformer blocks plus projection on Vulkan. The bounds use twice the observed deviations rounded outwards, including top-five overlap deficits. The experiment compares every row and full logits on 41 calls, using a 39-token prompt, 32 targets and nine held-out labels. Only passing sessions reset KV and attempt up to 32 free tokens.

The [explicit-placement reference](../fixtures/m4-capacity-reference.json) keeps the original prompt, targets, held-out labels and cuts. The helper checks that they match the calibration and still uses the original numerical bounds. The new complete graphs with 32 and 37 Vulkan blocks differ beyond those bounds on boundary and trajectory. The 32-block variant is not interchangeable with the pinned 37-block oracle.

An early direct worker smoke run produced 32 tokens at 2.34 tokens/s after first token. This timing predates numerical validation and is excluded from qualified comparisons. The [first paired control](../benchmarks/m4-capacity/auto-rejected.json) failed both boundary checks. The [diagnostic](../benchmarks/m4-capacity/offload-diagnostic.json) held weights fixed and changed only llama.cpp host operation offload. With automatic offload, block 21's output was on Vulkan for prefill and on host for the other 40 calls. With explicit placement all 41 were on host. Run `target/m4/concord-ranges.exe capacity-diagnose` to reproduce this distinction.

The [second control](../benchmarks/m4-capacity/repack-rejected.json) still failed absolute boundary error and trajectory loss. The CPU-only worker permits extra buffer types by default, whereas the Vulkan-capable reference prefers Vulkan host storage. Disabling optional CPU weight repacking for the large CPU span alone made every measured boundary and logit identical to the pinned explicit-placement reference. Both failed runs remain rejected. The original small-model path is unchanged.

The first successful trial ran alongside regression tests. Only the separate uncontended rerun is used for the desktop timing comparison. Run `python benchmarks/m4-capacity/report.py` to audit the reports and optionally pass the desktop physical capture as an argument. Decoding throughput excludes the first token. Timings start after qualification, KV reset and synchronization. Hashing, loading and numerical qualification are separate costs.
