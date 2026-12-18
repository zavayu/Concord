# Concord implementation plan

Revision 1.0 · 2026-12-18 · M0 through M3 passed locally. M4 capacity remains open. M5 passed the peer-library exit checks. [M6](m6.md#m6-disposition) met its implementation exit criteria. Laptop-origin warm regret was 16.9%, above the 15% investigation threshold. [M7 engineering](m7.md#m7-exit-record) passed for experimental small-model packages. Public release still depends on M4. The experimental API and CLI passed same-OS SDK tests on Windows and Linux under WSL. Both Windows coordinators passed the physical CLI and [OpenAI SDK streaming trials](m7.md#physical-openai-sdk-result), including context rejection and recovery. See [M7 desktop evidence](m7.md#desktop-validation-matrix) for cross-OS, session and packaging results. The [IPC spike](../ipc-bench/README.md) is evidence for M2 only. The [archived Python results](retirement.md) are a historical comparison.

Use [C1–C7](specification.md) as product requirements and [contracts](contracts.md) for behavior. Work in small, reviewable commits. For each milestone record revision, dependencies, commands, test results, raw local evidence location, sanitized summary, failures and unresolved platform gaps. Change a gate only through a documented decision. Dates depend on hardware access and upstream integration.

## 1. Proposed repository boundaries

| Future path | Ownership |
|---|---|
| `crates/concord` | CLI, daemon entry point, config and lifecycle |
| `crates/core` | Model, device, request, policy, accounting and plan types |
| `crates/planner` | Feasibility, scoring, calibration, replay and simulation |
| `crates/peer` | Discovery, trust store, encrypted transport and leases |
| `crates/runtime` | Native process supervision and safe IPC wrappers |
| `crates/api` | Local HTTP, streaming, administration and redaction |
| `native/` | CMake worker, pinned llama.cpp integration, small upstream patch series, direct reference runner |
| `protocol/` | Versioned schemas, compatibility matrix and golden frames |
| `tests/` and `benchmarks/` | Integration fixtures, fault injection, matched benchmarks and sanitized reports |
| `docs/` | Current specification, contracts, plan, decisions and operator guides |

Create modules as needed. Avoid empty scaffolding. Commit Rust lockfiles, native dependency revisions and verified model manifests. Keep upstream code separate from Concord modifications. Proposed libraries to evaluate include Tokio, Axum, clap, rustls, an mDNS library and a maintained GGUF reader. Choose based on compatibility tests, licensing and maintenance. No new crypto primitives. Document build flags and notices for each backend.

## 2. Delivery sequence

### M0 — Reproducible reference and dependency decision · C1, C7

**Complete on Windows and Linux under WSL2.** See the [reproduction guide and measurements](m0.md) and [dependency decision](m0-backend.md). The two CPU jobs are defined for CI. Hosted execution is pending.

1. Create the native build, Rust workspace and Windows/Linux CPU test jobs. Record tested Rust, CMake, compiler, SDK, driver and backend versions. Add formatting, lint and dependency checks.
2. Compare a pinned upstream llama.cpp revision with Prima.cpp's selective loader, KV allocator and graph builder. Document exact patch points, supported operator subset, upstream licenses and update procedure. Use the retired b13358 build as a comparator only.
3. Reproduce the small fixture below. Save reference token IDs, selected hidden-state statistics, logits, memory and output for deterministic synthetic prompts. Include tied embeddings, long prompts and multi-token decode.

**Exit:** A fresh checkout with documented toolchains builds a native reference on both CPU platforms. Repeated fixed-seed runs agree within a declared tolerance. Every artifact is digest verified. No worker transport is needed.

### M1 — Selective loader and range execution · C1, C3

**Passed locally on Windows and Linux under WSL2.** See [M1 evidence and commands](m1.md). The tests use the M0 CPU fixtures on one host.

- Parse metadata without materializing all weights. Implement owned block intervals, explicit embedding/head ownership, per-layer KV, per-pool byte estimates and actual allocation instrumentation.
- Expose embedding, range prefill, range decode and projection/sampling calls. Compare a full graph to two staged graphs in one process. Test every legal cut in the small fixture including the first and last interior boundaries.
- Exercise uneven ranges, chunked prefill, context exhaustion, tied weights, corrupt tensors, unsupported architectures and allocation failure. Track mapped address space separately from resident bytes.

**Exit:** Staged logits pass the correctness protocol below. Allocation traces identify each tensor owner and KV range. No unassigned decoder block is materialized. A worker can operate under a cap below the whole-model requirement. Stop and revise the backend if a hidden full-model allocation remains.

### M2 — Rust supervision and shared memory · C1, C6, C7

**Passed locally on Windows and Linux under WSL2.** See [M2 measurements and fault tests](m2.md). The existing microbenchmark remains unchanged as a control.

- Build the persistent child lifecycle, private control framing, bounded slot ownership, sequence checks, cancellation and crash fencing on both OSes.
- Run identical native layer calls directly through FFI and through the worker. Measure process startup separately. Include actual GPU staging when accelerators are available.
- Inject malformed dimensions, slot reuse, child crash, hung forward pass, partial reply, repeated cancellation and daemon shutdown.

**Exit:** Both paths give equivalent results. A killed worker cannot corrupt the daemon or subsequent request. No leaked processes, mappings, file descriptors or reservations after 100 lifecycle iterations. Report p50/p95/p99 overhead per chunk and token. Investigate any sustained IPC overhead above a proposed 5% of warm native completion time before optimizing.

### M3 — Authenticated peers and real split · C1, C2, C5, C6

**Passed on loopback on Windows and Linux under WSL2.** See [M3 results and reproduction](m3.md). Explicit test credentials and mutual TLS are in use. Physical network tests remain open.

- Implement peer identities, enrollment, revocation, version negotiation, link profiles and control/data channels. Enforce digest agreement and local policy. Use a conservative exclusive execution lock until M5.
- Execute local, remote and forced partitioned requests through the same runtime. Reverse coordinator direction. Test two executors plus a separate origin with no local artifact. Test a three-stage CPU chain in separate processes.
- Capture per-stage counters and payload types. Verify no weight-bearing messages or initialization traffic proportional to model weight bytes. Reject unauthorized neighbors, replayed steps, partial frames and wrong model versions.

**Exit:** Every mode streams a real completion. Each split stage reports distinct block execution and increasing KV positions. Worker loss ends the stream without duplicated text. A later request succeeds. Label loopback and physical tests separately.

### M4 — Heterogeneous acceleration and physical capacity · C1–C4

Use the [two-machine test](m4-physical.md) to collect paired results from both coordinators. Loopback controls alone cannot close this milestone.

**Desktop and laptop single-host checkpoints complete.** See the [desktop Vulkan results](m4.md) and [laptop CUDA, AC/battery results and handoff](m4-laptop.md). The laptop CPU controls, explicit CUDA placement, numerical sweeps, qualified workers and GPU loss/recovery passed. Both physical GPU orders ran with 57 of 94 numerical comparisons accepted. Combined resident capacity remains open. Continue later simulation and policy work independently if physical access is unavailable.

- Bring up CPU, Vulkan and CUDA individually. Verify all operators and actual placements. Report fallbacks and disallow unexpected CPU or disk spill in a forced test.
- Compare AMD Vulkan and NVIDIA CUDA layer ranges in both orders. Test one-node CPU/GPU mixtures, both GPUs together and combinations including CPUs. Profile host staging and network links separately.
- Exercise a GPU-capacity case and then an aggregate-memory case using the protocol below. Re-run with the laptop plugged in and under a battery policy. Keep temperature and power conditions in local reports.

**Exit:** Run real distributed decoding across physical machines and pass both correctness and memory checks. Record a case where the best single-node plan wins or document why it was unavailable. No required speedup. A hardware shortfall stays open.

### M5 — Registry, policy, leases and queue · C5–C7

Depends on M3. Can proceed alongside M4.

**[M5 evidence](m5.md)** — The two approved small artifacts support root scanning and owner policy. Windows tests cover renewable reservations, contention, queue progress, cache eviction and recovery. The laptop verified discovery, filtered inventory and queued desktop execution on wire v2. Wire v3 adds metadata, incremental updates, persistent enrollment, live resource queries and reset-worker retention. An isolated Linux WireGuard pair exercised explicit routing with discovery off.

- Add filesystem reconciliation, checksum cache, authenticated inventory deltas, visibility filtering, LAN discovery and explicit private routes. Exercise Tailscale or WireGuard with discovery disabled. Verify offline cold start.
- Implement pool accounting, effective limits, admission, fencing, lease renewal and FIFO queues with cancellation. Validate config changes and idle eviction.
- Race two coordinators requesting the same last capacity. Inject partial commit, network partition, stale incarnation, delayed renewal, power change, peer revocation and coordinator death.

**Exit:** Exactly one competing attempt owns an exclusive pool. No stranded partial holds after expiry and confirmed cleanup. Queued requests progress, cancel or return actionable deadlines. A local-only model cannot be listed or invoked by a peer. Unpaired hosts cannot obtain inventory or execute work.

### M6 — Automatic placement and session adaptation · C2–C6

Depends on M5 and measured backend profiles from M3. Validate against M4 when hardware is available.

- Build the deterministic planner in stages: exhaustive small-case oracle, constraint filtering, link-aware scoring, bounded search, then calibration and session-aware preparation.
- Replay measured traces with controlled memory, latency, bandwidth, residency, CPU contention and disconnection. Add one extremely slow candidate. Compare first-request policy against sustained sessions and one-request sessions.
- Instrument candidate count, search truncation, prediction error, rejected costs, fallback and missed opportunities. Test unknown values and near ties. Ensure a below-one-token/s plan remains eligible.

**Exit:** Real requests select all three modes automatically under documented conditions. The slow extra peer is excluded when it increases completion time. Compare against manual plans using the protocol below. Record where automatic selection loses and why.

### M7 — Product integration and release · C1–C7

**Experimental integration complete.** See [support and exit evidence](m7.md#m7-exit-record). M4 capacity remains an independent release blocker.

- Implement local API and CLI from the [contracts](contracts.md), including client authentication, SSE framing, structured errors and status. Verify a standard OpenAI client against local, remote and partitioned placements.
- Run clean Windows and Linux CPU installs, backend smoke suites and cross-OS pairing. Exercise two coding clients, context growth, reconnects, queue cancellation, cold starts and long idle periods.
- Package reproducible builds, checksums, example configurations, migration instructions, troubleshooting, license and notices. Review project license with the owner before distribution. Check public naming conflicts before publishing packages. No automatic upload, new remote or visibility change.

**Exit:** A new user can install, pair, discover, explain, benchmark and run inference using the release guide. Publish a support matrix distinguishing tested, experimental and unsupported combinations. All mandatory gates require evidence. Label incomplete builds experimental.

## 3. Test fixtures and benchmark protocol

### Reference artifact

Start with [Qwen2.5 0.5B Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67), file `qwen2.5-0.5b-instruct-q4_k_m.gguf`, 491400032 bytes, SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`. Use context 2048, seed 42, temperature 0, 32 output tokens and the prompt “Write a paragraph about the ocean and its wildlife.” for the historical comparison. Pin template and tokenization, record early stops and compare equal actual output lengths. Add synthetic long prefill and at least 128 decode steps for sustained tests.

### Primary physical matrix

| Target | Test intent |
|---|---|
| Windows 11, Ryzen 7 7800X3D, 32 GB RAM, RX 9070 XT 16 GB | CPU, Vulkan and mixed CPU/GPU reference |
| Windows 11, Core i9-12900H, 16 GB RAM, RTX 3070 Ti Laptop 8 GB | CPU thread and core-class sweeps, CUDA, plugged-in vs battery |
| Linux x86-64 | CPU build and inference, Windows interoperability, accelerator validation where available |

These are test fixtures, never scheduling constants. Laptop specifications were supplied by the owner. Discover actual devices, driver versions, memory availability and link characteristics at runtime. Do not infer 24 GB of allocatable VRAM or 72 GB of usable aggregate memory from labels.

### Correctness and capacity

- Compare the same token sequence using teacher forcing before comparing free generation. Check every cut for shape, position, finite values, hidden-state error, logit drift, top-k agreement and held-out perplexity. Exact IDs are expected where the same deterministic kernel permits. For mixed kernels first establish unsplit backend variation, then freeze per-fixture quantitative tolerances in a checked-in manifest before split testing. Fail unbounded drift, NaNs, missing layers and repeated positions even if text reads well.
- **GPU case.** Select a measured artifact larger than either available discrete VRAM budget but fitting the combined GPUs after overhead. A roughly 20 GB 32B quantization is a candidate only. Compare against single-host CPU offload. This tests potential speed gains.
- **Aggregate case.** Choose a verified artifact whose minimum resident demand exceeds each host's combined usable CPU/GPU pools individually. Show why every singleton fails without contrived caps. Prove each distributed pool fits through loading and sustained generation. Capture peak usage, allocations, device placement, page faults and recurring weight reads. Reject success that depends on swapping or repeated weight streaming. If no artifact fits the gap, change artifact or add a trusted test host. Never relabel a simulated cap as physical capacity.

### Performance and release evidence

Compare upstream standalone, native FFI, native IPC, each feasible forced single host, representative forced partitions, automatic cold and automatic warm. Hold artifact, template, precision, context, prompt, seed, output and cache state fixed. Vary one factor at a time. Distinguish application-cold from OS-cold. Randomize order, reset state between candidates, record background load, and report counts and raw sanitized samples. Proposed minimum is 3 cold and 10 warm trials per feasible plan. Use longer runs for tail claims.

Measure startup, loading, prefill, client TTFT, decode tokens/s, TPOT, completion, stage times, memory peaks, transmitted bytes, RTT, jitter, throughput, queueing and failure rates. Report medians and distributions. Compare observed LAN and overlay behavior to labeled synthetic delay and memory sweeps. Measure each direction and alternate origin. Do not attribute a change to hardware if discovery or queue time differs.

For each scenario compute placement regret as `(median_auto − best_matched_manual_median) / best_matched_manual_median`. Compare only equivalent starting states and report planner overhead separately. Proposed investigation threshold is median regret above 15% on a repeatable calibrated suite. Track session cumulative wall time, first-request regressions, unnecessary warmups and plan switches. A heuristic cannot guarantee the global optimum. Publish negative outcomes alongside successes.

## 4. Immediate backlog and unresolved decisions

1. Preserve the [physical baseline](m4-physical.md) and its placement-specific rejections. Repeat timings before using them for placement predictions.
2. Collect the reverse link profile and laptop first-token times from the laptop capture.
3. The [32B capacity trial](m4-capacity.md) rejected CUDA → Vulkan at cut 22. The three-stage CPU control passed on the physical pair. CUDA middle spans and four Vulkan-first prefill cuts failed. Preserve each exclusion. The [kernel investigation](m4-drift.md) is closed. Offline CUDA reproduced both boundary maxima for all three physical middle spans. Defer further sweeps and require a bounded quality comparison before changing eligibility. Aggregate resident-memory capacity needs a still larger artifact. Proceed with M5 independently.
4. Complete CPU thread/core-class profiling and production battery-sharing policy. Continue work on profile freshness, admission margins and model-family expansion. Persistent pairing and project licensing are covered by M5 and M7.
