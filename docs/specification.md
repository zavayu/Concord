# Concord engineering specification

Revision 0.1 · 2026-12-16 · First native release

This document defines target behavior. “Must” denotes acceptance criteria, “should” a preference and “may” an option. Numeric defaults, algorithms and wire fields are proposed starting points to validate. See [contracts](contracts.md) for interfaces and [delivery plan](implementation.md) for evidence. The [CPU reference](m0.md), [selective CPU stages](m1.md), [supervised workers](m2.md) and [authenticated loopback peers](m3.md) run locally. The [desktop Vulkan checkpoint](m4.md) covers a single discrete AMD GPU. The [laptop CUDA checkpoint](m4-laptop.md) covers a separate NVIDIA GPU, AC/battery measurements and single-host split tests. Physical cross-GPU qualification and combined capacity remain open. The [IPC experiment](../ipc-bench/README.md) remains separate.

## 1. Product contract

A user selects an exact language model. Concord finds the fastest feasible way to run it across trusted personal computers. The client connects to its own machine. Remote access to a stronger device and running a model larger than any one device can hold are equally important.

| ID | Required outcome |
|---|---|
| C1 Fidelity | Preserve artifact digest, quantization, effective context, chat template, sampler and generation limits across placements. Reject unsupported settings and ambiguous identities. Never silently substitute, truncate or requantize. |
| C2 Placement | Automatically choose local, remote or partitioned execution. Support overrides for diagnosis. A split runs distinct ranges of one forward pass on at least two computers. |
| C3 Capacity | Generate using resident weights for a model that no individual participant can hold alone. Prove this with physical memory measurements. |
| C4 Performance | Minimize predicted completion time among feasible plans. Slow valid plans remain eligible even below one token/s. Explain estimates and compare with actual results. |
| C5 Independence | Every peer can coordinate and execute. Local inference works offline. No permanent master, account, hosted inference or mandatory cloud control plane. |
| C6 Authority | Each peer controls its own resources and sharing. Concurrent coordinators cannot double-book capacity. Lost coordinators cannot hold resources indefinitely. |
| C7 Operations | Stream, cancel, queue, report health and recover from failures. Provide a CLI and OpenAI-compatible subset on Windows and Linux. |

**Initial scope.** Single-owner trusted computers, Windows and Linux x86-64, dense decoder-only text GGUF, CPU and discrete GPU memory. One active generation per participating node with queued requests. Many candidates may join. Start with one or two executors and generalize to validated longer chains. Report any supported chain or search limit explicitly.

**Deferred.** Disk-backed inference, automatic weight distribution, live migration, replicated KV, tensor parallelism, speculative decoding, intelligent concurrency and continuous batching, priorities, graphical dashboard, native NAT traversal, macOS/Metal, other architectures and direct application integrations. No performance floor, per-prompt hardware selection or mandatory session hint.

## 2. Architecture

```text
Client → loopback HTTP → Rust daemon on origin (request coordinator)
                           │ encrypted peer control and data
                 ┌─────────┴─────────┐
              Rust peer A         Rust peer B
               ↕ local IPC         ↕ local IPC
              C++ worker A        C++ worker B
              GGUF → CPU/GPU      GGUF → CPU/GPU
```

The coordinator may be A, B or neither. Every computer runs the same service. Roles belong to a request. An origin without the model can still run the entire request remotely.

| Component | Responsibilities |
|---|---|
| Rust daemon | API, CLI operations, peer discovery, authentication, transport, model registry, profiles, policy, leases, queue, supervision and diagnostics |
| Rust planner | Deterministic pure function over immutable snapshots. No I/O or allocations of execution resources while scoring |
| C++ worker | Pinned llama.cpp/ggml derivative, GGUF metadata, selective loading, CPU/GPU execution, KV storage, templating, tokenizer and sampling |
| Local IPC | Persistent processes, private control channel and bounded shared-memory tensor slots. Direct FFI remains a benchmark reference |
| Peer transport | Rust owns network framing, encryption, backpressure and cancellation. No native network listener |

Keep upstream patches reviewable and separable. Adapt [Prima.cpp's Qwen loader](https://github.com/OpenCPIL/prima.cpp/blob/288df6a2cc2120387e12d6f40798f30cc525c9ea/src/llama.cpp#L7475-L7545) and [KV ownership](https://github.com/OpenCPIL/prima.cpp/blob/288df6a2cc2120387e12d6f40798f30cc525c9ea/src/llama.cpp#L3918-L3975) to a pinned, tested llama.cpp revision. The [Prima paper](https://arxiv.org/abs/2504.08791) motivates subset selection and memory-aware placement. Start with resident contiguous ranges to minimize crossings. The [retired RPC path](retirement.md) sent weights at initialization.

## 3. Model registry

1. Watch configured roots, rescan on startup and periodically reconcile missed notifications. Stay inside approved roots. Reject escaping links, partial downloads, malformed offsets, out-of-bounds tensors and unsupported architectures. Explain failures locally.
2. Parse GGUF asynchronously. Cache SHA-256 by stable file identity, size and modification metadata. Invalidate on change. Verify against the trusted index at load and hold stable file handles or abort on replacement. Avoid repeated full scans on warm requests.
3. Start with one complete single-file GGUF per executor. Use `sha256:<hex>` as canonical identity. Resolve human aliases only when unambiguous. Record architecture, variant, quantization, tensor sizes by layer, vocabulary, template digest, supported context and runtime compatibility. Reject multipart sets until ordered manifests exist.
4. Advertise filtered metadata only to authorized peers. Never send local paths or model weights. Every executor including an embedding/output owner must have the identical artifact. A coordinating client without it can still list and run it.
5. Support shared (default inside configured roots), local-only, restricted allowlist and disabled. Apply the most restrictive applicable rule. Shared permits only paired peers. Enforce visibility and execution separately at discovery, reservation and load. Withdraw metadata on policy change, removal, expiry or disconnect.
6. Distinguish visible, supported, feasible now and busy. A warm placement needs matching weights, ranges, backend, context configuration and build. Weight residency gives no automatic credit for cached conversation state.

## 4. Inventory, accounting and owner policy

Each peer publishes a versioned snapshot with stable pseudonymous identity, incarnation, capabilities, effective policy, health, memory pools, resident ranges and current load. Profile each CPU and GPU separately. Include backend, operator support, architecture, logical cores and classes, device ID, free and installed memory, host-device link, timestamps and measurement source. Unknown values remain unknown. Require a conservative configured budget plus local admission checks if reliable free memory is unavailable.

A physical pool has one accounting owner. A GPU exposed by two backends is one device. Integrated graphics and system RAM may share a pool. Include host staging and workspaces for GPU plans. Combine memory across peers only through actual tensor placement.

**Proposed per-pool accounting in bytes**

```text
policy_remaining   = configured_cap − live_Concord_bytes − pending_unallocated_bytes
physical_remaining = observed_free − OS_headroom − pending_unallocated_bytes
allocatable        = max(0, min(policy_remaining, physical_remaining))
```

Observed free already excludes live allocations. Never count committed bytes as pending. Reserve incremental demand after exact residency reuse. Reclaim idle buffers before crediting reclaimed space. Recheck peak demand at commit. A mapping alone cannot prove residency. Swap and repeated page faults cannot supply missing capacity.

Count exact tensor storage, unique shared tensors, backend repacking, alignment, KV, scratch, loading peaks, staging, IPC slots, driver overhead and safety margin. For standard attention with equal K/V widths, estimate one sequence as `2 × local_layers × context_tokens × KV_heads × head_dim × bytes_per_element`. Use actual layouts, padding and distinct widths where needed. Reserve for requested context and prefill chunk size. Reject overlong prompts explicitly.

**Proposed automatic defaults**, locally adjustable and visible in status:

| Resource | Starting behavior |
|---|---|
| System RAM | Leave the larger of 2 GiB or 15% installed memory free |
| Discrete VRAM | Leave the larger of 512 MiB or 10% free per device. Increase margin under display pressure |
| CPU | Leave one logical thread free when possible. Benchmark thread counts and hybrid core classes |
| GPU | Permit idle capacity. Reevaluate under load, power or thermal changes |
| Battery | Decline new work for other coordinators by default. Keep local requests subject to local limits |
| Residency | Reclaim idle KV before weights. Evict unused weights under pressure or after adjustable inactivity |

Owner policy can make a plan infeasible. Reevaluate between requests. Emergency pressure may interrupt explicitly. Never migrate a live generation silently.

## 5. Execution and automatic scheduling

**Local** uses only the origin, including CPU/GPU combinations. **Remote** runs the complete model on one other authorized node. **Partitioned** exchanges intermediate activations between nodes executing consecutive transformer blocks. Independent calls and CPU/GPU splits on one host do not count as distributed execution.

Prefer one contiguous span per node with contiguous device subranges. Evaluate endpoint order. Assign embeddings, final normalization, projection and sampling explicitly. Returning a final hidden state to an output owner may save a large logits transfer. Account for tied weights, duplicated allocations and return links. Each stage owns KV for its blocks only.

### Decision procedure

1. Validate model, template, limits and context. If the coordinator lacks a tokenizer, obtain exact token counts from an authorized selected executor before final admission. Rank provisionally using length estimates. Avoid broadcasting prompt text to candidate peers.
2. Exclude stale, unreachable, incompatible, disallowed and over-budget candidates. Distinguish busy resources from impossible requests. Overrides retain all checks.
3. Evaluate single devices, CPU/GPU mixtures, ordered peer subsets and legal layer boundaries. Use prefix sums for costs. Exhaust small cases, including both two-peer orders. For larger searches use dynamic programming or bounded search. Report truncation and widen feasibility search before declaring failure. Search exhaustion is distinct from proven infeasibility.
4. Minimize predicted seconds. Break ties by fewer network crossings, lower preparation cost, then stable plan ID. Emit score components, profile provenance, uncertainty, rejection reasons and runner-up. Acquire reservations and replan if invalidated.
5. Record actual timing and prediction error. Reassess for the next request. A newly connected peer never gets layers solely because it has spare memory.

### Proposed cost model

```text
request = queue_delay + startup_critical_path + prefill + decode + control
startup = eviction + local_reads + upload + initialization + KV_rebuild
prefill = sum(stage_prefill) + sum(prefill_boundary_cost)
decode  = expected_new_tokens × (sum(stage_decode_per_token) + sum(step_boundary_cost))
boundary_cost = staging + IPC + one_way_delay + payload_bytes / effective_bytes_per_second
```

Combine parallel loads by critical path and account for shared storage. Avoid charging replay twice. Count each real crossing, including return state or sampled IDs. A full RTT covers a request/reply pair. Use measured directional estimates or mark RTT/2 uncertain. Never add communication already included in an end-to-end profile. Model prefill by chunk and decode by growing context. Output estimates stay within the requested maximum. There is no network weight distribution term.

**Calibration.** Measure sustained layer prefill and decode, special operators, disk reads, device transfers, shared-memory exchange, RTT, jitter and throughput. Key by hardware, backend build, quantization, shapes, batch and context bucket. Keep sample count, age and dispersion. Refresh after driver, power and thermal changes. Use conservative priors and update from successful comparable samples. Track failures separately.

**Sessions.** First request optimizes completion including setup. Later requests can use optional session IDs or content-free activity, recency, context and output lengths. Never assume two callers share KV. Reuse requires matching authorization, token prefix, template, positions, ranges and execution state. With weak evidence assume a single request. Extra setup S seconds and savings d positive seconds/token break even after S/d additional tokens. For example, 60 seconds and 50 ms/token require 1,200 more tokens. Include eviction and replay costs. Prepare local weights only with spare reserved capacity, cancel preparation under pressure and switch between requests. Track forecast errors and require gains exceeding measured uncertainty to avoid oscillation.

## 6. Operability

Every request should explain what ran, where, why, how fast and which constraints mattered. Default diagnostics omit prompts, output, activations, credentials, private addresses and absolute paths. Aggregate performance profiles stay local with reset and retention controls. No mandatory telemetry. The release must pass the physical capacity and correctness gates in the [implementation plan](implementation.md).
