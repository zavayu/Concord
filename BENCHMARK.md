# Concord Windows loopback results · December 15, 2026

Run `.venv/Scripts/python bench.py` after setup. This writes detailed snapshots to ignored `results.local.json`. The published [sample](results.json) omits process IDs, host timestamps, exact OS build and live device memory inventory. The test uses temporary keys and configurations on 127.0.0.1 ports 28730–31 and 28740–41. Use the supplied JSON templates unchanged. Run without Python optimization so assertions are active.

One Windows 11 Home host, Ryzen 7 7800X3D (8 cores, 16 logical), 31,908 MiB visible RAM, AMD Radeon RX 9070 XT (Vulkan0, 16,304 MiB reported). Python 3.14.0, [locked packages](requirements.txt), llama.cpp b13358. Names laptop and desktop are process labels. Both use the same host RAM. No SSH, Wi-Fi, second PC or RX 7800 XT measurements.

All requests used identical Qwen2.5 0.5B Instruct Q4_K_M, 2048 context, seed 42, temperature zero, 39 prompt tokens (“Write a paragraph about the ocean and its wildlife.” plus template) and 32 generated tokens. Prompt reuse disabled, cache_n zero. Cold means new native processes including default warmup, potentially warm OS file and driver caches. Python processes and model verification already complete. One cold observation per mode and medians of three warm requests. Milliseconds except final column.

| Path | Cold load | Cold TTFT | Cold total | Warm TTFT | Warm total | Warm decode tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Gateway CPU alone | 575 | 634 | 855 | 58 | 277 | 141.6 |
| Worker Vulkan | 1092 | 1486 | 1555 | 327 | 399 | 432.0 |
| CPU + RPC Vulkan | 1716 | 2245 | 2390 | 373 | 516 | 216.0 |
| Direct llama-server Vulkan | 1146 | 1189 | 1257 | 7 | 73 | 472.8 |

Load covers process launch through health including RPC startup for split. TTFT ends at first nonempty text delta and total at DONE on the client. Decode rate comes from llama.cpp predicted_per_second. Native working sets after warm generation were 573 MiB CPU, 717 MiB Vulkan worker and 548 + 136–138 MiB split. These are snapshots excluding Python, not peaks or GPU allocations. An idle local model also stayed resident during remote runs. The Vulkan free estimate barely changed, so don't use it as per-process accounting.

**Interpretation.** Direct Vulkan won. Remote accelerated decode but two fresh device inventories (gateway probe and worker admission) dominated this short request. Local-only skipped peer discovery. These are user-visible deployment paths with different discovery costs. A gateway with peers pays the initial parallel probe even when choosing local. Partitioning cost more than whole-worker serving here. Its primary utility is satisfying tighter placement budgets. Don't extrapolate to large models. Greedy output was stable within each mode. Direct and worker Vulkan agreed, CPU and split each produced different continuations. See raw text for quality limitations.

## Automatic runs

One observation per scenario in sequence after priming the respective mode. Budgets in MiB are simulated policy constraints, times are measured. No OS memory pressure was induced.

| Conditions | Selection | TTFT ms | Total ms | Decode tok/s |
|---|---|---:|---:|---:|
| No worker | Local | 50 | 271 | 140 |
| Home cap 800, peer 2048 | Remote | 341 | 410 | 453 |
| Home 800, peer 700 | Partitioned | 363 | 505 | 219 |
| Both restored to 2048, split resident | Partitioned | 363 | 508 | 214 |
| Worker stopped mid-generation, next request | Local | 1459 | 1683 | 138 |
| Peer removed, local stream cancelled, next request | Local | 654 | 876 | 140 |

The unconstrained decision avoided reloading either whole model. A warm whole GPU would have been faster. History and residency matter. Simulated RTT and a third slow worker are covered separately in test_policy.py. Warm peer HTTP ping was about 0.3–0.4 ms. The benchmark supplies a 500 MiB/s loopback prior, not a throughput measurement.

## Evidence of computation

Inspect the participating node labels and counters in each split row. Process IDs are available in local runs. The RPC process counted 34 graph operations and layer-boundary transfers after cold generation, then 66, 98 and 130 on successive requests. The initial standalone spike emitted these entries from GGML_RPC_DEBUG=2 (addresses removed).

    [graph_compute] device: 0, uid: 30, n_nodes: 380, n_tensors: 543
    [set_tensor] tensor: RPC0[127.0.0.1:50052]#ffn_inp-12#0 [NONE, f32, [896, 1, 1, 1]] ... size: 3.50 KiB
    [rpc_serve_client] GRAPH_RECOMPUTE
    [get_tensor] tensor: result_output [MUL_MAT, f32, [151936, 1, 1, 1]] ... size: 593.50 KiB

The host computes the first blocks. The RPC backend consumes these activations and returns logits to the host sampler. Sizes describe individual observed transfers, not total wire bytes. An additional CPU-to-CPU CLI smoke test returned “The capital of France is Paris.” and counted ten graph operations.

The suite also checks rejected credentials, unknown model, infeasible override, deadline, busy rejection, cancellation, explicit SSE interruption without DONE when the RPC worker exits, hot removal and recovery. Two earlier runs lost a post-request inventory snapshot during a warm split. The exact cause was not isolated. The current build retries a missing Vulkan adapter once, reports worker inventory errors and tests the 504 deadline before streaming during a failed peer probe. The table records the earlier successful run. Short samples and probe variability limit precision.
