# Concord architecture decisions

The planned Rust CLI will use the command `concord`. The current Python MVP runs through `engine.py`.

## Decision 001 · 2026-12-15

Target single-user Windows x64, one coordinator on the originating computer, N explicitly paired agents, one generation at a time. The desktop actually reports Windows 11 Home, Ryzen 7800X3D and RX 9070 XT. No laptop observed. Python 3.14 available, no native toolchain on PATH.

## Evidence and choice

* [Prima.cpp](https://github.com/OpenCPIL/prima.cpp) supports quantized GGUF, with pipelined disk reads and a hardware-aware ring. Windows is listed as future work. Its Metal/CUDA examples don't establish Windows Radeon support. Porting and securing a cluster runtime would dominate this project. Borrow subset selection from [Halda](https://arxiv.org/abs/2504.08791), omit disk streaming and reject pressure instead.
* [EXO](https://github.com/exo-explore/exo) emphasizes MLX distributed, [Petals](https://arxiv.org/abs/2312.08361) internet swarms and block routing. Interesting discovery and churn handling, neither an established Windows Vulkan GGUF path. Avoid peer discovery and public trust dependencies.
* [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/b13358) MIT, pinned Windows binaries include Vulkan, CPU, HTTP and [experimental RPC](https://github.com/ggml-org/llama.cpp/blob/b13358/tools/rpc/README.md). Verified device enumeration. RPC has real graph execution in ggml/src/ggml-rpc, but unsafe on open networks, chatty and expensive to initialize. Keep native services loopback only on trusted single-user machines. Require SSH key tunnels for cross-host access (explicit port forwarding and host keys, no overlay account or firewall changes by engine). Token-gate Python endpoints. Trust local processes and paired users with all data and compute.

## Sequence and acceptance

1. Spike Qwen2.5 0.5B Instruct Q4_K_M on a local llama-server with half its blocks on a second process over RPC. Check device buffers, graph trace and streamed text. Keep one checksum-pinned model profile throughout.
2. Package verified downloads. Python agent owns native processes, health, limits and warm state. Use local agent also for standalone. Remote whole-model streams via HTTP. Partition from local to one peer, bounded search, fixed split.
3. Coordinator reloads peer inventory each request. Probe health and headroom, reject incompatible or unavailable nodes. Rank by estimated load + prompt and decode time + network penalty, learn from timings. Serialize, bound deadlines, cancel on disconnect. Expose status, plans, model list and streaming chat subset.
4. Test scheduler with controlled constraints. Exercise real sockets, authorization, lifecycle, all modes, failures and automatic replanning. Benchmark matched cold/warm requests, retain evidence and document operator commands, limitations and upstream notices.

## Implementation notes after spike

The [RPC source](https://github.com/ggml-org/llama.cpp/blob/b13358/ggml/src/ggml-rpc/ggml-rpc.cpp) and a live graph trace confirmed activation and output transfers. We use -fit off, exactly one selected RPC device and -ngl 12 on a 24-block model. The gateway CPU handles the initial part even if its whole-model device is Vulkan. The remote process serves CPU or Vulkan. A whole-model worker uses its own HTTP server. Both native roles are mutually exclusive on its native port. A role switch costs a reload. Tensors move once per split load, no on-disk RPC cache. No arbitrary tensor split controls or multi-hop splits.

Admission uses conservative estimates of 1024 MiB whole, 768 head and 640 tail. Qwen has 24 blocks, 2 KV heads, width 64, 2048 positions and two f16 caches (24 MiB). Estimates include weights, workspace and margins. The cap limits estimated placement, not OS allocation. Reserve 512 MiB system RAM beyond admission and 128 MiB GPU slack. Warm plans require incremental space. Vulkan availability is a driver estimate, shared memory may overlap RAM. No paging model, kernel enforcement or external reservation. Limit operation to one gateway and trusted workers. Serialized generation rejects concurrent requests instead of queuing.

placement.py ranks all singletons and home-peer pairs. Minimize startup + estimated input tokens times prefill cost + requested tokens times decode cost + network and repeated admission cost. The cold RPC prior charges 240 MiB of transfer. Approximate decode adds three RTTs and 0.58 MiB per step before calibration. Measured split decode includes network, so only adjust for RTT changes afterwards. Last successful load, prefill and decode (at least four output tokens for decode) replace priors by mode and stable identity in memory. Restart after a hardware change. This is a heuristic, not Halda. It can miss a faster cold worker, overestimate short outputs, or learn noisy timings. No active exploration. Scores omit common initial inventory and some fixed overhead. A new request always refreshes topology. Worker loss interrupts generation and a later request can select a new path.

The paper's Sections 3–4 and Appendices A.7, A.9 and A.15–19 motivate subset selection, explicit KV budgets and independent latency tests. The disk-backed ring, speculative draft process and large heterogeneous testbeds answer different performance questions from this small resident model. Next priorities are physical two-host SSH tests, reducing duplicate device probes without stale admission, measuring real link throughput and adding separately validated larger model profiles.

## Decision 002 · 2026-12-16 · Native process boundary

The next architecture uses Rust for orchestration and networking, with persistent C++ inference workers in separate processes. Exchange activation payloads through bounded local shared memory. Pass commands and completion notifications separately. Keep weights, KV cache and device contexts within the worker. Issue one command per local run of layers to amortize synchronization. On failure invalidate outstanding buffers and reservations before reusing capacity. Preserve direct FFI as a performance reference.

The [Windows benchmark](ipc-bench/README.md) validates the local handoff mechanism. The existing Python MVP remains the operational server. The next comparison should use identical real layer ranges, prompt and decode workloads on each backend and include GPU staging, startup, cancellation and crash recovery.
