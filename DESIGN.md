# Decision 001 · 2026-12-15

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
