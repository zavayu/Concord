# Concord

Concord is a distributed inference engine for running a chosen language model across trusted computers. The client connects to its own machine. Concord decides whether to use local hardware, another computer, or a layer split across several peers.

**Status · M7 engineering complete · Experimental builds · M4 capacity open.** Concord runs Qwen CPU, desktop Vulkan and laptop CUDA stages. Laptop AC and battery checks passed. Independent workers exchange activations over authenticated connections. Small-model Vulkan/CUDA decoding passed in both orders at qualified cuts. The 32B model passed on the physical pair with both CPUs and desktop Vulkan. The tested 32B CUDA placements failed numerical checks. The automatic planner runs local, remote and split requests. Both physical coordinators met the cold performance target. Laptop-origin warm requests were 16.9% slower than the fastest manual control. The [M7 source build](docs/m7.md) serves text chat and CLI administration on loopback. Both Windows machines coordinated local, remote, split and automatic OpenAI SDK streams and recovered from oversized prompts. Windows and Ubuntu under WSL passed cross-OS CPU pairing. [Private test packages](docs/m7-install.md) are experimental. Release and combined capacity remain open.

## Start here

| Document | Use it to |
|---|---|
| [M0 runbook and evidence](docs/m0.md) | Build the oracle, fetch verified fixtures and check numerical results |
| [M1 runbook and evidence](docs/m1.md) | Verify every layer split and measure isolated stage memory |
| [M2 runbook and benchmarks](docs/m2.md) | Run supervised workers, test crash recovery and compare against direct FFI |
| [M3 authenticated peer tests](docs/m3.md) | Stream a split completion, verify independent processes and inspect traffic |
| [M4 desktop results](docs/m4.md) | Review Vulkan placement and mixed-backend failures |
| [M4 laptop results and desktop handoff](docs/m4-laptop.md) | Review CUDA qualification, AC/battery measurements and remaining physical tests |
| [M4 32B capacity trial](docs/m4-capacity.md) | Rebuild workers and run the pinned large-model controls |
| [M4 kernel and layer diagnostics](docs/m4-drift.md) | Reproduce the offline 32B CPU and GPU comparisons |
| [M4 two-machine test](docs/m4-physical.md) | Pair the desktop and laptop and test both GPU orders |
| [M5 registry and admission](docs/m5.md) | Exercise filtered inventory, LAN discovery, leases and the FIFO queue |
| [M6 automatic placement](docs/m6.md) | Run the scheduler and compare manual and automatic CPU requests |
| [M7 service and CLI](docs/m7.md) | Build the daemon, configure peers and run the OpenAI client checks |
| [Backend decision](docs/m0-backend.md) | Review dependency pins, operator scope and selective-loading patch points |
| [Engineering specification](docs/specification.md) | Understand scope, invariants, placement, resource policy and interfaces |
| [Runtime and peer contracts](docs/contracts.md) | Implement interoperable workers, leases, tensor transport and recovery |
| [Implementation plan](docs/implementation.md) | Pick up the next task and verify milestone exit criteria |
| [Prototype retirement record](docs/retirement.md) | Recover the old Python build or interpret historical results |

The specification governs product behavior. The contracts refine it. The plan tracks delivery. Change these together when a decision changes. Historical documents describe only their tagged revision.

**Next engineering task** — Address the [remaining capacity gate](docs/m4-capacity.md) before public release. See the [M7 exit record](docs/m7.md#m7-exit-record) and [distribution constraints](docs/m7.md#licensing-and-distribution). Track the [warm laptop placement miss](docs/m6.md#m6-disposition) alongside that work. The [kernel investigation](docs/m4-drift.md) is closed. M4 still needs a qualifying two-GPU 32B route and a larger model that fits only when at least two peers contribute memory.

## Contributing

Windows and Linux x86-64 are the initial targets. Keep hardware identifiers configurable. Use synthetic prompts, sanitized reports and example node names. Keep credentials, private addresses, model files, raw traces and personal configurations out of Git. Use `private/` for local work. Review both Git identities, staged changes and commit messages.

This checkout uses an optional Python 3 pre-commit check. On another clone, review `.githooks` and any existing hooks before setting `git config --local core.hooksPath .githooks`. It cannot detect every sensitive value.

Concord's original code is licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for third-party components. Models are separately licensed and excluded from the archives.
