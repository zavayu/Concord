# Concord

Concord is a distributed inference engine for running a chosen language model across trusted computers. The client connects to its own machine. Concord decides whether to use local hardware, another computer, or a layer split across several peers.

**Status · M3 complete on loopback.** Concord streams real Qwen CPU completions locally, on another authenticated peer or across a forced chain of peers. Windows and Linux tests use separate worker processes on one host. Physical GPU execution, automatic placement and the public API and CLI remain planned.

## Start here

| Document | Use it to |
|---|---|
| [M0 runbook and evidence](docs/m0.md) | Build the oracle, fetch verified fixtures and check numerical results |
| [M1 runbook and evidence](docs/m1.md) | Verify every layer split and measure isolated stage memory |
| [M2 runbook and benchmarks](docs/m2.md) | Run supervised workers, test crash recovery and compare against direct FFI |
| [M3 authenticated peer tests](docs/m3.md) | Stream a split completion, verify independent processes and inspect traffic |
| [Backend decision](docs/m0-backend.md) | Review dependency pins, operator scope and selective-loading patch points |
| [Engineering specification](docs/specification.md) | Understand scope, invariants, placement, resource policy and interfaces |
| [Runtime and peer contracts](docs/contracts.md) | Implement interoperable workers, leases, tensor transport and recovery |
| [Implementation plan](docs/implementation.md) | Pick up the next task and verify milestone exit criteria |
| [Prototype retirement record](docs/retirement.md) | Recover the old Python build or interpret historical results |

The specification governs product behavior. The contracts refine it. The plan tracks delivery. Change these together when a decision changes. Historical documents describe only their tagged revision.

**Next engineering task** — M4 will validate Vulkan and CUDA execution and measure the capacity of two physical computers. The decisive capacity test is a model that fits only when at least two peers contribute memory.

## Contributing

Windows and Linux x86-64 are the initial targets. Keep hardware identifiers configurable. Use synthetic prompts, sanitized reports and example node names. Keep credentials, private addresses, model files, raw traces and personal configurations out of Git. Use `private/` for local work. Review both Git identities, staged changes and commit messages.

This checkout uses an optional Python 3 pre-commit check. On another clone, review `.githooks` and any existing hooks before setting `git config --local core.hooksPath .githooks`. It cannot detect every sensitive value.

Concord is intended for open-source distribution. A project license has yet to be selected. Preserve upstream attribution and resolve licensing before distributing code or binaries.
