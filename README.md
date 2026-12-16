# Concord

Concord is a distributed inference engine for running a chosen language model across trusted computers. The client connects to its own machine. Concord decides whether to use local hardware, another computer, or a layer split across several peers.

**Status · design and validation.** The Rust service and C++ inference worker are planned. The [shared-memory experiment](ipc-bench/README.md) runs today. There is no installable `concord` command yet.

## Start here

| Document | Use it to |
|---|---|
| [Engineering specification](docs/specification.md) | Understand scope, invariants, placement, resource policy and interfaces |
| [Runtime and peer contracts](docs/contracts.md) | Implement interoperable workers, leases, tensor transport and recovery |
| [Implementation plan](docs/implementation.md) | Pick up the next task and verify milestone exit criteria |
| [Prototype retirement record](docs/retirement.md) | Recover the old Python build or interpret historical results |

The specification governs product behavior. The contracts refine it. The plan tracks delivery. Change these together when a decision changes. Historical documents describe only their tagged revision.

**Next engineering task** — establish a reproducible native build and deterministic one-device reference, then prove selective layer loading. The decisive capacity test is a model that fits only when at least two peers contribute memory.

## Contributing

Windows and Linux x86-64 are the initial targets. Keep hardware identifiers configurable. Use synthetic prompts, sanitized reports and example node names. Keep credentials, private addresses, model files, raw traces and personal configurations out of Git. Use `private/` for local work. Review both Git identities, staged changes and commit messages.

This checkout uses an optional Python 3 pre-commit check. On another clone, review `.githooks` and any existing hooks before setting `git config --local core.hooksPath .githooks`. The check accepts GitHub noreply addresses or aliases under the reserved .invalid domain. It cannot detect every sensitive value.

Concord is intended for open-source distribution. A project license has yet to be selected. Preserve upstream attribution and resolve licensing before distributing code or binaries.
