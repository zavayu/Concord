# Retired Python prototype

On 2026-12-16 the fixed-gateway Python prototype was retired at Git tag `prototype/python-rpc-v0` (commit `15e906d`). That snapshot contains its complete tracked source, README, design notes, setup script, example configurations, tests, report and sanitized results. It is historical evidence. Do not base new implementation work or installation instructions on it.

The old implementation used llama.cpp b13358, one Qwen2.5 0.5B Q4_K_M artifact, fixed role assignments and a fixed CPU-to-RPC split. Its loopback run demonstrated real graph execution, interruption and replanning. Simulated admission caps forced some selections. RPC sent weights during initialization. That run established neither physical two-host capacity nor optimal mixed-vendor placement.

The [Rust/C++ benchmark](../ipc-bench/README.md) stays on the active branch. It measures host-memory IPC only. Its historical Windows samples remain useful as a comparison point.

## Recovery

From the active checkout, inspect the snapshot or make an independent disposable copy in a new sibling directory.

```sh
git show prototype/python-rpc-v0:BENCHMARK.md
git clone --no-local --branch prototype/python-rpc-v0 . ../concord-python-reference
```

The clone starts at a detached revision. Follow its README from that directory. A clone of a future remote needs the tag to be available there. Publishing tags is a separate decision. No downloaded models, keys, environments or build products are stored in the tag.

On the development machine the retired working files, local model, Windows binaries, downloads, research notes, caches and logs were also moved under ignored `private/retired-python/`. Keep this folder private. The original ignored Python environment remains at its original path because virtual environments can contain absolute paths. For an offline check on that machine only, change into the retired folder and run `../../.venv/Scripts/python -m unittest -v`. The fresh clone procedure is the portable recovery path.

## Retirement convention

When replacing a working generation, verify the clean baseline, record the revision and limitations, preserve reusable tests, and retire obsolete entry points together. Keep only current instructions on the default branch. Use ignored private storage for local evidence and never commit recovery bundles. Check links, recovery and ignored paths before declaring retirement complete.
