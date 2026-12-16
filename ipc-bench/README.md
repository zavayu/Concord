# Concord Rust to C++ activation handoff

Run `./ipc-bench/run.cmd` from PowerShell on x64 Windows with Rust MSVC and Visual Studio 2022 Build Tools (C++ workload, Windows SDK). Tested on Windows 11, Ryzen 7 7800X3D, rustc 1.98.1 and MSVC toolset 14.44.35207. Uses only the standard libraries and Win32. Run `./ipc-bench/build/bench.exe` again for clean CSV.

Both paths link the same optimized C++ object. Rust fills a page-file-backed mapping. C++ applies a synthetic in-place FP32 transform. Rust checks a varying output position each round and the entire result after warmup and at the end. The FFI path calls directly. The IPC path wakes a persistent child using an auto-reset event and waits for a matching sequence acknowledgement on a second event. Only one slot is in flight. Unnamed handles are duplicated into the child. No payload serialization or extra staging copy is needed here.

100 warmups per size and path, alternating order, 5,000 timed rounds per path (500 for 4 MiB). Three independent process launches after the initial smoke test. Values below are medians of each run's percentile, in microseconds. Delta subtracts the displayed medians. See run1.csv through run3.csv. Zero-length FFI falls below timer resolution.

| Payload | FFI p50 | IPC p50 | Delta | IPC p99 |
|---|---:|---:|---:|---:|
| Empty | <0.1 | 4.5 | ~4.5 | 12.5 |
| 3.5 KiB | 0.1 | 4.4 | 4.3 | 12.7 |
| 32 KiB | 1.0 | 5.7 | 4.7 | 15.2 |
| 512 KiB | 15.3 | 24.3 | 9.0 | 40.1 |
| 4 MiB | 124.6 | 138.0 | 13.4 | 212.3 |

32 KiB corresponds to one 8,192-wide FP32 vector, 4 MiB to 128 vectors. The measured difference includes scheduling and cache effects. This isolates a warm host-memory exchange. It excludes model computation, process creation, GPU transfers, network transport and concurrent contention. No inference throughput claim follows from this test.
