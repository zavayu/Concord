# Concord experimental installation

These unsigned test archives are for private evaluation. Concord's original
code is licensed under Apache-2.0. See LICENSE, NOTICE and notices/ for
the terms and dependency inventory. No model, state or credentials are
included. Use only packages obtained through a trusted channel.

## Install

Use Windows x64 with the MSVC x64 runtime or Ubuntu 24.04 x86-64 and
an AVX2-capable CPU. Windows Vulkan also requires a compatible driver.
Use the archive built for this OS. Compare its SHA-256 to the separate
checksum before extracting. Use `Get-FileHash` on Windows or
`sha256sum -c <archive>.sha256` on Linux. Obtain the expected checksum
from a trusted source. A checksum alone does not authenticate a publisher.

Extract the entire ZIP into a new user-controlled directory. Keep the
workers directory beside the executable. On Linux use unzip to preserve
executable permissions, then run `sha256sum -c SHA256SUMS` inside it.
On Windows use Expand-Archive and open PowerShell in the extracted folder.

Put a local copy of the [pinned small Qwen GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf)
in a separate models folder on each execution host. Its SHA-256 must be
`74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`.
Other architectures, arbitrary GGUFs and 32B service inference are unsupported.

## Run

On each host use the commands below, replacing the example directory.
Run init once per identity. Set CONCORD_HOME in every shell to override
the per-user default with a private directory. Keep state outside the
installation and model directories. Use a fresh state for migration
from research builds. Never copy identities between hosts.

```sh
./concord init --models "/path/to/models"
./concord config show
./concord serve
```

The API defaults to IPv4 loopback on port 8080. From a second shell run

```sh
./concord models list
echo "What is a mutex?" | ./concord run qwen2.5-0.5b-instruct-q4_k_m
./concord status
./concord benchmark qwen2.5-0.5b-instruct-q4_k_m
```

Use `./concord explain <request-id>` to inspect a completed request or
`./concord cancel <request-id>` to cancel active work. Only the 64 most
recent finished traces are retained. The client-key command writes a
secret to stdout. Capture it directly in an application for bearer
authentication. Never paste it into command arguments or shared logs.

## Example settings

The default CPU configuration allows 1024 MiB each of host and device
memory, retains idle ranges for 120 seconds and uses HTTP port 8080.
For a shared workstation with a different local port and shorter retention,
stop the daemon and run these commands in the same state directory.

```sh
./concord config set port 8181
./concord config set host_mib 1024
./concord config set retain_secs 30
./concord config show
./concord serve
```

Use the new port in your SDK base URL. For a Windows Vulkan bundle set
`pool` to `Vulkan` and `device_mib` to the local allowance before serving.
Each daemon advertises one pool. Keep the CPU worker installed for
tokenization and reference checks. A zero retention time disables reuse.

## Pair

1. Stop the daemon with Ctrl+C. Set a fixed private interface and TCP port
   with `./concord config set peer <private-ip:port>` and restart it. The
   public HTTP API remains loopback only. Use trusted networks and hosts.
2. By default paired machines can use discovered models. Before pairing,
   use `./concord models share <model> LocalOnly` to restrict a model.
   Run `./concord peers discover` on both hosts to check LAN visibility.
   Multicast is optional. It grants no trust.
3. Run `./concord peers export` on each machine. Transfer each public
   contact JSON privately to the other machine. Verify the entire
   fingerprint independently on the originating console. On Windows run
   `Get-Content -Raw peer.json | ./concord peers pair <verified-fingerprint>`.
   On Linux use `./concord peers pair <verified-fingerprint> < peer.json`.
   Repeat in both directions. Use `peers list` to verify and `peers revoke`
   with a fingerprint to withdraw trust.
4. Repeat run with `--mode remote` or `--mode partitioned` and inspect the
   trace. Both peers must permit the model for split execution.

## Troubleshooting and migration

- Missing model: check the digest, model roots, sharing rules and
  `./concord models scan`. Empty roots are valid for a coordinator.
- Unreachable peer: compare endpoints and pins, verify both nodes use
  protocol 6 and check battery policy. Re-enroll after an address change.
- Missing worker: extract the complete matching archive. Use
  `./concord config set pool Cpu` and restart for CPU operation.
  Vulkan requires a bundle containing workers/vulkan.
- HTTP 422: reduce context or output length, check available capacity
  and retry with automatic placement. HTTP 429 indicates a busy queue.
- Upgrade by stopping the daemon, backing up private state securely
  and extracting into a new directory. Keep the worker and service
  versions together. To roll back, restore both the previous build and
  its matching state while stopped. Never run two copies of one identity.
