# Concord

Concord is a distributed inference engine for running language models across your own computers. Your client connects to a single endpoint on the same machine. Run a whole model here, run it on a paired worker, or split one forward pass between this CPU and a worker. Default placement is automatic. The service supports one verified English/multilingual text model, Qwen2.5 0.5B Instruct Q4_K_M. Expect limited answer quality from a model this small.

[Architecture and plan](DESIGN.md) · [Measured results](BENCHMARK.md) · [Sanitized observations](results.json)

## One PC

Tested on Windows 11 x64 with PowerShell, Python 3.14.0 x64 including the py launcher, curl.exe and tar.exe. Use a private, user-writable checkout. Allow about 1 GB free plus Python. Run from the repository root. No compiler, activation, administrator privileges or inference account needed.

~~~powershell
./setup.ps1
Copy-Item gateway.json home.local.json
.venv/Scripts/python engine.py init home.local.json
.venv/Scripts/python engine.py serve home.local.json
~~~

Setup downloads the [Windows Vulkan build](https://github.com/ggml-org/llama.cpp/releases/tag/b13358) and [GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67), verifies both SHA-256 digests in [setup.ps1](setup.ps1), extracts runtime and installs pinned packages. The server rechecks the 491,400,032-byte GGUF at startup. Keep it immutable while running. Setup can reuse verified files. Stop native services before extracting again. If scripts are disabled, review and run the setup commands interactively.

In another terminal at the same path run

~~~powershell
.venv/Scripts/python engine.py ask home.local.json "Explain why the sky looks blue." --tokens 64
.venv/Scripts/python engine.py status home.local.json
~~~

The first request loads the model. Ctrl+C in the client cancels a stream. Ctrl+C in the server stops it. On later starts repeat only serve. To accelerate standalone execution, inspect `runtime/llama-server.exe --list-devices`, set device to the desired ID such as Vulkan0 in home.local.json and restart that service. CPU is the portable default. Confirm which device is discrete. Shared graphics memory can overlap system RAM. The measured Radeon was a 9070 XT. Check driver and enumeration before relying on other cards. No laptop hardware was observed.

## Pair a worker

Use one gateway per cluster. Both endpoints and native children bind exclusively to IPv4 loopback. Use only dedicated, trusted single-user hosts. On a second Windows PC repeat setup, then

~~~powershell
Copy-Item worker.json desk.local.json
.venv/Scripts/python engine.py init desk.local.json
.venv/Scripts/python engine.py serve desk.local.json
~~~

The template selects Vulkan0. Change to CPU before startup if needed. Each node requires its own complete verified model. For a one-PC demo use a second terminal in the original checkout and skip the second setup, file copy of the key and SSH commands. Both processes can share model.gguf.

For a real LAN or remote connection use an existing key-authenticated SSH service reachable privately (for example through WireGuard). Verify its host fingerprint out of band. Use a trusted account for initial key transfer. From the gateway computer, substitute the SSH destination and actual private checkout path.

~~~powershell
scp owner@desktop-private:C:/Projects/distributed-inference/worker.key ./worker.key
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L 127.0.0.1:8900:127.0.0.1:8900 -L 127.0.0.1:8901:127.0.0.1:8901 owner@desktop-private
~~~

Keep the tunnel running. Use a dedicated forwarding identity restricted to these two destinations with no shell for ongoing service. No public ports, automatic firewall edits or NAT traversal. SSH setup across physical hosts remains unverified.

Replace the empty peers array in home.local.json with the following array. Save the file and run status. Both local ports must forward to the same worker. The second port exposes the worker's native service and is essential for partitioning.

~~~json
[
  {"id":"desktop","port":8900,"rpc":8901,"key":"worker.key","mib_s":12}
]
~~~

~~~powershell
.venv/Scripts/python engine.py ask home.local.json "Explain tides."
.venv/Scripts/python engine.py ask home.local.json "Explain tides." --mode remote --target desktop
.venv/Scripts/python engine.py ask home.local.json "Explain tides." --mode partitioned
.venv/Scripts/python engine.py ask home.local.json "Explain tides." --mode local
~~~

Each node has a stable unique id, API port, native port, private key file, device and admission limit in MiB. Paths are relative to the working directory. For more workers append entries with distinct ids, keys and forwarded port pairs. mib_s is estimated effective throughput in MiB/s, default 12. A peer entry may also lower its limit. Peers and gateway limit are reread on every request. Remove an entry to stop scheduling it. Close the tunnel and revoke SSH access and rotate worker.key to revoke trust. Restart a node after changing its own identity, ports, device or key. Use unique filenames ending in .key and private user ACLs. Init creates a random token and refuses overwrite.

## Client contract

Use base URL `http://127.0.0.1:8800/v1` and the trimmed contents of gateway.key as the bearer token. Only the streaming text subset is supported.

~~~powershell
$headers = @{Authorization = "Bearer " + (Get-Content gateway.key -Raw).Trim()}
Invoke-RestMethod http://127.0.0.1:8800/v1/models -Headers $headers
Invoke-RestMethod http://127.0.0.1:8800/status -Headers $headers | ConvertTo-Json -Depth 10
~~~

POST /v1/chat/completions accepts JSON like

~~~json
{"model":"qwen2.5-0.5b-instruct-q4_k_m","messages":[{"role":"user","content":"Explain tides."}],"stream":true,"max_tokens":128,"temperature":0,"seed":42,"mode":"auto","timeout":120}
~~~

Use system, user and assistant text messages. Optional fields after stream show defaults. max_tokens 1–1024, temperature 0–2, timeout 0.001–600 seconds. The 2048-token context uses a conservative admission bound of UTF-8 bytes plus 12 per message, 32 template allowance and requested output. This can reject some valid longer prompts. Optional target names the final participating node. Unsupported options fail explicitly. No model substitutions, tool calls or conversation store.

X-Plan names the selected path and X-Load reports native startup seconds. Read SSE data JSON choices[0].delta.content, skipping absent or null content. The last chunk includes native timings. Require [DONE] for success. On an error event or premature EOF discard or mark the partial answer. There is no automatic replay. Before streaming expect HTTP 400 for invalid input, 401 for auth, 429 for busy, 503 for unavailable plans or upstream failures, 504 for gateway deadline. Closing the connection cancels work and can discard residency.

GET /status probes live nodes and returns the latest plan, rejection reasons, recent per-plan measurements, last request timings and busy state. Times are seconds except fields named in ms, last_seen is Unix seconds, memory is MiB. Graph and activation counters are cumulative for the RPC process. A loaded partition label on a worker indicates an RPC service that may still be waiting for a head. Both sides must be live for warm reuse. The gateway keeps no prompt history. Model state, KV data and plaintext may exist in process memory. Access logs are disabled. Keep native logs and crash dumps private.

## Safety and troubleshooting

* Treat every local process and SSH forwarding principal as trusted. Native RPC is experimental and unauthenticated. Never expose it to the LAN or Internet, even through a public reverse proxy. SSH encrypts prompts, weights, activations and logits between machines. A paired worker can see sensitive data and influence results. No telemetry or cloud inference. Downloads contact GitHub, Hugging Face and PyPI.
* If a node is absent or rejected, check status, tunnel, matching id and token, port collisions, free memory and device enumeration. A failed probe immediately expires eligibility. If needed remove a dead peer to avoid its timeout. A wrong RPC forward may fail only at load. Avoid simultaneous direct clients on workers.
* On native failure check the pinned archive, graphics drivers and RAM. Use CPU if Vulkan is unavailable. A hard kill can leave a native child alive. Inspect its command line and PID before terminating your own orphan. Do not reuse occupied ports.
* Run `.venv/Scripts/python -m unittest -v` for simulated policy and input tests and `.venv/Scripts/python bench.py` for full real inference. See the benchmark report for prerequisites and limitations.

## Contributing without sharing private data

Use synthetic prompts and example node IDs. Keep pairing material, private network addresses, diagnostic dumps and local captures outside Git. Store personal files in `private/` or use `*.local.json` configurations. Review staged changes with `git diff --cached` and verify both identities with `git var GIT_AUTHOR_IDENT` and `git var GIT_COMMITTER_IDENT` before committing.

To enable the optional Python 3 pre-commit check on a new clone, review .githooks first. Set a repository-local alias and a GitHub noreply address or an alias under the reserved .invalid domain, then run `git config --local core.hooksPath .githooks` if you have no existing hooks. The check flags common secret formats, email addresses and home directories. It cannot detect every sensitive value. Review commit messages and benchmark data manually. Share a clean clone or archive, never the working directory or recovery bundles.

## Upstream software

[llama.cpp and ggml](https://github.com/ggml-org/llama.cpp/blob/b13358/LICENSE) use MIT terms. Keep the release's third-party notices including LLVM OpenMP. [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) is Apache-2.0. Python dependencies include [aiohttp](https://github.com/aio-libs/aiohttp) (Apache-2.0) and [psutil](https://github.com/giampaolo/psutil) (BSD-3-Clause). See installed package metadata for transitive notices. No upstream binaries, model weights or modified vendor sources are committed.
