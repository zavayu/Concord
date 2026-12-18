# Runtime and peer contracts

Revision 0.1 · Proposed implementation contracts for the [specification](specification.md). Field names, port and timings may change during validation. Version incompatible changes explicitly. See the [M7 source build](m7.md) for the implemented subset and current limits.

## 1. Local service

Bind the client and administrative interfaces to loopback only. Proposed base URL `http://127.0.0.1:8080/v1`. Generate separate scoped client and administrator credentials in OS-protected storage. Require bearer authentication. Keep tokens out of command arguments, logs and URLs. Disallow browser cross-origin access by default. Use an owner-only local control channel for initial enrollment.

| Operation | Contract |
|---|---|
| GET /v1/models | OpenAI list object with canonical IDs, including accessible remote-only models. Never advertise hidden models |
| POST /v1/chat/completions | Text messages with role and content. Support streaming and non-streaming, temperature, top_p, seed, stop and max_tokens. Reject unsupported features explicitly |
| GET /admin/v1/status | Local health, peer age, profiles, backend eligibility, pool budgets, active reservations, queues, warm ranges and failures |
| GET /admin/v1/requests/{id} | Redacted decision trace, participants, predicted components, actual timing and terminal state, subject to retention |
| DELETE /admin/v1/requests/{id} | Idempotent cancellation scoped to authorized requests |

Example request:

```json
{
  "model": "qwen2.5-0.5b-instruct-q4_k_m",
  "messages": [{"role": "user", "content": "Describe ocean currents."}],
  "stream": true,
  "temperature": 0,
  "seed": 42,
  "max_tokens": 64
}
```

An example alias must resolve to one digest. Validate UTF-8, body size, role order, finite numeric values, context and generation limits. Reject unknown model-affecting fields. Optional Concord headers carry mode (`auto`, `local`, `remote`, `partitioned`), allowed peer IDs, session hint, context length and deadline. Do not expose native arguments or file paths. Diagnostic layer overrides require administrator scope. Return request ID and chosen mode in response headers.

For streaming, emit ordered SSE chat completion chunks, a finish reason and `[DONE]` only on success. Respect incremental UTF-8 boundaries and stop strings across chunks. Before output, a bounded retry may select a new valid plan under the original deadline and overrides. After any visible output, send a structured error event if possible, close without success and never replay. Disconnect, explicit cancellation and expiry all trigger the same cleanup. Non-streaming returns one completion with usage.

| HTTP | Example condition |
|---|---|
| 400 / 413 / 422 | Invalid options, body too large, context exceeded or impossible explicit override |
| 401 / 403 | Missing credential or disallowed operation |
| 404 / 409 | Unknown or hidden artifact, ambiguous alias or state conflict |
| 429 | Queue full, with retry guidance |
| 503 | No eligible capacity, offline worker or bounded search exhausted. Include distinct machine-readable reasons |
| 504 | Client deadline exceeded before headers |

Use a stable error object with type, code, human-readable remediation and request ID. Never reveal unauthorized peer details. A transport heartbeat timeout is independent of a generation speed threshold.

### CLI surface

| Command family | Purpose |
|---|---|
| `concord init`, `concord serve` | Initialize local identity and start the daemon |
| `concord peers discover / pair / list / revoke` | Discover, enroll by address or discovery ID, inspect and revoke |
| `concord models list / scan / inspect / share` | Configure roots, inspect digest, feasibility, visibility and warm ranges |
| `concord status`, `concord explain <request-id>` | Show resources, effective policy, plan breakdown and measurements |
| `concord run <model>` | Read prompt from stdin by default. Optional mode, peer, context, seed and generation flags |
| `concord cancel <request-id>` | Cancel pending or active work |
| `concord benchmark` | Run synthetic workload suites and export a reviewed, redacted report |
| `concord config show / set` | Inspect and change validated local settings. Report restart requirements |

List entries separated by slashes denote subcommands. Support machine-readable JSON, stable exit classes and human-readable diagnostics on stderr. Proposed config groups are identity references, approved interfaces, explicit peer routes, model roots, sharing rules, device budgets, power policy, queue limits, timeouts and retention. Validate changes atomically. Preserve the previous valid config on failure.

## 2. Discovery and trust

Assume a hostile LAN, untrusted advertisements and accidental misconfiguration. Authorized compute peers can inspect sensitive inputs or activations and can misreport results. Trust only computers the owner controls. Compromised endpoints and malicious administrators are outside the protection boundary.

1. Generate a persistent device key using an established library. Store the private key in OS-protected storage. Derive a stable node ID from the public key. Use a fresh incarnation identifier per daemon start.
2. Advertise a minimal mDNS service on approved LAN interfaces only. Include a protocol version and rendezvous endpoint. Avoid model names, personal device names, credentials and resource details. Discovery supplies a candidate address only.
3. For remote routes accept an explicit private address over Tailscale, WireGuard or equivalent. Do not assume multicast crosses overlays. Pin identities independent of address. Prefer the measured best authenticated path. Do not expose public listeners, open firewall ports or implement relay infrastructure.
4. Pair only in an explicit time-limited enrollment window. Proposed bootstrap uses mutual out-of-band comparison of complete fingerprints or QR exchange and confirmation on both devices. A short code requires a reviewed authenticated pairing protocol. Never trust a public key solely because it arrived at the advertised address. Reject unexpected key changes.
5. Use mutually authenticated encrypted transport for every subsequent peer message, including on overlays. Proposed baseline is TLS 1.3 using a maintained Rust library with enrolled identities. Require compatible versions, bounded frames, session binding and authenticated participants. Never disable verification for convenience.
6. Revocation stops new work, tears down connections, interrupts affected requests and removes inventory. Key rotation requires re-enrollment. Enforce sharing on the owner for every request. No shell, remote file access, arbitrary native graph commands or model upload.

The coordinator and each executor must be paired. Direct activation links additionally require mutual authorization between adjacent peers. Exclude an untrusted edge. Never infer transitive trust. A coordinator without the model may send text to a selected tokenization peer. Record that disclosure locally and avoid probing unrelated nodes with prompt content.

## 3. Control and execution state

The [M3 loopback protocol](m3.md) introduced enrollment, mutual TLS and direct tensor channels. M4 added private routes and placement-specific GPU qualification. The [M5 implementation](m5.md) introduced wire v3 for filtered inventory deltas, resource queries, prepare, commit and independent renewals. The [M6 scheduler](m6.md) introduced wire v4 for authenticated prompt counts, directional link probes and the prefill flag on worker steps. Current peers require wire v5 for one authenticated inventory and resource inspection. A wire v5 connection that begins with Inspect may carry successive Inspect requests only, with increasing sequence numbers and fresh authorization and telemetry. A closed connection permits one read-only retry on a new authenticated connection. An unavailable artifact returns no telemetry. Rebuild both peers together and rebuild the worker for vocabulary-only counting. Persistent peers store their identity, pins and model rules. The acceptance harnesses remain ephemeral. An owner holds one exclusive generation slot. Heartbeat policy and further production deployment details below are targets for the daemon.

Use a versioned, length-bounded schema. Envelope fields include protocol major/minor, peer incarnation, request ID, attempt, plan digest, message kind and sequence. Reject unknown required features before admission. Authenticate using the connection identity. Never rely solely on a node ID in the payload.

| Operation | Required behavior |
|---|---|
| Hello / inventory delta / ping | Negotiate runtime, model, context, activation and transport support. Sequence inventories and request full refresh on gaps |
| Quote / prepare | Request exact capacity for device spans, special tensors, peak staging and KV. Return a short-lived opaque lease or typed rejection |
| Commit / renew / release | Bind to owner, request, attempt, incarnation and plan. Require matching lease generation. Duplicate delivery must be safe |
| Load / ready | Verify local artifact, allocate, report actual bytes and readiness. No forward pass until every executor is ready |
| Prefill / step / result | Ordered chunk or token position, bounded tensor metadata and payload, sampled token or output delta |
| Cancel / failed / finished | Single terminal state, invalidate slots and dispose of per-request KV before reporting available capacity |

Proposed defaults: heartbeat every 2 seconds, stale after 3 misses, tentative hold 10 seconds, committed lease 30 seconds renewed every 10 seconds. Use local monotonic time and allow independent control traffic during long loads or slow decode. Missed heartbeats remove eligibility. Expired leases fence old requests even after reconnect. Keep last-seen information separate from current health.

```text
received → validated → planning → preparing → committed → loading
                 ↑         ↓           ↓                    ↓
                 └──── queued ← contention                 ready
                                                           ↓
                               finished ← decoding ← prefill
Any live state → cancelled / failed / expired → reclaiming → released
```

Successful completion also reclaims request resources. Retained model allocations become accounted idle residency.

**Contention algorithm.** Serialize admissions at each owner. Acquire tentative reservations in stable node order, fail fast and release all partial holds before waiting. Commit only when every hold is valid. Partial commits may exist transiently. Never begin generation until every commit and readiness acknowledgement arrives. Roll back all on failure, with lease expiry as a backstop. Do not promise atomic network transactions.

Each coordinator maintains bounded FIFO queues with cancellation, deadlines, aging and jittered retry. Compare an available alternative against waiting for a faster busy plan. Queue transient contention only. Return permanent infeasibility immediately. A queued job holds no partial resources. Initial policy allows one active generation per participating node, independent jobs on disjoint peers and one transfer at a time per slot. No global fairness guarantee across disconnected coordinators.

## 4. Layer plan and activation path

A plan fixes artifact and tokenizer identities, build compatibility, sampler owner, effective context, prefill chunking, endpoint owners, ordered half-open block intervals, device pools, precision, link routes and peak reservations. Hash a canonical representation. Validate coverage of [0, layer_count) exactly once in order. Reject gaps, overlaps, inconsistent dimensions and unsupported tensor layouts.

M3 places the head and sampler on the final block owner and returns token IDs and decoded pieces to the origin. The example below illustrates an alternative for a 24-block dense model with tied input/output weights.

```text
Origin C coordinates. A owns tokenizer, embeddings, blocks [0,16), head and sampler.
B owns blocks [16,24). Each node reads its own GGUF and retains its own KV.
C → A    prompt and settings
A → B    hidden states, positions and chunk metadata
B → A    final hidden state(s) needed for projection
A → C    streamed text and finish state
```

A begins the next decode step from its sampled token. During prefill process bounded chunks in order. Cache positions, causal masking, RoPE settings and sequence lengths must agree across stages. For final-token-only generation avoid sending unnecessary per-position logits. Prevent duplicate KV writes by rejecting stale steps and aborting an ambiguous in-flight attempt. Cancelled state is never eligible for prefix reuse.

**Proposed activation format.** Start with contiguous little-endian FP32 for correctness. Specify tensor rank, token count, hidden width, position range, element type, byte count and sequence. Validate products with checked arithmetic before allocation. Negotiate FP16 only after accuracy validation. Keep GGUF quantization unchanged. For width 8,192 one FP32 token is 32 KiB per crossing before overhead. Count both directions and all prefill positions in network profiles.

## 5. Local worker IPC

Start persistent C++ workers under the Rust supervisor. Provide approved local file handles or validated local identifiers, never peer-supplied paths. Control operations include capabilities, inspect, load span, tokenize, prefill, step, project/sample, cancel, unload and shutdown. Keep device contexts, weights and KV private to the worker.

The [M2 implementation](m2.md) uses anonymous Windows mappings or Linux memfd descriptors. Private pipes publish commands and acknowledgements on both platforms. An acknowledgement changes slot ownership only after the supervisor validates the frame. Restrict access to the intended child. One producer and one consumer per slot. Each slot carries version, generation, request, sequence, dtype, dimensions, payload length and state. Synchronize publication with OS primitives. Validate bounds before every use. Only release a buffer after network and accelerator operations complete. Apply backpressure instead of unbounded buffering.

On crash or timeout, fence the generation, cancel downstream work, close handles and reap the worker. Return capacity only after confirming reclamation. Quarantine the device if reclamation fails. Recreate clean buffers for later jobs. One IPC round trip per local span is the goal. Shared host memory does not eliminate GPU staging.

## 6. Diagnostics

Record queue wait, discovery and planning, leases, load, prefill, first nonempty output, inter-token distribution, generated token count, completion, peak RAM/VRAM per pool, network bytes per direction, IPC time, worker errors, observed vs predicted cost and profile age. Separate client-visible TTFT from backend timing. Never persist prompts, generated text, activation buffers or bearer credentials in normal traces. Exports require synthetic fixtures and review. Provide local diagnostic retention limits and removal controls.
