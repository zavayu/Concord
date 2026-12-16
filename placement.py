"""One pinned model. Units are MiB, seconds and tokens."""
MODEL = "qwen2.5-0.5b-instruct-q4_k_m"
SHA = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
CTX = 2048
# Conservative admission estimates incl. workspace and 24 MiB f16 KV.
FULL, HEAD, TAIL = 1024, 768, 640


def rank(nodes, prompt, output, history, mode="auto", target=None):
    home, *others = nodes
    plans = []

    def consider(kind, node):
        split = kind == "partitioned"
        members = [home, node] if split else [node]
        key = kind + "/" + node["id"]
        reasons = []
        warm = all(n.get("loaded") == key for n in members)
        for n in members:
            if "error" in n:
                reasons.append(n["id"] + ": " + n["error"])
                continue
            if n.get("sha") != SHA:
                reasons.append("wrong GGUF")
            head = split and n is home
            size = (HEAD if head else TAIL) if split else FULL
            if n["limit"] < size:
                reasons.append(f"{n['id']} needs budget {size} MiB")
            gpu = not head and n["device"] != "CPU"
            ram = 128 if warm else (512 if gpu else size)
            if n["available"] < ram + 512:
                reasons.append(n["id"] + " RAM reserve")
            if gpu and n["vram_free"] < (128 if warm else size + 128):
                reasons.append(n["id"] + " VRAM reserve")
        plan = dict(key=key, mode=kind, participants=[m["id"] for m in members],
                    rejected=reasons, warm=warm)
        plans.append(plan)
        if reasons:
            return
        # Priors deliberately penalize uncalibrated RPC and its logits transfer.
        gpu = node["device"] != "CPU"
        rtt = node["rtt"]
        h = history.get(key, {})
        load = 0 if warm else h.get("load", 1.5 if split else .8 if gpu else .45)
        decode = h.get("decode", (.015 + 3*rtt + .58/node["mib_s"]) if split
                       else .005 if gpu else .014)
        prefill = h.get("prefill", .002 if split else .0006 if gpu else .0025)
        # The remote agent rechecks resources at admission. The initial
        # concurrent inventory is common to all candidates.
        network = (3*rtt if split else rtt) + node.get("probe_s", 0)
        if split and not warm and "load" not in h:
            network += 240/node["mib_s"]
        if split and "decode" in h:
            decode = max(.001, decode + 3*(rtt-h["rtt"]))
        plan.update(seconds=round(load + prompt*prefill + output*decode + network, 5),
                    load=load, prefill_s_token=prefill, decode_s_token=decode,
                    network=network, measured=sorted(h))
    consider("local", home)
    for n in others:
        consider("remote", n)
        consider("partitioned", n)
    valid = [p for p in plans if not p["rejected"] and mode in ("auto", p["mode"])
             and (not target or p["participants"][-1] == target)]
    best = min(valid, key=lambda p: (p["seconds"], p["key"]), default=None)
    return dict(chosen=best, candidates=plans, mode=mode, target=target,
                reason="minimum predicted seconds among eligible matches" if best
                else "no matching plan; check budget, connection, model and override")
