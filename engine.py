"""Concord distributed inference service. Run python engine.py --help."""
import argparse
import asyncio
import json
import math
from pathlib import Path
import re
import secrets
import time

import aiohttp
from aiohttp import web

from native import Native, auth, url
from placement import CTX, MODEL, TAIL, rank


def validate(data):
    if not isinstance(data, dict) or data.get("model") != MODEL:
        raise ValueError("use model " + MODEL)
    unsupported = set(data) - set("model messages stream max_tokens temperature seed mode target timeout".split())
    if unsupported or data.get("stream") is not True:
        raise ValueError(f"stream:true required; unsupported fields {sorted(unsupported)}")
    messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages required")
    size = 32
    for m in messages:
        if (not isinstance(m, dict) or set(m) != {"role", "content"}
                or m["role"] not in ("system", "user", "assistant")
                or not isinstance(m["content"], str)):
            raise ValueError("expected text messages with role and content")
        size += len(m["content"].encode()) + 12
    for k, default, lo, hi, integer in [
            ("max_tokens", 128, 1, 1024, True), ("seed", 42, 0, 2147483647, True),
            ("temperature", 0, 0, 2, False), ("timeout", 120, .001, 600, False)]:
        v = data.setdefault(k, default)
        if type(v) not in (int, float) or integer and type(v) != int or not lo <= v <= hi:
            raise ValueError(f"invalid {k}, expected {lo}..{hi}")
    if size + data["max_tokens"] > CTX:
        raise ValueError("context exceeds conservative byte budget of 2048; shorten messages")
    if data.get("target") is not None and not isinstance(data["target"], str):
        raise ValueError("invalid target")
    if data.get("mode", "auto") not in ("auto", "local", "remote", "partitioned"):
        raise ValueError("invalid mode")
    return math.ceil(size/3)


async def check(response):
    if response.status != 200:
        raise RuntimeError(f"upstream HTTP {response.status}, check key, worker and request limits")


class Engine:
    def __init__(self, path):
        self.path = Path(path)
        self.cfg = json.loads(self.path.read_text())
        self.node = Native(self.cfg)
        self.last = self.plan = None
        self.seen = {}
        self.history = {}
        self.busy = False
        self.partner = None

    async def lifecycle(self, app):
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as session:
            self.http = session
            try:
                yield
            finally:
                self.node.stop()

    async def probe(self, peer):
        name = peer["id"]
        try:
            async with asyncio.timeout(4):
                headers = auth(Path(peer["key"]).read_text().strip())
                before = time.monotonic()
                async with self.http.get(url(peer["port"], "/status"), headers=headers,
                                         timeout=aiohttp.ClientTimeout(sock_connect=.8)) as r:
                    if r.status == 400:
                        raise ValueError((await r.json()).get("error", "inventory failed"))
                    await check(r)
                    n = (await r.json())["nodes"][0]
                if n["loaded"] == "local/"+name:
                    n["loaded"] = "remote/"+name
                if n["id"] != name:
                    raise ValueError("identity mismatch")
                start = time.monotonic()
                async with self.http.get(url(peer["port"], "/ping"), headers=headers) as r:
                    await check(r)
                    await r.read()
                n.update(rtt=time.monotonic()-start, mib_s=peer.get("mib_s", 12),
                         probe_s=start-before)
                if n["mib_s"] <= 0:
                    raise ValueError("mib_s must be positive")
                self.seen[name] = n["last_seen"] = time.time()
                if "limit" in peer:
                    n["limit"] = min(n["limit"], peer["limit"])
                return n
        except Exception as exc:
            return dict(id=name, error=str(exc) or type(exc).__name__, last_seen=self.seen.get(name))

    async def inventory(self):
        cfg = json.loads(self.path.read_text())
        peers = cfg.get("peers", []) if self.cfg["role"] == "gateway" else []
        by_id = {p["id"]: p for p in peers}
        if len(peers) != len(by_id) or self.cfg["id"] in by_id:
            raise ValueError("duplicate node id")
        nodes = list(await asyncio.gather(self.node.status(), *map(self.probe, peers)))
        nodes[0]["limit"] = cfg["limit"]
        return nodes, by_id

    @web.middleware
    async def guard(self, request, handler):
        expected = auth(self.node.token)["Authorization"]
        if not secrets.compare_digest(request.headers.get("Authorization", "").encode(), expected.encode()):
            return web.json_response({"error": "unauthorized"}, status=401)
        try:
            return await handler(request)
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)
        except Exception as e:
            return web.json_response({"error": str(e) or type(e).__name__}, status=503)

    async def status(self, request):
        nodes, _ = await self.inventory()
        return web.json_response(dict(nodes=nodes, busy=self.busy, plan=self.plan,
                                      last=self.last, measurements=self.history))

    async def serve(self, request):
        if self.busy:
            return web.json_response({"error": "busy, retry later"}, status=429)
        self.busy = True
        self.plan = None
        start = time.monotonic()
        metrics = self.last = {}
        out = None
        active = False
        try:
            if request.path == "/rpc":
                n = await self.node.status()
                if min(n["limit"], json.loads(self.path.read_text())["limit"]) < TAIL:
                    raise ValueError("insufficient RPC budget")
                load = await self.node.prepare(self.http, "partitioned/"+n["id"], rpc=True)
                return web.json_response(dict(load=load, pid=self.node.proc.pid))
            data = await request.json()
            prompt = validate(data)
            timeout = data.pop("timeout")
            mode = data.pop("mode", "auto")
            target = data.pop("target", None)
            async with asyncio.timeout(timeout):
                nodes, peers = await self.inventory()
                if nodes[0]["loaded"] and nodes[0]["loaded"].startswith("partitioned/"):
                    # A restarted RPC server cannot resume the old native session.
                    if not any(n.get("loaded") == nodes[0]["loaded"] and
                               self.partner == (n["id"], peers[n["id"]]["rpc"], n["pid"])
                               for n in nodes[1:]):
                        self.node.stop()
                        nodes[0]["loaded"] = None
                self.plan = rank(nodes, prompt, data["max_tokens"], self.history, mode, target)
                chosen = self.plan["chosen"]
                if not chosen:
                    metrics["error"] = self.plan["reason"]
                    return web.json_response(self.plan, status=503)
                key = chosen["key"]
                kind = chosen["mode"]
                name = chosen["participants"][-1]
                metrics.update(key=key, warm=chosen["warm"])
                peer = peers.get(name)
                headers = auth(self.node.token)
                endpoint = url(self.cfg["native"], "/v1/chat/completions")
                load = 0
                if peer:
                    remote = auth(Path(peer["key"]).read_text().strip())
                    if kind == "remote":
                        if self.node.loaded == "partitioned/"+name:
                            self.node.stop()
                        headers = remote
                        endpoint = url(peer["port"], "/v1/chat/completions")
                        data["timeout"] = timeout
                    else:
                        active = True
                        async with self.http.post(url(peer["port"], "/rpc"), headers=remote) as r:
                            await check(r)
                            rpc = await r.json()
                        partner = (name, peer["rpc"], rpc["pid"])
                        if partner != self.partner or rpc["load"]:
                            self.node.stop()
                        self.partner = partner
                        load += rpc["load"]
                if kind != "remote":
                    active = True
                    load += await self.node.prepare(self.http, key,
                        peer=peer["rpc"] if peer else None)
                    data["cache_prompt"] = False
                async with self.http.post(endpoint, headers=headers, json=data) as r:
                    await check(r)
                    load = float(r.headers.get("X-Load", load))
                    metrics["load"] = load
                    out = web.StreamResponse(headers={"Content-Type": "text/event-stream",
                        "Cache-Control": "no-store", "X-Plan": key, "X-Load": str(load)})
                    await out.prepare(request)
                    timings = {}
                    async for line in r.content:
                        if not line.startswith(b"data: "):
                            continue
                        if line.strip() == b"data: [DONE]":
                            break
                        event = json.loads(line[6:])
                        if "error" in event:
                            raise RuntimeError("upstream interrupted")
                        if event["choices"][0]["delta"].get("content"):
                            metrics.setdefault("ttft", time.monotonic()-start)
                        timings.update(event.get("timings", {}))
                        await out.write(line+b"\n")
                    else:
                        raise RuntimeError("stream ended before DONE")
                    metrics.update(timings)
                    h = self.history.setdefault(key, {})
                    if load:
                        h["load"] = load
                    if timings.get("predicted_n", 0) >= 4:
                        h["decode"] = timings["predicted_per_token_ms"]/1000
                        h["rtt"] = next(n["rtt"] for n in nodes if n["id"] == name)
                    if timings.get("prompt_n", 0) > 0:
                        h["prefill"] = timings["prompt_per_token_ms"]/1000
                    await out.write(b"data: [DONE]\n\n")
                    return out
        except (Exception, asyncio.CancelledError) as exc:
            if active:
                self.node.stop()
            metrics["error"] = str(exc) or type(exc).__name__
            if isinstance(exc, asyncio.CancelledError):
                raise
            if out is None:
                if isinstance(exc, TimeoutError):
                    return web.json_response(metrics, status=504)
                raise
            await out.write(b'data: {"error":"generation interrupted"}\n\n')
            return out
        finally:
            metrics["total"] = time.monotonic()-start
            self.busy = False

    async def info(self, request):
        return web.json_response({"object": "list", "data": [{"id": MODEL, "object": "model"}]})

    def app(self):
        app = web.Application(middlewares=[self.guard], client_max_size=65536)
        app.cleanup_ctx.append(self.lifecycle)
        app.router.add_get("/status", self.status)
        app.router.add_get("/ping", self.info)
        app.router.add_get("/v1/models", self.info)
        app.router.add_post("/v1/chat/completions", self.serve)
        if self.cfg["role"] == "worker":
            app.router.add_post("/rpc", self.serve)
        return app


def main():
    parser = argparse.ArgumentParser(description="Concord distributed inference service")
    parser.add_argument("action", choices=["init", "serve", "status", "ask"])
    parser.add_argument("config")
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--mode", default="auto")
    parser.add_argument("--target")
    parser.add_argument("--tokens", default=128, type=int)
    args = parser.parse_args()
    c = json.loads(Path(args.config).read_text())
    if not re.fullmatch("[A-Za-z0-9_-]+", c["id"]):
        parser.error("invalid node id")
    if args.action == "init":
        with open(c["key"], "x") as f:
            f.write(secrets.token_urlsafe(32))
    elif args.action == "serve":
        web.run_app(Engine(args.config).app(), host="127.0.0.1", port=c["port"],
                    handler_cancellation=True, access_log=None)
    else:
        async def client():
            async with aiohttp.ClientSession(headers=auth(Path(c["key"]).read_text().strip())) as s:
                if args.action == "status":
                    async with s.get(url(c["port"], "/status")) as r:
                        print(json.dumps(await r.json(), indent=2))
                    return
                data = dict(model=MODEL, stream=True, mode=args.mode, target=args.target,
                            max_tokens=args.tokens, messages=[dict(role="user", content=args.prompt)])
                async with s.post(url(c["port"], "/v1/chat/completions"), json=data) as r:
                    if r.status != 200:
                        raise SystemExit(await r.text())
                    print(r.headers["X-Plan"])
                    async for line in r.content:
                        if line.strip() == b"data: [DONE]":
                            print()
                            return
                        if line.startswith(b"data: "):
                            event = json.loads(line[6:])
                            if "error" in event:
                                raise SystemExit(event["error"])
                            print(event["choices"][0]["delta"].get("content") or "", end="", flush=True)
                    raise SystemExit("stream interrupted")
        asyncio.run(client())


if __name__ == "__main__":
    main()
