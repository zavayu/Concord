"""Real sockets, two Python processes and two native backends. Run from repo root."""
import asyncio
import json
from pathlib import Path
import platform
import secrets
import subprocess
import sys
import tempfile
import time

from aiohttp import web, ClientSession
from engine import Engine
from native import Native, auth, url
from placement import MODEL

CHAT = "/v1/chat/completions"
BODY = dict(model=MODEL, stream=True, temperature=0, seed=42, max_tokens=32,
            messages=[dict(role="user", content="Write a paragraph about the ocean and its wildlife.")])


async def child(path):
    engine = Engine(path)
    runner = web.AppRunner(engine.app(), handler_cancellation=True)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", engine.cfg["port"]).start()
    print("ready", flush=True)
    await asyncio.to_thread(sys.stdin.readline)
    await runner.cleanup()


def launch(path):
    p = subprocess.Popen([sys.executable, __file__, str(path)], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "ready"
    return p


def stop(p):
    if p.poll() is None:
        p.communicate("\n", timeout=15)


async def run(tmp):
    home, worker = [json.loads(Path(name+".json").read_text()) for name in ("gateway", "worker")]
    a, b = tmp/"a.json", tmp/"b.json"
    for c, path, port in [(home, a, 28730), (worker, b, 28740)]:
        c.update(port=port, native=port+1, key=str(path.with_suffix(".key")))
        Path(c["key"]).write_text(secrets.token_hex(32))
        path.write_text(json.dumps(c))
    peer = dict(id=worker["id"], port=worker["port"], rpc=worker["native"],
                key=worker["key"], mib_s=500)
    base = url(home["port"], "")
    headers = auth(Path(home["key"]).read_text())
    rows = []
    processes = []
    try:
        processes.append(launch(a))
        async with ClientSession() as s:
            async def status():
                async with s.get(base+"/status", headers=headers) as r:
                    assert r.status == 200, await r.text()
                    return await r.json()

            async def request(expected, mode="auto", label="scenario", **kwargs):
                start = time.monotonic()
                text = ""
                first = None
                async with s.post(base+CHAT, headers=headers, json={**BODY, "mode": mode, **kwargs}) as r:
                    assert r.status == 200, await r.text()
                    assert not expected or r.headers["X-Plan"].startswith(expected+"/"), r.headers
                    async for line in r.content:
                        if line.strip() == b"data: [DONE]":
                            break
                        if line.startswith(b"data: "):
                            event = json.loads(line[6:])
                            delta = event["choices"][0]["delta"].get("content") or ""
                            if delta and first is None:
                                first = time.monotonic()-start
                            text += delta
                    else:
                        raise AssertionError("missing DONE")
                elapsed = time.monotonic()-start
                state = await status()
                metrics = state["last"]
                assert text and metrics["predicted_n"] == BODY["max_tokens"], (text, metrics)
                if expected == "partitioned":
                    assert state["nodes"][1].get("graphs") and state["nodes"][1]["activations"], state["nodes"][1]
                rows.append(dict(label=label, mode=mode, ttft=first, elapsed=elapsed, text=text, **state))
                print(label, mode, metrics["key"], round(first, 3), round(elapsed, 3),
                      round(metrics["predicted_per_second"], 2), repr(text[:36]), flush=True)

            async with s.get(url(home["port"], "/status")) as r:
                assert r.status == 401
            for changes, code in [({"model":"wrong"}, 400), ({"mode":"remote"}, 503)]:
                async with s.post(base+CHAT, headers=headers, json={**BODY, **changes}) as r:
                    assert r.status == code, await r.text()
            await request("local", "local", "cold")
            for _ in range(3):
                await request("local", "local", "warm")
            await request("local")
            processes.append(launch(b))
            async with s.post(url(worker["port"], "/rpc")) as r:
                assert r.status == 401
            home["peers"] = [peer]
            a.write_text(json.dumps(home))
            await request("remote", "remote", "cold")
            for _ in range(3):
                await request("remote", "remote", "warm")
            home["limit"] = 800
            a.write_text(json.dumps(home))
            await request("remote")
            peer["limit"] = 700
            a.write_text(json.dumps(home))
            await request("partitioned", "partitioned", "cold")
            for _ in range(3):
                await request("partitioned", "partitioned", "warm")
            await request("partitioned")
            home["limit"] = 2048
            peer["limit"] = 2048
            a.write_text(json.dumps(home))
            await request("", "auto", "unconstrained")
            # Drop the real worker after the first chunk. No restart or DONE is legal.
            async with s.post(base+CHAT, headers=headers,
                              json={**BODY, "mode":"partitioned", "max_tokens":1024}) as r:
                assert r.status == 200, await r.text()
                await r.content.readline()
                await asyncio.to_thread(stop, processes[-1])
                tail = await asyncio.wait_for(r.read(), 15)
                assert b"generation interrupted" in tail and b"[DONE]" not in tail
            await request("local", label="peer down")
            assert "error" in rows[-1]["nodes"][1]
            async with s.post(base+CHAT, headers=headers, json={**BODY, "timeout":.001}) as r:
                assert r.status == 504, await r.text()
            home["peers"] = []
            a.write_text(json.dumps(home))
            assert len((await status())["nodes"]) == 1
            async with s.post(base+CHAT, headers=headers, json={**BODY, "mode":"local", "max_tokens":1024}) as r:
                assert r.status == 200, await r.text()
                await r.content.readline()
                async with s.post(base+CHAT, headers=headers, json=BODY) as second:
                    assert second.status == 429
                r.close()
            await asyncio.sleep(.3)
            state = await status()
            assert not state["busy"] and "error" in state["last"], state
            await request("local", label="after cancel")
            direct = []
            native = Native(worker)
            try:
                for label in ("cold", "warm", "warm", "warm"):
                    start = time.monotonic()
                    load = await native.prepare(s, "baseline")
                    first = None
                    text = ""
                    async with s.post(url(worker["native"], CHAT), headers=auth(native.token),
                                      json=dict(BODY, cache_prompt=False)) as r:
                        assert r.status == 200, await r.text()
                        async for line in r.content:
                            if line.strip() == b"data: [DONE]":
                                break
                            if line.startswith(b"data: "):
                                event = json.loads(line[6:])
                                text += event["choices"][0]["delta"].get("content") or ""
                                if text and first is None:
                                    first = time.monotonic()-start
                        else:
                            raise AssertionError("baseline missing DONE")
                    assert event["timings"]["predicted_n"] == 32
                    direct.append(dict(label=label, ttft=first, elapsed=time.monotonic()-start,
                                       text=text, load=load, **event["timings"]))
            finally:
                native.stop()
            Path("results.local.json").write_text(json.dumps(dict(python=platform.python_version(),
                os=platform.platform(), body=BODY, rows=rows, direct=direct), indent=2))
    finally:
        for p in processes:
            stop(p)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        asyncio.run(child(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory() as folder:
            asyncio.run(run(Path(folder)))
