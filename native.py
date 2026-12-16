"""Own a single loopback llama.cpp service per node."""
import asyncio
import hashlib
import os
from pathlib import Path
import re
import subprocess
import threading
import time

import aiohttp
import psutil

from placement import MODEL, SHA, CTX

SERVER = "runtime/llama-server.exe"
RPC = "runtime/ggml-rpc-server.exe"


def url(port, path):
    return f"http://127.0.0.1:{int(port)}{path}"


def auth(token):
    return {"Authorization": "Bearer " + token}


def devices():
    result = subprocess.run([SERVER, "--list-devices"], capture_output=True,
                            timeout=6, text=True, errors="replace", check=True)
    return {d: dict(name=name, total=int(total), free=int(free))
            for d, name, total, free in re.findall(
                r"(Vulkan\d+): (.+) \((\d+) MiB, (\d+) MiB free\)", result.stdout)}


class Native:
    def __init__(self, cfg):
        self.cfg = cfg
        self.proc = self.loaded = None
        self.rpc = False
        self.graphs = self.transfers = 0
        with open("model.gguf", "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
                raise ValueError("model.gguf checksum mismatch; rerun setup")
        self.token = Path(cfg["key"]).read_text().strip()
        if len(self.token) < 32:
            raise ValueError("generate a key with init")

    def live(self):
        return self.proc and self.proc.poll() is None

    def stop(self):
        if self.live():
            self.proc.kill()
            self.proc.wait()
        self.proc = self.loaded = None
        self.graphs = self.transfers = 0

    async def status(self):
        c = self.cfg
        dev = c["device"]
        gpus = {}
        if dev != "CPU":
            # Handle a transient missing adapter during Windows enumeration.
            # Retry the read once, never fall back to stale memory figures.
            for attempt in range(2):
                gpus = await asyncio.to_thread(devices)
                if dev in gpus:
                    break
                if not attempt:
                    await asyncio.sleep(.1)
            else:
                raise ValueError(f"{dev} unavailable, check driver or configure CPU")
        mem = psutil.virtual_memory()
        p = psutil.Process(self.proc.pid) if self.live() else None
        return dict(id=c["id"], device=dev, gpus=gpus, cpu=os.cpu_count(),
                    ram=mem.total >> 20, available=mem.available >> 20,
                    vram_free=gpus.get(dev, {}).get("free"), limit=c["limit"],
                    loaded=self.loaded if p else None, sha=SHA, model=MODEL,
                    context=CTX, rss=p.memory_info().rss >> 20 if p else 0,
                    pid=p.pid if p else None, graphs=self.graphs,
                    activations=self.transfers, last_seen=time.time(), rtt=0)

    def trace(self, pipe):
        for line in pipe:
            if b"[rpc_serve_client] GRAPH_" in line:
                self.graphs += 1
            if b"ffn_inp-12" in line:
                self.transfers += 1
        pipe.close()

    async def prepare(self, session, key, rpc=False, peer=None):
        if self.live() and self.loaded == key and self.rpc == rpc:
            return 0
        self.stop()
        self.rpc = rpc
        c = self.cfg
        start = time.monotonic()
        port = c["native"]
        dev = c["device"]
        env = dict(os.environ, GGML_RPC_NO_RDMA="1")
        if rpc:
            args = [RPC, "-H", "127.0.0.1", "-p", str(port), "-d", dev]
            env["GGML_RPC_DEBUG"] = "2"
            self.graphs = self.transfers = 0
        else:
            args = [SERVER, "-m", "model.gguf", "--alias", MODEL, "--host",
                    "127.0.0.1", "--port", str(port), "-c", str(CTX), "-np", "1",
                    "-fit", "off", "--no-ui", "--api-key-file", c["key"],
                    "--no-context-shift", "-cram", "0", "--log-disable"]
            if peer:
                args += ["--rpc", f"127.0.0.1:{int(peer)}", "-dev", "RPC0", "-ngl", "12"]
            elif dev == "CPU":
                args += ["-dev", "none", "-ngl", "0"]
            else:
                args += ["-dev", dev, "-ngl", "99"]
        self.proc = subprocess.Popen(args, env=env, stdout=subprocess.PIPE if rpc
                                     else subprocess.DEVNULL, stderr=subprocess.STDOUT)
        if rpc:
            threading.Thread(target=self.trace, args=(self.proc.stdout,), daemon=True).start()
        try:
            async with asyncio.timeout(60):
                while self.live():
                    await asyncio.sleep(.05)
                    try:
                        if rpc:
                            _, w = await asyncio.open_connection("127.0.0.1", port)
                            w.close()
                            await w.wait_closed()
                            break
                        async with session.get(url(port, "/health"), headers=auth(self.token)) as r:
                            if r.status == 200:
                                break
                    except (OSError, aiohttp.ClientError):
                        pass
                if not self.live():
                    raise RuntimeError("native launch failed; check port, RAM and device")
            self.loaded = key
            return time.monotonic()-start
        except BaseException:
            self.stop()
            raise
