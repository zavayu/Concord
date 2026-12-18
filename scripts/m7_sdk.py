"""Real SDK smoke checks. Requires installed openai and built Concord workers."""
import argparse
import json
import os
import socket
import subprocess
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import httpx2 as httpx
import openai

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("CONCORD_TEST_BIN", ROOT / "target" / "release" / ("concord.exe" if os.name == "nt" else "concord")))
MODEL = "qwen2.5-0.5b-instruct-q4_k_m"
HOST = socket.inet_ntoa(bytes([127, 0, 0, 1]))


class Node:
    def __init__(self, stack, state, pool="Cpu", budget=1024):
        self.state = state
        with socket.socket() as sock:
            sock.bind((HOST, 0))
            port = sock.getsockname()[1]
            with socket.socket() as peer_sock:
                peer_sock.bind((HOST, 0))
                peer = f"{HOST}:{peer_sock.getsockname()[1]}"
        self.url = f"http://{HOST}:{port}"
        self.cli("init", "--models", str(ROOT / "models"), "--port", str(port), "--peer", peer)
        self.cli("config", "set", "pool", pool)
        self.cli("config", "set", "host_mib", str(budget))
        self.http = stack.enter_context(httpx.Client(trust_env=False, timeout=45))
        self.sdk = stack.enter_context(openai.OpenAI(
            api_key=self.cli("client-key").strip(), base_url=self.url + "/v1",
            http_client=self.http, max_retries=0, timeout=45))
        self.stack = stack
        self.start()

    def start(self):
        proc = self.proc = subprocess.Popen([BIN, "--state", self.state, "serve"])
        self.stack.callback(proc.wait, timeout=10)
        self.stack.callback(proc.terminate)
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError("service startup failed")
            try:
                if self.http.get(self.url + "/v1/models").status_code == 401:
                    break
            except httpx.ConnectError:
                pass
            time.sleep(0.1)
        else:
            raise TimeoutError("service not ready")
        self.pin = json.loads(self.cli("peers", "export"))

    def cli(self, *args, data=""):
        return subprocess.run([BIN, "--state", self.state, *args], input=data,
                              text=True, stdout=subprocess.PIPE, check=True).stdout

    def pair(self, other):
        self.cli("peers", "pair", other.pin["fingerprint"], data=json.dumps(other.pin))

    def chat(self, mode="auto", expected=None, **options):
        args = dict(model=MODEL, messages=[{"role": "user", "content": "Count to twenty."}],
                    max_tokens=12, extra_headers={"X-Concord-Mode": mode})
        args.update(options)
        start = time.monotonic()
        raw = self.sdk.chat.completions.with_raw_response.create(**args)
        actual = raw.headers["x-concord-mode"]
        assert mode in ("auto", actual)
        if expected:
            assert actual == expected, actual
        print(mode, actual, round((time.monotonic() - start) * 1000), "ms", flush=True)
        return raw.parse()


def fail(code, call):
    try:
        call()
    except openai.APIStatusError as e:
        assert e.status_code == code, e.status_code
    else:
        raise AssertionError("expected rejection")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vulkan", action="store_true")
    options = parser.parse_args()
    print("openai", openai.__version__)
    with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
        a = Node(stack, Path(temp) / "a")
        b = Node(stack, Path(temp) / "b")
        assert a.sdk.models.list().data
        assert a.http.get(a.url + "/admin/v1/status", headers={
            "Authorization": "Bearer " + a.sdk.api_key}).status_code == 401
        fail(400, lambda: a.chat(temperature=-1))
        fail(404, lambda: a.chat(model="missing"))
        fail(422, lambda: a.chat("remote"))
        first = a.chat("local")
        text = first.choices[0].message.content
        assert text and first.usage.completion_tokens > 0
        a.pair(b)
        b.pair(a)
        assert b.pin["fingerprint"] in json.loads(a.cli("peers", "list"))
        assert len(json.loads(a.cli("models", "inspect", MODEL))) == 2
        for mode in ("remote", "partitioned"):
            assert a.chat(mode).choices[0].message.content == text
        stream = list(a.chat("remote", stream=True))
        assert "".join(c.choices[0].delta.content or "" for c in stream) == text
        assert stream[-1].choices[0].finish_reason == first.choices[0].finish_reason
        assert a.chat("local", stop=text[:4]).choices[0].message.content == ""
        args = dict(temperature=0.8, top_p=0.9, seed=17, messages=[
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Write a poem."}])
        x = a.chat("remote", **args).choices[0].message.content
        assert x == a.chat("remote", **args).choices[0].message.content
        assert a.chat("remote").choices[0].message.content == text
        trace = a.cli("explain", first.id)
        assert "Count to twenty" not in trace and json.loads(trace)["state"] == "completed"
        with ThreadPoolExecutor(2) as pool:
            work = [pool.submit(a.chat, "local") for _ in range(2)]
            assert all(f.result().choices[0].message.content == text for f in work)
        b.cli("models", "share", MODEL, "LocalOnly")
        fail(422, lambda: a.chat("remote"))
        fail(422, lambda: a.chat(extra_headers={"X-Concord-Context": "16"}))
        fail(504, lambda: a.chat(extra_headers={"X-Concord-Deadline-Ms": "1"}))
        fail(422, lambda: a.chat(extra_headers={"X-Concord-Mode": "remote",
                                               "X-Concord-Peers": "0" * 64}))
        long = dict(max_tokens=512, messages=[{"role": "user", "content":
                    "Write a long essay about the history of mathematics."}])
        stream = a.chat("local", stream=True, **long)
        head = next(stream)
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(a.chat, "local", **long)
            for _ in range(60):
                status = json.loads(a.cli("status"))
                if status["queued"] and len(status["active"]) == 2:
                    break
                time.sleep(0.05)
            else:
                raise AssertionError("second client did not queue")
            queued = next(i for i in status["active"] if i != head.id)
            a.cli("cancel", queued)
            fail(409, pending.result)
        stream.close()
        for _ in range(100):
            status = json.loads(a.cli("status"))
            if not status["exclusive"] and not status["active"]:
                break
            time.sleep(0.05)
        else:
            raise AssertionError("active after disconnect")
        assert json.loads(a.cli("explain", head.id))["code"] == "cancelled"
        assert a.chat("local").choices[0].message.content == text
        a.cli("models", "share", MODEL, "Disabled")
        b.cli("models", "share", MODEL, "Shared")
        a.chat(expected="remote")
        fail(404, lambda: a.chat("local"))
        assert a.sdk.models.list().data
        with a.http.stream("POST", a.url + "/v1/chat/completions",
                           headers={"Authorization": "Bearer " + a.sdk.api_key},
                           json=dict(model=MODEL, stream=True, **long)) as response:
            assert response.status_code == 200
            a.cli("cancel", response.headers["x-request-id"])
            events = list(response.iter_lines())
            assert "data: [DONE]" not in events
            assert any('"code":"cancelled"' in line for line in events)
        assert a.chat(expected="remote").choices[0].message.content == text
        c = Node(stack, Path(temp) / "c", budget=420)
        d = Node(stack, Path(temp) / "d", budget=420)
        c.pair(d)
        d.pair(c)
        assert c.chat(expected="partitioned").choices[0].message.content == text
        if options.vulkan:
            v = Node(stack, Path(temp) / "v", pool="Vulkan")
            v.chat(expected="local")
            v.chat("local", **args)
            timings = json.loads(v.cli("benchmark", MODEL))
            print("Vulkan benchmark", timings)
        print("SDK checks passed")


if __name__ == "__main__":
    main()
