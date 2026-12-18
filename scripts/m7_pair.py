"""M7 two-console trial. No credentials, commands or paths on the bootstrap socket."""
import argparse
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target/release/concord.exe"
MODEL = "qwen2.5-0.5b-instruct-q4_k_m"


def endpoint(text):
    ip = ipaddress.IPv4Address(text.strip())
    if not (ip.is_private and not (ip.is_unspecified or ip.is_multicast or ip.is_link_local)):
        raise ValueError("Use a private IPv4 address")
    return str(ip), 48174


def connect(desktop):
    if not desktop:
        addr = endpoint(input("Desktop IPv4 address (no port): "))
        return socket.create_connection(addr, timeout=15)
    addr = endpoint(os.environ["CONCORD_TRIAL_IP"])
    with socket.socket() as listener:
        listener.bind(addr)
        listener.listen(1)
        listener.settimeout(1800)
        print("Desktop listening on", addr[0])
        sock, _ = listener.accept()
        return sock


def read(sock, length):
    data = bytearray()
    while len(data) < length:
        block = sock.recv(length - len(data))
        if not block:
            raise ConnectionError("Other console stopped")
        data.extend(block)
    return bytes(data)


def exchange(sock, own, desktop, sdk):
    magic = b"CM7S" if sdk else b"CM70"
    ip = endpoint(sock.getpeername()[0])[0]
    addr, cert = own["contact"]
    port = int(addr.rsplit(":", 1)[1])
    sock.sendall(magic + port.to_bytes(2, "big") + len(cert).to_bytes(2, "big") + bytes(cert))
    head = read(sock, 8)
    port = int.from_bytes(head[4:6], "big")
    size = int.from_bytes(head[6:8], "big")
    if head[:4] != magic or not port or not 1 <= size <= 8192:
        raise ValueError("Incompatible contact")
    cert = read(sock, size)
    pin = hashlib.sha256(cert).hexdigest()
    pins = [own["fingerprint"], pin]
    if not desktop:
        pins.reverse()
    code = hashlib.sha256("".join(pins).encode()).hexdigest()
    print("Pairing code", " ".join(code[i:i + 8] for i in range(0, 64, 8)))
    if input("Only if ALL groups match the other console, type PAIR: ").strip() != "PAIR":
        raise RuntimeError("Pairing cancelled")
    return pin, json.dumps({"contact": [f"{ip}:{port}", list(cert)]})


def sdk_trial(cli, port):
    import httpx2
    import openai

    # Never put a bearer key on the command line or on the bootstrap socket.
    with openai.OpenAI(api_key=cli("client-key").strip(), max_retries=0,
                       http_client=httpx2.Client(trust_env=False, timeout=90),
                       base_url=f"http://localhost:{port}/v1") as client:
        if not client.models.list().data:
            raise RuntimeError("No visible model")
        messages = [{"role": "user", "content": "Describe a binary tree."}]
        for mode in ("local", "remote", "partitioned", "auto"):
            raw = client.chat.completions.with_raw_response.create(
                model=MODEL, messages=messages, max_tokens=16, stream=True,
                extra_headers={"X-Concord-Mode": mode, "X-Concord-Session": "7"})
            chosen = raw.headers["x-concord-mode"]
            chunks = list(raw.parse())
            if (not chunks or not chunks[-1].choices[0].finish_reason
                    or (mode != "auto" and chosen != mode)):
                raise RuntimeError("Unexpected SDK placement or incomplete stream")
            text = "".join(c.choices[0].delta.content or "" for c in chunks)
            if not text:
                raise RuntimeError("Empty SDK completion")
            messages.extend([{"role": "assistant", "content": text},
                             {"role": "user", "content": "Give another example."}])
            print("SDK stream", mode, "->", chosen)
        try:
            client.chat.completions.create(model=MODEL, max_tokens=1,
                messages=[{"role": "user", "content": " x" * 2100}],
                extra_headers={"X-Concord-Mode": "local"})
        except openai.APIStatusError as error:
            if error.status_code != 422:
                raise
        else:
            raise RuntimeError("Oversized prompt accepted")
        result = client.chat.completions.create(model=MODEL, messages=messages, max_tokens=4,
            temperature=0.8, top_p=0.9, seed=17, extra_headers={"X-Concord-Mode": "local"})
        if not result.choices[0].message.content:
            raise RuntimeError("No completion after context rejection")
        print("SDK context rejection and recovery passed")


def trial(desktop, cpu=False, sdk=False):
    with connect(desktop) as sock, tempfile.TemporaryDirectory() as state:
        sock.settimeout(900)
        cmd = [str(BIN), "--state", state]

        def cli(*args, data=""):
            return subprocess.check_output(cmd + list(args), input=data, text=True, timeout=180)

        def sync():
            sock.sendall(b"+")
            if read(sock, 1) != b"+":
                raise ConnectionError("Trial synchronization failed")

        def run(mode):
            start = time.monotonic()
            result = json.loads(cli("run", MODEL, "--mode", mode, "--max-tokens", "16",
                                    data="Describe ocean currents."))
            if not result["choices"][0]["message"]["content"]:
                raise RuntimeError("Empty completion")
            elapsed = round((time.monotonic() - start) * 1000)
            for _ in range(20):
                trace = json.loads(cli("explain", result["request_id"]))
                if trace["state"] == "completed":
                    break
                time.sleep(0.1)
            winner = trace["report"]["decision"]["winner"]
            if mode != "auto" and winner["mode"].lower() != mode:
                raise RuntimeError("Unexpected placement")
            stages = [(s.get("pool", "Cpu"), s["begin"], s["end"]) for s in winner["stages"]]
            print(mode, "->", winner["mode"], stages, elapsed, "ms")

        with socket.socket() as probe:
            probe.bind(("localhost", 0))
            port = probe.getsockname()[1]
        cli("init", "--models", str(ROOT / "models"), "--port", str(port),
            "--peer", f"{sock.getsockname()[0]}:0")
        pool = "Cpu" if cpu else ("Vulkan" if desktop else "Cuda")
        cli("config", "set", "pool", pool)
        with subprocess.Popen(cmd + ["serve"], stdin=subprocess.DEVNULL) as process:
            try:
                for _ in range(300):
                    if process.poll() is not None:
                        raise RuntimeError("Service startup failed")
                    with socket.socket() as probe:
                        if probe.connect_ex(("localhost", port)) == 0:
                            break
                    time.sleep(0.1)
                else:
                    raise TimeoutError("Service startup timed out")
                run("local")
                pin, contact = exchange(sock, json.loads(cli("peers", "export")), desktop, sdk)
                cli("peers", "pair", pin, data=contact)
                sync()
                print("Paired. Checking split eligibility.")
                if desktop and not cpu:
                    checks = json.loads(cli("peers", "qualify", pin))
                    if len(checks) != 3 or not all(c["accepted"] for c in checks):
                        raise RuntimeError("Frozen numerical gate rejected a GPU cut")
                    print("Both GPU orders qualified.")
                sync()
                for origin in [True, False]:
                    if desktop == origin:
                        if sdk:
                            sdk_trial(cli, port)
                        else:
                            for mode in ["remote", "partitioned", "auto"]:
                                run(mode)
                    sync()
                print("Both coordinators completed.")
            finally:
                process.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=["desktop", "laptop"])
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--sdk", action="store_true")
    args = parser.parse_args()
    trial(args.role == "desktop", args.cpu, args.sdk)
