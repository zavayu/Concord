"""Verify the packaged CLI using only installed files and the pinned Qwen model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import tempfile
import time

from m7_install_test import extract

MODEL = "qwen2.5-0.5b-instruct-q4_k_m"
DIGEST = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
IMAGE = "ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18"

# No interpreter, package manager or test harness dependency inside the image
# beyond the shell and system utilities already present in Ubuntu.
SMOKE = r"""
set -eu
cp -R /bundle /tmp/app
cd /tmp/app
chmod +x concord workers/cpu/concord-worker
sha256sum --check --quiet SHA256SUMS
./concord init --models /models
./concord serve &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for i in $(seq 1 120); do
    if ./concord status >/dev/null 2>&1; then break; fi
    sleep 0.25
done
./concord models list | grep -q "$DIGEST"
echo 'What is a mutex?' | ./concord run "$MODEL" --mode local --max-tokens 8 > /tmp/result
id=$(sed -n 's/.*"request_id": "\([^"]*\)".*/\1/p' /tmp/result)
test -n "$id"
./concord explain "$id" | grep -q '"completed"'
./concord benchmark "$MODEL" | grep -q '"elapsed_ms"'
echo 'Clean Ubuntu CLI passed'
"""


def linux(app, model):
    subprocess.run(["docker", "run", "--rm", "--network", "none", "--read-only",
                    "--cap-drop", "ALL", "--user", "10001:10001",
                    "--tmpfs", "/tmp:exec,nosuid,size=256m,mode=1777",
                    "--mount", f"type=bind,src={app},dst=/bundle,readonly",
                    "--mount", f"type=bind,src={model},dst=/models/qwen.gguf,readonly",
                    "-e", "HOME=/tmp", "-e", f"MODEL={MODEL}", "-e", f"DIGEST={DIGEST}",
                    IMAGE, "sh", "-ec", SMOKE], check=True, timeout=180)


def windows(app, model):
    root = app.parent
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "TEMP", "TMP", "USERPROFILE")}
    env["PATH"] = str(Path(env["SystemRoot"]) / "System32")
    binary = str(app / "concord.exe")
    settings = dict(env=env, cwd=root)

    models = root / "models"
    models.mkdir()
    shutil.copyfile(model, models / "qwen.gguf")

    def start(stack, name):
        cmd = [binary, "--state", str(root / name)]

        def cli(*args, data=""):
            return subprocess.check_output(cmd + list(args), **settings, text=True,
                                           input=data, timeout=90)

        with socket.socket() as probe:
            probe.bind(("localhost", 0))
            port = probe.getsockname()[1]
        cli("init", "--models", str(models), "--port", str(port))
        cli("config", "set", "retain_secs", "30")
        assert json.loads(cli("config", "show"))["retain_secs"] == 30
        daemon = subprocess.Popen(cmd + ["serve"], **settings)
        stack.callback(daemon.wait, timeout=10)
        stack.callback(daemon.terminate)
        for _ in range(150):
            if daemon.poll() is not None:
                raise RuntimeError("Service failed to start")
            with socket.socket() as s:
                s.settimeout(0.2)
                if s.connect_ex(("localhost", port)) == 0:
                    return cli
            time.sleep(0.1)
        raise TimeoutError("Service failed to listen")

    with ExitStack() as stack:
        a, b = start(stack, "a"), start(stack, "b")
        contacts = [json.loads(node("peers", "export")) for node in (a, b)]
        with ThreadPoolExecutor(2) as pool:
            events = list(pool.map(lambda node: json.loads(node("peers", "discover")), (a, b)))
        # Discovery is only a hint. Enroll using the two local consoles.
        assert any(pin["contact"][0] in event["addresses"]
                   for pin, seen in zip(reversed(contacts), events) for event in seen)
        for cli, peer in zip((a, b), reversed(contacts)):
            assert peer["fingerprint"] not in json.loads(cli("peers", "list"))
            cli("peers", "pair", peer["fingerprint"], data=json.dumps(peer))
        assert DIGEST in a("models", "list")
        for mode in ("local", "remote", "partitioned", "auto"):
            result = json.loads(a("run", MODEL, "--mode", mode, "--max-tokens", "8",
                                  data="What is a mutex?"))
            assert result["choices"][0]["message"]["content"]
            for _ in range(30):
                trace = json.loads(a("explain", result["request_id"]))
                if trace["state"] == "completed":
                    break
                time.sleep(0.1)
            winner = trace["report"]["decision"]["winner"]["mode"].lower()
            assert mode in ("auto", winner)
        assert len(json.loads(a("benchmark", MODEL))) == 3
        a("peers", "revoke", contacts[1]["fingerprint"])
        assert contacts[1]["fingerprint"] not in json.loads(a("peers", "list"))
        print("Windows isolated CLI, discovery, pairing and placements passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/qwen.gguf"))
    args = parser.parse_args()
    with args.model.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != DIGEST:
            raise ValueError("Incorrect test model")
    with extract(args.archive) as install:
        if "linux-gnu" in args.archive.name:
            linux(install, args.model.resolve())
        elif os.name == "nt":
            windows(install, args.model.resolve())
        else:
            raise RuntimeError("Run the Windows check on Windows")
