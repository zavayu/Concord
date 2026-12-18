"""Pair fresh Windows and WSL CPU daemons over the WSL NAT interface.

Run from Windows. Contacts travel only over this local subprocess's pipes.
No multicast, firewall changes or forwarding rules.
"""
import argparse
import ipaddress
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager

MODEL = "qwen2.5-0.5b-instruct-q4_k_m"


@contextmanager
def node(binary, models, ip):
    if not ipaddress.IPv4Address(ip).is_private:
        raise ValueError("Expected a private WSL NAT interface")
    with tempfile.TemporaryDirectory() as state:
        cmd = [str(binary), "--state", state]

        def cli(*args, data=""):
            return subprocess.check_output(cmd + list(args), text=True, input=data, timeout=90)

        with socket.socket() as s:
            s.bind(("localhost", 0))
            port = s.getsockname()[1]
        cli("init", "--models", str(models), "--port", str(port), "--peer", f"{ip}:0")
        with subprocess.Popen(cmd + ["serve"], stdin=subprocess.DEVNULL) as daemon:
            try:
                for _ in range(120):
                    if daemon.poll() is not None:
                        raise RuntimeError("Daemon exited")
                    with socket.socket() as probe:
                        probe.settimeout(0.2)
                        if probe.connect_ex(("localhost", port)) == 0:
                            break
                    time.sleep(0.1)
                else:
                    raise TimeoutError("Daemon startup failed")
                yield cli
            finally:
                daemon.terminate()


def pair(cli, peer):
    cli("peers", "pair", peer["fingerprint"], data=json.dumps(peer))


def verify(cli):
    for mode in ("remote", "partitioned"):
        result = json.loads(cli("run", MODEL, "--mode", mode, "--max-tokens", "8",
                                data="Describe a binary tree."))
        assert result["choices"][0]["message"]["content"]
        for _ in range(30):
            trace = json.loads(cli("explain", result["request_id"]))
            if trace["state"] == "completed":
                break
            time.sleep(0.1)
        assert trace["report"]["decision"]["winner"]["mode"].lower() == mode
        print(sys.platform, "origin passed", mode, file=sys.stderr)


def linux(args):
    route = subprocess.check_output(["ip", "-4", "route", "show", "default"], text=True).split()
    gateway = route[route.index("via") + 1]
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect((gateway, 9))
        ip = s.getsockname()[0]
    with node(args.linux_bin, args.linux_models, ip) as cli:
        print(json.dumps([gateway, json.loads(cli("peers", "export"))]), flush=True)
        pair(cli, json.loads(input()))
        print("ready", flush=True)
        if input().strip() != "verify":
            raise RuntimeError("unexpected handshake")
        verify(cli)


def windows(args):
    wsl = ["wsl.exe", "-d", args.distro, "--exec"]
    path = subprocess.check_output(wsl + ["wslpath", "-a", str(Path(__file__).resolve())],
                                   text=True).strip()
    command = wsl + ["python3", path, "--linux-bin", args.linux_bin,
                     "--linux-models", args.linux_models]
    with subprocess.Popen(command, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        gateway, peer = json.loads(p.stdout.readline())
        with node(args.windows_bin, args.windows_models, gateway) as cli:
            pair(cli, peer)
            print(json.dumps(json.loads(cli("peers", "export"))), file=p.stdin, flush=True)
            if p.stdout.readline().strip() != "ready":
                raise RuntimeError("Linux enrollment failed")
            verify(cli)
            print("verify", file=p.stdin, flush=True)
            if p.wait(timeout=180):
                raise RuntimeError("Linux-origin trial failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows-bin", default="target/release/concord.exe")
    parser.add_argument("--windows-models", default="models")
    parser.add_argument("--distro", default="Ubuntu-24.04")
    parser.add_argument("--linux-bin", required=True)
    parser.add_argument("--linux-models", required=True)
    (windows if os.name == "nt" else linux)(parser.parse_args())
