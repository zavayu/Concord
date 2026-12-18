"""Linux-only private overlay integration test. No host interfaces or routes change."""
import ctypes
import ipaddress
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time


def output(*args, data=None):
    return subprocess.run(args, input=data, capture_output=True, check=True, text=True).stdout.strip()


def message(peer, op, **params):
    print(json.dumps(dict(op=op, **params)), file=peer.stdin, flush=True)
    return json.loads(peer.stdout.readline())


def check(binary):
    # Enter a new unprivileged user and network namespace before creating links.
    # WireGuard UDP sockets stay here when we move each link to a child namespace.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.unshare(0x10000000 | 0x40000000) != 0:  # CLONE_NEWUSER | CLONE_NEWNET
        raise OSError(ctypes.get_errno(), "unprivileged namespaces unavailable")
    Path("/proc/self/setgroups").write_text("deny")
    Path("/proc/self/uid_map").write_text(f"0 {uid} 1")
    Path("/proc/self/gid_map").write_text(f"0 {gid} 1")
    output("ip", "link", "set", "lo", "up")
    addr = [str(ipaddress.IPv4Address((10 << 24) | (secrets.randbits(16) << 8) | i))
            for i in (1, 2)]
    underlay = str(ipaddress.IPv4Address(127 << 24 | 1))
    children, peers, keys, ports = [], [], [], []
    try:
        for i in range(2):
            child = subprocess.Popen(["unshare", "-n", "sleep", "90"])
            children.append(child)
            for _ in range(100):
                if os.readlink(f"/proc/{child.pid}/ns/net") != os.readlink("/proc/self/ns/net"):
                    break
                time.sleep(0.01)
            else:
                raise TimeoutError("child namespace")
            dev = f"wg{i}"
            output("ip", "link", "add", dev, "type", "wireguard")
            output("wg", "set", dev, "private-key", "/dev/stdin", "listen-port", "0",
                   data=output("wg", "genkey") + "\n")
            keys.append(output("wg", "show", dev, "public-key"))
            output("ip", "link", "set", dev, "up")
            ports.append(output("wg", "show", dev, "listen-port"))
        for i in range(2):
            dev = f"wg{i}"
            output("wg", "set", dev, "peer", keys[1-i], "allowed-ips", addr[1-i] + "/32",
                   "endpoint", f"{underlay}:{ports[1-i]}")
            output("ip", "link", "set", dev, "netns", str(children[i].pid))
        contacts = []
        for i in range(2):
            enter = ["nsenter", "-t", str(children[i].pid), "-n"]
            output(*enter, "ip", "link", "set", "lo", "up")
            dev = f"wg{i}"
            output(*enter, "ip", "addr", "add", addr[i] + "/32", "dev", dev)
            output(*enter, "ip", "link", "set", dev, "up")
            output(*enter, "ip", "route", "add", addr[1-i] + "/32", "dev", dev)
            peer = subprocess.Popen([*enter, binary, addr[i] + ":0", ("cpu", "origin")[i]],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            peers.append(peer)
            contacts.append(json.loads(peer.stdout.readline()))
        for i, peer in enumerate(peers):
            other = contacts[1-i]
            assert message(peer, "enroll", pin=other["pin"], contact=other["contact"])["event"] == "enrolled"
        for i, peer in enumerate(peers):
            assert message(peer, "profile", pin=contacts[1-i]["pin"])["event"] == "profile"
        owner, client = peers
        assert message(owner, "scan") == {"event": "scanned", "count": 2}
        assert message(client, "inventory", pin=contacts[0]["pin"]) == {
            "event": "inventory", "models": ["Qwen"], "unchanged": True}
        assert message(owner, "revoke", pin=contacts[1]["pin"])["event"] == "revoked"
        assert message(client, "inventory", pin=contacts[0]["pin"])["event"] == "error"
        print("WireGuard passed bidirectional TLS, filtered inventory, delta and revocation.")
    finally:
        for process in peers + children:
            process.terminate()
            process.wait()


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit("Run python3 scripts/m5-wireguard.py PATH_TO_PHYSICAL")
    uid, gid = os.getuid(), os.getgid()
    check(Path(sys.argv[1]).resolve(strict=True))
