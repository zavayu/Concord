"""Exercise persistent contacts, alternating owners, session growth and real idle eviction."""
import argparse
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from m7_sdk import Node, fail


def coding_session(node, session):
    messages = []
    previous = 0
    for turn in range(8):
        messages.append({"role": "user", "content":
                         f"Review commit {turn}. Return one short Python test. " +
                         "def add(a,b): return a+b\n" * (1 + turn)})
        result = node.chat(messages=messages, max_tokens=8, extra_headers={
            "X-Concord-Mode": "local", "X-Concord-Session": str(session)})
        assert result.usage.prompt_tokens > previous
        previous = result.usage.prompt_tokens
        messages.append({"role": "assistant", "content": result.choices[0].message.content})
    fail(422, lambda: node.chat(messages=messages + [{"role": "user", "content": " x" * 2100}]))
    node.chat("local", max_tokens=1)
    print("Session", session, "reached", previous, "tokens", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--idle", type=int, default=120)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
        a = Node(stack, Path(temp) / "origin")
        b = Node(stack, Path(temp) / "peer")
        a.pair(b)
        b.pair(a)
        a.chat("local")
        b.chat("local")
        a.chat("remote")
        b.chat("remote")
        old = b.pin
        b.proc.kill()
        b.proc.wait(timeout=10)
        a.chat(expected="local")
        b.start()
        assert b.pin["fingerprint"] == old["fingerprint"] and b.pin["contact"] == old["contact"]
        a.chat("remote")
        b.chat("partitioned")
        b.cli("config", "set", "retain_secs", str(args.idle))
        b.proc.terminate()
        b.proc.wait(timeout=10)
        b.start()
        before = b.chat("local").choices[0].message.content
        assert json.loads(b.cli("status"))["live"]["host"] > 0
        idle_start = time.monotonic()
        with ThreadPoolExecutor(2) as pool:
            tasks = [pool.submit(coding_session, a, i) for i in (1, 2)]
            for task in tasks:
                task.result()
        time.sleep(max(0, idle_start + args.idle + 2 - time.monotonic()))
        status = json.loads(b.cli("status"))
        assert status["live"] == {"host": 0, "device": 0} and not status["active"]
        assert b.chat("local").choices[0].message.content == before
        print("Restart, sessions and idle recovery passed", args.idle)


if __name__ == "__main__":
    main()
