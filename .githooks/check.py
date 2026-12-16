"""Inspect the actual Git index. Never print a matched secret."""
import re
import subprocess
import sys
from pathlib import PurePosixPath


def git(*args):
    return subprocess.check_output(["git", *args])


RULES = {
    "private key": rb"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----",
    "token": rb"\b(?:gh[pousr]_|github_pat_|sk-|hf_|tskey-|bearer\s+)[\w.-]{16,}",
    "credential": rb"""\b(?:password|api[_-]?key|secret|token|access_key)["']?\s*[:=]\s*["'][^"'\r\n]{12,}["']""",
    "user directory": rb"(?:[a-z]:[\\/]+users|/home|/users)[\\/]+[\w.-]+",
    "email": rb"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b",
    "URL credentials": rb"https?://[^/\s]+:[^/\s]+@",
    "standalone key": rb"(?m)^[A-Za-z0-9_-]{43}\r?$",
}
PRIVATE = re.compile(r"(?i)(?:^\.env(?:\.|$)|\.local\.|\.(?:key|pem|pfx|p12|bundle|dmp|gguf|log)$|^id_(?:rsa|ed25519)$)")


def findings(name, data):
    base = PurePosixPath(name).name
    if PRIVATE.search(base) and base != ".env.example":
        yield "private filename"
    for label, pattern in RULES.items():
        if re.search(pattern, data, re.I):
            yield label


def main():
    failed = False
    for field in ("GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT"):
        address = git("var", field).split(b"<")[-1].split(b">")[0].lower()
        if not address.endswith((b".invalid", b"@users.noreply.github.com")):
            print("Check Git identity. Use a project alias and a private commit address.", file=sys.stderr)
            return 1
    names = git("diff", "--cached", "--name-only", "--diff-filter=ACMRT", "-z")
    for raw in names.split(b"\0"):
        if raw:
            name = raw.decode("utf8")
            for label in findings(name, git("show", ":" + name)):
                print(f"Review {name} ({label})", file=sys.stderr)
                failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
