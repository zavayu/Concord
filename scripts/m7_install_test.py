"""Verify and exercise a locally built test package in a fresh directory."""
import argparse
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile


@contextmanager
def extract(archive):
    expected = archive.with_suffix(".zip.sha256").read_text().split()[0]
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise ValueError("Archive checksum mismatch")
    with tempfile.TemporaryDirectory(prefix="Concord install ") as root:
        install = Path(root) / "app"
        with zipfile.ZipFile(archive) as bundle:
            install.mkdir()
            manifest = bundle.read("SHA256SUMS")
            (install / "SHA256SUMS").write_bytes(manifest)
            sums = manifest.decode().splitlines()
            if len(sums) + 1 != len(bundle.namelist()):
                raise ValueError("Unexpected archive entries")
            for row in sums:
                checksum, path = row.split("  ", 1)
                item = install / path
                if not item.resolve().is_relative_to(install.resolve()) or item.exists():
                    raise ValueError("Invalid file path")
                content = bundle.read(path)
                if hashlib.sha256(content).hexdigest() != checksum:
                    raise ValueError("Invalid file checksum")
                item.parent.mkdir(parents=True, exist_ok=True)
                item.write_bytes(content)
                item.chmod((bundle.getinfo(path).external_attr >> 16) & 0o777)
        for required in ("LICENSE", "NOTICE", "notices/llama.cpp-b13382/LICENSE"):
            if not (install / required).read_bytes():
                raise ValueError(f"Missing {required}")
        inventory = (install / "notices/rust.tsv").read_text(encoding="utf8").splitlines()
        if len(inventory) < 2:
            raise ValueError("Empty dependency inventory")
        for row in inventory[1:]:
            name, terms, count = row.split("\t")
            notices = install / "notices" / "rust" / name
            actual = sum(1 for f in notices.rglob("*") if f.is_file() and f.stat().st_size)
            if not terms or not actual or actual != int(count):
                raise ValueError(f"Check notices for {name}")
        try:
            yield install
        finally:
            # Windows releases mapped images asynchronously after job teardown.
            if os.name == "nt":
                deadline = time.monotonic() + 10
                for path in install.glob("workers/*/*"):
                    while True:
                        try:
                            path.unlink()
                            break
                        except PermissionError:
                            if time.monotonic() >= deadline:
                                raise
                            time.sleep(0.1)


def check(archive, vulkan):
    with extract(archive) as install:
        binary = install / ("concord.exe" if os.name == "nt" else "concord")
        command = [sys.executable, str(Path(__file__).resolve().with_name("m7_sdk.py"))]
        if vulkan:
            command.append("--vulkan")
        subprocess.run(command, cwd=install.parent, check=True,
                   env=dict(os.environ, CONCORD_TEST_BIN=str(binary)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--vulkan", action="store_true")
    options = parser.parse_args()
    check(options.archive, options.vulkan)
