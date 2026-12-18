"""Verify and exercise a locally built test package in a fresh directory."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile


def check(archive, vulkan):
    expected = archive.with_suffix(".zip.sha256").read_text().split()[0]
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise ValueError("Archive checksum mismatch")
    with tempfile.TemporaryDirectory(prefix="Concord install ") as root:
        install = Path(root) / "app"
        with zipfile.ZipFile(archive) as bundle:
            sums = bundle.read("SHA256SUMS").decode().splitlines()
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
        binary = install / ("concord.exe" if os.name == "nt" else "concord")
        command = [sys.executable, str(Path(__file__).resolve().with_name("m7_sdk.py"))]
        if vulkan:
            command.append("--vulkan")
        try:
            subprocess.run(command, cwd=root, check=True,
                           env=dict(os.environ, CONCORD_TEST_BIN=str(binary)))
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--vulkan", action="store_true")
    options = parser.parse_args()
    check(options.archive, options.vulkan)
