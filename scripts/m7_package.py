"""Assemble a private experimental archive from a locked service and built workers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"
EXE = ".exe" if WINDOWS else ""
BRIDGE = "concord_bridge.dll" if WINDOWS else "libconcord_bridge.so"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rust_notices(files, host):
    metadata = json.loads(subprocess.check_output([
        "cargo", "metadata", "--locked", "--offline", "--format-version", "1",
        "--filter-platform", host, "--features", "concord/bundle"]))
    packages = {p["id"]: p for p in metadata["packages"]}
    edges = {n["id"]: n["deps"] for n in metadata["resolve"]["nodes"]}
    todo = [p["id"] for p in packages.values() if p["name"] == "concord"]
    seen, report = set(), []
    while todo:
        key = todo.pop()
        if key in seen:
            continue
        seen.add(key)
        todo.extend(dep["pkg"] for dep in edges[key]
                    if any(d["kind"] != "dev" for d in dep["dep_kinds"]))
        pkg = packages[key]
        if not pkg["source"]:
            continue
        name = pkg["name"] + "-" + pkg["version"]
        root = Path(pkg["manifest_path"]).parent
        count = 0
        for path in root.rglob("*"):
            if (path.is_file() and not path.is_symlink()
                    and path.name.upper().startswith(("LICENSE", "COPYING", "NOTICE", "COPYRIGHT"))):
                files[f"notices/rust/{name}/{path.relative_to(root).as_posix()}"] = path.read_bytes()
                count += 1
        # Some crates publish a subdirectory of a repository and omit the
        # repository-level license files. Only use version-specific copies.
        if not count:
            for path in (ROOT / "notices" / name).glob("LICENSE*"):
                files[f"notices/rust/{name}/{path.name}"] = path.read_bytes()
                count += 1
        if not count or not pkg["license"]:
            raise RuntimeError(f"Review missing license information for {name}")
        report.append((name, pkg["license"], count))
    files["notices/rust.tsv"] = ("crate\tdeclared license\tnotice files\n" + "".join(
        f"{name}\t{license_id}\t{count}\n" for name, license_id, count in sorted(report))).encode()


def assemble(vulkan):
    os.chdir(ROOT)
    host = next(line.split()[1] for line in subprocess.check_output(
        ["rustc", "-vV"], text=True).splitlines() if line.startswith("host:"))
    if host not in ("x86_64-pc-windows-msvc", "x86_64-unknown-linux-gnu"):
        raise RuntimeError("Unsupported build host")
    # Encoded flags preserve spaces in user profile and checkout paths.
    env = os.environ.copy()
    flags = [f"--remap-path-prefix={Path.home()}=/user",
             f"--remap-path-prefix={ROOT}=/concord"]
    if "CARGO_HOME" in env:
        flags.append(f"--remap-path-prefix={env['CARGO_HOME']}=/cargo")
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(flags)
    subprocess.run(["cargo", "build", "--release", "--locked", "-p", "concord",
                    "--features", "bundle", "--target-dir", "target/bundle-build", "-j", "5"], check=True, env=env)
    name = "concord" + EXE
    files = {name: (ROOT / "target/bundle-build/release" / name).read_bytes(),
             "README.md": (ROOT / "docs/m7-install.md").read_bytes(),
             "LICENSE": (ROOT / "LICENSE").read_bytes(),
             "NOTICE": (ROOT / "NOTICE").read_bytes(),
             "Cargo.lock": (ROOT / "Cargo.lock").read_bytes()}
    workers = {"cpu": "m1"}
    if vulkan:
        workers["vulkan"] = "m4"
    for pool, tree in workers.items():
        for binary in ("concord-worker" + EXE, BRIDGE):
            files[f"workers/{pool}/{binary}"] = (ROOT / "target" / tree / binary).read_bytes()
    patch = ROOT / "native/ranges/qwen2.patch"
    # CMake names the extraction after the patch bytes on this platform.
    vendor = ROOT / "target/m1" / ("vendor-" + digest(patch.read_bytes())[:10])
    files["notices/llama.cpp-b13382/LICENSE"] = (vendor / "LICENSE").read_bytes()
    for path in (vendor / "licenses").glob("LICENSE*"):
        files["notices/llama.cpp-b13382/" + path.name] = path.read_bytes()
    files["notices/qwen2.patch"] = patch.read_bytes()
    rust_notices(files, host)
    for filename, data in files.items():
        for root in (Path.home(), ROOT):
            if any(str(root).lower().encode(enc) in data.lower() for enc in ("utf8", "utf-16le")):
                raise RuntimeError(f"Build path found in {filename}. Rebuild native workers.")
    files["SHA256SUMS"] = "".join(
        f"{digest(data)}  {path}\n" for path, data in sorted(files.items())).encode()
    output = ROOT / "target/packages" / f"concord-experimental-{host}-{'-'.join(workers)}.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w") as archive:
        for path, data in sorted(files.items()):
            info = zipfile.ZipInfo(path)
            info.create_system = 3
            executable = path == name or path.startswith("workers/")
            info.external_attr = (0o100755 if executable else 0o100644) << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    checksum = digest(output.read_bytes())
    output.with_suffix(".zip.sha256").write_bytes(f"{checksum}  {output.name}\n".encode())
    print(checksum, output.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vulkan", action="store_true")
    assemble(parser.parse_args().vulkan)
