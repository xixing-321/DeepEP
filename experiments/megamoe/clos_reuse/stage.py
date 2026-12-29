"""Export the EP16/EP32 CLOS experiment to a fresh directory, optionally building an external SDK."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REVISION = "89b76a211a5229c55f14b86c3f90499c56d98885"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "third-party/shmem", help="local SHMEM Git checkout")
    parser.add_argument("--output", type=Path, required=True, help="new source directory outside both checkouts")
    parser.add_argument("--build-sdk", action="store_true", help="also build OUTPUT/install/shmem on Linux")
    parser.add_argument("--json-header", type=Path, help="local nlohmann/json 3.11.3 single header for the SDK build")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if args.output.is_symlink() or output.exists() or ROOT in output.parents or source in output.parents:
        parser.error("--output must be a new directory outside both checkouts")

    sys.dont_write_bytecode = True
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    from build_shmem import cann_version, get_release_patch, record, shmem_release_identity, validate_shmem_sdk

    lock = json.loads((ROOT / "dependencies.lock.json").read_text(encoding="utf-8"))
    config = lock["shmem"]
    if config["revision"] != REVISION:
        parser.error("this experiment requires the pinned SHMEM 89b76a21 revision")
    release = get_release_patch(ROOT, config)
    if not release:
        parser.error("the locked SHMEM release patch is required")

    # Read the exact Git object, never the checkout's index, local edits or untracked sources.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="", GIT_OPTIONAL_LOCKS="0", GIT_NO_REPLACE_OBJECTS="1")
    if not (source / ".git").exists():
        parser.error("--source must be the root of a local SHMEM Git checkout")
    top = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=source, env=env, text=True)
    if Path(top.strip()).resolve() != source:
        parser.error("unexpected SHMEM Git root")
    archive = subprocess.check_output(
        ["git", "-c", "core.autocrlf=false", "archive", "--format=tar", REVISION], cwd=source, env=env
    )
    patch, header = [(HERE / name).read_bytes().replace(b"\r\n", b"\n") for name in ("manager.patch", "clos_reuse.h")]
    patches = [
        shmem_release_identity(config),
        {"kind": "clos-reuse-manager", "sha256": hashlib.sha256(patch).hexdigest()},
        {"kind": "clos-reuse-header", "sha256": hashlib.sha256(header).hexdigest()},
    ]
    if args.build_sdk:
        if not sys.platform.startswith("linux") or not args.json_header or not args.json_header.is_file():
            parser.error("--build-sdk requires Linux and --json-header /path/to/nlohmann/json.hpp")
        version = cann_version(lock["cann_version"])

    output.mkdir(parents=True, exist_ok=False)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        if not all(item.isfile() or item.isdir() for item in tar):
            parser.error("unexpected non-file entry in SHMEM archive")
        tar.extractall(output, filter="data")
    env["GIT_CEILING_DIRECTORIES"] = str(output.parent)
    for change in (release, patch):
        for flags in (["--check"], [], ["--reverse", "--check"]):
            subprocess.run(
                ["git", "-c", "core.autocrlf=false", "apply", *flags, "-"],
                input=change,
                cwd=output,
                env=env,
                check=True,
            )
    with (output / "src/host/transport/device_udma/clos_reuse.h").open("xb") as f:
        f.write(header)
    identity = {"revision": REVISION, "source_patches": patches}
    (output / "clos-reuse.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {REVISION} + release + CLOS reuse to {output}", flush=True)
    if not args.build_sdk:
        return

    dep = output / "3rdparty/json/single_include/nlohmann/json.hpp"
    dep.parent.mkdir(parents=True, exist_ok=True)
    dep.write_bytes(args.json_header.read_bytes())
    subprocess.run(["bash", "-e", "scripts/build.sh", "-soc_type", lock["target"]], cwd=output, env=env, check=True)
    sdk = output / "install/shmem"
    build = {
        "cann_version": version["Version"],
        "cann_timestamp": version.get("timestamp", "unknown"),
        "target": lock["target"],
        "metadata_mode": "fixed",
        "source_patches": patches,
    }
    record(sdk, REVISION, expected=config, build_info=build)
    if validate_shmem_sdk(sdk, config, require_release_patch=True)["build"] != build:
        raise RuntimeError("unexpected CLOS SDK build identity")
    print(f"SHMEM_ROOT={sdk}")


if __name__ == "__main__":
    main()
