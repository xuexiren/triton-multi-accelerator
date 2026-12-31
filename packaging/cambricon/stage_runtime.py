"""Collect ELF dependencies from a matching build environment. SDK libraries stay in its base image."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess

p = argparse.ArgumentParser()
p.add_argument("prefix", type=Path)
p.add_argument("dest", type=Path)
args = p.parse_args()
root = Path(__file__).resolve().parents[2]
deps = Path(os.environ.get("CAMBRICON_DEPS", root / ".deps"))
tools = Path(os.environ.get("BUILD_DEPS_PREFIX", deps / "builddeps")).resolve()
sdk = Path(os.environ.get("NEUWARE_HOME", "/usr/local/neuware")).resolve()
if not sdk.is_dir():
    p.error(f"Set NEUWARE_HOME to the installed SDK directory (tried {sdk})")

shutil.copytree(args.prefix / "bin", args.dest / "bin")
shutil.copytree(args.prefix / "lib", args.dest / "lib")
shutil.copytree(
    args.prefix / "backends/cambricon_onnx", args.dest / "backends/cambricon_onnx"
)
shutil.copytree(root / "third_party/licenses", args.dest / "licenses/upstream")
libraries = [
    *args.dest.glob("bin/*"),
    *args.dest.glob("lib/*.so*"),
    *args.dest.glob("backends/*/*.so*"),
]
env = os.environ.copy()
env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [
    str(args.prefix.resolve() / "lib"), str(tools / "lib"), str(sdk / "lib64"),
    env.get("LD_LIBRARY_PATH"),
]))
for library in libraries:
    report = subprocess.check_output(["ldd", str(library)], text=True, env=env)
    if "not found" in report:
        raise RuntimeError(f"unresolved dependency for {library}\n{report}")
    for name, location in re.findall(r"^\s*(\S+) => (/\S+) ", report, re.M):
        source = Path(location).resolve()
        if str(source).startswith(str(sdk) + "/") or name.startswith(
            ("libcnnl", "libcnrt", "libcndrv")
        ):
            continue
        if name.startswith(("libtriton", "libonnxruntime")):
            continue
        if (
            tools in source.parents
            or "builddeps" in source.parts
            or str(source).startswith("/opt/cambricon-dev/tools/")
            or name.startswith("libb64")
        ):
            target = args.dest / "lib" / name
            if not target.exists():
                shutil.copyfile(source, target)
licenses = tools / "share/licenses"
if licenses.is_dir():
    shutil.copytree(licenses, args.dest / "licenses/builddeps")
b64 = Path("/usr/share/doc/libb64-0d/copyright")
if b64.exists():
    shutil.copyfile(b64, args.dest / "licenses/libb64.txt")
