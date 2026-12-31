"""Start Triton without devices and check HTTP V2 and the gRPC listener."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def smoke(prefix):
    version = (Path(__file__).resolve().parents[1] / "src/server/TRITON_VERSION").read_text().strip()
    with socket.socket() as sock, socket.socket() as grpc_sock:
        sock.bind(("127.0.0.1", 0))
        grpc_sock.bind(("127.0.0.1", 0))
        grpc_port = grpc_sock.getsockname()[1]
        port = sock.getsockname()[1]
    api = f"http://127.0.0.1:{port}/v2"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(prefix / "lib"), env.get("LD_LIBRARY_PATH")]))
    with tempfile.TemporaryDirectory() as repo:
        server = subprocess.Popen([
            str(prefix / "bin/tritonserver"),
            "--model-repository=" + repo, "--model-control-mode=explicit",
            "--http-address=127.0.0.1", f"--http-port={port}",
            "--grpc-address=127.0.0.1", f"--grpc-port={grpc_port}",
        ], env=env)
        try:
            deadline = time.monotonic() + 30
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"tritonserver exited with status {server.returncode}")
                try:
                    with urlopen(api + "/health/ready", timeout=2):
                        break
                except URLError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.2)
            with socket.create_connection(("127.0.0.1", grpc_port), timeout=2):
                pass
            with urlopen(api + "/health/live", timeout=2), urlopen(api, timeout=2) as response:
                metadata = json.load(response)
                if metadata["version"] != version:
                    raise RuntimeError(f"Expected Triton {version}, got {metadata}")
            with urlopen(Request(api + "/repository/index", method="POST"), timeout=2) as response:
                if json.load(response) != []:
                    raise RuntimeError("Expected an empty model repository")
        finally:
            server.terminate()
            try:
                server.wait(timeout=35)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
                raise
        if server.returncode:
            raise RuntimeError(f"Shutdown failed with status {server.returncode}")
    print(f"Triton {version} HTTP and gRPC listener smoke test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path, help="Triton installation directory")
    smoke(parser.parse_args().prefix.resolve())
