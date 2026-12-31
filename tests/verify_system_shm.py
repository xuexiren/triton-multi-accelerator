"""Exercise the io_batch (Ascend) and implicit/explicit (DLNNE) test models.

Run on the server host, in its IPC namespace, with --allow-client-shm=true.
Generate the models with tests/ascend/verify_io.py or tests/denglin/verify_batch.py.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from multiprocessing.shared_memory import SharedMemory
import struct
from threading import Barrier
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def verify(url, model):
    def request(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = Request(url.rstrip("/") + "/v2/" + path, data, {"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=180) as response:
                payload = response.read()
                return json.loads(payload) if payload else None
        except HTTPError as error:
            raise RuntimeError(f"{path}: {error.read().decode()}") from error

    dims, width, difference = (([2], 2, "delta") if model == "io_batch"
                               else ([3, 4, 4], 48, "difference"))
    request("repository/models/" + model + "/load", {})

    def infer(batch, seed, output, gate=None):
        count = batch * width
        x = [seed + i for i in range(count)]
        y = [2 * i + 1 for i in range(count)]
        values = struct.Struct("<" + str(count) + "f")
        size = values.size
        region = SharedMemory(create=True, size=3 * size + 32)
        path = "systemsharedmemory/region/" + region.name
        try:
            region.buf[:] = b"\xa5" * region.size
            values.pack_into(region.buf, 8, *x)
            values.pack_into(region.buf, size + 16, *y)
            before = bytes(region.buf)
            request(path + "/register", {"key": "/" + region.name, "byte_size": region.size})
            try:
                def tensor(name, offset):
                    return {"name": name, "parameters": {"shared_memory_region": region.name,
                            "shared_memory_offset": offset, "shared_memory_byte_size": size}}

                inputs = [dict(tensor(name, offset), shape=[batch] + dims, datatype="FP32")
                          for name, offset in (("x", 8), ("y", size + 16))]
                out_offset = 2 * size + 24
                if gate:
                    gate.wait(timeout=10)
                result = request("models/" + model + "/infer", {
                    "inputs": inputs, "outputs": [tensor(output, out_offset)]})
                assert [o["name"] for o in result["outputs"]] == [output]
                assert result["outputs"][0]["shape"] == [batch] + dims
                expected = [a + b if output == "sum" else a - b for a, b in zip(x, y)]
                assert list(values.unpack_from(region.buf, out_offset)) == expected
                assert region.buf[:out_offset] == before[:out_offset]
                assert region.buf[out_offset + size:] == before[out_offset + size:]
            finally:
                request(path + "/unregister", {})
        finally:
            region.close()
            region.unlink()

    def execution_count():
        return int(request("models/" + model + "/stats")["model_stats"][0]["execution_count"])

    infer(4, 7, "sum")
    before = execution_count()
    gate = Barrier(4)
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(infer, 1, i + 1, "sum" if i % 2 else difference, gate) for i in range(4)]
        for job in jobs:
            job.result()
    assert execution_count() == before + 1, "expected one merged batch on an idle test instance"
    print(model, "passed single-request and merged-batch shared-memory I/O")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("model", choices=["io_batch", "implicit", "explicit"])
    args = parser.parse_args()
    verify(args.url, args.model)
