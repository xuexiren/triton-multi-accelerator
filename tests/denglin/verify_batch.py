"""Generate and test dynamic-batch ONNX fixtures on an explicit-control Triton server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def create(repository):
    import onnx
    from onnx import helper as h, TensorProto

    for name, leading, maximum in [
        ("explicit", "N", 4), ("implicit", 1, 4), ("native", 4, 0), ("wrong", 4, 4)
    ]:
        root = Path(repository) / name
        (root / "1").mkdir(parents=True, exist_ok=True)
        def tensor(key):
            return h.make_tensor_value_info(key, TensorProto.FLOAT, [leading, 3, 4, 4])
        graph = h.make_graph([h.make_node("Add", ["x", "y"], ["sum"]),
                              h.make_node("Sub", ["x", "y"], ["difference"])], name,
                             [tensor("x"), tensor("y")], [tensor("sum"), tensor("difference")])
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 11)])
        model.ir_version = 7
        onnx.save(model, str(root / "1/model.onnx"))
        dims = [3, 4, 4] if maximum else [4, 3, 4, 4]
        config = ['backend: "dlnne_onnx"', 'instance_group [{kind: KIND_DENGLIN gpus:[0]}]',
                  'max_batch_size: {}'.format(maximum)]
        reshape = ' reshape {shape:[1,3,4,4]}' if name == 'implicit' else ''
        for field, names in [('input', ['x', 'y']), ('output', ['sum', 'difference'])]:
            config.append(field + ' [' + ', '.join(
                '{{ name:"{}" data_type: TYPE_FP32 dims:{}{} }}'.format(n, dims, reshape) for n in names) + ']')
        if maximum:
            config.append('dynamic_batching {preferred_batch_size:[4] max_queue_delay_microseconds:150000}')
        (root / "config.pbtxt").write_text('\n'.join(config) + '\n')


def verify(url):
    def request(path, body=None):
        payload = None if body is None else json.dumps(body).encode()
        with urlopen(Request(url.rstrip('/') + '/v2/' + path, data=payload,
                             headers={'Content-Type': 'application/json'}), timeout=180) as response:
            raw = response.read()
            return json.loads(raw) if raw else None

    def infer(name, batch, seed, outputs):
        x = [seed + j for j in range(batch * 48)]
        y = [2 * j - seed for j in range(batch * 48)]
        shape = [batch, 3, 4, 4]
        tensors = [dict(name=n, data=data, datatype='FP32', shape=shape) for n, data in [('x', x), ('y', y)]]
        r = request('models/' + name + '/infer',
                    dict(inputs=tensors, outputs=[{'name': n} for n in outputs]))
        assert {o['name'] for o in r['outputs']} == set(outputs)
        for output in r['outputs']:
            expected = [a + b for a, b in zip(x, y)] if output['name'] == 'sum' else [a - b for a, b in zip(x, y)]
            assert output['shape'] == shape and output['data'] == expected, (name, batch, seed, output['name'])

    def counters(name):
        s = request('models/' + name + '/stats')['model_stats'][0]
        return int(s['inference_count']), int(s['execution_count'])

    def expect_rejected(fn):
        try:
            fn()
        except HTTPError as error:
            assert error.code == 400, error
            return
        raise AssertionError('expected a rejected request')

    for name in ('implicit', 'explicit', 'native'):
        request('repository/models/' + name + '/load', {})
        if name == 'native':
            infer(name, 4, 7, ['difference', 'sum'])
            expect_rejected(lambda: infer(name, 1, 7, ['sum']))
            continue
        for batch in (1, 4, 2, 3, 1):
            infer(name, batch, 17, ['difference', 'sum'])
        expect_rejected(lambda: infer(name, 5, 3, ['sum']))
        for batches in ([1, 1, 1, 1], [1, 2, 1], [3, 1]):
            before = counters(name)
            gate = Barrier(len(batches))
            def worker(index):
                gate.wait(timeout=5)
                infer(name, batches[index], index * 19 + 1, ['sum'] if index % 2 else ['difference', 'sum'])
            with ThreadPoolExecutor(len(batches)) as pool:
                list(pool.map(worker, range(len(batches))))
            after = counters(name)
            delta = tuple(b - a for a, b in zip(before, after))
            assert delta == (4, 1), (name, batches, delta)
            print(name, batches, 'sample/execution delta', delta)
    expect_rejected(lambda: request('repository/models/wrong/load', {}))
    print('PASS: variable batch, merged requests, output selection, fixed-batch compatibility and rejection')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--create', metavar='MODEL_REPOSITORY')
    group.add_argument('--url', metavar='SERVER_URL')
    args = parser.parse_args()
    if args.create:
        create(args.create)
    else:
        verify(args.url)
