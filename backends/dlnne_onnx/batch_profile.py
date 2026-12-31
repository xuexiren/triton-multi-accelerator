"""Select a DLNNE batch mode from the model's ONNX input shapes."""
import os
import sys

import onnx


def compiler_profile(path):
    graph = onnx.load(path, load_external_data=False).graph
    initializers = {tensor.name for tensor in graph.initializer}
    inputs = [value for value in graph.input if value.name not in initializers]
    if not inputs:
        raise ValueError("batched models need at least one input")
    modes = set()
    profile = []
    for value in inputs:
        dims = value.type.tensor_type.shape.dim
        if not dims:
            raise ValueError("missing batch dimension on " + value.name)
        leading = dims[0]
        if leading.HasField("dim_value"):
            if leading.dim_value != 1:
                raise ValueError("fixed leading dimension must be 1 for SDK implicit batching: " + value.name)
            modes.add("implicit")
        else:
            modes.add("explicit")
            if any(dim.dim_value <= 0 for dim in dims[1:]):
                raise ValueError("dynamic batch requires fixed non-batch dimensions: " + value.name)
            profile.extend([value.name, ",".join(str(dim.dim_value) for dim in dims[1:])])
    if len(modes) != 1:
        raise ValueError("all model inputs must use the same kind of batch dimension")
    return [modes.pop()] + profile


if __name__ == "__main__":
    compiler = os.path.join(os.path.dirname(os.path.realpath(__file__)), "compile-dlnne")
    try:
        args = compiler_profile(sys.argv[2])
    except Exception as exc:
        sys.exit("dlnne_onnx batch profile: " + str(exc))
    os.execv(compiler, [compiler] + sys.argv[1:] + args)
