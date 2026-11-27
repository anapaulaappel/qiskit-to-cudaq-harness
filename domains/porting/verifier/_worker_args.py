"""Like _worker.py, for kernels WITH arguments (the converter-hard split): calls the kernel with each argument set
declared in the task and saves the state vectors. Knows nothing about the reference."""
import importlib.util, inspect, json, sys
import numpy as np


def main(path, out, args_json):
    import cudaq
    from cudaq.kernel.kernel_decorator import PyKernelDecorator
    cudaq.set_target("qpp-cpu")
    arg_sets = json.loads(args_json)
    spec = importlib.util.spec_from_file_location("candidato", path)  # name kept: it can appear in errors the model sees
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except BaseException as e:
        return {"status": "compile_error", "error": f"{type(e).__name__}: {e}"[:300]}
    kernels = {k: v for k, v in vars(mod).items() if isinstance(v, PyKernelDecorator)}
    if not kernels:
        return {"status": "no_kernel"}
    target = kernels.get("kernel") or list(kernels.values())[-1]
    if len(inspect.signature(target.kernelFunction).parameters) != len(arg_sets[0]):
        return {"status": "wrong_signature"}
    states = []
    for args in arg_sets:
        try:
            states.append(np.array(cudaq.get_state(target, *args), dtype=np.complex128))
        except BaseException as e:
            kind = "compile_error" if type(e).__name__ == "CompilerError" else "runtime_error"
            return {"status": kind, "error": f"{type(e).__name__}: {e}"[:300]}
    np.savez(out, *states)
    return {"status": "ok", "n": len(states)}


if __name__ == "__main__":
    print("\n" + json.dumps(main(sys.argv[1], sys.argv[2], sys.argv[3])), flush=True)
