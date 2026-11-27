"""Runs in its own process: loads a candidate and saves its state vector. Knows nothing about the reference."""
import importlib.util, inspect, json, sys
import numpy as np


def main(path, out):
    import cudaq
    from cudaq.kernel.kernel_decorator import PyKernelDecorator
    cudaq.set_target("qpp-cpu")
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
    if inspect.signature(target.kernelFunction).parameters:
        return {"status": "needs_arguments"}    # otherwise it runs with garbage and looks valid
    try:
        psi = np.array(cudaq.get_state(target), dtype=np.complex128)
    except BaseException as e:
        kind = "compile_error" if type(e).__name__ == "CompilerError" else "runtime_error"
        return {"status": kind, "error": f"{type(e).__name__}: {e}"[:300]}
    np.save(out, psi)
    return {"status": "ok", "n_amplitudes": int(psi.size)}


if __name__ == "__main__":
    print("\n" + json.dumps(main(sys.argv[1], sys.argv[2])), flush=True)
