"""Reference formulas and a persistent Python worker for the graph sheet."""

import hashlib
import json
import sys
from time import perf_counter_ns

import numpy as np


def formula(lib, name):
    if name in ("gradient", "sgd"):
        def loss(w, x, target):
            r = x * w - target
            return lib.sum(r * r) * 0.5
        if lib is np:
            def reference(x, w, target):
                g = (x * w - target) * x
                return loss(w, x, target), g if name == "gradient" else w - g * 0.125
            return reference
        if lib.__name__ == "torch":
            grad = lib.func.grad_and_value(loss)
            # Dynamo caches specializations per code object. Each track needs six
            # shapes/dtypes, but sharing one function would exceed the default eight.
            if name == "gradient":
                def torch_gradient(x, w, target):
                    g, value = grad(w, x, target)
                    return value, g
                return torch_gradient

            def torch_step(x, w, target):
                g, value = grad(w, x, target)
                return value, w - g * 0.125
            return torch_step
        import jax
        grad = jax.value_and_grad(loss)
        def jax_step(x, w, target):
            value, g = grad(w, x, target)
            return value, g if name == "gradient" else w - g * 0.125
        return jax_step
    if name == "affine":
        return lambda x, y, z: x * y + z
    if name == "ratio":
        return lambda x, y, z: (x - y) / (x + y)
    if name == "activation":
        return lambda x, y, z: lib.tanh(x * y - z)
    if name == "select":
        return lambda x, y, z: lib.where(x > y, x * z, y + z)
    if name == "shared":
        def shared(x, y, z):
            r = x * y - z
            p = r * r
            return (p + y) / (p + z)
        return shared
    if name == "horner":
        def horner(x, y, z):
            h = y
            for k in range(9):
                h = h * x + (z if k % 2 == 0 else y)
            return h
        return horner
    if name == "mse":
        def mse(x, y, z):
            r = x * y - z
            return lib.mean(r * r)
        return mse
    raise ValueError(name)


def peer(engine):
    """Convert inputs once. Force completion inside the clock for asynchronous backends."""
    identity = lambda *xs: xs
    if engine == "numpy":
        return np.__version__, identity, lambda name: formula(np, name), np.asarray
    if engine == "numexpr":
        import numexpr as ne
        ne.set_num_threads(1)
        horner = "y"
        for coefficient in "zyzyzyzyz":
            horner = f"({horner}*x+{coefficient})"
        text = {"affine": "x*y+z", "ratio": "(x-y)/(x+y)", "activation": "tanh(x*y-z)",
                "select": "where(x>y, x*z, y+z)", "horner": horner,
                "shared": "((x*y-z)*(x*y-z)+y)/((x*y-z)*(x*y-z)+z)"}
        def build(name):
            expr = text[name]
            return lambda x, y, z: ne.evaluate(expr, local_dict={"x": x, "y": y, "z": z})
        return ne.__version__, identity, build, np.asarray
    if engine == "numba":
        import numba
        # njit compiles vector expressions to a single native loop. Preserve the reduction dtype.
        def build(name):
            if name == "horner":
                @numba.njit
                def poly(x, y, z):
                    out = np.empty_like(x)
                    for i in range(x.size):
                        h = y[i]
                        for k in range(9):
                            h = h * x[i] + (z[i] if k % 2 == 0 else y[i])
                        out[i] = h
                    return out
                return poly
            if name == "mse":
                @numba.njit
                def mse(x, y, z):
                    total = 0.0
                    for i in range(x.size):
                        residual = x[i] * y[i] - z[i]
                        total += residual * residual
                    return np.asarray(total / x.size, dtype=x.dtype)
                return mse
            return numba.njit(formula(np, name))
        return numba.__version__, identity, build, np.asarray
    if engine == "jax":
        import jax
        import jax.numpy as jnp
        jax.config.update("jax_enable_x64", True)
        def prepare(*xs):
            return tuple(jax.device_put(a).block_until_ready() for a in xs)
        def build(name):
            f = jax.jit(formula(jnp, name))
            return lambda *xs: jax.block_until_ready(f(*xs))
        return jax.__version__, prepare, build, np.asarray
    if engine in ("torch", "torch-compile"):
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        def build(name):
            f = formula(torch, name)
            return torch.compile(f, fullgraph=True, dynamic=False) if engine == "torch-compile" else f
        return torch.__version__, lambda *xs: tuple(map(torch.from_numpy, xs)), build, lambda v: v.detach().numpy()
    raise ValueError(engine)


def serve(version, prepare, build, to_numpy):
    print(version, flush=True)
    for request in sys.stdin:
        name, warmups = request.split()
        buffers = tuple(np.load(f"{k}.npy", allow_pickle=False) for k in "xyz")
        hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in buffers]
        xs = prepare(*buffers)
        del buffers
        start = perf_counter_ns()
        run = build(name)
        plan = (perf_counter_ns() - start) / 1e6
        start = perf_counter_ns()
        first = run(*xs)
        elapsed = (perf_counter_ns() - start) / 1e6
        if isinstance(first, tuple):
            np.save("result.npy", to_numpy(first[0]), allow_pickle=False)
            np.save("auxiliary.npy", to_numpy(first[1]), allow_pickle=False)
        else:
            np.save("result.npy", to_numpy(first), allow_pickle=False)
        del first
        print(json.dumps({"build": plan, "first": elapsed, "inputs": hashes}), flush=True)
        if sys.stdin.readline().strip() != "warm":
            continue
        for _ in range(2 * int(warmups)):
            run(*xs)
        print("ready", flush=True)
        for line in sys.stdin:
            if line.strip() == "next":
                break
            paired = line.startswith("w")
            count = int(line[1:] if paired else line)
            start = perf_counter_ns()
            for _ in range(count):
                run(*xs)
            ns = perf_counter_ns() - start
            print(json.dumps({"ns": ns, "jit": 0, "gc": 0}) if paired else ns / (count * 1e6), flush=True)


if __name__ == "__main__":
    serve(*peer(sys.argv[1]))
