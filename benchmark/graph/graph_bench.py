"""Reference formulas and a persistent Python worker for the graph sheet."""

import hashlib
import json
import sys
from time import perf_counter_ns

import numpy as np

TRAIN_LABELS = {
    "gradient": "Loss + gradient",
    "sgd": "SGD step",
    "matmul": "Matrix product + gradient",
    "mlp": "Two-layer MLP",
    "softmax": "Softmax VJP",
    "cross_entropy": "Cross-entropy + gradient",
    "adam": "Adam step",
}


def input_keys(name):
    return {"softmax": "xy", "cross_entropy": "xy", "mlp": "xyzu", "adam": "xyzuv"}.get(name, "xyz")


def inputs_for(case, dtype, n, seed=247):
    """N is a work tier. Never materialize a quadratic array for a dense case."""
    rng = np.random.default_rng(seed)

    def draw(shape, low=-1.0, high=1.0):
        return rng.uniform(low, high, shape).astype(dtype)

    if case in ("matmul", "mlp"):
        batch = (n + 63) // 64
        x = draw((batch, 8, 1))
        w = draw((8, 8), -0.25, 0.25)
        if case == "matmul":
            return x, w, draw((batch, 8))
        return x, w, draw(8, -0.25, 0.25), draw(batch)
    if case in ("softmax", "cross_entropy"):
        batch = (n + 7) // 8
        logits = draw((batch, 8), -4.0, 4.0)
        if case == "softmax":
            return logits, draw((batch, 8))
        labels = np.eye(8, dtype=dtype)[rng.integers(0, 8, batch)]
        return logits, labels
    vectors = tuple(draw(n, 0.125, 1.125) for _ in "xyz")
    if case == "adam":
        return (*vectors, draw(n, -0.1, 0.1), draw(n, 0.01, 0.1))
    return vectors


def dense_reference(case):
    # Independent matrix products for the oracle. Timed engines contract via
    # broadcast multiplication and summation on exactly the same input layouts.
    if case == "matmul":
        def matmul(x, w, target):
            x = x[..., 0]
            residual = x @ w - target
            return 0.5 * np.mean(residual ** 2), (x.T @ residual) / residual.size
        return matmul

    def mlp(x, w, head, target):
        x = x[..., 0]
        h = np.tanh(x @ w)
        residual = h @ head - target
        delta = residual / residual.size
        hidden = (delta[:, None] * head) * (1 - h * h)
        return 0.5 * np.mean(residual ** 2), x.T @ hidden, h.T @ delta
    return mlp


def training(lib, name):
    if lib is np:
        if name in ("matmul", "mlp"):
            return dense_reference(name)
        if name in ("softmax", "cross_entropy"):
            def reference(logits, other):
                shifted = logits - np.max(logits, axis=1, keepdims=True)
                e = np.exp(shifted)
                total = np.sum(e, axis=1, keepdims=True)
                p = e / total
                if name == "softmax":
                    return p, p * (other - np.sum(other * p, axis=1, keepdims=True))
                return -np.sum(other * (shifted - np.log(total))), p - other
            return reference

        def vector(x, w, target, *state):
            residual = x * w - target
            value = np.sum(residual * residual) * 0.5
            g = residual * x
            if name == "adam":
                m = 0.9 * state[0] + (1 - 0.9) * g
                v = 0.999 * state[1] + (1 - 0.999) * np.square(g)
                step = (m / (1 - 0.9**12)) / (np.sqrt(v / (1 - 0.999**12)) + 1e-8)
                return value, w - 0.001 * step, m, v
            return value, g if name == "gradient" else w - g * 0.125
        return vector

    torch = lib.__name__ == "torch"
    if torch:
        def value_and_grad(loss, argnums):
            transform = lib.func.grad_and_value(loss, argnums=argnums)

            def evaluate(*args):
                g, value = transform(*args)
                return value, g
            return evaluate
        vjp = lib.func.vjp
    else:
        import jax
        value_and_grad = jax.value_and_grad
        vjp = jax.vjp

    # A separate entry point per compiled case keeps six specializations (two
    # dtypes by three sizes) within Dynamo's default limit of eight per function.
    if name == "matmul":
        def dense_loss(x, w, target):
            residual = lib.sum(x * w, 1) - target
            return lib.mean(residual * residual) * 0.5
        grad = value_and_grad(dense_loss, argnums=1)

        def matmul(x, w, target):
            return grad(x, w, target)
        return matmul
    if name == "mlp":
        def network_loss(x, w, head, target):
            h = lib.tanh(lib.sum(x * w, 1))
            error = lib.sum(h * head, 1) - target
            return lib.mean(error * error) * 0.5
        grad = value_and_grad(network_loss, argnums=(1, 2))

        def mlp(x, w, head, target):
            value, (dw, dh) = grad(x, w, head, target)
            return value, dw, dh
        return mlp
    if name in ("softmax", "cross_entropy"):
        def normalize(logits):
            if torch:
                shift = lib.amax(logits, dim=1, keepdim=True).detach()
            else:
                shift = jax.lax.stop_gradient(lib.max(logits, axis=1, keepdims=True))
            centered = logits - shift
            exp = lib.exp(centered)
            total = lib.sum(exp, 1, True) if torch else lib.sum(exp, axis=1, keepdims=True)
            return centered, exp, total
        if name == "softmax":
            def probabilities(logits):
                _, exp, total = normalize(logits)
                return exp / total

            def softmax(logits, seed):
                p, pull = vjp(probabilities, logits)
                return p, pull(seed)[0]
            return softmax

        def negative_log_likelihood(logits, labels):
            centered, _, total = normalize(logits)
            return -lib.sum(labels * (centered - lib.log(total)))
        grad = value_and_grad(negative_log_likelihood, argnums=0)

        def cross_entropy(logits, labels):
            return grad(logits, labels)
        return cross_entropy

    def loss(w, x, target):
        r = x * w - target
        return lib.sum(r * r) * 0.5
    grad = value_and_grad(loss, argnums=0)
    if name == "gradient":
        def gradient(x, w, target):
            return grad(w, x, target)
        return gradient
    if name == "sgd":
        def sgd(x, w, target):
            value, g = grad(w, x, target)
            return value, w - g * 0.125
        return sgd

    def adam(x, w, target, m0, v0):
        value, g = grad(w, x, target)
        m = 0.9 * m0 + 0.1 * g
        v = 0.999 * v0 + 0.001 * g * g
        corrected_m = m / (1 - 0.9**12)
        corrected_v = v / (1 - 0.999**12)
        return value, w - 0.001 * corrected_m / (lib.sqrt(corrected_v) + 1e-8), m, v
    return adam


def formula(lib, name):
    if name in TRAIN_LABELS:
        return training(lib, name)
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
        name, warmups, *_ = request.split()
        buffers = tuple(np.load(f"{k}.npy", allow_pickle=False) for k in input_keys(name))
        hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in buffers]
        xs = prepare(*buffers)
        del buffers
        start = perf_counter_ns()
        run = build(name)
        plan = (perf_counter_ns() - start) / 1e6
        start = perf_counter_ns()
        first = run(*xs)
        elapsed = (perf_counter_ns() - start) / 1e6
        for i, result in enumerate(first if isinstance(first, tuple) else (first,)):
            filename = "result.npy" if i == 0 else "auxiliary.npy" if i == 1 else f"auxiliary{i}.npy"
            np.save(filename, to_numpy(result), allow_pickle=False)
        del result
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
