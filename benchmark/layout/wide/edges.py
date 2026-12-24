"""Add boundary cases to the paired inputs and pin the result bytes with NumPy."""
import csv
from hashlib import sha256
import sys

import numpy as np

from twin import sample


TYPES = ("bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
         "float16", "float32", "float64", "complex128")


def mixed_scalars():
    for dtype in TYPES:
        kind = np.dtype(dtype).kind
        if kind == "c":
            values = (2 + 1j, 2 - 3j)
        elif kind == "b":
            values = (False, True)
        elif kind == "u":
            values = (2, np.iinfo(dtype).max)
        elif kind == "i":
            values = (-3, np.iinfo(dtype).min)
        else:
            values = (-1.5, 0.25)
        for value in values:
            scalar = np.array(value, dtype=dtype)
            for n in (15, 16, 17, 18, 19, 20, 29, 30, 31, 32, 33, 257, 1000):
                i = np.arange(n)
                a = (i % 19 - 9) + 1j * (i % 13 - 6)
                for op in ("add", "multiply", "subtract"):
                    fn = getattr(np, op)
                    for side in ("left", "right"):
                        result = fn(a, scalar) if side == "right" else fn(scalar, a)
                        yield [op, f"mixed-{side}-{dtype}", a.dtype.name, n, "", 0, 0,
                               *signature(result), a.tobytes().hex(), scalar.tobytes().hex()]


def edge_rows():
    rng = np.random.default_rng(1337)
    for dtype in ("float32", "float64"):
        unsigned = np.uint32 if dtype == "float32" else np.uint64
        payload = 0xffc1ab54 if dtype == "float32" else 0xfff8abcde0013322
        for n in [*range(1, 161), 255, 256, 257, 1023, 1024, 1025, 8191, 8192, 8193, 65535, 65536, 65537]:
            for x in (rng.choice([-0., 0.], n).astype(dtype),
                      rng.choice([-1., -0., 0., 1.], n).astype(dtype),
                      rng.standard_normal(n).astype(dtype),
                      np.frombuffer(rng.bytes(np.dtype(dtype).itemsize * n), dtype=dtype)):
                for op in ("max", "min"):
                    yield op, x, None
            for i in (-1, rng.integers(0, n)):
                x = np.linspace(-3., 5., n, dtype=dtype)
                x.view(unsigned)[i] = payload
                for op in ("max", "min"):
                    yield op, x, None

    for dtype in TYPES:
        dt = np.dtype(dtype)

        def generate(n):
            if dt.kind in "iu":
                return np.frombuffer(rng.bytes(n * dt.itemsize), dtype=dt)
            if dt.kind == "b":
                return rng.integers(0, 2, n) != 0
            return rng.integers(-9, 10, n).astype(dt)

        for n in (1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129,
                  255, 256, 257, 509, 511, 512, 513, 2047, 4099):
            a, b = generate(n), generate(n)
            for op in ("add", "multiply", "subtract", "bitwise_and", "bitwise_or", "bitwise_xor"):
                if dt.kind == "b" and op == "subtract":
                    continue
                if op.startswith("bitwise") and dt.kind not in "biu":
                    continue
                yield op, a, b
            for op in ("min", "max"):
                yield op, a, None

    for dtype in ("int64", "uint64"):
        for n in (529, 546, 911, 4099, 100003):
            x = np.arange(n, dtype=np.int64) - n // 2
            if dtype == "uint64":
                x = x.astype(dtype) ^ np.uint64(1 << 63)
            for op in ("min", "max"):
                for i in range(4):
                    y = x.copy() if op == "max" else x[::-1].copy()
                    if i == 1:
                        y[-16:] = y[:16]
                    elif i == 2:
                        y[n // 2] = np.iinfo(dtype).min if op == "min" else np.iinfo(dtype).max
                    elif i == 3:
                        rng.shuffle(y)
                    yield op, y, None


def signature(result):
    return [result.dtype.name, "x".join(map(str, result.shape)), sha256(result).hexdigest()]


if __name__ == "__main__":
    print("NumPy", np.__version__)
    with open(sys.argv[1]) as src, open(sys.argv[2], "w", newline="") as dest:
        reader, writer = csv.reader(src), csv.writer(dest, lineterminator="\n")
        writer.writerow(next(reader))
        for r in reader:
            x, y, fn = sample(r[0], r[1], r[2], int(r[3]))
            if signature(np.asarray(fn())) + [x.tobytes().hex(), y.tobytes().hex()] != r[7:]:
                raise ValueError(f"Changed fixture or reference result for {r[:4]}")
            writer.writerow(r)
            del fn
        for op, x, y in edge_rows():
            fn = getattr(np, op)
            result = np.asarray(fn(x) if y is None else fn(x, y))
            writer.writerow([op, "api", x.dtype.name, len(x), "", 0, 0, *signature(result),
                             x.tobytes().hex(), "" if y is None else y.tobytes().hex()])
        writer.writerows(mixed_scalars())
