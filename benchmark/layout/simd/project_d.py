"""NumPy-first tangent and inverse tangent audits with Project C's layout matrix."""
import project_c as unary
from matrix import Case, np

OPS = ("arctan", "tan")


def cases(suite):
    yield from unary.cases(suite, OPS)
    if suite == "edges":
        for op in OPS:
            for dtype in ("float16", "float32", "float64", "complex128"):
                for layout in ("C", "step", "F", "reverse", "row"):
                    yield Case("near", op, dtype, layout, (5, 515))


def generate(c, shape, dt, op, special):
    if c.profile == "cancel":
        return np.resize(np.array([0j, complex(-0., 0.), 1j, -1j, complex(-0., 2.),
                                   complex(-0., -2.), complex(1e-150, 1.), complex(-1e-150, -1.),
                                   1.25+22j, 2.-23j, 3.+460j, 0.25-1.25j, 0.25+0.875j]), shape)
    if c.profile == "near":
        points = [0., .125, np.sqrt(2)-1, 1., np.sqrt(2)+1, 8., 16., 1024.]
        points += [k * np.pi / 4 for k in range(1, 18)]
        t = np.empty((), dt).real.dtype
        x = np.array(points, t)
        y = np.concatenate([x, -x])
        x = np.concatenate([np.nextafter(y, -np.inf), y, np.nextafter(y, np.inf)])
        return np.resize(x.astype(dt), shape)
    if dt in ("float16", "float32", "float64", "complex128") and c.profile in ("random", "sparse"):
        u = np.random.RandomState(42).random_sample(shape)
        x = np.asarray((u * 4 - 2) * np.pi if op == "tan" else u * 8 - 4, dtype=dt)
        if c.profile == "sparse":
            s = [-0., np.inf, -np.inf, np.nan, np.finfo(dt).smallest_subnormal]
            x.flat[::31] = np.resize(np.array(s, dt), x.flat[::31].shape)
        return x
    return unary.generate(c, shape, dt, op, special)


if __name__ == "__main__":
    unary.main(cases, generate, __doc__)
