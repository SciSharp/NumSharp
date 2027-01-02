"""numpy_twins.py — the NumPy side of the NDIter probes (same shapes, same timing policy).

    python benchmark/nditer/probes/numpy_twins.py fixed     # twin of fixed_cost_probe.cs
    python benchmark/nditer/probes/numpy_twins.py ab        # twin of ab_ops_probe.cs (id<TAB>ns rows)
    python benchmark/nditer/probes/numpy_twins.py angles    # twin of angles_probe.cs
    python benchmark/nditer/probes/numpy_twins.py narrow [ABCDE]   # twin of narrow_probe.cs (2-D block kernel)
    python benchmark/nditer/probes/numpy_twins.py fancy_where [ABC] # twin of fancy_where_probe.cs (fancy index, where= runs, masked narrow rows; its section D is C#-only)
    python benchmark/nditer/probes/numpy_twins.py neighbours [EFG]  # twin of neighbours_probe.cs (fancy-index neighbours, where= neighbours, Tier 2 claims)
    python benchmark/nditer/probes/numpy_twins.py repeated_rows [types]  # twin of repeated_rows_probe.cs
    python benchmark/nditer/probes/numpy_twins.py bool_half         # twin of bool_half_probe.cs
    python benchmark/nditer/probes/numpy_twins.py half_scans DIR    # writes inputs for half_scans_probe.cs
    python benchmark/nditer/probes/numpy_twins.py half_arg_math DIR # writes inputs for half_arg_math_probe.cs
    python benchmark/nditer/probes/numpy_twins.py arg_math_dtypes DIR # all numeric types, half_arg_math_probe.cs
    python benchmark/nditer/probes/numpy_twins.py unary_tables DIR [half] [scalar-reference] # six unary ufuncs, same C# probe
    python benchmark/nditer/probes/numpy_twins.py repeat_two DIR    # inputs for repeat_two_probe.cs
    python benchmark/nditer/probes/numpy_twins.py repeat_many DIR   # larger counts, same probe
    python benchmark/nditer/probes/numpy_twins.py integer_masks DIR # reference for integer_masks_probe.cs
    python benchmark/nditer/probes/numpy_twins.py numeric_predicates DIR # reference for numeric_predicates_probe.cs
    python benchmark/nditer/probes/numpy_twins.py broadcast_unary DIR  # writes inputs for broadcast_unary_probe.cs
    python benchmark/nditer/probes/numpy_twins.py unique_family DIR [extended]  # inputs for unique_probe.cs
    python benchmark/nditer/probes/numpy_twins.py broadcast_cast [types|copies]  # twin of broadcast_cast_probe.cs
    python benchmark/nditer/probes/numpy_twins.py close [half]      # twin of close_probe.cs
    python benchmark/nditer/probes/numpy_twins.py complex_close DIR # reference for complex_close_probe.cs
    python benchmark/nditer/probes/numpy_twins.py complex_close_views DIR # same probe for mixed inputs
    python benchmark/nditer/probes/numpy_twins.py real_close DIR # same probe for real-only pairs
    python benchmark/nditer/probes/numpy_twins.py join before.tsv after.tsv [numpy.tsv]

Run with OPENBLAS_NUM_THREADS=1 so nothing on the NumPy side fans out, and on a hybrid P/E-core host
with NS_PROBE_AFFINITY=<hex mask> (the same mask as the C# probe) so both sides sit on one P-core.
See docs/NDITER_PERF_DISCOVERY.md.
"""
import sys
import time

import numpy as np


def best_ns(body):
    t = time.perf_counter()
    body()
    while time.perf_counter() - t < 0.06:
        body()
    t0 = time.perf_counter()
    pc = 0
    while time.perf_counter() - t0 < 0.02:
        body()
        pc += 1
    per = (time.perf_counter() - t0) / pc
    it = max(1, min(1_000_000, int(round(0.001 / max(per, 1e-9)))))
    rds = max(3, int(0.15 / max(it * per, 1e-9)) + 1)
    best = float("inf")
    for _ in range(rds):
        t0 = time.perf_counter()
        for _ in range(it):
            body()
        best = min(best, (time.perf_counter() - t0) * 1e9 / it)
    return best


def best_ms(body, rounds=7):
    t = time.perf_counter()
    body()
    while time.perf_counter() - t < 0.08:
        body()
    best = float("inf")
    for _ in range(rounds):
        t0 = time.perf_counter()
        body()
        best = min(best, (time.perf_counter() - t0) * 1e3)
    return best


def fixed():
    a = np.arange(1000, dtype=np.float64)
    b = a + 1.0
    o = np.empty(1000)
    RO, WO = ["readonly"], ["writeonly"]
    print("--- A. np.nditer construction (ns) ---")
    print(f"nditer 1op            : {best_ns(lambda: np.nditer(a)):.1f}")
    print(f"nditer 3op exl        : {best_ns(lambda: np.nditer((a, b, o), flags=['external_loop'], op_flags=[RO, RO, WO])):.1f}")
    print("--- B. strided rows positive (2M f64), ms [ns/row] ---")
    for w in (4, 16, 64):
        rows = 2_097_152 // w
        back = np.arange(rows * 2 * w, dtype=np.float64).reshape(rows, 2 * w)
        sv, dst = back[:, :w], np.empty((rows, w))
        t = best_ms(lambda: np.positive(sv, out=dst))
        print(f"w={w:4d} rows={rows:7d}: np.positive(out) {t:.3f} [{t * 1e6 / rows:.1f}]")
    print("--- C. contiguous elementwise 1M / 10M (ms) ---")
    for n in (1_000_000, 10_000_000):
        A = (np.arange(n, dtype=np.float64) % 97.0) + 1.0
        B = (np.arange(n, dtype=np.float64) % 31.0) + 2.0
        O = np.empty(n)
        print(f"n={n:9d}: np.add(out) {best_ms(lambda: np.add(A, B, out=O)):.3f}  np.sqrt(out) {best_ms(lambda: np.sqrt(A, out=O)):.3f}  np.positive(out) {best_ms(lambda: np.positive(A, out=O)):.3f}")
    for n in (1, 1000, 100_000):
        a = (np.arange(n, dtype=np.float64) % 97.0) + 1.0
        b = (np.arange(n, dtype=np.float64) % 31.0) + 2.0
        o = np.empty(n)
        ob = np.empty(n, dtype=bool)
        sa = ((np.arange(2 * n, dtype=np.float64) % 53.0) + 1.0)[::2]
        sb = ((np.arange(2 * n, dtype=np.float64) % 17.0) + 1.0)[::2]
        ipa = a.copy()
        print(f"--- D. production routes n={n} (ns/call) ---")
        print(f"np.add(a,b,out=o)          : {best_ns(lambda: np.add(a, b, out=o)):.1f}")
        print(f"np.multiply(a,b,out=a)     : {best_ns(lambda: np.multiply(ipa, b, out=ipa)):.1f}")
        print(f"np.less(a,b,out=ob)        : {best_ns(lambda: np.less(a, b, out=ob)):.1f}")
        print(f"np.sqrt(a,out=o)           : {best_ns(lambda: np.sqrt(a, out=o)):.1f}")
        print(f"np.negative(a,out=o)       : {best_ns(lambda: np.negative(a, out=o)):.1f}")
        print(f"np.positive(a,out=o)       : {best_ns(lambda: np.positive(a, out=o)):.1f}")
        print(f"np.add(a,b) new            : {best_ns(lambda: np.add(a, b)):.1f}")
        print(f"np.add(sa,sb) strided new  : {best_ns(lambda: np.add(sa, sb)):.1f}")
    print("--- E. allocation ---")
    print(f"np.empty(1000)             : {best_ns(lambda: np.empty(1000)):.1f}")


def ab():
    for n in (1000, 100_000):
        tag = "1K" if n == 1000 else "100K"
        R, C = (25, 40) if n == 1000 else (250, 400)
        a = (np.arange(n, dtype=np.float64) % 97.0) + 1.0
        b = (np.arange(n, dtype=np.float64) % 31.0) + 2.0
        o = np.empty(n)
        A = ((np.arange(n, dtype=np.float64) % 97.0) + 1.0).reshape(R, C)
        At = A.T
        row = (np.arange(C, dtype=np.float64) % 5.0) + 1.0
        col = ((np.arange(R, dtype=np.float64) % 5.0) + 1.0).reshape(R, 1)
        sa = ((np.arange(2 * n, dtype=np.float64) % 53.0) + 1.0)[::2]
        sb = ((np.arange(2 * n, dtype=np.float64) % 17.0) + 1.0)[::2]
        af32 = (np.arange(n, dtype=np.float32) % 977) + 1
        ai32 = (np.arange(n) % 1000).astype(np.int32)
        mask = (np.arange(n) % 2) == 0
        sparse = (np.arange(n) % 97) == 0
        mask_dst = a.copy()
        anan = a.copy()
        anan[3] = np.nan
        dst_strided = np.empty(2 * n)[::2]
        ob = np.empty(n, dtype=bool)
        ipa = a.copy()
        idx = ((np.arange(n, dtype=np.int64) * 2654435761) % n).astype(np.int32)

        def masked_set():
            mask_dst[mask] = 5.0

        rows = [
            (f"add(A,row) bcast@{tag}", lambda: np.add(A, row)),
            (f"add(A,col) bcast@{tag}", lambda: np.add(A, col)),
            (f"add(sa,sb) strided@{tag}", lambda: np.add(sa, sb)),
            (f"add(At,At) transposed@{tag}", lambda: np.add(At, At)),
            (f"sqrt(sa) strided@{tag}", lambda: np.sqrt(sa)),
            (f"sqrt(ai32) promote@{tag}", lambda: np.sqrt(ai32)),
            (f"less(A,row) bcast@{tag}", lambda: np.less(A, row)),
            (f"less(sa,sb) strided@{tag}", lambda: np.less(sa, sb)),
            (f"left_shift(ai32,1)@{tag}", lambda: np.left_shift(ai32, 1)),
            (f"add(a,b,out)@{tag}", lambda: np.add(a, b, out=o)),
            (f"multiply(a,b,out=a) inplace@{tag}", lambda: np.multiply(ipa, b, out=ipa)),
            (f"add(a,b,out,where)@{tag}", lambda: np.add(a, b, out=o, where=mask)),
            (f"less(a,b,out)@{tag}", lambda: np.less(a, b, out=ob)),
            (f"sqrt(a,out)@{tag}", lambda: np.sqrt(a, out=o)),
            (f"sqrt(af32,out f64) cast@{tag}", lambda: np.sqrt(af32, out=o)),
            (f"copyto(strided,src)@{tag}", lambda: np.copyto(dst_strided, a)),
            (f"At.copy()@{tag}", lambda: At.copy()),
            (f"ravel(At)@{tag}", lambda: np.ravel(At)),
            (f"sa.astype(f32)@{tag}", lambda: sa.astype(np.float32)),
            (f"concatenate([a,b])@{tag}", lambda: np.concatenate([a, b])),
            (f"pad(a,2)@{tag}", lambda: np.pad(a, 2)),
            (f"diff(a)@{tag}", lambda: np.diff(a)),
            (f"a.fill(1.0)@{tag}", lambda: ipa.fill(1.0)),
            (f"sum(A,axis=1)@{tag}", lambda: np.sum(A, axis=1)),
            (f"sum(At,axis=1)@{tag}", lambda: np.sum(At, axis=1)),
            (f"amin(A,axis=1)@{tag}", lambda: np.amin(A, axis=1)),
            (f"sum(af32,dtype=f64)@{tag}", lambda: np.sum(af32, dtype=np.float64)),
            (f"nanmax(anan)@{tag}", lambda: np.nanmax(anan)),
            (f"nanmean(anan)@{tag}", lambda: np.nanmean(anan)),
            (f"nanstd(anan)@{tag}", lambda: np.nanstd(anan)),
            (f"any(sparse)@{tag}", lambda: np.any(sparse)),
            (f"all(mask)@{tag}", lambda: np.all(mask)),
            (f"cumsum(A,axis=1)@{tag}", lambda: np.cumsum(A, axis=1)),
            (f"average(a,weights=b)@{tag}", lambda: np.average(a, weights=b)),
            (f"where(cond,a,b)@{tag}", lambda: np.where(mask, a, b)),
            (f"a[mask]@{tag}", lambda: a[mask]),
            (f"a[mask]=5@{tag}", masked_set),
            (f"count_nonzero(a)@{tag}", lambda: np.count_nonzero(a)),
            (f"argwhere(mask)@{tag}", lambda: np.argwhere(mask)),
            (f"nonzero(sparse)@{tag}", lambda: np.nonzero(sparse)),
            (f"sort(A,axis=1)@{tag}", lambda: np.sort(A, axis=1)),
            (f"argsort(A,axis=1)@{tag}", lambda: np.argsort(A, axis=1)),
            (f"np.nditer class iternext@{tag}", lambda: [None for _ in np.nditer(a)]),
            (f"copy(a) contiguous@{tag}", lambda: a.copy()),
            (f"a[idx] fancy@{tag}", lambda: a[idx]),
        ]
        for name, body in rows:
            print(f"{name}\t{best_ns(body):.1f}")


def angles():
    print("--- (1) narrow strided rows, 2M f64 (ms) ---")
    for w in (4, 16, 64):
        rows = 2_097_152 // w
        back = np.arange(rows * 2 * w, dtype=np.float64).reshape(rows, 2 * w)
        sv, d = back[:, :w], np.empty((rows, w))
        print(f"w={w:4d}: np.positive(out) {best_ms(lambda: np.positive(sv, out=d)):.3f}  np.sqrt(out) {best_ms(lambda: np.sqrt(sv, out=d)):.3f}")
    n = 100_000
    a = (np.arange(n, dtype=np.float64) % 97.0) + 1.0
    b = (np.arange(n, dtype=np.float64) % 31.0) + 2.0
    o = np.empty(n)
    alt = (np.arange(n) % 2) == 0
    blocks = ((np.arange(n) // 64) % 2) == 0
    half = np.arange(n) < n // 2
    print("--- (2) where= masked, 100K (us) ---")
    print(f"where=alternating {best_ns(lambda: np.add(a, b, out=o, where=alt)) / 1e3:.1f}  where=64-blocks {best_ns(lambda: np.add(a, b, out=o, where=blocks)) / 1e3:.1f}  where=half {best_ns(lambda: np.add(a, b, out=o, where=half)) / 1e3:.1f}  unmasked {best_ns(lambda: np.add(a, b, out=o)) / 1e3:.1f}")
    idx = ((np.arange(n, dtype=np.int64) * 2654435761) % n).astype(np.int32)
    vals = np.arange(n, dtype=np.float64)
    dst = a.copy()

    def scat():
        dst[idx] = vals

    print("--- (3) fancy index vs take/put, 100K (us) ---")
    print(f"a[idx] {best_ns(lambda: a[idx]) / 1e3:.1f}  np.take {best_ns(lambda: np.take(a, idx)) / 1e3:.1f}  a[idx]=v {best_ns(scat) / 1e3:.1f}  np.put {best_ns(lambda: np.put(dst, idx, vals)) / 1e3:.1f}")
    print("--- (4) allocation floor (ns) ---")
    print(f"np.empty(1000) {best_ns(lambda: np.empty(1000)):.1f}  np.empty(1) {best_ns(lambda: np.empty(1)):.1f}")
    # Interleaved and repeated on purpose (see the C# twin): a one-shot placement number is not evidence.
    print("--- (5) 1M add: page-offset stagger, 5 interleaved reps (ms) ---")
    n = 1_000_000
    A = (np.arange(n, dtype=np.float64) % 97.0) + 1.0
    B = (np.arange(n, dtype=np.float64) % 31.0) + 2.0
    O = np.empty(n)
    m = n - 1024
    print(f"page offsets mod 4096: A {A.ctypes.data % 4096}  B {B.ctypes.data % 4096}  O {O.ctypes.data % 4096}")
    for rep in range(5):
        t0 = best_ms(lambda: np.add(A[:m], B[:m], out=O[:m]), 15)
        t1 = best_ms(lambda: np.add(A[:m], B[16:16 + m], out=O[32:32 + m]), 15)
        t2 = best_ms(lambda: np.add(A[:m], B[8:8 + m], out=O[16:16 + m]), 15)
        print(f"rep{rep}: natural (same) offsets {t0:.3f}   B+128B/O+256B {t1:.3f}   B+64B/O+128B {t2:.3f}")


def best_us(body):
    return best_ns(body) / 1e3


def narrow(sections="ABCDE"):
    """Twin of narrow_probe.cs — the 2-D block kernel outside the first report's regime."""
    if "A" in sections:
        print("=== (A) f64 (rows, w) strided view, out=: positive | add | sqrt ===")
        for total in (100_000, 1_000_000, 2_097_152):
            for w in (1, 2, 3, 4, 8, 16, 64):
                rows = total // w
                back = np.arange(rows * 2 * w, dtype=np.float64).reshape(rows, 2 * w)
                back2 = (np.arange(rows * 2 * w, dtype=np.float64) % 7.0).reshape(rows, 2 * w)
                sv, sv2, dst = back[:, :w], back2[:, :w], np.empty((rows, w))
                tp = best_us(lambda: np.positive(sv, out=dst))
                ta = best_us(lambda: np.add(sv, sv2, out=dst))
                ts = best_us(lambda: np.sqrt(sv, out=dst))
                print(f"N={total:8d} w={w:3d} rows={rows:7d}: positive {tp:9.1f} [{tp * 1e3 / rows:5.2f}]  add {ta:9.1f} [{ta * 1e3 / rows:5.2f}]  sqrt {ts:9.1f} [{ts * 1e3 / rows:5.2f}]   (us [ns/row])")
    if "B" in sections:
        print("=== (B) 1M other dtypes (rows, w) out=: positive | add ===")
        for dt, name, widths in ((np.float32, "f32", (3, 4, 8, 16)), (np.uint8, "u8", (3, 16, 32)), (np.int32, "i32", (3, 4, 8))):
            total = 1_000_000
            for w in widths:
                rows = total // w
                back = (np.arange(rows * 2 * w) % 100).astype(dt).reshape(rows, 2 * w)
                back2 = (np.arange(rows * 2 * w) % 7).astype(dt).reshape(rows, 2 * w)
                sv, sv2, dst = back[:, :w], back2[:, :w], np.empty((rows, w), dtype=dt)
                tp = best_us(lambda: np.positive(sv, out=dst))
                ta = best_us(lambda: np.add(sv, sv2, out=dst))
                print(f"{name:4s} w={w:3d} rows={rows:7d}: positive {tp:9.1f} [{tp * 1e3 / rows:5.2f}]  add {ta:9.1f} [{ta * 1e3 / rows:5.2f}]")
    if "C" in sections:
        print("=== (C) 1M f64 exp(out) | mod(sv, 3.0, out) | contiguous twins ===")
        for w in (4, 16, 64):
            total = 1_000_000
            rows = total // w
            back = ((np.arange(rows * 2 * w, dtype=np.float64) % 13.0) + 0.5).reshape(rows, 2 * w)
            sv, dst = back[:, :w], np.empty((rows, w))
            flat, fdst = np.ascontiguousarray(sv), np.empty((rows, w))
            te, tec = best_us(lambda: np.exp(sv, out=dst)), best_us(lambda: np.exp(flat, out=fdst))
            tm, tmc = best_us(lambda: np.mod(sv, 3.0, out=dst)), best_us(lambda: np.mod(flat, 3.0, out=fdst))
            print(f"w={w:3d} rows={rows:7d}: exp {te:9.1f} [{te * 1e3 / rows:5.2f}] (contig {tec:8.1f})   mod {tm:9.1f} [{tm * 1e3 / rows:5.2f}] (contig {tmc:8.1f})")
    if "D" in sections:
        print("=== (D) 1M f64 broadcast shapes, out=: add(A,col) | multiply(view,2.0) | view*2.0 | add(A,row) | add(view,col) ===")
        for c in (4, 16, 64):
            total = 1_000_000
            r = total // c
            A = (np.arange(total, dtype=np.float64) % 97.0).reshape(r, c)
            col = (np.arange(r, dtype=np.float64) % 5.0).reshape(r, 1)
            row = (np.arange(c, dtype=np.float64) % 5.0).reshape(1, c)
            back = np.arange(r * 2 * c, dtype=np.float64).reshape(r, 2 * c)
            sv, dst = back[:, :c], np.empty((r, c))
            tc = best_us(lambda: np.add(A, col, out=dst))
            tms = best_us(lambda: np.multiply(sv, 2.0, out=dst))
            tos = best_us(lambda: sv * 2.0)
            tr = best_us(lambda: np.add(A, row, out=dst))
            tvc = best_us(lambda: np.add(sv, col, out=dst))
            print(f"c={c:3d} rows={r:7d}: add(A,col) {tc:8.1f} [{tc * 1e3 / r:5.2f}]  multiply(sv,2.0,out) {tms:8.1f} [{tms * 1e3 / r:5.2f}]  sv*2.0 {tos:8.1f}  add(A,row) {tr:8.1f} [{tr * 1e3 / r:5.2f}]  add(sv,col) {tvc:8.1f} [{tvc * 1e3 / r:5.2f}]")
    if "E" in sections:
        print("=== (E) 2M f64 3-D: flattenable x[:, :, :w] vs non-flattenable x[::2, :, :w], out=: positive | add ===")
        for w in (4, 16):
            total = 2_097_152
            d1 = 64
            d0 = total // (w * d1)
            x = np.arange(d0 * d1 * 2 * w, dtype=np.float64).reshape(d0, d1, 2 * w)
            y = (np.arange(d0 * d1 * 2 * w, dtype=np.float64) % 7.0).reshape(d0, d1, 2 * w)
            flat, flat2, dstF = x[:, :, :w], y[:, :, :w], np.empty((d0, d1, w))
            half, half2, dstH = x[::2, :, :w], y[::2, :, :w], np.empty(((d0 + 1) // 2, d1, w))
            rowsF, rowsH = d0 * d1, ((d0 + 1) // 2) * d1
            tpf, taf = best_us(lambda: np.positive(flat, out=dstF)), best_us(lambda: np.add(flat, flat2, out=dstF))
            tph, tah = best_us(lambda: np.positive(half, out=dstH)), best_us(lambda: np.add(half, half2, out=dstH))
            print(f"w={w:3d}: flat  positive {tpf:8.1f} [{tpf * 1e3 / rowsF:5.2f}]  add {taf:8.1f} [{taf * 1e3 / rowsF:5.2f}]   |  ::2  positive {tph:8.1f} [{tph * 1e3 / rowsH:5.2f}]  add {tah:8.1f} [{tah * 1e3 / rowsH:5.2f}]")


# ---------------------------------------------------------------------------
# fancy_where — the NumPy twin of fancy_where_probe.cs (identical keys): (A) the fancy-index
# operator vs np.take/np.put at 1K/100K/10M, (B) where= across mask run lengths, (C) where=
# over narrow strided rows. Masks use `//` (the C# side uses np.floor_divide — `/` on an
# integer NDArray is true division).
# ---------------------------------------------------------------------------
def _fw_row(key, us):
    print(f"{key}\t{us!r}")


def fancy_where_a():
    for n in (1_000, 100_000, 10_000_000):
        tag = {1_000: "1K", 100_000: "100K"}.get(n, "10M")
        a = (np.arange(n, dtype=np.float64) % 97.0) + 1.0
        ai = np.arange(n, dtype=np.int32)
        idx32 = ((np.arange(n, dtype=np.int64) * 2654435761) % n).astype(np.int32)
        idx64 = idx32.astype(np.int64)
        vals = np.arange(n, dtype=np.float64)
        vals_i = np.arange(n, dtype=np.int32)
        dst = a.copy()
        dst_i = ai.copy()
        _fw_row(f"{tag}|f64|get|a[idx32]", best_us(lambda: a[idx32]))
        _fw_row(f"{tag}|f64|get|a[idx64]", best_us(lambda: a[idx64]))
        _fw_row(f"{tag}|f64|get|take(a,idx32)", best_us(lambda: np.take(a, idx32)))
        _fw_row(f"{tag}|f64|get|take(a,idx64)", best_us(lambda: np.take(a, idx64)))
        _fw_row(f"{tag}|i32|get|a[idx32]", best_us(lambda: ai[idx32]))
        _fw_row(f"{tag}|i32|get|take(a,idx64)", best_us(lambda: np.take(ai, idx64)))

        def s1():
            dst[idx32] = vals

        def s2():
            dst[idx64] = vals

        def s3():
            dst[idx64] = 3.0

        def s4():
            dst_i[idx32] = vals_i

        _fw_row(f"{tag}|f64|set|a[idx32]=v", best_us(s1))
        _fw_row(f"{tag}|f64|set|a[idx64]=v", best_us(s2))
        _fw_row(f"{tag}|f64|set|put(a,idx64,v)", best_us(lambda: np.put(dst, idx64, vals)))
        _fw_row(f"{tag}|f64|set|a[idx64]=scalar", best_us(s3))
        _fw_row(f"{tag}|i32|set|a[idx32]=v", best_us(s4))
        _fw_row(f"{tag}|i32|set|put(a,idx64,v)", best_us(lambda: np.put(dst_i, idx64, vals_i)))
        if n >= 8:
            rows_ = n // 8
            m = a.reshape(rows_, 8)
            ridx = ((np.arange(rows_, dtype=np.int64) * 2654435761) % rows_).astype(np.int64)
            rvals = np.arange(rows_ * 8, dtype=np.float64).reshape(rows_, 8)
            md = m.copy()

            def s5():
                md[ridx] = rvals

            def s6():
                md[ridx] = rvals[0]

            _fw_row(f"{tag}|f64|get2d|m[ridx]", best_us(lambda: m[ridx]))
            _fw_row(f"{tag}|f64|get2d|take(m,ridx,0)", best_us(lambda: np.take(m, ridx, axis=0)))
            _fw_row(f"{tag}|f64|set2d|m[ridx]=v", best_us(s5))
            _fw_row(f"{tag}|f64|set2d|m[ridx]=row", best_us(s6))


def fancy_where_b():
    for n in (100_000, 1_000_000):
        tag = "100K" if n == 100_000 else "1M"
        a = (np.arange(n, dtype=np.float64) % 97.0) + 1.0
        b = (np.arange(n, dtype=np.float64) % 31.0) + 2.0
        o = np.empty(n)
        ar = np.arange(n)
        for run in (1, 8, 64, 1024):
            mask = (ar // run % 2) == 0
            _fw_row(f"{tag}|add|where=run{run}", best_us(lambda: np.add(a, b, out=o, where=mask)))
            if run == 64:
                _fw_row(f"{tag}|sqrt|where=run{run}", best_us(lambda: np.sqrt(a, out=o, where=mask)))
        half = ar < n // 2
        all_t = ar >= 0
        all_f = ar < 0
        _fw_row(f"{tag}|add|where=half", best_us(lambda: np.add(a, b, out=o, where=half)))
        _fw_row(f"{tag}|add|where=allTrue", best_us(lambda: np.add(a, b, out=o, where=all_t)))
        _fw_row(f"{tag}|add|where=allFalse", best_us(lambda: np.add(a, b, out=o, where=all_f)))
        _fw_row(f"{tag}|add|unmasked", best_us(lambda: np.add(a, b, out=o)))


def fancy_where_c():
    for w in (3, 4, 16):
        total = 1_000_000
        rows_ = total // w
        back = (np.arange(rows_ * 2 * w, dtype=np.float64) % 97.0 + 1.0).reshape(rows_, 2 * w)
        back2 = (np.arange(rows_ * 2 * w, dtype=np.float64) % 31.0 + 2.0).reshape(rows_, 2 * w)
        sv, sv2 = back[:, :w], back2[:, :w]
        o = np.empty((rows_, w))
        ar = np.arange(rows_ * w).reshape(rows_, w)
        blocks = (ar // 64 % 2) == 0
        rowmask = ((np.arange(rows_) % 2) == 0)[:, None]
        colmask = ((np.arange(w) % 2) == 0)[None, :]
        _fw_row(f"1M|w{w}|add|where=blocks64", best_us(lambda: np.add(sv, sv2, out=o, where=blocks)))
        _fw_row(f"1M|w{w}|add|where=rowmask", best_us(lambda: np.add(sv, sv2, out=o, where=rowmask)))
        _fw_row(f"1M|w{w}|add|where=colmask", best_us(lambda: np.add(sv, sv2, out=o, where=colmask)))
        _fw_row(f"1M|w{w}|sqrt|where=blocks64", best_us(lambda: np.sqrt(sv, out=o, where=blocks)))
        _fw_row(f"1M|w{w}|add|unmasked", best_us(lambda: np.add(sv, sv2, out=o)))
        _fw_row(f"1M|w{w}|sqrt|unmasked", best_us(lambda: np.sqrt(sv, out=o)))



def fancy_where(sections="ABC"):
    if "A" in sections:
        fancy_where_a()
    if "B" in sections:
        fancy_where_b()
    if "C" in sections:
        fancy_where_c()


# ---------------------------------------------------------------------------
# neighbours — the NumPy twin of neighbours_probe.cs (identical keys): (E) the fancy-index shapes
# still on the delegate route, (F) where= neighbours, (G) the Tier 2 claims. Masks use `//`.
# ---------------------------------------------------------------------------
def _nb_row(key, us):
    print(f"{key}\t{us!r}")


def neighbours_e():
    for n in (100_000, 1_000_000):
        tag = "100K" if n == 100_000 else "1M"
        side = int(np.sqrt(n))
        m = (np.arange(side * side, dtype=np.float64) % 97.0 + 1.0).reshape(side, side)
        mT = m.T
        a = (np.arange(n, dtype=np.float64) % 97.0) + 1.0
        ri = (np.arange(n, dtype=np.int64) * 2654435761) % side
        ci = (np.arange(n, dtype=np.int64) * 40503) % side
        rk = (np.arange(side, dtype=np.int64) * 2654435761) % side
        idx = (np.arange(n, dtype=np.int64) * 2654435761) % n
        idx_view = np.concatenate([idx, idx])[::2]
        mask = (np.arange(n) % 2) == 0
        mask_few = (np.arange(n) % 100) == 0
        vals = np.arange(n, dtype=np.float64)
        dst = a.copy()
        dst_view = np.arange(2 * n, dtype=np.float64)[::2]
        col_vals = np.arange(side * side, dtype=np.float64).reshape(side, side)

        def set2():
            m[ri, ci] = vals

        def setcol():
            m[:, rk] = col_vals

        def setmask_s():
            dst[mask] = 3.0

        def setmask_v():
            dst[mask] = vals[mask]

        def setview():
            dst_view[idx] = vals

        _nb_row(f"{tag}|fancy|m[ri,ci] (2 index arrays)", best_us(lambda: m[ri, ci]))
        _nb_row(f"{tag}|fancy|m[:, rk] (column gather)", best_us(lambda: m[:, rk]))
        _nb_row(f"{tag}|fancy|m[rk, :2] (rows + slice)", best_us(lambda: m[rk, :2]))
        _nb_row(f"{tag}|fancy|mT[rk] (F-order source rows)", best_us(lambda: mT[rk]))
        _nb_row(f"{tag}|fancy|a[idx[::2]] (strided index view)", best_us(lambda: a[idx_view]))
        _nb_row(f"{tag}|fancy|m[ri,ci]=v (2-array set)", best_us(set2))
        _nb_row(f"{tag}|fancy|m[:, rk]=v (column set)", best_us(setcol))
        _nb_row(f"{tag}|mask|a[mask] (50%)", best_us(lambda: a[mask]))
        _nb_row(f"{tag}|mask|a[mask] (1%)", best_us(lambda: a[mask_few]))
        _nb_row(f"{tag}|mask|a[mask]=scalar (50%)", best_us(setmask_s))
        _nb_row(f"{tag}|mask|a[mask]=v (50%)", best_us(setmask_v))
        _nb_row(f"{tag}|mask|compress", best_us(lambda: np.compress(mask, a)))
        _nb_row(f"{tag}|mask|count_nonzero", best_us(lambda: np.count_nonzero(mask)))
        _nb_row(f"{tag}|take|axis1 m.take(rk, axis=1)", best_us(lambda: np.take(m, rk, axis=1)))
        _nb_row(f"{tag}|put|put(view[::2], idx, v)", best_us(lambda: np.put(dst_view, idx, vals)))
        _nb_row(f"{tag}|put|view[::2][idx]=v", best_us(setview))


def neighbours_f():
    for n in (100_000, 1_000_000):
        tag = "100K" if n == 100_000 else "1M"
        a = (np.arange(n, dtype=np.float64) % 97.0) + 1.0
        b = (np.arange(n, dtype=np.float64) % 31.0) + 2.0
        a32, b32 = a.astype(np.float32), b.astype(np.float32)
        o = np.empty(n)
        ob = np.empty(n, dtype=bool)
        ar = np.arange(n)
        blocks = (ar // 64 % 2) == 0
        _nb_row(f"{tag}|where|add(f32,f32,out=f64,where) cast-out", best_us(lambda: np.add(a32, b32, out=o, where=blocks)))
        _nb_row(f"{tag}|where|add(f32,f32,out=f64) cast-out unmasked", best_us(lambda: np.add(a32, b32, out=o)))
        _nb_row(f"{tag}|where|less(a,b,out,where)", best_us(lambda: np.less(a, b, out=ob, where=blocks)))
        _nb_row(f"{tag}|where|less(a,b,out)", best_us(lambda: np.less(a, b, out=ob)))
        _nb_row(f"{tag}|where|copyto(o,a,where)", best_us(lambda: np.copyto(o, a, where=blocks)))
        _nb_row(f"{tag}|where|np.where(mask,a,b)", best_us(lambda: np.where(blocks, a, b)))
        _nb_row(f"{tag}|where|add(a,b,where) no out (alloc)", best_us(lambda: np.add(a, b, where=blocks)))
        w = 4
        rows_ = n // w
        sv2 = b.reshape(rows_, w)
        o32 = np.empty((rows_, w), dtype=np.float32)
        m2 = blocks.reshape(rows_, w)
        back = (np.arange(rows_ * 2 * w, dtype=np.float64) % 97.0 + 1.0).reshape(rows_, 2 * w)
        svs = back[:, :4]
        o2 = np.empty((rows_, w))
        _nb_row(f"{tag}|where|rows w4 add(view,view,out=f32,where) cast-out", best_us(lambda: np.add(svs, sv2, out=o32, where=m2, casting="unsafe")))
        _nb_row(f"{tag}|where|rows w4 add(view,view,out,where)", best_us(lambda: np.add(svs, sv2, out=o2, where=m2)))


def neighbours_g():
    for n in (100_000, 1_000_000):
        tag = "100K" if n == 100_000 else "1M"
        i32 = (np.arange(n, dtype=np.int32) % 97) + 1
        i64 = i32.astype(np.int64)
        f32 = i32.astype(np.float32)
        f64 = i32.astype(np.float64)
        o64 = np.empty(n)
        _nb_row(f"{tag}|cast|sqrt(i32)", best_us(lambda: np.sqrt(i32)))
        _nb_row(f"{tag}|cast|sqrt(i32,out=f64)", best_us(lambda: np.sqrt(i32, out=o64)))
        _nb_row(f"{tag}|cast|sqrt(i64)", best_us(lambda: np.sqrt(i64)))
        _nb_row(f"{tag}|cast|sqrt(f32)", best_us(lambda: np.sqrt(f32)))
        _nb_row(f"{tag}|cast|sqrt(f64)", best_us(lambda: np.sqrt(f64)))
        _nb_row(f"{tag}|cast|exp(i32)", best_us(lambda: np.exp(i32)))
        _nb_row(f"{tag}|cast|negative(i32,out=f64)", best_us(lambda: np.negative(i32, out=o64)))
        _nb_row(f"{tag}|cast|add(i32,f64)", best_us(lambda: np.add(i32, f64)))
        _nb_row(f"{tag}|cast|astype(i32->f64)", best_us(lambda: i32.astype(np.float64)))
        _nb_row(f"{tag}|reduce|sum(f32,dtype=f64)", best_us(lambda: np.sum(f32, dtype=np.float64)))
        _nb_row(f"{tag}|reduce|sum(f32)", best_us(lambda: np.sum(f32)))
        _nb_row(f"{tag}|reduce|sum(i32) (->i64)", best_us(lambda: np.sum(i32)))
        _nb_row(f"{tag}|reduce|mean(f32)", best_us(lambda: np.mean(f32)))
        _nb_row(f"{tag}|reduce|sum(i32,dtype=f64)", best_us(lambda: np.sum(i32, dtype=np.float64)))
        for w in (3, 4, 8, 16, 64):
            rows_ = n // w
            x = f64[:rows_ * w].reshape(rows_, w)
            _nb_row(f"{tag}|axis|sum(x,axis=1) w{w}", best_us(lambda: np.sum(x, axis=1)))
            _nb_row(f"{tag}|axis|max(x,axis=1) w{w}", best_us(lambda: np.max(x, axis=1)))
            _nb_row(f"{tag}|axis|mean(x,axis=1) w{w}", best_us(lambda: np.mean(x, axis=1)))
            xt = f64[:rows_ * w].reshape(w, rows_)
            _nb_row(f"{tag}|axis|sum(xt,axis=0) ({w},N)", best_us(lambda: np.sum(xt, axis=0)))
    for n in (1, 16, 100, 1000):
        a = np.arange(n, dtype=np.float64) + 1.0
        b = a.copy()
        o = a.copy()
        i32 = np.arange(n, dtype=np.int32)
        _nb_row(f"tiny{n}|add(out)", best_us(lambda: np.add(a, b, out=o)))
        _nb_row(f"tiny{n}|add (alloc)", best_us(lambda: np.add(a, b)))
        _nb_row(f"tiny{n}|sqrt(out)", best_us(lambda: np.sqrt(a, out=o)))
        _nb_row(f"tiny{n}|sqrt(i32) cast", best_us(lambda: np.sqrt(i32)))
        _nb_row(f"tiny{n}|sum", best_us(lambda: np.sum(a)))
        _nb_row(f"tiny{n}|less(out)", best_us(lambda: np.less(a, b)))



def neighbours(sections="EFG"):
    if "E" in sections:
        neighbours_e()
    if "F" in sections:
        neighbours_f()
    if "G" in sections:
        neighbours_g()


def repeated_row_types():
    """All integer accumulator inputs, plus the Boolean and Char layouts (Char uses uint16)."""
    from math import prod

    def measure(key, op, expected):
        np.testing.assert_array_equal(op(), expected, strict=True)
        _nb_row(key, best_us(op))

    def check(name, row, rows, extended=False):
        a = np.broadcast_to(row, (rows, row.size))
        dtype = np.uint64 if row.dtype.kind == "u" else np.int64
        values = row.tolist()
        total = sum(values)
        product = prod(values) % 2**64
        if dtype == np.int64 and product >= 2**63:
            product -= 2**64
        sums = np.full(rows, total, dtype)
        products = np.full(rows, product, dtype)
        key = f"{name}/{rows}x{row.size}" if extended else name
        measure(f"{key}/sum", lambda: np.sum(a, 1), sums)
        measure(f"{key}/prod", lambda: np.prod(a, 1), products)
        if not extended or rows != 1024:
            return

        columns, reverse = a.T, a[:, ::-1]
        cube = np.broadcast_to(row.reshape(1, -1, 1), (32, row.size, 32))
        measure(f"{name}/transposed/sum", lambda: np.sum(columns, 0), sums)
        measure(f"{name}/transposed/prod", lambda: np.prod(columns, 0), products)
        measure(f"{name}/reversed/sum", lambda: np.sum(reverse, -1), sums)
        measure(f"{name}/reversed/prod", lambda: np.prod(reverse, -1), products)
        measure(f"{name}/middle/sum", lambda: np.sum(cube, 1, keepdims=True), sums.reshape(32, 1, 32))
        measure(f"{name}/middle/prod", lambda: np.prod(cube, 1, keepdims=True), products.reshape(32, 1, 32))
        measure(f"{name}/explicit/sum", lambda: np.sum(a, 1, dtype=dtype), sums)
        measure(f"{name}/explicit/prod", lambda: np.prod(a, 1, dtype=dtype), products)
        measure(f"{name}/explicit/mean", lambda: np.mean(a, 1, dtype=dtype), np.full(rows, total // row.size, dtype))
        if row.dtype == np.bool_:
            measure("bool/logical/prod", lambda: np.prod(a, 1, dtype=bool), np.zeros(rows, bool))

    data = 2 * (np.arange(1024) % 5) + 1
    for t in ("i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8"):
        check(np.dtype(t).name, data.astype(t), 1024)
    for rows, width in ((16, 33), (1024, 1024)):
        check("bool", np.where(data[:width] == 1, 0, 128).astype("u1").view("?"), rows, True)
        check("char", (data[:width] + 32768).astype("u2"), rows, True)


def repeated_rows():
    """Int32 reductions on repeated rows and two controls, in microseconds."""
    from math import prod

    def measure(key, op, expected):
        np.testing.assert_array_equal(op(), expected, strict=True)
        _nb_row(key, best_us(op))

    for rows, width in [(2, 3), (16, 33), (1024, 1024), (2048, 2048), (65536, 7)]:
        row = 2 * (np.arange(width, dtype=np.int32) % 5) + 1
        a = np.broadcast_to(row, (rows, width))
        sums = np.full(rows, sum(row.tolist()), dtype=np.int64)
        product = (prod(row.tolist()) + 2**63) % 2**64 - 2**63
        measure(f"sum/row/{rows}x{width}", lambda: np.sum(a, 1), sums)
        measure(f"prod/row/{rows}x{width}", lambda: np.prod(a, 1), np.full(rows, product, np.int64))
        if rows == 1024:
            columns, reverse, dense = a.T, a[:, ::-1], a.copy()
            measure("sum/transposed", lambda: np.sum(columns, 0), sums)
            measure("sum/reversed", lambda: np.sum(reverse, -1), sums)
            measure("sum/reduce_broadcast_axis", lambda: np.sum(a, 0), rows * row.astype(np.int64))
            measure("sum/dense", lambda: np.sum(dense, 1), sums)


def integer_masks(directory):
    """Reference metadata and timings for integer_masks_probe.cs. Each call returns or fills a mask."""
    from hashlib import sha256
    from pathlib import Path

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    inputs = dict(Boolean="?", SByte="i1", Byte="u1", Int16="i2", UInt16="u2", Char="u2",
                  Int32="i4", UInt32="u4", Int64="i8", UInt64="u8")
    outputs = dict(inputs, Half="f2", Single="f4", Double="f8", Complex="c16")
    rows = []

    def measure(name, layout, a, out=None, where=None):
        for fn in (np.isnan, np.isinf, np.isfinite):
            key = f"{fn.__name__}/{name}/{layout}/{a.size}"
            if where is not None:
                call = lambda: fn(a, out=out, where=where)
            elif out is not None:
                call = lambda: fn(a, out=out)
            else:
                call = lambda: fn(a)
            value = fn is np.isfinite
            if out is not None:
                out.fill(not value)
            result = call()
            assert out is None or result is out
            assert result.dtype == (np.bool_ if out is None else out.dtype)
            assert np.all(result == (value if where is None else np.where(where, value, not value)))
            shape = ",".join(map(str, result.shape))
            strides = ",".join(str(s // result.itemsize) for s in result.strides)
            rows.append((key, shape, strides, sha256(result.tobytes()).hexdigest()))
            del result
            _nb_row(key, best_us(call))

    n = 1 << 20
    x = np.arange(2 * n, dtype=np.int32)
    for name, dtype in inputs.items():
        a = x[:n].astype(dtype)
        measure(name, "flat", a)
        measure(name, "out-Boolean", a, np.empty(n, dtype=bool))
    for size in (33, 4096, 4 * n):
        measure("Int32", "flat", np.arange(size, dtype=np.int32))
    a = x[:n]
    measure("Int32", "reversed", a[::-1])
    measure("Int32", "step2", x[1::2])
    measure("Int32", "F", a.reshape(1024, 1024).T)
    measure("Int32", "permuted", a.reshape(32, 128, 256).transpose(1, 2, 0))
    measure("Int32", "broadcast", np.broadcast_to(a[:1024], (1024, 1024)))
    measure("Int32", "offset-out", a, np.empty(n + 1, dtype=bool)[1:])
    measure("Int32", "F-out", a.reshape(1024, 1024), np.empty((1024, 1024), dtype=bool, order="F"))
    for name, dtype in outputs.items():
        if name != "Boolean":
            measure("Int32", f"out-{name}", a, np.empty(n, dtype=dtype))
    # Controls for the iterator fallback.
    measure("Int32", "strided-out", a, np.empty(2 * n, dtype=bool)[1::2])
    measure("Int32", "where", a, np.empty(n, dtype=bool), a % 3 != 1)
    (root / "cases.tsv").write_text("".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")


def unique_family(directory, extended=False):
    """NumPy inputs and byte checks for unique_probe.cs. Integer and complex unique_values are sets."""
    from decimal import Decimal
    from hashlib import sha256
    from pathlib import Path

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    cases = []
    ops = ("unique", "unique_values", "unique_counts", "unique_inverse", "unique_all")

    def measure(dtype, layout, data, functions=ops, scale=0):
        name = f"{dtype}-{layout}"
        np.save(root / f"{name}.npy", data)
        a = data[::-2] if layout == "reversed" else data
        if dtype == "decimal" and extended:
            # Use the actual fixed-point ordering in an object array. Exchange exact Int64
            # coefficients with the probe, including at scale 28 where floats lose bits.
            a = np.array([Decimal(int(x)).scaleb(-scale).quantize(Decimal("0.00"))
                          if layout == "mixed" and i % 2 else Decimal(int(x)).scaleb(-scale)
                          for i, x in enumerate(a)], dtype=object)
        for op in functions:
            fn = getattr(np, op)
            key = f"{op}/{dtype}/{layout}/{a.size}"
            out = fn(a)
            if op == "unique_values" and a.dtype.kind in "biuc":
                out = np.sort(out)
            fields = [key]
            for result in ((out,) if isinstance(out, np.ndarray) else out):
                if result.dtype == object:
                    result = np.array([int(x.scaleb(scale)) for x in result], dtype=np.int64)
                fields.append(",".join(map(str, result.shape)) + ":" + sha256(result.tobytes()).hexdigest())
            cases.append(fields)
            del out
            # NumPy has no native CLR char or decimal throughput comparison.
            if dtype not in ("char", "decimal"):
                _nb_row(key, best_us(lambda: fn(a)))

    for dtype in ("bool", "uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64", "int64",
                  "char", "float16", "float32", "float64", "decimal", "complex128"):
        rng = np.random.default_rng(4917)
        dt = np.dtype({"char": "uint16", "decimal": "int64"}.get(dtype, dtype))
        n = 65536
        if dt.kind == "c":
            data = rng.normal(size=n) + 1j * rng.normal(size=n)
        elif dt.kind == "f":
            data = rng.normal(size=n)
        elif dt.kind == "b":
            data = rng.integers(2, size=n)
        else:
            data = rng.integers(-n if dt.kind == "i" else 0, n, size=n)
        measure(dtype, "random", data.astype(dt))
        if dtype in ("float16", "float32", "float64", "complex128", "int32", "decimal"):
            measure(dtype, "reversed", rng.integers(201, size=65537).astype(dt))
        if dtype == "float64":
            n = 1048576
            measure(dtype, "distinct", rng.random(n))
            measure(dtype, "ties", rng.integers(201, size=n).astype(dt))
            measure(dtype, "sorted", np.arange(n, dtype=dt), ("unique",))
            measure(dtype, "small", rng.normal(size=32))
        if dtype == "int32":
            measure(dtype, "distinct", rng.permutation(262144).astype(dt))

    if extended:
        rng = np.random.default_rng(7501)
        indexed = ("unique_inverse", "unique_all")
        for n in (1, 8, 16, 31, 32, 33, 64, 119, 120, 121, 256):
            measure("float64", f"dense-{n}", rng.normal(size=n), indexed)
            measure("float64", f"ties-{n}", rng.integers(-8, 8, size=n).astype("float64"), indexed)
        for n in (64, 127, 128, 129, 256, 257, 4096, 65536):
            measure("decimal", f"cents-{n}", rng.integers(-100000, 100000, size=n, dtype=np.int64),
                    ("unique", "unique_inverse"), scale=2)
        measure("decimal", "scale28", rng.integers(-2**62, 2**62, size=8193, dtype=np.int64), scale=28)
        measure("decimal", "mixed", rng.integers(-1000, 1000, size=8193, dtype=np.int64))

        # Reproduce the crossover sweep separately from the original random stream.
        rng = np.random.default_rng(924)
        for kind in ("random", "sorted", "few", "constant", "wide"):
            sizes = ((320, 384, 512, 640, 768, 1023, 1024, 1025, 1536, 2047, 2048, 2049, 4096, 8192)
                     if kind == "random" else (512, 1024, 2048, 4096, 16384))
            for n in sizes:
                data = rng.integers(-100000, 100000, size=n, dtype=np.int64)
                if kind == "sorted":
                    data.sort()
                elif kind == "few":
                    data = rng.integers(-2, 3, size=n, dtype=np.int64)
                elif kind == "constant":
                    data.fill(147)
                elif kind == "wide":
                    data = rng.integers(-2**62, 2**62, size=n, dtype=np.int64)
                measure("decimal", f"cents-{kind}-{n}", data, ("unique", "unique_inverse"), scale=2)
        for n in (4095, 4097):
            measure("decimal", f"cents-{n}", rng.integers(-100000, 100000, size=n, dtype=np.int64),
                    ("unique", "unique_inverse"), scale=2)

    with (root / "cases.tsv").open("w", encoding="ascii") as f:
        for case in cases:
            print(*case, sep="\t", file=f)


def broadcast_unary(directory):
    """Match the allocating broadcast_unary_probe.cs calls, including output bits and layout."""
    from hashlib import sha256
    from pathlib import Path

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    cases = []
    for dtype in ("float16", "float32", "float64", "complex128"):
        rng = np.random.default_rng(4917)
        values = rng.random(8192) * .5 + .25
        if dtype == "complex128":
            values = values + (rng.random(values.size) * .5 + .25) * 1j
        data = values.astype(dtype)
        np.save(root / f"{dtype}.npy", data)

        def measure(op, layout, repeats, width):
            row = data[1:width + 1]
            if layout == "reverse":
                row = row[::-1]
            if layout == "step":
                row = data[1:2 * width:2]
            a = np.broadcast_to(row, (repeats, width))
            if layout == "column":
                a = a.T
            if layout == "dense":
                a = a.copy()
            fn = getattr(np, op)
            key = f"{op}/{dtype}/{layout}/{repeats}x{width}"
            y = fn(a)
            assert y.flags.owndata and y.flags.writeable
            strides = ",".join(str(s // y.itemsize) for s in y.strides)
            cases.append((key, y.dtype.name, ",".join(map(str, y.shape)), strides, sha256(y.tobytes()).hexdigest()))
            del y
            _nb_row(key, best_us(lambda: fn(a)))

        for op in (("abs",) if dtype == "complex128" else ("exp", "sin", "cos", "log", "sqrt")):
            for layout in ("row", "column"):
                measure(op, layout, 1024, 1024)
        op = "abs" if dtype == "complex128" else "exp"
        for layout in ("reverse", "step", "dense"):
            measure(op, layout, 1024, 1024)
        for n in (128, 2048):
            measure(op, "row", n, n)
        for repeats in (2, 63, 64, 65):
            measure(op, "row", repeats, 257)
            measure(op, "column", repeats, 257)
        for width in (3, 17):
            measure(op, "row", 4096, width)
    with (root / "cases.tsv").open("w", encoding="ascii") as f:
        for case in cases:
            print(*case, sep="\t", file=f)


def numeric_predicates(directory):
    """Generate classification cases for numeric_predicates_probe.cs, then time NumPy in µs."""
    from hashlib import sha256
    from pathlib import Path

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    rows = []

    def measure(name, layout, a, out=None, where=None):
        for fn in (np.isnan, np.isinf, np.isfinite):
            key = f"{fn.__name__}/{name}/{layout}/{a.size}"
            if where is not None:
                call = lambda: fn(a, out=out, where=where)
            elif out is not None:
                call = lambda: fn(a, out=out)
            else:
                call = lambda: fn(a)
            if out is not None:
                out.fill(fn is not np.isfinite)
            y = call()
            assert y.shape == a.shape and y.dtype == np.bool_ and (out is None or y is out)
            rows.append((key, ",".join(map(str, y.shape)), ",".join(map(str, y.strides)),
                         sha256(y.tobytes()).hexdigest()))
            del y
            # Decimal fixtures contain small integers with exact float64 representations.
            # NumPy has no corresponding dtype to time.
            if name != "Decimal":
                _nb_row(key, best_us(call))

    n = 1 << 20
    rng = np.random.default_rng(8754)
    for name, dtype in (("Half", "f2"), ("Single", "f4"), ("Double", "f8"),
                        ("Complex", "c16"), ("Decimal", "f8")):
        if name == "Decimal":
            x = rng.integers(-10000, 10000, n).astype(dtype)
        else:
            x = rng.standard_normal(n).astype(dtype)
            x[::113], x[1::113], x[2::113] = np.nan, np.inf, -np.inf
            if name == "Complex":
                x.imag = rng.standard_normal(n)
                x.imag[::127], x.imag[1::127] = np.inf, np.nan
        np.save(root / f"{name}.npy", x)
        for count in (33, 4096, 65536, n):
            measure(name, "flat", x[:count])
            measure(name, "out", x[:count], np.empty(count, dtype=bool))
        m = x.reshape(1024, 1024).T
        measure(name, "F-out", m, np.empty_like(m, dtype=bool))
        measure(name, "offset-out", x[1:], np.empty(n, dtype=bool)[1:])
        measure(name, "reversed", x[::-1])
        measure(name, "where", x, np.empty(n, dtype=bool), np.arange(n) % 3 != 1)
    (root / "cases.tsv").write_text("".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")


def half_scans(directory):
    """Write inputs and NumPy prefix digests for half_scans_probe.cs, then time each call."""
    from hashlib import sha256
    from pathlib import Path

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    cases = []

    def measure(op, layout, a, axis=None):
        fn = np.cumsum if op == "sum" else np.cumprod
        expected = fn(a, axis=axis)
        assert expected.dtype == np.float16
        key = f"{op}/{layout}/{a.size}"
        digest = sha256(expected.tobytes()).hexdigest()
        shape = ",".join(map(str, expected.shape))
        strides = ",".join(str(s // expected.itemsize) for s in expected.strides)
        cases.append((key, "flat" if axis is None else axis, shape, strides, digest))
        del expected
        _nb_row(key, best_us(lambda: fn(a, axis=axis)))

    for n in (33, 16384, 1048576, 4194304):
        # Same seed and distributions as the original survey. Avoid a product that reaches zero immediately.
        values = (np.random.default_rng(4901 + n).random(2 * n) * .5 + .25).astype("f2")
        for op, data in (("sum", values), ("prod", np.where(values > .5, -1, 1).astype("f2"))):
            np.save(root / f"{op}-{n}.npy", data)
            measure(op, "flat", data[:n])
            if n != 1048576:
                continue
            m = data[:n].reshape(1024, 1024)
            measure(op, "reversed", data[n-1::-1])
            measure(op, "step2", data[1::2])
            measure(op, "inner", m, -1)
            measure(op, "outer", m, 0)
            measure(op, "transpose", m.T, 0)
            measure(op, "flat-T", m.T)
            measure(op, "mixed", np.resize(np.array([1.25, -.8, -.5, 2], "f2"), n))
            tiny = np.full(n, 1 if op == "prod" else 2**-24, "f2")
            tiny[0] = 2**-24
            measure(op, "subnormal", tiny)
        if n == 1048576:
            measure("prod", "underflow", values[:n])

    with (root / "cases.tsv").open("w", encoding="ascii") as f:
        for case in cases:
            print(*case, sep="\t", file=f)


def repeat_two(directory, many=False):
    """Inputs and exact NumPy digests for repeat_two_probe.cs, with raw storage shared by width."""
    from hashlib import sha256
    from pathlib import Path

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    m = 1024 * 1024
    cases = []
    types = {"Boolean": "?", "Byte": "u1", "SByte": "i1", "Int16": "i2", "UInt16": "u2",
             "Char": "u2", "Half": "f2", "Int32": "i4", "UInt32": "u4", "Single": "f4",
             "Int64": "i8", "UInt64": "u8", "Double": "f8", "Decimal": "V16", "Complex": "c16"}
    rng = np.random.default_rng(710)
    for width in (1, 2, 4, 8, 16):
        size = 2112**2 if width == 8 else 2*m
        data = rng.integers(0, 256, size*width, dtype="u1")
        if width == 16:
            # Valid CLR decimal flags (little-endian). V16 provides the byte-copy reference only.
            i = np.arange(size, dtype="u4")
            data.view("u4")[::4] = ((i % 29) << 16) | ((i & 1) << 31)
        data.tofile(root / f"data-{width}.bin")

    def measure(name, layout, n, count=2, axis=None):
        dt = np.dtype(types[name])
        source = np.fromfile(root / f"data-{dt.itemsize}.bin", dtype=dt,
                             count=2*n if layout == "step2" else n)
        a = source
        if layout in ("inner", "outer", "transpose", "chunk3"):
            width = 3 if layout == "chunk3" else 1024
            a = a.reshape(-1, width)
            if layout == "transpose":
                a = a.T
        if layout == "step2":
            a = source[1::2]
        if layout == "reversed":
            a = source[::-1]
        if layout == "singleton":
            count = np.array([count], dtype="i2")
        fn = lambda: np.repeat(a, count, axis=axis)
        y = fn()
        assert y.flags.c_contiguous and y.flags.owndata and y.flags.writeable and y.dtype == a.dtype
        key = f"{name}/{layout}/{n}"
        digest = sha256(y.tobytes()).hexdigest()
        shape = ",".join(map(str, y.shape))
        strides = ",".join(str(s // dt.itemsize) for s in y.strides)
        cases.append((key, dt.itemsize, int(np.asarray(count).item()), "" if axis is None else axis,
                      shape, strides, digest))
        del y
        assert sha256(fn().tobytes()).hexdigest() == digest
        if name != "Decimal":
            _nb_row(key, best_us(fn))

    for name, dtype in types.items():
        if many:
            measure(name, "flat", m, 3)
            measure(name, "inner", m, 3, axis=-1)
            for count in (4, 5, 8, 17, 64, 129):
                # Limit the larger cases to 16 MiB so they stay below the pool cutoff.
                n = min(65536, (16*m) // (np.dtype(dtype).itemsize * count))
                measure(name, f"flat{count}", n, count)
        else:
            measure(name, "flat", 33)
            measure(name, "flat", m)
            measure(name, "inner", m, axis=-1)
    for name in ("Byte", "Int32", "Double", "Complex"):
        measure(name, "outer", m, 3 if many else 2, axis=0)
        measure(name, "singleton", 65537, 5 if many else 2)
        measure(name, "step2", 65537, 7 if many else 2)
        measure(name, "transpose", 65536, 4 if many else 2, axis=0)
        measure(name, "reversed", 65537, 3 if many else 2)
        if many:
            measure(name, "flat", 65536, 3)
            measure(name, "control2", 65536, 2)
        else:
            measure(name, "control3", 65536, 3)
    measure("Byte", "chunk3", 3*65536, 5 if many else 2, axis=0)
    if many:
        for n in (m-1, m, m+1):
            measure("Complex", "flat4", n, 4)
    else:
        for side in (1984, 2048, 2112):
            measure("Double", "flat", side**2)

    # Fixed-width S/U inputs compare raw bytes. StringDType contains process-local pointers,
    # so compare the UTF-8 encoding of its logical strings after duplication instead.
    for name in ("S3", "S4", "U3", "U4", "T"):
        size = 4096 if name == "T" else 65536
        texts = ["Hi", "a rather long non-inline string", "abc" if name[0] == "S" else "λ😀", ""]
        a = np.array(texts * (size//4), dtype=name)
        copies = 3 if many else 2
        result = np.repeat(a, copies)
        assert result.dtype == a.dtype and result.tolist() == [v for v in a.tolist() for _ in range(copies)]
        payload = "\n".join(result.tolist()).encode("utf8") if name == "T" else result.tobytes()
        key = f"{name}/flat/{size}"
        cases.append((key, a.itemsize, copies, "", str(result.size), "1", sha256(payload).hexdigest()))
        _nb_row(key, best_us(lambda: np.repeat(a, copies)))

    with (root / "cases.tsv").open("w", encoding="ascii") as sink:
        for case in cases:
            print(*case, sep="\t", file=sink)


def arg_math_dtypes(directory):
    """Dense arg reductions and unary loops. Exchange raw storage, exact digests and result metadata."""
    from hashlib import sha256
    from pathlib import Path

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    n = 1024**2
    rng = np.random.default_rng(250461)
    types = {"Boolean": "?", "Byte": "u1", "SByte": "i1", "Int16": "i2", "UInt16": "u2",
             "Char": "u2", "Half": "f2", "Int32": "i4", "UInt32": "u4", "Single": "f4",
             "Int64": "i8", "UInt64": "u8", "Double": "f8", "Decimal": "u4", "Complex": "c16"}
    output = {"f2": "Half", "f4": "Single", "f8": "Double", "c16": "Complex"}
    cases = []

    def measure(name, op, layout, src, axis=None):
        key = f"{name}/{op}/{layout}/{src.size}"
        arg = op.startswith("arg")
        fn = getattr(np, op)
        call = (lambda: fn(src, axis=axis)) if arg else (lambda: fn(src))
        if name == "Decimal" and not arg:
            # NumPy has no CLR decimal loop. The probe independently checks the CLR result.
            cases.append((key, "", "Decimal", str(src.size), "1", "CLR"))
            return
        y = np.asarray(call())
        typ = "Int64" if arg else output[y.dtype.str[1:]]
        assert not arg or y.dtype == np.int64
        if name == "Complex" and op == "sin":
            y.tofile(root / f"sin-{layout}.bin")
        digest = sha256(y.tobytes()).hexdigest()
        assert sha256(np.asarray(call()).tobytes()).hexdigest() == digest
        shape = ",".join(map(str, y.shape))
        strides = ",".join(str(s // y.itemsize) for s in y.strides)
        cases.append((key, "" if axis is None else axis, typ, shape, strides, digest))
        if name != "Decimal":
            _nb_row(key, best_us(call))

    with np.errstate(all="ignore"):
        for name, dtype in types.items():
            dt = np.dtype(dtype)
            if dt.kind in "iu":
                a = rng.integers(0, 256, size=n*dt.itemsize, dtype="u1").view(dt)
            elif dt.kind == "b":
                a = rng.integers(0, 2, size=n, dtype="u1").view(dt)
            elif dt.kind == "c":
                a = rng.standard_normal(2*n).view(dt)
            else:
                a = (rng.random(n) * 8 - 4).astype(dt)
            a.tofile(root / f"{name}-arg.bin")
            for op in ("argmax", "argmin"):
                measure(name, op, "flat", a)
                measure(name, op, "rows", a.reshape(1024, 1024), 1)

            # Use a bounded range for promoting wide integers and a separate full-range control.
            if name == "Decimal":
                x = rng.integers(0, 32, size=n, dtype=dt)
            elif dt.kind in "iu" and dt.itemsize >= 4:
                x = rng.integers(-512 if dt.kind == "i" else 0, 512, size=n, dtype=dt)
            else:
                x = a
            x.tofile(root / f"{name}-math.bin")
            for op in ("exp", "sin"):
                measure(name, op, "dense", x)
                if dt.kind in "iu" and dt.itemsize >= 4 and name != "Decimal":
                    measure(name, op, "wide", a)
                if name in ("Single", "Double", "Complex", "Decimal"):
                    measure(name, op, "runs", np.repeat(x[:n//64], 64))
    with (root / "cases.tsv").open("w", encoding="ascii") as sink:
        for case in cases:
            print(*case, sep="\t", file=sink)


def unary_tables(directory, half_only=False, scalar_reference=False):
    """Six dense unary operations. Share input bytes and NumPy results with half_arg_math_probe.cs."""
    from hashlib import sha256
    from pathlib import Path

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    ops = ("exp2", "cosh", "sinh", "log10", "tan", "arctan")
    differences = []
    cases = []
    output = {"f2": "Half", "f4": "Single", "f8": "Double", "c16": "Complex"}

    def measure(name, op, layout, x):
        key = f"{name}/{op}/{layout}/{x.size}"
        if name == "Decimal":
            cases.append((key, "", name, str(x.size), "1", "CLR"))
            return
        fn = getattr(np, op)
        with np.errstate(all="ignore"):
            result = fn(x)
            assert result.shape == x.shape and result.strides == (result.itemsize,)
            digest = sha256(result.tobytes()).hexdigest()
            assert sha256(fn(x).tobytes()).hexdigest() == digest
            if scalar_reference and name == "Half":
                # NumPy's contiguous AVX-512 half loop can use SVML. The baseline engine
                # follows its scalar libm loop. Record both digests and time the original x.
                scalar = fn(np.repeat(x, 2)[::2])
                assert np.array_equal(np.isnan(scalar), np.isnan(result))
                delta = np.abs(scalar.view("u2").astype("i4") - result.view("u2"))
                ulp = np.where(np.isnan(scalar), 0, delta)
                scalar_hash = sha256(scalar.tobytes()).hexdigest()
                differences.append((key, digest, scalar_hash, np.count_nonzero(ulp), ulp.max(),
                                    np.count_nonzero(np.isnan(scalar) & (delta != 0))))
                digest = scalar_hash
            if name == "Complex" or (name in ("Single", "Double") and op == "exp2"):
                result.tofile(root / f"{name}-{op}-{layout}.bin")
            cases.append((key, "", output[result.dtype.str[1:]], str(x.size), "1", digest))
            _nb_row(key, best_us(lambda: fn(x)))

    # Use the ranges from the benchmark harness and prefix slices of identical bytes.
    a = np.random.RandomState(42).rand(10_000_000)
    for op in ops:
        if op == "exp2":
            values = a * 10
        elif op in ("sinh", "cosh"):
            values = a * 2 - 1
        elif op == "log10":
            values = a * 100 + 1
        elif op == "tan":
            values = (a * 4 - 2) * np.pi
        else:
            values = a * 8 - 4
        data = values.astype("f2")
        data.tofile(root / f"Half-{op}.bin")
        for size in (33, 1000, 100_000, 262_144, 10_000_000):
            measure("Half", op, "flat", data[:size])
        measure("Half", op, "step2", data[1:200_000:2])
        measure("Half", op, "domain", np.tile(np.arange(65536, dtype="u2"), 4).view("f2"))

    if not half_only:
        rng = np.random.default_rng(250461)
        n = 524288
        types = {"Boolean": "?", "Byte": "u1", "SByte": "i1", "Int16": "i2", "UInt16": "u2",
                 "Char": "u2", "Int32": "i4", "UInt32": "u4", "Int64": "i8", "UInt64": "u8",
                 "Single": "f4", "Double": "f8", "Decimal": "u4", "Complex": "c16"}
        for name, dtype in types.items():
            if name == "Decimal":
                x = rng.integers(1, 9, n, dtype=dtype)
            elif dtype[0] in "fc":
                x = rng.uniform(.25, 1.25, n).astype(dtype)
                if dtype == "c16":
                    x += 0.125j
            elif dtype in ("?", "i1", "u1", "i2", "u2"):
                x = np.frombuffer(rng.bytes(n * np.dtype(dtype).itemsize), dtype=dtype)
            else:
                x = rng.integers(-1024 if dtype[0] == "i" else 0, 1024, n, dtype=dtype)
            x.tofile(root / f"{name}-math.bin")
            for op in ops:
                measure(name, op, "flat", x)
                if name in ("Single", "Double", "Complex", "Decimal"):
                    measure(name, op, "runs", np.repeat(x[:n // 64], 64))
    if differences:
        header = "case\tdense_sha256\tscalar_sha256\tfinite_differences\tmax_ulp\tnan_bit_differences\n"
        (root / "half-reference.tsv").write_text(
            header + "".join("\t".join(map(str, row)) + "\n" for row in differences), encoding="utf8")
    (root / "cases.tsv").write_text("".join("\t".join(row) + "\n" for row in cases), encoding="utf8")


def half_arg_math(directory):
    """NumPy fixtures and timings for half_arg_math_probe.cs. Hold all four operations to exact bytes."""
    from hashlib import sha256
    from pathlib import Path

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(4901)
    data = (rng.random(4194304) * .5 + .25).astype("f2")
    np.save(root / "finite.npy", data)
    words = np.tile(np.arange(65536, dtype="u2"), 16)
    rng.shuffle(words)
    np.save(root / "domain.npy", words.view("f2"))
    cases = []

    def measure(op, layout, a, axis=None):
        fn = getattr(np, op)
        call = (lambda: fn(a, axis=axis)) if op.startswith("arg") else (lambda: fn(a))
        key = f"{op}/{layout}/{a.size}"
        result = np.asarray(call())
        assert result.dtype == (np.int64 if op.startswith("arg") else np.float16)
        digest = sha256(result.tobytes()).hexdigest()
        assert sha256(np.asarray(call()).tobytes()).hexdigest() == digest
        shape = ",".join(map(str, result.shape))
        strides = ",".join(str(s // result.itemsize) for s in result.strides)
        cases.append((key, "" if axis is None else axis, shape, strides, digest))
        _nb_row(key, best_us(call))

    n = 1024 * 1024
    m = data[:n].reshape(1024, 1024)
    for op in ("argmax", "argmin"):
        for size in (33, 4097, n, 4 * n):
            measure(op, "flat", data[:size])
        for width in (15, 16, 31, 32, 33, 64, 127, 1024, 4097):
            rows = min(4096, n // width)
            measure(op, f"rows{width}", data[:rows*width].reshape(rows, width), 1)
        measure(op, "reverse_rows", m[::-1], 1)
        measure(op, "transpose", m.T, 0)
        measure(op, "outer", m, 0)
        measure(op, "step2", data[1:2*n:2], 0)
        for index in (0, 3, 100, 1023):
            z = m.copy()
            z[:, index] = np.nan
            measure(op, f"nan{index}", z, 1)

    with np.errstate(all="ignore"):
        for op in ("exp", "sin"):
            for size in (33, 16384, 65536, 131072, 262143, 262144, 262145, n, 4 * n):
                measure(op, "flat", data[:size])
            measure(op, "domain", words.view("f2"))
            measure(op, "transpose", m.T)
            measure(op, "step2", data[1:2*n:2])
            measure(op, "offset", data[1:n+1])

    with (root / "cases.tsv").open("w", encoding="ascii") as sink:
        for case in cases:
            print(*case, sep="\t", file=sink)


def bool_half():
    """Twin of bool_half_probe.cs, comparing binary16 bits before timing."""
    def measure(key, a, order="K"):
        def cast():
            return a.astype(np.float16, order=order)
        bits = np.where(a.view("u1") != 0, 0x3c00, 0).astype("u2")
        np.testing.assert_array_equal(cast().view("u2"), bits, strict=True)
        _nb_row(key, best_us(cast))

    n = 1024 * 1024
    x = np.arange(1, 2 * n + 1, dtype="u4") * np.uint32(0x9e3779b9)
    x ^= x >> 16
    raw = np.where((x & 1) == 0, 0, 1 + (x >> 8) % 255).astype("u1")
    for length in (15, 16, 17, 31, 32, 33, 65, 4097, 65536, n):
        measure(f"bool/contiguous/{length}", raw[:length] != 0)

    source = raw.view("?")
    offset = source[n - 1:2 * n - 1]
    matrix = offset.reshape(1024, 1024)
    broadcast = np.broadcast_to(matrix[0], matrix.shape)
    measure("raw/offset", offset)
    measure("raw/stride2", source[1::2])
    measure("raw/reversed", offset[::-1])
    measure("raw/rows", source.reshape(2048, 1024)[1::2])
    measure("raw/transpose-K", matrix.T)
    measure("raw/transpose-C", matrix.T, "C")
    measure("raw/broadcast-C", broadcast, "C")
    measure("control/broadcast-K", broadcast)


def broadcast_cast_types(copies=False):
    """All NumPy-backed dtype pairs. Char uses uint16. Decimal has no NumPy equivalent."""
    import warnings

    names = ("bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
             "char", "float16", "float32", "float64", "complex128")
    types = {name: np.dtype("uint16" if name == "char" else name) for name in names}
    values = [0, 1, 2, 3, 7, 15, 31, 127] * 128
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
        for src, source in types.items():
            rows = np.broadcast_to(np.array(values, dtype=source), (1024, 1024))
            for dst, target in types.items():
                if (src == dst) != copies:
                    continue
                data = list(map(bool, values)) if src == "bool" else values
                expected = np.broadcast_to(np.array(data, dtype=target), rows.shape)
                for layout, a, want, strides in (("row", rows, expected, (1, 1024)),
                                                  ("column", rows.T, expected.T, (1024, 1))):
                    result = a.astype(target)
                    np.testing.assert_array_equal(result, want, strict=True)
                    assert tuple(s // target.itemsize for s in result.strides) == strides
                    del result
                    _nb_row(f"{src}-{dst}/{layout}", best_us(lambda: a.astype(target)))
                    if copies:
                        result = np.copy(a)
                        np.testing.assert_array_equal(result, want, strict=True)
                        assert tuple(s // target.itemsize for s in result.strides) == strides
                        assert result.flags.owndata and result.flags.writeable
                        del result
                        _nb_row(f"copy/{src}-{dst}/{layout}", best_us(lambda: np.copy(a)))


def broadcast_copy_controls():
    """Allocating copies around the run cutoff and controls for memory order."""
    for length, width in [(32, 1024), (63, 1024), (64, 1024), (65, 1024),
                          (128, 128), (1024, 1024), (2048, 2048)]:
        row = np.arange(width, dtype=np.int32)
        rows = np.broadcast_to(row, (length, width))
        expected = np.tile(row, (length, 1))

        def measure(layout, a, order, want, strides):
            result = np.copy(a, order=order)
            np.testing.assert_array_equal(result, want, strict=True)
            assert tuple(s // a.itemsize for s in result.strides) == strides
            del result
            _nb_row(f"copy/int32/{layout}/{length}x{width}", best_us(lambda: np.copy(a, order=order)))

        measure("row", rows, "K", expected, (1, length))
        measure("column", rows.T, "K", expected.T, (length, 1))
        if length == 1024:
            measure("reversed", rows[:, ::-1], "K", expected[:, ::-1], (1, length))
            measure("dense", rows.copy(), "K", expected, (width, 1))
            measure("row-C", rows, "C", expected, (width, 1))
            measure("row-F", rows, "F", expected, (1, length))


def broadcast_cast():
    """Allocating KEEPORDER casts of repeated rows, columns and controls, in microseconds."""
    def measure(key, a, expected, strides):
        dtype = expected.dtype
        result = a.astype(dtype)
        np.testing.assert_array_equal(result, expected, strict=True)
        assert tuple(s // dtype.itemsize for s in result.strides) == strides
        del result
        _nb_row(key, best_us(lambda: a.astype(dtype)))

    for rows, width in [(8, 1024), (32, 1024), (63, 1024), (64, 1024), (65, 1024),
                        (128, 128), (1024, 1024), (2048, 2048)]:
        row = np.arange(-width // 2, width // 2, dtype=np.int32)
        a = np.broadcast_to(row, (rows, width))
        exact = np.broadcast_to(row.astype(np.float64), a.shape)
        measure(f"i32-f64/row/{rows}x{width}", a, exact, (1, rows))
        if rows != width:
            continue
        fractions = row + 0.75
        b = np.broadcast_to(fractions, a.shape)
        truncated = np.broadcast_to(np.array([int(x) for x in fractions], dtype=np.int64), a.shape)
        measure(f"f64-i64/row/{rows}x{width}", b, truncated, (1, rows))
        if rows == 1024:
            measure("i32-f64/column", a.T, exact.T, (rows, 1))
            measure("f64-i64/column", b.T, truncated.T, (rows, 1))
            measure("i32-c128/column", a.T, np.broadcast_to(row.astype(np.complex128), a.shape).T, (rows, 1))
            measure("i32-f64/reversed", a[:, ::-1], exact[:, ::-1], (1, rows))
            measure("i32-f64/dense", a.copy(), exact, (width, 1))
            multi = np.broadcast_to(row.reshape(1, 32, 1, 32), (9, 32, 8, 32))
            values = np.broadcast_to(row.astype(np.float64).reshape(1, 32, 1, 32), multi.shape)
            measure("i32-f64/9x32x8x32", multi, values, (8, 2304, 1, 72))


def real_close(directory):
    """Inputs, NumPy answers and full-scan timings for the paired close probe."""
    from hashlib import sha256
    from pathlib import Path

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    types = dict(Boolean="?", Byte="u1", SByte="i1", Int16="i2", UInt16="u2", Int32="i4",
                 UInt32="u4", Int64="i8", UInt64="u8", Char="u2", Half="f2", Single="f4",
                 Double="f8", Decimal="f8")
    rows = []

    def measure(case, x, y, left, right, rtol=1.e-5, atol=1.e-8, equal_nan=False):
        name = f"real-{case}-{left}-{right}"
        mask = np.isclose(x, y, rtol, atol, equal_nan)
        assert mask.dtype == np.bool_
        ok = np.allclose(x, y, rtol, atol, equal_nan)
        assert ok == mask.all() and (ok or case == "first")
        shape = ",".join(map(str, mask.shape))
        strides = ",".join(map(str, mask.strides))
        for fn in (np.isclose, np.allclose):
            key = f"{fn.__name__}/{name}/{n}"
            rows.append((key, repr(rtol), repr(atol), str(int(equal_nan)), shape, strides,
                         sha256(mask.tobytes()).hexdigest(), str(int(ok))))
            # A full matrix has over 700 rows. Calibrate batches separately for each size.
            def batch(count):
                start = time.perf_counter_ns()
                for _ in range(count):
                    fn(x, y, rtol, atol, equal_nan)
                return (time.perf_counter_ns() - start) / count
            count = max(1, min(512, round(1e6 / batch(3))))
            _nb_row(key, min(batch(count) for _ in range(7)) / 1000.)

    for n in (1024, 16384, 262144, 1048576):
        side = int(np.sqrt(n))
        # Distinct buffers. Both Booleans and numeric inputs can represent these exactly.
        base = np.random.default_rng(724 + n).integers(0, 2, n, dtype=np.int32)
        np.save(root / f"real-{n}.npy", base)
        if n in (1024, 262144):
            # One cast at the small and large ends of the measured size range.
            wide = base.astype("f8")
            for code, dt in types.items():
                if code in ("Half", "Single", "Double", "Decimal"):
                    continue
                ints = base.astype(dt)
                measure("dense", ints, wide, code, "Double")
                measure("dense", wide, ints, "Double", code)
            continue
        for left, dtype in types.items():
            a = base.astype(dtype)
            b = a.copy()
            ones = np.ones(n, dtype=dtype)
            for right, other in types.items():
                if n == 16384 or left == right or (left, right) in (
                        ("Double", "Half"), ("Half", "Double"), ("Double", "Single"),
                        ("Single", "Double"), ("Int32", "Double"), ("Double", "Int32")):
                    measure("dense", a, base.astype(other), left, right)
            if n == 16384 or left in ("Half", "Single", "Double", "Int32", "Decimal"):
                measure("step", a[1::2], b[1::2], left, left)
                measure("reverse", a[::-1], b[::-1], left, left)
                measure("row", np.broadcast_to(a[:side], (side, side)), np.tile(b[:side], (side, 1)), left, left)
                measure("column", ones.reshape(side, side), ones.copy().reshape(side, side)[:, :1], left, left)
                measure("strongL", np.array(1, dtype=dtype), ones, left, left)
                measure("strongR", ones, np.array(1, dtype=dtype), left, left)
                measure("weakL", 1., ones, "Double", left)
                measure("weakR", ones, 1., left, "Double")
            if n == 16384:
                measure("pair", np.array(1, dtype=dtype), np.array(1, dtype=dtype), left, left)
                measure("outer", ones.reshape(side, side)[:, :1], ones[:side].copy(), left, left)
                measure("c_f", ones.reshape(side, side), ones.copy().reshape(side, side).T, left, left)
                measure("mixedstep", a[::-2], base.astype("f4")[::-2], left, "Single")
                measure("mixedrow", ones.reshape(side, side), np.ones(side, "f2"), left, "Half")
        for name in ("Half", "Single", "Double"):
            x = np.ones(n, dtype=types[name])
            y = x.copy()
            x[::97] = y[::97] = np.nan
            measure("nan", x[::-1], y[::-1], name, name, 1.e-3, 1.e-4, True)
            x[-1], y[-1] = 1, 0
            measure("first", x[::-1], y[::-1], name, name, equal_nan=True)
    (root / "cases.tsv").write_text("".join("\t".join(row) + "\n" for row in rows), encoding="utf-8")


def complex_close(directory, views=False):
    """NumPy fixtures and timings for complex_close_probe.cs, including early exits."""
    from hashlib import sha256
    from pathlib import Path

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in ((1, 16384, 1048576) if views else (33, 16384, 1048576)):
        rng = np.random.default_rng(4901 + 2 * n)
        # The two halves of the original survey's complex input.
        z = rng.random(2 * n) * .5 + .25 + (rng.random(2 * n) * .5 + .25) * 1j
        a, b = z[:n].copy(), z[n:].copy()
        if views:
            a = 1 + a * 1.e-7
        near = a + complex(1e-8, -2e-8)
        for key, values in (("a", a), ("b", b), ("near", near)):
            np.save(root / f"{key}-{n}.npy", values)

        def measure(case, x, y, rtol=1.e-5, atol=1.e-8, equal_nan=False):
            mask = np.isclose(x, y, rtol, atol, equal_nan)
            assert mask.dtype == np.bool_
            all_match = np.allclose(x, y, rtol, atol, equal_nan)
            assert all_match == mask.all()
            if views:
                assert all_match == (case != "early-row")
            shape = ",".join(map(str, mask.shape))
            strides = ",".join(map(str, mask.strides))
            digest = sha256(mask.tobytes()).hexdigest()
            for fn in (np.isclose, np.allclose):
                key = f"{fn.__name__}/{case}/{n}"
                rows.append((key, repr(rtol), repr(atol), str(int(equal_nan)), shape, strides, digest, str(int(all_match))))
                _nb_row(key, best_us(lambda: fn(x, y, rtol, atol, equal_nan)))

        if views and n == 1:
            measure("strong-pair", np.array(a[0]), np.array(near[0]))
            measure("weak-pair", complex(a[0]), complex(near[0]))
            continue

        if views:
            # All these allclose rows must reach the last lane, apart from the named early exit.
            side = int(np.sqrt(n))
            left, right = a.reshape(side, side), near.reshape(side, side)
            measure("step", a[1::2], near[1::2])
            measure("reverse", a[::-1], near[::-1])
            measure("opposite", a[::-1], near)
            measure("c-f", left, right.T)
            measure("permute", a.reshape(2, side, -1).transpose(1, 2, 0),
                    near.reshape(2, side, -1).transpose(1, 2, 0))
            measure("row", left, near[:side])
            measure("column", left, right[:, :1])
            measure("expand", np.broadcast_to(a[:side], right.shape), right)
            measure("outer", left[:, :1], right[0])
            measure("half-step", a[1::2], np.ones(n, dtype=np.float16)[1::2])
            measure("int-row", np.ones(side, dtype=np.int32), left)
            measure("single-column", left, np.ones((side, 1), dtype=np.float32))
            measure("weak-right", a, complex(near[0]))
            measure("weak-left", complex(near[0]), a)
            measure("strong-right", a, np.array(near[0]))
            measure("strong-left", np.array(near[0]), a)
            changed = near.copy()
            changed[0] = 0
            measure("early-row", left, changed[:side])
            # NumSharp Char and Decimal use uint16 and exactly represented float64 values as proxies.
            for code, dtype in (("Half", "f2"), ("Single", "f4"), ("Double", "f8"), ("Boolean", "?"),
                                ("Byte", "u1"), ("SByte", "i1"), ("Int16", "i2"), ("UInt16", "u2"),
                                ("Int32", "i4"), ("UInt32", "u4"), ("Int64", "i8"), ("UInt64", "u8"),
                                ("Char", "u2"), ("Decimal", "f8")):
                real = np.ones(n, dtype=dtype)
                measure("left-" + code, real, a)
                measure("right-" + code, a, real)
                if code in ("Half", "Single"):
                    measure("literal-left-" + code, complex(a[0]), real)
                    measure("literal-right-" + code, real, complex(a[0]))
            continue

        measure("random", a, b)
        measure("same", a, a)
        measure("equal", a, a.copy())
        measure("near", a, near)
        measure("custom", a, near, 2.e-8, 1.e-8)
        for case, index in (("first", 0), ("middle", n // 2), ("last", n - 1)):
            changed = near.copy()
            changed[index] = 0
            measure(case, a, changed)
        left, right = a.copy(), near.copy()
        left.real[::97], right.imag[::97] = np.nan, np.nan
        measure("paired-nan", left, right, equal_nan=True)
        measure("offset", a[1:], near[1:])
        if n > 33:
            side = int(np.sqrt(n))
            measure("fortran", a.reshape(side, side).T, near.reshape(side, side).T)
        if n == 16384:
            measure("reverse", a[::-1], near[::-1])
            measure("broadcast", a.reshape(128, 128), near[:128])
            measure("mixed", a, near.real.copy())
            measure("scalar", a, near[0])
    (root / "cases.tsv").write_text("".join("\t".join(row) + "\n" for row in rows), encoding="utf-8")


def close(half=False):
    """Full scans, early exits and layout controls for close_probe.cs, in µs."""
    def mask(key, a, b, expected=True, **kwargs):
        def op():
            return np.isclose(a, b, **kwargs)
        want = np.broadcast_to(expected, np.broadcast_shapes(a.shape, b.shape))
        np.testing.assert_array_equal(op(), want, strict=True)
        _nb_row("isclose/" + key, best_us(op))

    def reduce(key, op, expected=True):
        assert op() == expected, key
        _nb_row(key, best_us(op))

    size = 1024 * 1024
    if half:
        for n in (17, 33, size, 4 * size):
            a = (np.arange(n) % 127 + 1).astype(np.float16)
            b = a.copy()
            mask(f"default/{n}", a, b)
            reduce(f"allclose/default/{n}", lambda: np.allclose(a, b))
            if n != size:
                continue
            reduce("array_equal/same", lambda: np.array_equal(a, b))
            reduce("array_equiv/same", lambda: np.array_equiv(a, b))
            mask("scalar", a, np.array(1, np.float16), a == 1)
            matrix = a.reshape(1024, 1024).T
            mask("fortran", matrix, matrix.copy(order="F"))
            mask("reversed", a[::-1], a[::-1])

            adjacent = np.nextafter(a, np.float16(np.inf))
            mask("adjacent", a, adjacent, False)
            mask("relative", a, adjacent, rtol=0.001, atol=0)
            reduce("allclose/relative", lambda: np.allclose(a, adjacent, 0.001, 0))
            within = adjacent - a <= np.float16(0.002) + np.float16(0.0005) * adjacent
            mask("custom", a, adjacent, within, rtol=0.0005, atol=0.002)
            reduce("allclose/custom", lambda: np.allclose(a, adjacent, 0.001, 0.002))

            b[-1] = 0
            reduce("allclose/last", lambda: np.allclose(a, b), False)
            b[0] = 0
            reduce("allclose/first", lambda: np.allclose(a, b), False)
            b[-1] = a[-1]
            a[::257] = np.nan
            b.view(np.uint16)[::257] = 0x7c01
            mask("paired_nan", a, b, equal_nan=True)
            reduce("allclose/paired_nan", lambda: np.allclose(a, b, equal_nan=True))
            reduce("array_equal/paired_nan", lambda: np.array_equal(a, b, equal_nan=True))
        return

    for n in (17, size, 4 * size):
        x = (np.arange(n) % 127 + 1).astype(np.float64)
        y = x * 1.000001
        mask(f"f64/{n}", x, y)
        reduce(f"allclose/f64/{n}", lambda: np.allclose(x, y))
        if n != size:
            continue
        y[-1] = -1
        reduce("allclose/last", lambda: np.allclose(x, y), False)
        y[0] = -1
        reduce("allclose/first", lambda: np.allclose(x, y), False)
        mask("scalar", x, np.array(1.), x == 1)
        mask("reversed", x[::-1], x[::-1])
        square = x.reshape(1024, 1024)
        mask("fortran", square.T, square.T.copy(order="F"))
        mask("broadcast", square, square[0], square == square[0])
        paired = x.copy()
        paired[::257] = x[::257] = np.nan
        mask("paired_nan", x, paired, equal_nan=True)
        reduce("allclose/paired_nan", lambda: np.allclose(x, paired, equal_nan=True))
        reduce("array_equal/paired_nan", lambda: np.array_equal(x, paired, equal_nan=True))
        paired[0] = 1
        reduce("array_equal/first", lambda: np.array_equal(x, paired, equal_nan=True), False)

    data = np.arange(size, dtype=np.int32) % 127
    for name in ("bool", "int8", "uint8", "int16", "uint16", "char", "int32", "uint32", "int64",
                 "uint64", "float16", "float32", "float64", "complex128"):
        a = data.astype("uint16" if name == "char" else name)
        b = a.copy()
        mask(f"{name}/same", a, b)
        reduce(f"allclose/{name}/same", lambda: np.allclose(a, b))
        if name == "float32":
            reduce("array_equal/float32/nan", lambda: np.array_equal(a, b, equal_nan=True))


def join(before, after, numpy_tsv=None):
    def load(path):
        d = {}
        for line in open(path, encoding="utf-8"):
            if "\t" in line:
                k, v = line.rstrip("\n").split("\t")
                try:
                    d[k] = float(v)
                except ValueError:
                    pass
        return d

    b, a = load(before), load(after)
    npd = load(numpy_tsv) if numpy_tsv else {}
    print(f"{'op':40s} {'before':>10s} {'after':>10s} {'gain':>7s} {'numpy':>10s} {'NPY/NS':>7s}")
    for k in b:
        if k not in a:
            continue
        npv = npd.get(k)
        print(f"{k:40s} {b[k]:10.1f} {a[k]:10.1f} {b[k] / a[k]:6.2f}x {('%10.1f' % npv) if npv else '':>10s} {('%6.2fx' % (npv / a[k])) if npv else '':>7s}")


def pin_affinity():
    """NS_PROBE_AFFINITY=<hex mask> pins the process like the C# probes do (hybrid-core hosts).

    Delegates to benchmark/scripts/benchmark_host.py — the ONE pin implementation the official
    orchestrator, numpy_benchmark.py and this probe share. The previous in-place ctypes call had
    no argtypes/restype, so GetCurrentProcess() returned a 32-bit -1, the HANDLE was invalid and
    SetProcessAffinityMask failed SILENTLY: this twin was never actually pinned while the C#
    probe was. benchmark_host reads the mask back and logs the outcome either way."""
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from benchmark_host import pin_current_process_from_env
    pin_current_process_from_env()


if __name__ == "__main__":
    pin_affinity()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "fixed"
    print(f"# numpy {np.__version__}", file=sys.stderr)
    if cmd == "fixed":
        fixed()
    elif cmd == "ab":
        ab()
    elif cmd == "angles":
        angles()
    elif cmd == "narrow":
        narrow(sys.argv[2] if len(sys.argv) > 2 else "ABCDE")
    elif cmd == "fancy_where":
        fancy_where(sys.argv[2] if len(sys.argv) > 2 else "ABC")
    elif cmd == "neighbours":
        neighbours(sys.argv[2] if len(sys.argv) > 2 else "EFG")
    elif cmd == "repeated_rows":
        if "types" in sys.argv[2:]:
            repeated_row_types()
        else:
            repeated_rows()
    elif cmd == "broadcast_cast":
        if "copies" in sys.argv[2:]:
            broadcast_cast_types(copies=True)
            broadcast_copy_controls()
        elif "types" in sys.argv[2:]:
            broadcast_cast_types()
        else:
            broadcast_cast()
    elif cmd == "close":
        close(half="half" in sys.argv[2:])
    elif cmd == "complex_close":
        complex_close(sys.argv[2])
    elif cmd == "complex_close_views":
        complex_close(sys.argv[2], views=True)
    elif cmd == "real_close":
        real_close(sys.argv[2])
    elif cmd == "bool_half":
        bool_half()
    elif cmd == "half_scans":
        half_scans(sys.argv[2])
    elif cmd == "half_arg_math":
        half_arg_math(sys.argv[2])
    elif cmd == "arg_math_dtypes":
        arg_math_dtypes(sys.argv[2])
    elif cmd == "unary_tables":
        unary_tables(sys.argv[2], "half" in sys.argv[3:], "scalar-reference" in sys.argv[3:])
    elif cmd == "repeat_two":
        repeat_two(sys.argv[2])
    elif cmd == "repeat_many":
        repeat_two(sys.argv[2], many=True)
    elif cmd == "integer_masks":
        integer_masks(sys.argv[2])
    elif cmd == "numeric_predicates":
        numeric_predicates(sys.argv[2])
    elif cmd == "broadcast_unary":
        broadcast_unary(sys.argv[2])
    elif cmd == "unique_family":
        unique_family(sys.argv[2], extended="extended" in sys.argv[3:])
    elif cmd == "join":
        join(*sys.argv[2:])
    else:
        print(__doc__)
