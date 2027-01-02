"""Pinned NumPy state, reconstruction and display contracts for random objects."""

from pathlib import Path
import re
import struct

import numpy as np

import gen_surface_oracle as surface


ENGINES = ("MT19937", "PCG64", "PCG64DXSM", "Philox", "SFC64")
STATE_SIGNATURES = {
    "BitGenerator": {
        "legacy": "BitGeneratorState",
        "modern": "ValueTuple<BitGeneratorState,ISeedSequence>",
    },
    "Generator": {"legacy": "object"},
    "RandomState": {"legacy": "object"},
    "SeedSequence": {"modern": "ValueTuple<object,uint,uint[],long,BigInteger[]>"},
}


def words(values):
    return ",".join(str(int(value)) for value in values)


def float_bits(value):
    return f"{struct.unpack('<Q', struct.pack('<d', value))[0]:016X}"


def engine_state(state):
    name = state["bit_generator"]
    core = state["state"]
    if name == "MT19937":
        return f"{name}:{core['pos']}:{words(core['key'])}"
    if name in ("PCG64", "PCG64DXSM"):
        body = f"{core['state']}:{core['inc']}"
    elif name == "Philox":
        body = f"{words(core['counter'])}:{words(core['key'])}:{words(state['buffer'])}:{state['buffer_pos']}"
    else:
        body = words(core["state"])
    return f"{name}:{body}:{state['has_uint32']}:{state['uinteger']}"


def seed_state(sequence):
    if sequence is None:
        return "None"
    return (f"{sequence.entropy!r}:{sequence.n_children_spawned}:{sequence.pool_size}:"
            f"{words(sequence.spawn_key)}:{words(sequence.pool)}")


def bit_source(name, seed, prime):
    value = getattr(np.random, name)(np.random.SeedSequence(seed, spawn_key=(9,), n_children_spawned=2))
    if prime:
        np.random.Generator(value).integers(0, 2**32, dtype=np.uint32)
    return value


def raw_stream(engine):
    return words(engine.random_raw(4))


def bit_protocol(owner, member, p):
    src = bit_source(p["engine"], p["seed"], p["prime"])
    # Exercise the declared base hook explicitly as well as the inherited concrete hooks.
    method = getattr(np.random.BitGenerator, member) if owner == "BitGenerator" else None
    source = lambda: method(src) if method else getattr(src, member)()
    if member == "__getstate__":
        state, sequence = source()
        return f"{engine_state(state)}|{seed_state(sequence)}|{sequence is src.seed_seq}"
    if member == "__reduce__":
        factory, args, state = source()
        dest = factory(*args)
        dest.__setstate__(state)
        return f"{args[0].__name__}:{dest is src}:{seed_state(dest.seed_seq)}:{raw_stream(dest)}:{raw_stream(src)}"
    dest = bit_source(p["engine"], 23, False)
    original_sequence = dest.seed_seq
    if p.get("null"):
        state = None
    elif p.get("foreign"):
        state = np.random.PCG64(8).state if p["engine"] != "PCG64" else np.random.MT19937(8).state
    else:
        state = src.state
    argument = state if p["form"] == "legacy" else (state, src.seed_seq)
    if method:
        method(dest, argument)
    else:
        dest.__setstate__(argument)
    return f"{dest.seed_seq is original_sequence}:{seed_state(dest.seed_seq)}:{raw_stream(dest)}"


def normalized_repr(obj):
    value = obj.__repr__()
    match = re.fullmatch(r"(.+) at 0x[0-9A-F]+", value)
    return f"{match[1]} at 0x<identity>:{obj.__repr__() == value}" if match else value


def modern_protocol(member, p):
    source = bit_source(p["engine"], p["seed"], p["prime"])
    obj = np.random.Generator(source)
    if member == "__repr__":
        return normalized_repr(obj)
    if member == "__getstate__":
        return f"{obj.__getstate__()!r}:{raw_stream(source)}"
    if member == "__setstate__":
        prior = bit_source(p["engine"], 23, False)
        dst = np.random.Generator(prior)
        dst.__setstate__(None if p.get("ignore") else source.state)
        return f"{dst.bit_generator is prior}:{raw_stream(prior)}"
    factory, args, state = obj.__reduce__()
    dst = factory(*args)
    return f"{dst is obj}:{args[0] is source}:{dst.bit_generator is source}:{state!r}:{raw_stream(dst.bit_generator)}"


def random_state_text(state):
    return f"{engine_state(state)}:{state['has_gauss']}:{float_bits(state['gauss'])}"


def random_continuation(target, source, prime):
    if not prime:
        return f"{raw_stream(target._bit_generator)}:{raw_stream(source._bit_generator)}"
    return f"{float_bits(target.standard_normal())}:{float_bits(source.standard_normal())}"


def legacy_protocol(member, p):
    src = np.random.RandomState(p["seed"] if p["engine"] == "legacy" else bit_source(p["engine"], p["seed"], p["prime"]))
    if p["prime"]:
        snapshot = src.get_state(legacy=False)
        snapshot.update(has_gauss=1, gauss=-1.25)
        src.set_state(snapshot)
    if member == "__repr__":
        return normalized_repr(src)
    if member == "__getstate__":
        return random_state_text(src.__getstate__())
    if member == "__reduce__":
        factory, args, state = src.__reduce__()
        # A serializer reconstructs the nested bit generator before passing it to this callable.
        engine_factory, engine_args, engine_state_value = args[0].__reduce__()
        copy = engine_factory(*engine_args)
        copy.__setstate__(engine_state_value)
        dst = factory(copy)
        dst.__setstate__(state)
        return f"{args[0] is src._bit_generator}:{dst is src}:{random_continuation(dst, src, p['prime'])}"
    destination_seed = 23 if p["engine"] == "legacy" else bit_source(p["engine"], 23, False)
    dst = np.random.RandomState(destination_seed)
    if p.get("null"):
        dst.__setstate__(None)
    elif p["engine"] == "legacy" and not p["prime"]:
        dst.__setstate__(src.get_state(legacy=True))
    else:
        dst.__setstate__(src.__getstate__())
    return random_continuation(dst, src, p["prime"])


def seed_protocol(member, p):
    if "restored_pool" in p:
        target = np.random.SeedSequence(0)
        target.__setstate__((123, 2, np.array(p["restored_pool"], dtype=np.uint32), p["declared_pool_size"], (4,)))
        summary = f"{seed_state(target)}|{words(target.generate_state(p['word_count']))}"
        return f"{summary}|{seed_state(target.spawn(1)[0])}" if p["spawn_child"] else summary
    sequence = np.random.SeedSequence([p["seed"], 11], spawn_key=(9, 2), pool_size=8, n_children_spawned=3)
    if p.get("edit_pool"):
        sequence.pool[-1] = 0x7234abcd
    if member == "__reduce__":
        factory, args, state = sequence.__reduce__()
    else:
        # Independently spell the state payload to exercise restoration without depending on the reducer.
        factory, args = np.random.SeedSequence, (0,)
        state = (sequence.entropy, sequence.n_children_spawned, sequence.pool,
                 sequence.pool_size, sequence.spawn_key)
    target = factory(*args)
    target.__setstate__(state)
    summary = seed_state(target)
    child = target.spawn(1)[0]
    return f"{summary}|{words(target.generate_state(12))}|{seed_state(child)}|{target.n_children_spawned}"


def capture(display_owner, member, label, fn, **params):
    declaring = "BitGenerator" if display_owner in ENGINES else display_owner
    type_owner = "NumPyRandom" if declaring == "RandomState" else declaring
    ctype = STATE_SIGNATURES[declaring][params["form"]] if member == "__setstate__" else ""
    sig = f"{type_owner}.{member}({ctype})"
    params.update(api=f"random.{display_owner}.{member}", owner=display_owner, member=member, sig=sig)
    surface.emit("random_protocol", "random_protocol", f"{display_owner}-{member}-{label}", [], params,
                 "text", lambda _: fn(params))


if __name__ == "__main__":
    for owner in ("BitGenerator", *ENGINES):
        for engine in (ENGINES if owner == "BitGenerator" else (owner,)):
            for seed, prime in ((7, False), (65535, True)):
                for member in ("__getstate__", "__reduce__"):
                    capture(owner, member, f"{engine}-{seed}", lambda p: bit_protocol(owner, member, p),
                            engine=engine, seed=seed, prime=prime)
                for form in ("legacy", "modern"):
                    member = "__setstate__"
                    capture(owner, member, f"{engine}-{seed}-{form}", lambda p: bit_protocol(owner, member, p),
                            engine=engine, seed=seed, prime=prime, form=form)
            capture(owner, "__setstate__", f"{engine}-foreign", lambda p: bit_protocol(owner, "__setstate__", p),
                    engine=engine, seed=7, prime=True, form="modern", foreign=True)
        capture(owner, "__setstate__", "none", lambda p: bit_protocol(owner, "__setstate__", p),
                engine=owner if owner != "BitGenerator" else "PCG64", seed=7, prime=False, form="legacy", null=True)
    for owner, engines, fn in (("Generator", ENGINES, modern_protocol), ("RandomState", (*ENGINES, "legacy"), legacy_protocol)):
        for engine in engines:
            for member in ("__repr__", "__getstate__", "__reduce__", "__setstate__"):
                capture(owner, member, engine, lambda p: fn(member, p), engine=engine, seed=7, prime=True, form="legacy")
        capture(owner, "__setstate__", "none", lambda p: fn("__setstate__", p),
                engine=engines[0], seed=123, prime=False, form="legacy", null=True, ignore=True)
    capture("RandomState", "__setstate__", "tuple", lambda p: legacy_protocol("__setstate__", p),
            engine="legacy", seed=65535, prime=False, form="legacy")
    for member in ("__reduce__", "__setstate__"):
        for seed, edit_pool in ((7, False), (65535, True)):
            capture("SeedSequence", member, str(seed), lambda p: seed_protocol(member, p),
                    seed=seed, edit_pool=edit_pool, form="modern")
    for pool, size, count, spawn in (([8, 7, 6, 5], 8, 6, True), ([8, 7, 6, 5], 2, 6, False),
                                      ([8, 7, 6, 5], 2, 0, True), ([], 8, 0, True), ([], 8, 1, False)):
        capture("SeedSequence", "__setstate__", f"pool-{len(pool)}-{size}-{count}-{spawn}",
                lambda p: seed_protocol("__setstate__", p), restored_pool=pool, declared_pool_size=size,
                word_count=count, spawn_child=spawn, form="modern")
    surface.write_jsonl(str(Path(surface.CORPUS) / "random_protocols.jsonl"), surface.CASES)
