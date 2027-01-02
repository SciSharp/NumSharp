"""Direct pinned vectorize attribute and invocation contracts."""

import json
from pathlib import Path

import numpy as np

import gen_surface_oracle as surface
from numpy_pin import require


def snapshot(value):
    if isinstance(value, tuple):
        return ';'.join(snapshot(part) for part in value)
    value = np.asarray(value)
    return f'{value.dtype.str}:{list(value.shape)}:{value.tobytes().hex()}'


def cache_case(case):
    calls = []

    def counter(value):
        calls.append(int(value))
        return int(value) + len(calls)

    v = np.vectorize(counter)
    initial = int(v.cache)
    if case == 'typed':
        v.otypes = [np.int16]
    a = np.array([7, 4, 2], dtype='i8')
    if case == 'empty':
        a = a[:0]
    if case == 'strided':
        a = a[::-2]
    settings = [False, True, False] if case == 'toggle' else [case == 'strided']
    snapshots = []
    for setting in settings:
        calls.clear()
        v.cache = setting
        snapshots.append(f'{int(v.cache)}:{snapshot(v(a))}:{calls}')
    return f'{initial}:' + '|'.join(snapshots)


def otypes_case(case):
    if case == 'multi':
        v = np.vectorize(lambda x: (x + 1, x * 2), otypes=['h', 'd'])
        a = np.array([1, 3, 5], dtype='i8')
        first = v(a)
        v.otypes[0] = np.dtype('float32')
        v.otypes[1] = np.dtype('int16')
        return f'{snapshot(first)}:{snapshot(v(a))}'
    v = np.vectorize(lambda x: x * 2, otypes=[np.int16])
    a = np.array({'nonempty': [1, 3, 5], 'scalar': 3, 'empty': []}[case], dtype='i8')
    before = v(a)
    v.otypes = [np.float32]
    replaced = v(a)
    v.otypes = None
    return f'{snapshot(before)}:{snapshot(replaced)}:{snapshot(v(a))}'


def pyfunc_case(case):
    def first(value):
        return value + 1

    def second(value):
        return value * 3

    def two(value, increment):
        return value - increment

    explicit = case not in ('inferred', 'signature')
    v = np.vectorize(first if case != 'signature' else np.negative,
                     otypes=[np.dtype('i8')] if explicit else None,
                     signature='(n)->(n)' if case == 'signature' else None)
    a = np.array([1, 3, 5], dtype='i8')
    before = v(a)
    original = int(v.pyfunc is (first if case != 'signature' else np.negative))
    replacement = two if case == 'arity' else second
    v.pyfunc = replacement
    new = int(v.pyfunc is replacement)
    if case == 'arity':
        after = v(a, 2)
    elif case == 'skip-cached':
        v.excluded.add('unused')
        after = v(a)
    else:
        after = v(a)
    v.otypes = None
    recovered = v(a, 2) if case == 'arity' else v(a)
    return f'{original}:{new}:{snapshot(before)}:{snapshot(after)}:{snapshot(recovered)}'


def excluded_case(case):
    if case in ('all-otypes', 'zero-argument-otypes'):
        if case == 'all-otypes':
            result = np.vectorize(lambda x, y: 100000, excluded={0, 1}, otypes=[np.int16])(3, 4)
        else:
            result = np.vectorize(lambda: 100000, otypes=[np.int16])()
        return f'{type(result).__name__}:{result}'
    if case == 'scalar-snapshot':
        storage = np.array(4, dtype='i8')

        def mutate(value, scalar):
            storage[...] += 1
            return value + scalar

        v = np.vectorize(mutate, excluded={1}, otypes=[np.dtype('i8')])
        result = v(np.array([1, 3, 5], dtype='i8'), int(storage))
        return f'{snapshot(result)}:{int(storage)}'

    if case in ('array', 'named', 'signature'):
        calls = []

        def with_array(value, whole):
            calls.append(int(whole[0]))
            return value + whole[0]

        key = 'whole' if case == 'named' else 1
        v = np.vectorize(with_array, excluded={key}, otypes=[np.dtype('i8')],
                         signature='(n)->(n)' if case == 'signature' else None)
        a = np.array([1, 3, 5], dtype='i8')
        b = np.array([4, 8], dtype='i8')
        response = v(a, whole=b) if case == 'named' else v(a, b)
        return f'{int(key in v.excluded)}:{snapshot(response)}:{calls}'

    def scalar(value, increment):
        return value + increment

    v = np.vectorize(scalar, otypes=[np.dtype('i8')])
    a = np.array([1, 3, 5], dtype='i8')
    b = np.array(4, dtype='i8')
    v.excluded.add(1)
    before = v(a, b)
    if case == 'all':
        v.excluded = {0, 1}
        a = a[0]
    else:
        v.excluded = {'increment'}
    named = v(a, b) if case == 'all' else v(a, increment=b)
    v.excluded.clear()
    return f'{snapshot(before)}:{snapshot(named)}:{snapshot(v(a, b))}'


def generate():
    for member, function, inputs in (
        ('cache', cache_case, ('toggle', 'typed', 'empty', 'strided')),
        ('otypes', otypes_case, ('nonempty', 'empty', 'multi', 'scalar')),
        ('pyfunc', pyfunc_case, ('inferred', 'cached', 'skip-cached', 'arity', 'signature')),
        ('excluded', excluded_case, ('array', 'named', 'signature', 'all', 'mutable', 'scalar-snapshot', 'all-otypes', 'zero-argument-otypes')),
    ):
        for case in inputs:
            surface.emit('vectorize_attributes', f'vectorize.{member}', case, [], {'case': case}, 'text',
                         lambda _: function(case))


if __name__ == '__main__':
    require(np, 'vectorize attributes')
    generate()
    target = Path(surface.CORPUS) / 'vectorize_attributes.jsonl'
    with target.open('w', encoding='utf-8', newline='\n') as stream:
        for case in surface.CASES:
            stream.write(json.dumps(case, separators=(',', ':')) + '\n')
    print(f'{len(surface.CASES)} cases written to {target}')
