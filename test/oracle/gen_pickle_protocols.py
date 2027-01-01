"""Direct NumPy dtype and scalar pickle protocol states."""

from pathlib import Path

import numpy as np

import gen_surface_oracle as surface
from numpy_pin import require


def dtype_case(name):
    if name == 'metadata':
        return np.dtype('i2', metadata={'label': 'meter'})
    if name == 'subarray':
        return np.dtype(('i2', (2, 3)))
    if name == 'aligned':
        return np.dtype([(('primary', 'a'), 'i1'), ('b', 'U2')], align=True)
    if name == 'strings':
        return np.dtypes.StringDType()
    if name == 'strings-none':
        return np.dtypes.StringDType(na_object=None, coerce=False)
    if name == 'strings-text':
        return np.dtypes.StringDType(na_object='missing')
    return np.dtype(name)


def reduce_dtype(name):
    dtype = dtype_case(name)
    result = dtype.__reduce__()
    function, args = result[:2]
    if len(result) == 2:
        return f'{function.__name__}|{list(args)!r}'
    state = result[2]
    version, endian, subarray, names, _, size, alignment, flags = state[:8]
    metadata = dtype.metadata.get('label') if dtype.metadata else None
    subshape = list(subarray[1]) if subarray else None
    return f'{function.__name__}|{list(args)!r}|{version}|{endian}|{size}|{alignment}|{flags}|{list(names) if names else None!r}|{subshape!r}|{metadata!r}'


def restore_dtype(name):
    source = np.dtype('>i2').__reduce__()[2]
    if name == 'strings':
        dtype_case(name).__setstate__(source)
    if name == 'canonical':
        canonical = np.dtype('i2')
        canonical.__setstate__(source)
        return canonical.str
    if name == 'bad-version':
        source = (5, *source[1:])
    copy = np.dtype('i2', copy=True)
    copy.__setstate__(source)
    return copy.str


def scalar_case(name):
    if name == 'record':
        return np.rec.fromrecords([(1, 2)], dtype=[('x', 'i2'), ('y', 'i4')])[0]
    return {'short': np.int16(-123), 'float': np.float32(-0.0), 'text': np.str_('aé'),
            'opaque': np.void(b'\x00\xff'), 'datetime': np.datetime64('2001-02-03') }[name]


def scalar_state(member, name):
    scalar = scalar_case(name)
    if member == '__setstate__':
        return str(scalar.__setstate__({'ignored': 1})) + '|' + scalar.tobytes().hex()
    function, (dtype, payload) = scalar.__reduce__()
    restored = function(dtype, payload)
    return f'{function.__name__}|{dtype.str}|{payload.hex()}|{restored.tobytes().hex()}'


if __name__ == '__main__':
    require(np, 'dtype and scalar pickle protocols')

    def emit(owner, member, name, run):
        surface.emit('pickle-protocols', 'pickle_protocol', f'{owner}:{member}:{name}', [],
                     {'api': f'{owner}.{member}', 'owner': owner, 'member': member, 'name': name}, 'text', lambda _: run())

    for name in ('i2', '>i2', 'S0', '>U2', 'M8[3us]', 'metadata', 'subarray', 'aligned'):
        emit('dtype', '__reduce__', name, lambda: reduce_dtype(name))
    for name in ('strings', 'strings-none', 'strings-text'):
        emit('dtypes.StringDType', '__reduce__', name, lambda: reduce_dtype(name))
    for name in ('canonical', 'copy', 'bad-version', 'strings'):
        emit('dtype', '__setstate__', name, lambda: restore_dtype(name))
    for name in ('record', 'short', 'float', 'text', 'opaque', 'datetime'):
        for member in ('__reduce__', '__setstate__'):
            emit('record' if name == 'record' else 'generic', member, name, lambda: scalar_state(member, name))
    surface.write_jsonl(Path(surface.CORPUS) / 'pickle_protocols.jsonl', surface.CASES)
