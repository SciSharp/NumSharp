"""Array ctypes addresses, shape and byte strides for all array owners."""

import ctypes
from pathlib import Path

import numpy as np

from gen_array_exchange import MASKED_RECORDS, OWNERS, emit, exchange_source, surface


def describe(owner, member, params, path):
    variant = params.get('variant')
    root = np.broadcast_to(np.uint8(7), (70000,)) if variant == 'wide-axis' else exchange_source(owner, path, variant)
    try:
        if variant == 'temporal':
            root[0] = np.timedelta64(21, 'D')
        a = root[::-1] if params.get('reverse') else root
        result = getattr(a, member)
        pointer = result.data_as(ctypes.POINTER(ctypes.c_uint8))
        address = ctypes.cast(pointer, ctypes.c_void_p).value
        expected, readonly = a.__array_interface__['data']
        first = None if a.size == 0 or a.dtype.hasobject else pointer[0]

        def vector(values):
            return repr(None if values is None else list(values))

        return ':'.join((vector(result.shape), vector(result.strides), vector(result.shape_as(ctypes.c_uint16)),
                         vector(result.strides_as(ctypes.c_int16)), repr(result.data == expected),
                         repr(address == expected), repr(result._as_parameter_.value == expected), repr(readonly), repr(first)))
    finally:
        if isinstance(root, np.memmap):
            root._mmap.close()


if __name__ == '__main__':
    for owner in (*OWNERS, MASKED_RECORDS):
        emit('array_exchange', owner, 'ctypes', 'normal', describe)
        emit('array_exchange', owner, 'ctypes', 'reverse', describe, reverse=True)
    for variant in ('scalar', 'empty', 'broadcast', 'packed-field', 'temporal', 'endian', 'vstring', 'wide-axis'):
        emit('array_exchange', 'ndarray', 'ctypes', variant, describe, variant=variant)
    emit('array_exchange', 'ma.MaskedArray', 'ctypes', 'scalar', describe, variant='scalar')
    surface.write_jsonl(Path(surface.CORPUS) / 'array_ctypes.jsonl', surface.CASES)
