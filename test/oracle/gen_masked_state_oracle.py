"""MaskedArray and MaskedRecords pickle protocol state, including their different byte orders."""

from pathlib import Path

import numpy as np
from numpy import ma
from numpy.ma import mrecords
from numpy.lib.format import dtype_to_descr

import gen_surface_oracle as surface


def fixture(layout):
    if layout == 'constant':
        return ma.masked
    if layout == 'regular-f':
        return ma.array(np.arange(6, dtype='i2').reshape(2, 3).T)
    if layout == 'string-f':
        return ma.array(np.array([['a', 'b'], ['cd', '']], dtype='T').T, mask=[[True, False], [False, True]], fill_value='?')
    if layout == 'regular-scalar':
        return ma.array(3.0, mask=True)
    if layout == 'regular-endian':
        return ma.array(np.array([300, 400], dtype='>i2'), mask=[False, True])
    if layout == 'regular-structured':
        values = np.array([(1, 2), (3, 4)], dtype=[('x', 'i2'), ('y', 'i4')])
        mask = np.array([(True, False), (False, True)], dtype=[('x', '?'), ('y', '?')])
        return ma.array(values, mask=mask)
    if layout.startswith('records'):
        if layout == 'records-f':
            dtype = np.dtype([('x', 'i2'), ('y', 'i4')])
            a = mrecords.MaskedRecords((3, 2), dtype=dtype, buf=bytearray(36), strides=(6, 18))
            a.data['x'][:] = np.arange(6).reshape(3, 2) + 2
            a.data['y'][:] = np.arange(6).reshape(3, 2) + 20
            a.mask['x'][0, 1] = True
            return a
        if layout in ('records-subarray', 'records-aligned', 'records-title'):
            dtype = {
                'records-subarray': np.dtype([('x', 'i2'), ('y', 'i4', (2,))]),
                'records-aligned': np.dtype([('x', 'i1'), ('y', 'i4')], align=True),
                'records-title': np.dtype([(('primary', 'x'), 'i2'), ('y', 'i4')]),
            }[layout]
            return mrecords.MaskedRecords((2,), dtype=dtype, buf=bytearray(2 * dtype.itemsize))
        result = mrecords.fromarrays([ma.array([2, 4, 8], dtype='i2', mask=[True, False, False]),
                                       np.array([3, 5, 9], dtype='i4')], names='x,y')
        if layout == 'records-bool':
            return result.__eq__(result)
        result.fill_value = (30, 40)
        result.harden_mask()
        if layout == 'records-reverse':
            return result[::-1]
        if layout == 'records-scalar':
            return result[0]
        if layout == 'records-empty':
            return result[:0]
        return result
    result = ma.array([2, 4, 8], dtype='i2', mask=[True, False, False], fill_value=18, hard_mask=True)
    return result[::-1] if layout == 'regular-reverse' else result


def dtype_text(dtype):
    return repr(dtype) if dtype.kind == 'T' else repr(dtype_to_descr(dtype) if dtype.names is not None else dtype.str)


def array_text(value):
    if value is None:
        return 'None'
    return ':'.join((dtype_text(value.dtype), repr(list(value.shape)), repr(list(value.strides)),
                     repr(value.ravel(order='C').tolist()) if value.dtype.kind == 'T' else value.tobytes('C').hex()))


def state_text(state):
    version, shape, dtype, is_fortran, raw, mask, fill = state
    return ':'.join((str(version), dtype_text(dtype), repr(list(shape)), repr(is_fortran),
                     raw.hex() if isinstance(raw, bytes) else repr(raw), mask.hex(), array_text(fill)))


def result_text(value):
    mask = None if value._mask is ma.nomask else value._mask
    return ':'.join((type(value).__name__, array_text(value._data), array_text(mask), array_text(value._fill_value),
                     repr(value.hardmask), repr(value.sharedmask)))


def run(owner, member, params, _path):
    a = fixture(params['layout'])
    if member == '__getstate__':
        return state_text(a.__getstate__())
    if member in ('__reduce__', '__reduce_ex__'):
        reduced = a.__reduce__() if member == '__reduce__' else a.__reduce_ex__(params['protocol'])
        function, args = reduced[:2]
        if len(reduced) == 2:
            return function.__name__ + ':' + repr(function(*args) is ma.masked)
        result = ':'.join((function.__name__, args[0].__name__, args[1].__name__, state_text(reduced[2])))
        if params['layout'] not in ('records-subarray', 'records-aligned'):
            value = function(*args)
            value.__setstate__(reduced[2])
            result += ':' + result_text(value)
        return result

    state = list(a.__getstate__())
    variant = params.get('variant')
    if variant == 'invalid-data':
        state[4] = state[4][:-1]
    if variant == 'invalid-mask':
        state[5] = state[5][:-1]
    if variant == 'version':
        state[0] = 700
    if variant == 'no-mask':
        target = ma.array(np.array([11]))
    elif variant in ('existing-fill', 'shared-fill'):
        target = ma.array([11], dtype='i4', mask=[True], fill_value=90, hard_mask=True)
    elif a is ma.masked:
        target = a
    else:
        function, args = a.__reduce__()[:2]
        target = function(*args)
    child = target[:] if variant == 'shared-fill' else None
    target.__setstate__(tuple(state))
    result = result_text(target)
    if child is not None:
        result += ':' + repr(target._fill_value is child._fill_value) + ':' + result_text(child)
    return result


if __name__ == '__main__':
    from gen_array_lifecycle import emit

    MA = 'ma.MaskedArray'
    MR = 'ma.mrecords.MaskedRecords'

    def case(owner, member, layout, **params):
        variant = params.get('variant', params.get('protocol', 'normal'))
        emit('array_protocol', owner, f'__{member}__', f'{layout}-{variant}', run,
             masked_state=True, layout=layout, **params)

    for layout in ('regular-vector', 'regular-f', 'regular-scalar', 'regular-reverse', 'regular-endian',
                   'regular-structured', 'string-f', 'constant'):
        for method in ('getstate', 'reduce', 'setstate'):
            case(MA, method, layout)
    for layout in ('records-vector', 'records-f', 'records-reverse', 'records-scalar', 'records-empty', 'records-bool',
                   'records-subarray', 'records-aligned', 'records-title'):
        for method in ('getstate', 'reduce', 'setstate'):
            case(MR, method, layout)
    for protocol in (0, 4, 5, -1, 9):
        case(MA, 'reduce_ex', 'regular-vector', protocol=protocol)
        case(MR, 'reduce_ex', 'records-vector', protocol=protocol)
    case(MA, 'reduce_ex', 'constant', protocol=5)
    for variant in ('invalid-data', 'invalid-mask', 'no-mask', 'version', 'existing-fill', 'shared-fill'):
        case(MA, 'setstate', 'regular-vector', variant=variant)
    for variant in ('invalid-data', 'invalid-mask', 'version'):
        case(MR, 'setstate', 'records-vector', variant=variant)
    surface.write_jsonl(Path(surface.CORPUS) / 'masked_pickle_state.jsonl', surface.CASES)
