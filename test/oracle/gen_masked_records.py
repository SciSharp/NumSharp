"""Structured masks, their row objects, and the flexible interchange format."""

import json
from pathlib import Path

import numpy as np
from numpy.lib.format import dtype_to_descr

import gen_surface_oracle as surface


def array_text(a):
    return f"{dtype_to_descr(a.dtype)!r}:{list(a.shape)!r}:{a.tobytes().hex()}"


def value_text(a):
    return array_text(a._data) + '/' + array_text(np.ma.getmaskarray(a))


def run(member, p):
    section, name = member.split('.', 1)
    source = p['source']
    if source == 'vector':
        a = np.ma.array([5, 7], dtype='u1', mask=[True, False])
    elif source == 'scalar':
        a = np.ma.array(5, dtype='i4', mask=True)
    elif source in ('i8-u8', 'u8-range', 'i4-U1', 'no-fields'):
        if source == 'i8-u8':
            data = np.array([(2**53 + 1, 5)], dtype='i8,u8')
        elif source == 'u8-range':
            data = np.array([(2**63 + 2, 5)], dtype='u8,u8')
        elif source == 'i4-U1':
            data = np.array([(123, 'x')], dtype='i4,U1')
        else:
            data = np.zeros(2, dtype=[])
        a = np.ma.array(data)
    elif source in ('subarray', 'swapped-subarray', 'nested'):
        if source == 'nested':
            dtype = [('outer', [('a', 'i2'), ('b', 'i2')])]
            data = np.array([((1, 2),)], dtype=dtype)
            mask = np.array([((True, False),)], dtype=np.ma.make_mask_descr(dtype))
        else:
            dtype = [('a', '>i2' if source == 'swapped-subarray' else 'i2', (2,))]
            data = np.array([([1, 2],)], dtype=dtype)
            mask = np.array([([True, True],)], dtype=np.ma.make_mask_descr(dtype))
        a = np.ma.array(data, mask=mask)
    elif source == 'temporal':
        data = np.array([(1, '2024-01-01', 'NaT', -1)], dtype='i2,M8[D],M8[D],m8[s]')
        a = np.ma.array(data, mask=np.array([(True, False, False, False)], dtype='?,?,?,?'))
    elif source == 'subarray-fill':
        dtype = [('samples', 'i2', (2,))]
        data = np.array([([1, 2],), ([3, 4],)], dtype=dtype)
        mask = np.array([([True, False],), ([False, True],)], dtype=np.ma.make_mask_descr(dtype))
        fill = np.array([] if p.get('empty_fill') else [([10, 20],), ([30, 40],)], dtype=dtype)
        return array_text(np.ma.array(data, mask=mask).filled(fill))
    else:
        data = np.array([(1, 2), (3, 4)], dtype='i2,i2')
        mask = np.array([(True, False), (False, False)], dtype='?,?')
        if source == 'transposed':
            data = data.reshape(1, 2).T
            mask = mask.reshape(1, 2).T
        if source == 'empty':
            data, mask = data[:0], mask[:0]
        a = np.ma.array(data, mask=mask, hard_mask=p.get('hard', False))
    if name in ('toflex', 'torecords'):
        return array_text(getattr(a, name)())
    if name == 'fromflex':
        packed = a.toflex()
        if p.get('padded'):
            dtype = np.dtype({'names': ['_data', '_mask'], 'formats': ['i4', '?'], 'offsets': [0, 4], 'itemsize': 8})
            packed = np.zeros(2, dtype=dtype)
            packed['_data'] = [5, 7]
            packed['_mask'] = [True, False]
        rebuilt = np.ma.fromflex(packed)
        if p.get('mutate'):
            rebuilt.data[1] = 14
            rebuilt.mask[0] = False
            prefix = f"{int(packed['_data'][1])}:{bool(packed['_mask'][0])}:"
            del packed
            return prefix + value_text(rebuilt)
        return (value_text(rebuilt) + ':' + str(np.shares_memory(rebuilt.data, packed)) + ':'
                + str(np.shares_memory(rebuilt.mask, packed)))
    if name == 'flatten_structured_array':
        return value_text(np.ma.flatten_structured_array(a)) if p.get('masked') else array_text(np.ma.flatten_structured_array(a.data))
    if name == '__setmask__':
        a.__setmask__(p['value'], copy=p.get('copy', False))
        return value_text(a)
    row = a[0]
    key = p.get('key')
    if name == '__getitem__':
        value = row.__getitem__(key)
        return 'masked' if value is np.ma.masked else array_text(value)
    if name == '__setitem__':
        row.__setitem__(key, 8)
        return value_text(a)
    if name == 'filled':
        return array_text(row.filled(p.get('value')))
    if name == 'tolist':
        return repr(row.tolist())
    if name == '__len__':
        return repr(row.__len__())
    if name == '__iter__':
        return repr([None if v is np.ma.masked else v.item() for v in row.__iter__()])
    return getattr(row, name)()


def case(member, label, source='record', **params):
    params.update(member=member, source=source, api=member if member.startswith('ma.') else 'ma.' + member)
    surface.emit('masked_records', 'masked_records', label, [], params, 'text', lambda _: run(member, params))


def generate():
    for member in ('toflex', 'torecords'):
        for source in ('vector', 'scalar', 'record', 'transposed', 'empty'):
            case(f'ma.MaskedArray.{member}'.removeprefix('ma.'), f'{member}-{source}', source)
    for source in ('vector', 'scalar', 'empty'):
        case('ma.fromflex', f'fromflex-{source}', source)
    case('ma.fromflex', 'fromflex-owned-by-view', 'vector', mutate=True)
    case('ma.fromflex', 'fromflex-padded-int32', 'vector', mutate=True, padded=True)
    for source in ('record', 'transposed', 'empty', 'vector'):
        case('ma.flatten_structured_array', f'flatten-{source}', source)
        case('ma.flatten_structured_array', f'flatten-masked-{source}', source, masked=True)
    for source in ('i8-u8', 'u8-range', 'i4-U1', 'no-fields', 'subarray', 'swapped-subarray', 'nested'):
        case('ma.flatten_structured_array', f'flatten-{source}', source)
    for member in ('__len__', '__iter__', '__repr__', '__str__', 'filled', 'tolist'):
        case(f'mvoid.{member}', member)
    case('mvoid.filled', 'fill-override', value=8)
    case('mvoid.filled', 'fill-short-record', value=[90])
    case('mvoid.filled', 'fill-empty-record', value=[])
    case('MaskedArray.filled', 'array-subarray-fill', 'subarray-fill')
    case('MaskedArray.filled', 'incompatible-empty-fill', 'subarray-fill', empty_fill=True)
    for source in ('subarray', 'swapped-subarray', 'nested', 'temporal'):
        case('mvoid.__str__', f'str-{source}', source)
    for label, key in (('masked', 'f0'), ('positional', 1), ('negative', -1), ('invalid', 4), ('missing', 'bad')):
        case('mvoid.__getitem__', label, key=key)
    case('mvoid.__setitem__', 'soft', key=0)
    case('mvoid.__setitem__', 'hard', key='f0', hard=True)
    case('MaskedArray.__setmask__', 'record-mask-clear', value=False)
    case('MaskedArray.__setmask__', 'record-mask-hard', value=True, hard=True)


if __name__ == '__main__':
    generate()
    path = Path(surface.CORPUS) / 'masked_records.jsonl'
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        for entry in surface.CASES:
            stream.write(json.dumps(entry, separators=(',', ':')) + '\n')
    print(f'{len(surface.CASES)} cases written to {path}')
