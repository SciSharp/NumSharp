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


def packed_field_case(source, p):
    dtype = {'packed-int32': 'i4', 'packed-swapped': '>i4', 'packed-bytes': 'S3', 'packed-unicode': 'U1'}[source]
    packed = np.ma.array(np.array([5, 7, 9, 11], dtype=dtype).reshape(2, 2), mask=[[True, False], [False, True]]).toflex()
    view = packed.T[::-1] if p.get('reverse') else packed
    if p.get('readonly'):
        view.flags.writeable = False
    rebuilt = np.ma.fromflex(view)
    data, mask = rebuilt.data, rebuilt.mask
    info = ':'.join((repr(list(data.strides)), repr(list(mask.strides)), str(data.flags.aligned),
                     str(data.flags.writeable), str(mask.flags.writeable), str(np.shares_memory(data, packed)),
                     str(np.shares_memory(mask, packed)), str(np.shares_memory(data, mask))))
    if p.get('readonly'):
        np.copyto(data, np.array(6, dtype=dtype))
    data[1, 1] = 3
    mask[0, 0] = False
    return (info + ':' + value_text(rebuilt) + ':' + array_text(packed) + ':' + array_text(data.copy('K')) + ':' +
            array_text(rebuilt.filled(8)))


def packed_nested_case(source):
    if source == 'packed-nested':
        dtype = [('a', 'i4'), ('b', [('x', '>i2'), ('y', 'u1')])]
        data = np.array([(11, (22, 33)), (44, (55, 66))], dtype=dtype)
        mask = np.array([(False, (True, False)), (True, (False, False))], dtype=np.ma.make_mask_descr(dtype))
    else:
        dtype = [('tile', 'i4', (2,)), ('tag', 'i2')]
        data = np.array([([11, 22], 33), ([44, 55], 66)], dtype=dtype)
        mask = np.array([([False, True], False), ([True, False], False)], dtype=np.ma.make_mask_descr(dtype))
    packed = np.ma.array(data, mask=mask).toflex()
    rebuilt = np.ma.fromflex(packed[::-1])
    if source == 'packed-nested':
        leaf = rebuilt.data['b']['x']
        leaf[1] = 91
        rebuilt.mask['b']['x'][0] = True
    else:
        leaf = rebuilt.data['tile']
        leaf[1, 1] = 91
        rebuilt.mask['tile'][0, 0] = False
    return (repr(list(leaf.strides)) + ':' + str(np.shares_memory(leaf, packed)) + ':' + value_text(rebuilt) + ':' +
            array_text(packed) + ':' + array_text(leaf.copy('K')))


def record_mask_cast_case(p):
    data = {
        'primitive': 'i4',
        'one': [('x', 'i4')],
        'two': [('x', 'i4'), ('y', 'i4')],
        'empty-data': [],
        'nested': [('x', 'i4'), ('nested', [('a', 'i4')])],
        'nested-only': [('nested', [('a', 'i4'), ('b', 'i4')])],
        'subarray': [('x', 'i4', (2,))],
        'subarray-and-bool': [('x', 'i4', (2,)), ('y', '?')],
        'nested-subarray': [('x', [('a', 'i4'), ('b', 'i4')], (2,))],
    }[p['data_kind']]
    fields = [(f'm{i}', '?') for i in range(p['mask_fields'])]
    mask_kind = p.get('mask_kind')
    if mask_kind == 'subarray-record':
        fields = [('m0', [('l', '>f4')], (1,))]
    elif mask_kind == 'record':
        fields = [('m0', [('l', '>f4'), ('r', 'S3')])]
    records = np.zeros(p['dims'], dtype=[('tag', 'u1'), ('_data', data), ('_mask', fields)])
    if records.size and fields:
        if mask_kind:
            records['_mask']['m0']['l'] = 2
        else:
            records['_mask'][fields[-1][0]].flat[0] = True
    rebuilt = np.ma.fromflex(records[0] if p.get('record_scalar') else records)
    return (value_text(rebuilt) + ':' + str(np.shares_memory(rebuilt.data, records))
            + ':' + str(np.shares_memory(rebuilt.mask, records)))


def run(member, p):
    section, name = member.split('.', 1)
    source = p['source']
    if source in ('not-structured', 'no-data', 'no-mask'):
        dtype = {'not-structured': 'i4', 'no-data': [('_mask', '?')], 'no-mask': [('_data', 'i4')]}[source]
        return value_text(np.ma.fromflex(np.zeros(3, dtype=dtype)))
    if source == 'record-mask-cast':
        return record_mask_cast_case(p)
    if source in ('packed-nested', 'packed-subarray'):
        return packed_nested_case(source)
    if source.startswith('packed-'):
        return packed_field_case(source, p)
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
    for source in ('not-structured', 'no-data', 'no-mask'):
        case('ma.fromflex', 'fromflex-' + source, source)
    for kind in ('primitive', 'one', 'two', 'empty-data', 'nested', 'nested-only', 'subarray',
                 'subarray-and-bool', 'nested-subarray'):
        for fields in (0, 1, 2, 3):
            for dims in ((3,), (3, 1), (2, 2), (0,), (2, 0), (), (1,)):
                case('ma.fromflex', f'mask-cast-{kind}-{fields}-{dims}', 'record-mask-cast', data_kind=kind,
                     mask_fields=fields, dims=dims, record_scalar=dims == (1,))
    case('ma.fromflex', 'mask-cast-named-destination', 'record-mask-cast', data_kind='nested-only',
         mask_fields=1, dims=(3,), record_scalar=False, mask_kind='subarray-record')
    case('ma.fromflex', 'mask-cast-record-scalar-into-subarray', 'record-mask-cast', data_kind='nested-subarray',
         mask_fields=1, dims=(1,), record_scalar=True, mask_kind='record')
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
    for source in ('packed-int32', 'packed-swapped', 'packed-bytes', 'packed-unicode'):
        case('ma.fromflex', source, source)
        case('ma.fromflex', source + '-reverse', source, reverse=True)
        case('ma.fromflex', source + '-readonly', source, readonly=True)
    case('ma.fromflex', 'packed-nested', 'packed-nested')
    case('ma.fromflex', 'packed-subarray', 'packed-subarray')


if __name__ == '__main__':
    generate()
    path = Path(surface.CORPUS) / 'masked_records.jsonl'
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        for entry in surface.CASES:
            stream.write(json.dumps(entry, separators=(',', ':')) + '\n')
    print(f'{len(surface.CASES)} cases written to {path}')
