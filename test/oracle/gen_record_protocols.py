"""Display and field protocols for record scalars, recarray and memmap."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import gen_surface_oracle as surface


def make_records(source):
    if source == "nested":
        dtype = [('id', 'i4'), ('nested', [('i', 'i2'), ('v', 'i2')]), ('values', 'i2', (2,))]
        return np.rec.fromrecords([(8, (2, 9), [1, 5]), (3, (4, 7), [6, 8])], dtype=np.dtype(dtype))
    if source == "empty-shape":
        return np.rec.array(None, dtype='i4,f4', shape=(2, 0))
    if source == "empty-record":
        return np.rec.array(None, dtype=np.dtype([]), shape=(1,))
    if source == "opaque":
        return np.rec.fromstring(bytes.fromhex('31203261207f'), dtype='V2')
    if source == "plain-opaque":
        return np.rec.array(np.array([b'a'], dtype='V2'))
    if source == "temporal":
        return np.rec.fromrecords([(19359, 3), ('NaT', 'NaT')], formats='M8[D],m8[h]', names='date,duration')
    if source == "swapped":
        return np.rec.fromrecords([([1, 2],)], formats=['(2,)>f4'], names='array')
    if source == "aligned":
        descriptor = np.dtype([(('title', 'flag'), 'u1'), ('amount', 'i8')], align=True)
        return np.rec.fromrecords([(1, 2)], dtype=descriptor)
    if source == "summary":
        array = np.zeros(1, dtype='(32,)f4,(32,)c8').view(np.recarray)
        array['f0'][0, 0] = 0.0034
        array['f0'][0, 16] = -123456.0
        array['f1'][0, 0] = 0.0034 + 0.5j
        array['f1'][0, 16] = -123456.0 - 1j
        return array
    return np.rec.fromrecords([(1, 0.1, 'A'), (-12, -0.0, 'B')], formats='i2,f4,U2', names='i,value,label')


def describe(result, origin):
    dtype = 'scalar' if isinstance(result, np.generic) and not isinstance(result, np.record) else type(result).__name__
    descriptor = np.dtype((np.void, result.dtype)) if result.dtype.type is np.record else result.dtype
    return (f"{dtype}:{descriptor!s}:{list(result.shape)!r}:{result.tobytes().hex()}:"
            f"{int(result.flags.writeable)}:{int(result.flags.owndata)}:{int(np.shares_memory(result, origin))}")


def run(member, params):
    owner, name = member.split('.', 1)
    source = params['source']
    if owner == 'memmap':
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'array.bin'
            path.write_bytes(bytes.fromhex(params['bytes']))
            array = np.memmap(path, dtype=params['dtype'], mode='r', shape=tuple(params['shape']))
            try:
                return getattr(array, name)()
            finally:
                array._mmap.close()
    array = make_records(source)
    if owner == 'recarray':
        if source == 'summary':
            with np.printoptions(threshold=8, edgeitems=2):
                return getattr(array, name)()
        if params.get('array_repr'):
            return np.array_repr(array)
        if name == 'field':
            if 'value' in params:
                array.field(params['key'], params['value'])
                return describe(array, array)
            return describe(array.field(params['key']), array)
        return getattr(array, name)()
    if params.get('reverse'):
        array = array[::-1]
    if 'project' in params:
        array = array[params['project']]
    row = array[params.get('index', 0)]
    if name == '__getitem__':
        index = ... if params.get('ellipsis') else params['key']
        return describe(row[index], array)
    return getattr(row, name)()


def case(member, label, source='basic', **parameters):
    parameters['source'] = source
    surface.emit('record_protocols', member, label, [], parameters, 'text', lambda _: run(member, parameters))


def generate():
    for member in ('__repr__', '__str__', 'pprint'):
        for source in ('basic', 'nested', 'empty-record', 'temporal', 'swapped', 'aligned'):
            case(f'record.{member}', source, source)
    for member in ('__repr__', '__str__'):
        for source in ('basic', 'nested', 'empty-shape', 'opaque', 'plain-opaque', 'temporal', 'aligned', 'summary'):
            case(f'recarray.{member}', source, source)
        case(f'memmap.{member}', 'matrix', 'mapped', bytes='01000200fdff0400', dtype='i2', shape=[2, 2])
        case(f'memmap.{member}', 'scalar', 'mapped', bytes='0000000000000080', dtype='f8', shape=[])
        case(f'memmap.{member}', 'empty', 'mapped', bytes='01000200', dtype='i2', shape=[3, 0])
        case(f'memmap.{member}', 'date', 'mapped', bytes='9f4b0000000000000000000000000080', dtype='M8[D]', shape=[2])
        case(f'memmap.{member}', 'duration', 'mapped', bytes='03000000000000000000000000000080', dtype='m8[h]', shape=[2])
        case(f'memmap.{member}', 'generic-duration', 'mapped', bytes='03000000000000000000000000000080', dtype='m8', shape=[2])
    case('recarray.__repr__', 'array-repr', array_repr=True)
    case('record.__repr__', 'sliced', 'nested', reverse=True)
    case('record.__repr__', 'projection', 'nested', project=['values', 'id'])
    for label, key in (('name', 'i'), ('negative', -1), ('integer', 1), ('invalid', 3),
                       ('negative-oob', -4), ('missing', 'bogus'), ('empty-index', []), ('true', True), ('false', False)):
        case('record.__getitem__', label, key=key)
    case('record.__getitem__', 'nested', 'nested', key='nested')
    case('record.__getitem__', 'subarray', 'nested', key='values')
    case('record.__getitem__', 'projected', 'nested', key=['values', 'id'])
    case('record.__getitem__', 'missing-projection', 'nested', key=['bogus'])
    case('record.__getitem__', 'ellipsis', ellipsis=True)
    for label, key in (('nested', 'nested'), ('position', 1), ('subarray', -1), ('missing', 'bogus'), ('outside', 8)):
        case('recarray.field', label, 'nested', key=key)
    case('recarray.field', 'assign', 'nested', key=0, value=12)


if __name__ == '__main__':
    generate()
    path = Path(surface.CORPUS) / 'record_protocols.jsonl'
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        for entry in surface.CASES:
            stream.write(json.dumps(entry, separators=(',', ':')) + '\n')
    print(f'{len(surface.CASES)} cases written to {path}')
