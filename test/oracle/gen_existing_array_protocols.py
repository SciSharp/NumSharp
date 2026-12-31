"""Direct NumPy contracts for the established ndarray, subclass and record slots."""

from contextlib import contextmanager
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import warnings

import numpy as np
from numpy.lib.format import dtype_to_descr

import gen_surface_oracle as surface


ARRAY_OWNERS = ('ndarray', 'char.chararray', 'matrix', 'memmap', 'recarray')
RECORD_DTYPE = np.dtype([('a', '<i4'), ('b', '<i4')])


@contextmanager
def source(owner, kind, mode):
    if owner in ('recarray', 'record') and kind != 'primitive':
        if kind == 'zero':
            array = np.array((0, 0), dtype=RECORD_DTYPE)
        elif kind == 'scalar':
            array = np.array((1, 2), dtype=RECORD_DTYPE)
        elif kind == 'empty-record':
            array = np.array((), dtype=[])
        elif kind == 'empty':
            array = np.empty(0, dtype=RECORD_DTYPE)
        else:
            array = np.array([(1, 2), (3, 4), (5, 6)], dtype=RECORD_DTYPE)
        records = array.view(np.recarray)
        yield records[()] if owner == 'record' else records
        return

    if owner == 'char.chararray':
        values = {'zero': '', 'scalar': ' -12 ', 'empty': [], 'vector': ['a ', 'b', 'c ']}[kind]
        yield np.array(values, dtype='U5').view(np.char.chararray)
        return

    values = {
        'zero': 0., 'scalar': -12.75, 'primitive': -12.75, 'singleton': [3.], 'vector': [1., -2., 3.],
        'complex': 1.25 - 2.5j, 'index': -9, 'empty': [], 'empty-rows': [[], []],
        'matrix': [[1., -2.], [3., 4.]], 'reverse': [1., -2., 3.], 'nan': float('nan'),
    }[kind]
    array = np.array(values)
    if owner == 'matrix':
        yield np.asmatrix(array)
    elif owner == 'recarray':
        yield array.view(np.recarray)
    elif owner == 'memmap':
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'values.bin'
            path.write_bytes(array.tobytes() or b'\0' * 8)
            actual = np.memmap(path, dtype=array.dtype, mode=mode, shape=array.shape)
            try:
                yield actual
            finally:
                actual._mmap.close()
    else:
        yield array[::-1] if kind == 'reverse' else array


def describe(value, origin):
    if not isinstance(value, (np.ndarray, np.record)):
        if isinstance(value, np.generic):
            return 'scalar:' + value.dtype.str + ':' + value.tobytes().hex()
        raise TypeError(f'Unexpected result {type(value)}')
    return (f'{type(value).__name__}:{dtype_to_descr(value.dtype)!r}:{list(value.shape)!r}:'
            f'{value.tobytes().hex()}:{int(value.flags.writeable)}:{int(value.flags.owndata)}:'
            f'{int(value is origin)}:{int(np.shares_memory(value, origin))}')


class CapsuleSource:
    def __init__(self, capsule):
        self.capsule = capsule

    def __dlpack__(self, **kwargs):
        return self.capsule

    def __dlpack_device__(self):
        return (1, 0)


def index_of(p):
    key = p.get('key', -1)
    return slice(None, None, -1) if key == 'reverse' else slice(0, 0) if key == 'empty' else key


def run(p):
    owner, _, member = p['api'].rpartition('.')
    with warnings.catch_warnings(), source(owner, p['source'], p.get('mode', 'r+')) as value:
        warnings.simplefilter('ignore')
        method = getattr(value, member)
        if member == '__array_priority__':
            return str(method)
        if member == '__contains__':
            needle = value[0] if p.get('first') else p['value']
            return repr(method(needle))
        if member == '__float__':
            return struct.pack('<d', method()).hex()
        if member == '__complex__':
            result = method()
            return struct.pack('<dd', result.real, result.imag).hex()
        if member == '__dlpack_device__':
            return repr(method())
        if member == '__dlpack__':
            kwargs = {'max_version': (1, 0)} if p.get('versioned') else {}
            capsule = method(**kwargs)
            imported = np.from_dlpack(CapsuleSource(capsule))
            return describe(imported, value)
        if member == '__iter__':
            return '\n'.join(describe(item, value) for item in method())
        if member == '__getitem__':
            return describe(method(index_of(p)), value)
        if member == '__setitem__':
            method(index_of(p), p['value'])
            return describe(value, value)
        if member == '__array__':
            args = () if 'dtype' not in p else (np.dtype(p['dtype']),)
            return describe(method(*args), value)
        if member == '__array_wrap__':
            argument = np.array(p['value'], dtype='i8')
            if p.get('matrix'):
                argument = np.asmatrix(argument)
            wrapped = method(argument, None, p['return_scalar']) if 'return_scalar' in p else method(argument)
            return describe(wrapped, argument)
        if member in ('__copy__', '__deepcopy__'):
            return describe(method({}) if member == '__deepcopy__' else method(), value)
        if member == '__format__':
            return method(p.get('format', ''))
        if member in ('__repr__', '__str__'):
            return method()
        if member in ('__divmod__', '__rdivmod__', '__floordiv__', '__rfloordiv__', '__pow__', '__rpow__'):
            result = method(2, 3) if p.get('modulo') else method(2)
            return repr(result)
        return repr(method())


def case(owner, member, kind, **params):
    api = f'{owner}.{member}'
    variants = ':'.join(f'{key}={value!r}' for key, value in params.items())
    label = f'{api}:{kind}' + (f':{variants}' if variants else '')
    params.update(api=api, source=kind)
    surface.emit('existing_array_protocols', 'existing_array_protocol', label, [], params, 'text', lambda _: run(params))


def generate():
    for owner in ARRAY_OWNERS:
        case(owner, '__array_priority__', 'vector')
        for kind in ('zero', 'vector', 'empty'):
            case(owner, '__bool__', kind)
        if owner in ('ndarray', 'memmap', 'matrix'):
            case(owner, '__bool__', 'singleton')
        for member in ('__complex__', '__float__', '__int__'):
            case(owner, member, 'scalar')
            case(owner, member, 'vector')
            if owner == 'recarray':
                case(owner, member, 'primitive')
        if owner in ('ndarray', 'memmap'):
            case(owner, '__complex__', 'complex')
            case(owner, '__int__', 'nan')
        if owner == 'recarray':
            case(owner, '__contains__', 'vector', first=True)
            case(owner, '__contains__', 'vector', value=1)
            case(owner, '__contains__', 'empty', value=1)
        elif owner == 'char.chararray':
            case(owner, '__contains__', 'vector', value='a')
            case(owner, '__contains__', 'vector', value='z')
        else:
            case(owner, '__contains__', 'vector', value=-2.)
            case(owner, '__contains__', 'vector', value=8.)
        if owner != 'ndarray':
            case(owner, '__len__', 'vector')
            case(owner, '__len__', 'scalar')
            case(owner, '__dlpack__', 'vector')
            case(owner, '__dlpack_device__', 'scalar')
            case(owner, '__index__', 'vector')
            if owner in ('matrix', 'memmap'):
                case(owner, '__index__', 'index')
            else:
                case(owner, '__index__', 'scalar')
    case('memmap', '__dlpack__', 'matrix', mode='r', versioned=True)
    case('memmap', '__dlpack__', 'matrix', mode='r')
    case('recarray', '__dlpack__', 'primitive')
    for owner in ('memmap', 'recarray'):
        for key in (-1, 'reverse', 'empty'):
            case(owner, '__getitem__', 'vector', key=key)
        case(owner, '__setitem__', 'vector', key=0, value=7 if owner == 'memmap' else 8)
        case(owner, '__iter__', 'vector')
        case(owner, '__iter__', 'scalar')
    case('memmap', '__setitem__', 'vector', key=0, value=7, mode='r')
    case('memmap', '__iter__', 'matrix')
    case('recarray', '__getitem__', 'vector', key='a')
    case('recarray', '__setitem__', 'vector', key='a', value=7)
    case('char.chararray', '__setitem__', 'vector', key=0, value='longer')
    for kind in ('reverse', 'matrix', 'empty-rows', 'scalar'):
        case('ndarray', '__iter__', kind)
    for kind in ('scalar', 'empty-rows'):
        case('ndarray', '__repr__', kind)
        case('ndarray', '__str__', kind)
    for member in ('__abs__', '__array__', '__array_priority__', '__bool__', '__copy__', '__deepcopy__', '__divmod__',
                   '__float__', '__floordiv__', '__format__', '__hash__', '__int__', '__len__', '__pow__', '__rdivmod__',
                   '__rfloordiv__', '__rpow__'):
        case('record', member, 'scalar')
    case('record', '__len__', 'empty-record')
    case('record', '__bool__', 'zero')
    case('record', '__array__', 'scalar', dtype='f8')
    case('record', '__array_wrap__', 'scalar', value=7)
    case('record', '__array_wrap__', 'scalar', value=7, return_scalar=False)
    case('record', '__array_wrap__', 'scalar', value=[7, 4])
    case('record', '__array_wrap__', 'scalar', value=[7, 4], matrix=True)
    case('record', '__format__', 'scalar', format='d')
    case('record', '__pow__', 'scalar', modulo=True)
    for key in (0, -1, 'a', 'missing'):
        case('record', '__setitem__', 'scalar', key=key, value=7)


if __name__ == '__main__':
    generate()
    surface.write_jsonl(Path(surface.CORPUS) / 'existing_array_protocols.jsonl', surface.CASES)
