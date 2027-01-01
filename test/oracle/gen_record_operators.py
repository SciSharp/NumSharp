"""Direct record slots, including ufunc and reflected object dispatch."""

import json
from pathlib import Path

import numpy as np

import gen_surface_oracle as surface
from numpy_pin import require


FIELDS = [('x', 'i2'), ('y', 'i2')]
ARITHMETIC = ('add', 'sub', 'mul', 'truediv', 'mod', 'and', 'or', 'xor', 'lshift', 'rshift')
COMPARISONS = ('eq', 'ne', 'lt', 'le', 'gt', 'ge')


class RecordOverride:
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        return f"{ufunc.__name__}:{method}:{','.join(type(value).__name__ for value in inputs)}"


class RecordDisabled:
    __array_ufunc__ = None


class RecordArrayOperand:
    def __array__(self, dtype=None, copy=None):
        return np.array((1, 2), dtype=FIELDS)


class RecordPeer:
    def __add__(self, value):
        return f'__add__:{type(value).__name__}:{value!r}'

    def __radd__(self, value):
        return f'__radd__:{type(value).__name__}:{value!r}'

    def __rsub__(self, value):
        return f'__rsub__:{type(value).__name__}:{value!r}'

    def __eq__(self, value):
        return f'__eq__:{type(value).__name__}:{value!r}'

    def __ne__(self, value):
        return f'__ne__:{type(value).__name__}:{value!r}'

    def __gt__(self, value):
        return f'__gt__:{type(value).__name__}:{value!r}'


class RecordMaskedPeer:
    def __radd__(self, value):
        return np.ma.array([10, 20], dtype='i4', mask=[False, True], fill_value=33)


def operand(name, first):
    if name == 'record':
        return first
    if name == 'other-record':
        return np.rec.fromrecords([(1, 4)], dtype=FIELDS)[0]
    if name == 'plain-void-scalar':
        return np.array([(1, 2)], dtype=FIELDS)[0]
    if name == 'opaque':
        return np.void(b'abcd')
    if name == 'plain':
        return np.array([(1, 2), (1, 3)], dtype=FIELDS)
    if name == 'plain-0d':
        return np.array((1, 2), dtype=FIELDS)
    if name == 'recarray' or name == 'recarray-0d':
        array = np.rec.fromrecords([(1, 2), (1, 3)], dtype=FIELDS)
        return array[:1].reshape(()) if name == 'recarray-0d' else array[::-1]
    if name == 'different-width':
        return np.array([(1, 2), (1, 3)], dtype=[('x', 'i8'), ('y', 'f4')])
    if name == 'different-fields':
        return np.array([(1, 2)], dtype=[('x', 'i2'), ('z', 'i2')])
    if name == 'packed':
        return np.array([(1, 2), (1, -4)], dtype={'names': ['x', 'y'], 'formats': ['i2', '>i2'],
                                                 'offsets': [0, 3], 'itemsize': 5})[::-1]
    if name == 'masked':
        return np.ma.array(np.array([(1, 2), (1, 3)], dtype=FIELDS),
                           mask=[(False, False), (False, True)])
    return {'none': None, 'object': object(), 'bool': True, 'int': 2, 'float': .5, 'complex': 2j,
            'scalar': np.int16(2), 'list': [1, 2], 'ragged': [[1], [2, 3]], 'tuple': (1, 2), 'str': 'hi',
            'bytes': b'hi', 'variable-text': np.array(['hi'], dtype='T'), 'ufunc': RecordOverride(),
            'disabled': RecordDisabled(), 'custom-array': RecordArrayOperand(), 'peer': RecordPeer(),
            'masked-peer': RecordMaskedPeer()}[name]


def evaluate(member, name, receiver):
    first = (np.zeros(1, dtype=(np.record, 4))[0] if receiver == 'opaque' else
             np.rec.fromrecords([(1, 2)], dtype=FIELDS)[0])
    result = getattr(first, member)(operand(name, first))
    if result is NotImplemented:
        return 'NotImplemented'
    if type(result) is bool:
        return f'bool:{int(result)}'
    if isinstance(result, str):
        return result
    tag = 'scalar' if isinstance(result, np.generic) else type(result).__name__
    array = np.asarray(result)
    text = f'{tag}:{array.dtype.str}:{list(array.shape)}:{array.tobytes().hex()}'
    if isinstance(result, np.ma.MaskedArray):
        mask = np.ma.getmask(result)
        text += f":{'-' if mask is np.ma.nomask else mask.tobytes().hex()}"
        if name == 'masked-peer':
            text += ':' + result._fill_value.tobytes().hex()
    return text


def generate():
    def case(name, member, receiver='named'):
        params = {'api': f'record.{member}', 'member': member, 'operand': name, 'receiver': receiver}
        surface.emit('record_operators', 'record_operator', f'{member}-{receiver}-{name}', [], params, 'text',
                     lambda _: evaluate(member, name, receiver))

    common = ('record', 'plain', 'recarray', 'int', 'none', 'object', 'str', 'bytes', 'tuple', 'list',
              'ufunc', 'disabled', 'custom-array', 'variable-text')
    for op in ARITHMETIC:
        for direction in ('', 'r'):
            for other in common:
                case(other, f'__{direction}{op}__')
    for op in COMPARISONS:
        for other in (*common, 'other-record', 'plain-void-scalar', 'opaque', 'scalar', 'bool', 'float', 'complex',
                      'plain-0d', 'recarray-0d', 'different-width', 'different-fields', 'packed', 'masked'):
            case(other, f'__{op}__')
    for member in ('__add__', '__radd__', '__sub__', '__eq__', '__ne__', '__lt__'):
        case('peer', member)
        case('peer', member, 'opaque')
    case('masked-peer', '__add__')
    for member in ('__add__', '__eq__', '__ne__'):
        case('int', member, 'opaque')
        case('record', member, 'opaque')
    case('ragged', '__add__')


if __name__ == '__main__':
    require(np, 'record operators')
    generate()
    target = Path(surface.CORPUS) / 'record_operators.jsonl'
    with target.open('w', encoding='utf-8', newline='\n') as stream:
        for case in surface.CASES:
            stream.write(json.dumps(case, separators=(',', ':')) + '\n')
    print(f'{len(surface.CASES)} cases written to {target}')
