"""Direct poly1d protocols and the NumPy 2.5.4 coefficient, ownership and display results."""

import json
from pathlib import Path

import numpy as np

import gen_surface_oracle as surface
from numpy_pin import require


def polynomial(name):
    variable = {'unicode': '𝑥a', 'marker': 'x**7', 'long-variable': 's' * 74}.get(name)
    cases = {
        'int': np.array([2, 0, -4], dtype='i2'),
        'float': np.array([1.5, -2.0, 0.5], dtype='f4'),
        'half': np.array([1, -2, 0.5], dtype='f2'),
        'zero': np.array([], dtype='i2'),
        'constant': np.array([2], dtype='i8'),
        'signed': np.array([-1., -0., 0., -2.]),
        'scientific': np.array([1e4, -5e8, 1e-6, .00012345, np.nan, np.inf, -np.inf]),
        'complex': np.array([0+2j, complex(2, -6), 0j, -3+0j, complex(0, -4)]),
        'complex64': np.array([complex(0, np.nan), complex(np.nan, 2), -3j], dtype='c8'),
        'unicode': np.array([2, -1, 1, 1]),
        'marker': np.array([2, -1, 1, 1]),
        'long-variable': np.array([2, -1, 1, 1]),
        'wrapped': np.arange(1, 23, dtype='i8'),
        'mutated': np.array([4, 3, 2, 1]),
        'strided': np.array([3, 1, 2, 1, -1], dtype='i4')[::2],
        'descending': np.array([-1, 2, 3], dtype='i4')[::-1],
        'swapped': np.array([1.5, -2.0, 0.5], dtype='>f4'),
        'live': np.array([1.5, -2.0, 0.5], dtype='f4'),
        'bool': np.array([True, False, True]),
        'text': np.array(['x', 'y']),
        'bytes': np.array([b'x', b'y']),
        'variable-text': np.array(['x', 'y'], dtype='T'),
        'limits': np.array([2**63, 2**64 - 1], dtype='u8'),
    }
    if name == 'constant':
        variable = 'y'
    p = np.poly1d(cases[name], variable=variable)
    if name == 'mutated':
        p.coeffs[:2] = 0
    return p


def operand(name):
    return {
        '0': 0, '1': 1, '2': 2, '3': 3, 'negative': -1, 'integral-float': 2.0,
        'fractional': .5, 'numpy-float': np.float32(2), 'numpy-int': np.int16(2),
        'bool': True, 'numpy-bool': np.bool_(True), 'complex': 2+0j, 'numpy-complex': np.complex64(2+0j),
        'nan': np.nan, 'infinity': np.inf, 'text': '2', 'bad-text': 'two', 'bytes': b'2', 'none': None,
        'underscored-text': '1_0', 'unicode-text': '١', 'numpy-bad-text': np.str_('two'),
        'array-scalar': np.array(2, dtype='i2'), 'tuple': (1, 0, -1), 'sequence': [3, -3],
        'empty': [], 'array': np.array([5., -2., 1., 0.], dtype='f4'),
        'matrix': np.array([[2, 1]], dtype='i4'), 'polynomial': np.poly1d([3, -5, 1], variable='z'),
    }[name]


def snapshot(array):
    return f'{array.dtype.str}:{list(array.shape)}:{array.tobytes().hex()}'


def poly_snapshot(p):
    return f'{p.variable}:{snapshot(p.coeffs)}'


def evaluate(member, receiver, name, dtype, copy):
    p = polynomial(receiver)
    if member == '__array__':
        descriptor = p.coeffs.dtype if dtype == 'same-descr' else None if dtype is None else np.dtype(dtype)
        array = p.__array__(descriptor, copy=copy)
        return f'{int(array is p.coeffs)}:{int(np.shares_memory(array, p.coeffs))}:{snapshot(array)}'
    if member == '__str__':
        return p.__str__()
    if member == '__len__':
        return str(p.__len__())
    if member == '__iter__':
        values = p.__iter__()
        if receiver == 'live':
            first = next(values).item()
            p.coeffs[1] = 7
            return repr([first, *(value.item() for value in values)])
        return repr([value.item() for value in values])
    result = getattr(p, member)(operand(name))
    return ';'.join(poly_snapshot(value) for value in result) if type(result) is tuple else poly_snapshot(result)


def generate():
    def case(member, receiver, name=None, dtype=None, copy=None):
        params = dict(receiver=receiver, operand=name, dtype=dtype, copy=copy)
        label = f'{receiver}-{name}-{dtype}-{copy}'
        surface.emit('poly1d_protocols', f'poly1d.{member}', label, [], params, 'text',
                     lambda _: evaluate(member, receiver, name, dtype, copy))

    for receiver in ('float', 'zero', 'strided', 'descending', 'swapped'):
        for dtype in (None, 'f4', 'f8', '>f4'):
            for copy in (None, True, False):
                case('__array__', receiver, dtype=dtype, copy=copy)
    for copy in (None, True, False):
        case('__array__', 'swapped', dtype='same-descr', copy=copy)
    for receiver in ('int', 'float', 'zero', 'constant', 'strided', 'descending', 'mutated', 'bool', 'text'):
        case('__len__', receiver)
        case('__iter__', receiver)
        case('__str__', receiver)
    for receiver in ('signed', 'scientific', 'complex', 'complex64', 'unicode', 'marker',
                     'long-variable', 'wrapped', 'bytes', 'variable-text', 'limits'):
        case('__str__', receiver)
    for receiver in ('live', 'swapped', 'complex', 'complex64'):
        case('__iter__', receiver)
    for receiver in ('int', 'float', 'half', 'zero', 'constant', 'complex', 'bool'):
        for name in ('0', '1', '2', 'numpy-int', 'bool', 'numpy-bool'):
            case('__pow__', receiver, name)
    for name in ('3', 'negative', 'integral-float', 'fractional', 'numpy-float', 'complex',
                 'numpy-complex', 'nan', 'infinity', 'text', 'bad-text', 'bytes', 'none', 'array-scalar',
                 'underscored-text', 'unicode-text', 'numpy-bad-text'):
        case('__pow__', 'int', name)
    for member in ('__radd__', '__rsub__', '__rtruediv__'):
        for receiver in ('float', 'int', 'constant'):
            for name in ('1', 'fractional', 'numpy-int', 'numpy-float', 'bool', 'numpy-bool',
                         'array-scalar', 'complex', 'tuple', 'sequence', 'array', 'empty', 'matrix', 'polynomial'):
                case(member, receiver, name)
        case(member, 'float', 'none')
        case(member, 'float', 'text')


if __name__ == '__main__':
    require(np, 'poly1d protocols')
    generate()
    target = Path(surface.CORPUS) / 'poly1d_protocols.jsonl'
    with target.open('w', encoding='utf-8', newline='\n') as stream:
        for case in surface.CASES:
            stream.write(json.dumps(case, separators=(',', ':')) + '\n')
    print(f'{len(surface.CASES)} cases written to {target}')
