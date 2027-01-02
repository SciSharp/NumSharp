"""Record NumPy ufunc object members through the actual object protocol."""

import hashlib
import json
from pathlib import Path

import numpy as np

import gen_surface_oracle as surface


def describe(result):
    a = np.asarray(result)
    return f"{a.dtype.name}:{','.join(map(str, a.shape))}:{a.tobytes().hex().upper()}"


def result_text(result):
    return "/".join(map(describe, result)) if isinstance(result, tuple) else describe(result)


def execute(member, name, operands, case):
    operation = getattr(np, name)
    target = getattr(operation, member)
    if member == '__doc__':
        return hashlib.sha256(target.encode()).hexdigest().upper()
    if member in ('__str__', '__repr__'):
        return target()
    if member == 'types':
        return ','.join(target)
    if member == '__call__':
        if case == 'masked-out':
            result = target(*operands[:2], out=operands[2], where=operands[3])
            return f'{result is operands[2]}:{result_text(result)}'
        if case in ('one-positional-output', 'both-positional-outputs', 'masked-positional-outputs'):
            kwargs = {'where': operands[-1]} if case == 'masked-positional-outputs' else {}
            args = operands[:-1] if kwargs else operands
            result = target(*args, **kwargs)
            supplied = args[operation.nin:]
            return f'{all(actual is expected for actual, expected in zip(result, supplied))}:{result_text(result)}'
        if case == 'single-keyword-output':
            return result_text(target(*operands[:-1], out=operands[-1]))
        return result_text(target(*operands))
    if member == 'resolve_dtypes':
        dtypes = tuple(np.dtype(value) if value is not None else None for value in case)
        return ','.join(d.name for d in target(dtypes))
    if member == 'at':
        if target(operands[0], operands[1], *operands[2:]) is not None:
            raise AssertionError('at must return None')
        return describe(operands[0])
    if member in ('accumulate', 'reduce'):
        return describe(target(operands[0], axis=-1))
    if member == 'reduceat':
        return describe(target(*operands, axis=-1))
    if member == 'outer':
        return result_text(target(*operands))
    return str(target)


def case(member, operation, label='metadata', operands=(), arg=None):
    descs = [surface.describe(a, a) for a in operands]
    parameters = {'api': f'ufunc.{member}', 'operation': operation, 'case': arg}
    surface.emit('ufunc_objects', 'ufunc_object', label, descs, parameters, 'text',
                 lambda ops: execute(member, operation, ops, arg))


if __name__ == '__main__':
    if np.__version__ != '2.5.4':
        raise RuntimeError(f'NumPy 2.5.4 is required, found {np.__version__}')
    for member in ('__doc__', '__name__', '__repr__', '__signature__', '__str__', 'identity', 'nargs', 'nin', 'nout',
                   'ntypes', 'signature', 'types'):
        for name in ('add', 'sqrt', 'modf', 'divmod', 'matmul', 'logaddexp', 'bitwise_and', 'abs', 'true_divide'):
            case(member, name)

    a = np.array([[4, 6, 8], [9, 2, 3]], dtype='i2')
    b = np.array([2, 3, 1], dtype='i2')
    x = np.array([-2.5, 1.25, 4.125], dtype='f4')
    for name, operands in (('add', (a, b)), ('modf', (x,)), ('divmod', (a, b)),
                           ('matmul', (a, b)), ('sqrt', (a,))):
        case('__call__', name, 'array', operands)
    case('__call__', 'add', 'masked-out', (a, b, np.full_like(a, -7), np.array([True, False, True])), 'masked-out')
    case('__call__', 'add', 'missing-input', (a,))
    case('__call__', 'modf', 'one-positional-output', (x, np.zeros_like(x)), 'one-positional-output')
    case('__call__', 'modf', 'both-positional-outputs', (x, np.zeros_like(x), np.zeros_like(x)), 'both-positional-outputs')
    case('__call__', 'divmod', 'both-positional-outputs', (a, b, np.zeros_like(a), np.zeros_like(a)), 'both-positional-outputs')
    case('__call__', 'divmod', 'masked-positional-outputs',
         (a, b, np.full_like(a, -7), np.full_like(a, -9), np.array([True, False, True])), 'masked-positional-outputs')
    case('__call__', 'modf', 'masked-positional-outputs',
         (x, np.full_like(x, -7), np.full_like(x, -9), np.array([True, False, True])), 'masked-positional-outputs')
    case('__call__', 'modf', 'single-keyword-output', (x, np.zeros_like(x)), 'single-keyword-output')
    for name in ('add', 'multiply', 'maximum', 'sqrt', 'matmul', 'divmod'):
        case('reduce', name, 'negative-axis', (a,))
        case('accumulate', name, 'negative-axis', (a,))
        case('reduceat', name, 'repeated-indices', (a, np.array([1, 1, 0], dtype='i8')))
        case('outer', name, 'rank-two', (a, b))
    case('at', 'add', 'duplicate', (b, np.array([1, 1, 0]), np.array([2, 3, 1], dtype='i2')))
    case('at', 'negative', 'duplicate', (b, np.array([1, 1, 0])))
    case('at', 'divmod', 'two-outputs', (b, np.array([1, 1, 0]), np.array([2, 3, 1], dtype='i2')))
    case('at', 'add', 'missing-operand', (b, np.array([1, 1, 0])))
    case('at', 'negative', 'extra-operand', (b, np.array([1, 1, 0]), np.array([2, 3, 1], dtype='i2')))
    for name, dtypes in (('add', ('i2', 'f4', None)), ('true_divide', ('i2', 'i2', None)),
                         ('sqrt', ('f4', None)), ('modf', ('f4', None, None)),
                         ('divmod', ('i2', 'i2', None, None)), ('add', ('i2', None))):
        case('resolve_dtypes', name, 'descriptors', arg=dtypes)

    output = Path(surface.CORPUS) / 'ufunc_objects.jsonl'
    with output.open('w', encoding='utf-8', newline='\n') as stream:
        for entry in surface.CASES:
            stream.write(json.dumps(entry, separators=(',', ':')) + '\n')
    print(f'{len(surface.CASES)} cases written to {output}')
