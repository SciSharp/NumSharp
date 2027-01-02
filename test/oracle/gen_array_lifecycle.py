"""Direct NumPy array and subclass lifecycle protocols."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np
from numpy.lib.format import dtype_to_descr

import gen_surface_oracle as surface


OWNERS = ('ndarray', 'matrix', 'recarray', 'char.chararray', 'memmap', 'ma.MaskedArray')


def source(owner, path, scalar=False):
    a = np.array(1.25, dtype='f8') if scalar else np.array([[1.25, -2.5], [4, 9]], dtype='f8', order='F')
    if owner == 'matrix':
        return a.view(np.matrix)
    if owner == 'recarray':
        a = np.array((1, 2), dtype='i4,i4') if scalar else np.zeros((2, 2), dtype='i4,i4', order='F')
        return a.view(np.recarray)
    if owner == 'char.chararray':
        a = np.array('a ', dtype='U3') if scalar else np.array([['a ', 'b'], [' c', 'dd']], dtype='U3', order='F')
        return a.view(np.char.chararray)
    if owner == 'memmap':
        path.write_bytes(a.tobytes(order='F'))
        return np.memmap(path, dtype=a.dtype, shape=a.shape, order='F', mode='r')
    if owner == 'ma.MaskedArray':
        return np.ma.array(a, mask=True if scalar else [[True, False], [False, True]])
    return a


def describe(value, argument):
    name = type(value).__name__ if isinstance(value, np.ndarray) else 'scalar'
    flags = value.flags
    dtype = dtype_to_descr(value.dtype)
    text = (f"{name}:{dtype!r}:{list(value.shape)!r}:{list(value.strides)!r}:{value.tobytes().hex()}:"
            f"{int(flags.owndata)}:{int(flags.writeable)}:{int(value is argument)}:{int(np.shares_memory(value, argument))}")
    if isinstance(value, np.ma.MaskedArray):
        text += f"/{value.mask.tolist()!r}"
    return text


def protocol(owner, member, p, path):
    if p.get('format_kind'):
        examples = {'int': np.array(12), 'float32': np.array(1.23, dtype='f4'), 'complex': np.array(1 + 0.5j),
                    'complex_large': np.array(1234 + 5678j), 'imaginary': np.array(0.5j), 'zero': np.array(0.0),
                    'float': np.array(12.0), 'text': np.array('abc')}
        value = examples[p['format_kind']]
    else:
        value = np.ma.masked if p.get('masked_constant') else source(owner, path, p.get('scalar', False))
    try:
        return run_protocol(member, p, value, path)
    finally:
        if isinstance(value, np.memmap):
            value._mmap.close()


def run_protocol(member, p, value, path):
    call = getattr(value, member)
    if member == '__array__':
        kw = {key: p[key] for key in ('copy', 'dtype') if key in p}
        return describe(call(**kw), value)
    if member == '__array_wrap__':
        if 'ufunc' in p:
            return wrap_context(p)
        kind = p.get('result', 'number')
        if kind == 'map':
            argument = np.memmap(path, dtype='f8', shape=(1, 2), mode='r')
            try:
                return describe(call(argument, None, True), argument)
            finally:
                argument._mmap.close()
        argument = value if kind == 'self' else np.array([['x', 'y']], dtype='U2') if kind == 'text' else np.array(4)
        return describe(call(argument, None, p.get('return_scalar', False)), argument)
    if member == '__format__':
        return call(p.get('spec', ''))
    if p.get('check_fill'):
        value.fill_value = 19
        result = call({}) if member == '__deepcopy__' else call()
        result.fill_value = 42
        return f'{int(value.fill_value)}:{int(result.fill_value)}'
    result = call({}) if member == '__deepcopy__' else call()
    return str(result is value) if p.get('masked_constant') else describe(result, value)


def wrap_context(p):
    f = getattr(np, p['ufunc'])
    case = p['context_case']
    a = np.ma.array([-1., .5, 4., 1., np.nan], mask=[False, True, False, True, False],
                    hard_mask=True, fill_value=17.)
    b = np.ma.array([1., 1., 0., 1., 1.], mask=[False, False, False, False, True])
    out = np.full(a.shape, 8.)
    if case == 'plain':
        a, b = a.data, b.data
    elif case in ('zero-masked', 'zero-nan'):
        a = np.ma.array(2. if case == 'zero-masked' else np.nan, mask=case == 'zero-masked')
        out = np.array(8.)
    elif case == 'in-place':
        out = a
    elif case == 'read-only':
        out.flags.writeable = False
    elif case == 'broadcast':
        a = a[::-2, None]
        b = b[1:4]
        out = np.full((3, 3), 8.)
    elif case == 'wide-output':
        a = a[0:2, None]
        out = np.full((2, 3), 8.)
    elif case in ('structured', 'unusual-bool-bytes'):
        out = np.zeros(2, dtype=[('p', 'i4'), ('q', 'f4')])
        a = np.ma.array(out.copy(), mask=[(True, False), (False, False)])
        b = np.ma.array(out.copy(), mask=[(False, False), (False, True)])
        if case == 'unusual-bool-bytes':
            a._mask.view(np.uint8)[0] = 2
            b._mask.view(np.uint8)[3] = 4
    elif case == 'masked-constant':
        a = out = np.ma.masked

    owner = a if isinstance(a, np.ma.MaskedArray) else np.ma.array(a, fill_value=17., hard_mask=True)
    before = np.ma.getmaskarray(a)
    operands = (np.array(0.) if case == 'masked-constant' else a, b)[:f.nin]
    context = (f, operands + (np.ma.array(np.asarray(out), mask=True),), 0)
    if case == 'short-context':
        context = (f, operands)
    elif case == 'no-inputs':
        context = (f, (), 0)
    elif case == 'bad-operands':
        context = (f, 1, 0)
    raw = np.asarray(out)
    result = owner.__array_wrap__(out, context, p.get('return_scalar', False))
    result_mask = result.mask
    if case == 'wide-output':
        # Compare the logically repeated mask. NumSharp stores the expanded shape so every output
        # element has a mask address even when the inputs were smaller than out.
        result_mask = np.broadcast_to(result_mask, result.shape).copy()
    record = result_mask.dtype.names is not None
    fill = '-' if result is np.ma.masked or record else f'{result.fill_value:g}'
    mask = result_mask.tobytes().hex() if record else repr(result_mask.tolist())
    return (f'{int(result is np.ma.masked)}:{int(result is out)}:{raw.tobytes().hex()}:'
            f'{mask}:{int(result.sharedmask)}:{int(result.hardmask)}:'
            f'{int(np.shares_memory(result_mask, before))}:{fill}')


def run(owner, member, p, fn):
    with TemporaryDirectory() as folder:
        return fn(owner, member, p, Path(folder) / 'array.bin')


def emit(section, owner, member, label, fn, **params):
    params.update(owner=owner, member=member, api=f'{owner}.{member}')
    surface.emit(section, section, f'{owner}-{member}-{label}', [], params, 'text', lambda _: run(owner, member, params, fn))


def generate_protocols():
    for owner in OWNERS:
        for option in (None, False, True):
            emit('array_protocol', owner, '__array__', str(option), protocol, copy=option)
        if owner in ('ndarray', 'matrix', 'memmap', 'ma.MaskedArray'):
            emit('array_protocol', owner, '__array__', 'cast', protocol, dtype='f4')
            emit('array_protocol', owner, '__array__', 'refuse-copy', protocol, dtype='f4', copy=False)
        for result in ('self', 'number', 'text'):
            emit('array_protocol', owner, '__array_wrap__', result, protocol, result=result, return_scalar=result == 'number')
        if owner == 'memmap':
            emit('array_protocol', owner, '__array_wrap__', 'ranked-scalar-flag', protocol, result='text', return_scalar=True)
            emit('array_protocol', owner, '__array_wrap__', 'separate-mapping', protocol, result='map', return_scalar=True)
        for member in ('__copy__', '__deepcopy__'):
            emit('array_protocol', owner, member, 'fortran', protocol)
            if owner == 'ma.MaskedArray':
                emit('array_protocol', owner, member, 'copy-fill-state', protocol, check_fill=True)
                emit('array_protocol', owner, member, 'masked-singleton', protocol, masked_constant=True)
        emit('array_protocol', owner, '__format__', 'display', protocol)
        emit('array_protocol', owner, '__format__', 'reject-format', protocol, spec='.2f')
        if owner != 'matrix':
            emit('array_protocol', owner, '__format__', 'scalar', protocol, scalar=True,
                 spec='>12' if owner in ('char.chararray', 'recarray') else '+08.2f')
    for label, kind, spec in (
            ('grouped-integer-zero-fill', 'int', '012,'),
            ('grouped-float-zero-fill', 'float32', '012,.2f'),
            ('complex-general-precision', 'complex', '.2'),
            ('imaginary-general-precision', 'imaginary', '8.3'),
            ('integer-binary-group-refusal', 'int', ',b'),
            ('integer-character-sign-refusal', 'int', '+c'),
            ('unicode-fill', 'int', '🚀^7'),
            ('float-default-precision', 'float', '.2'),
            ('float-zero-precision', 'zero', '.2'),
            ('text-grouping-refusal', 'text', '012,'),
            ('complex-literal-zero-fill-refusal', 'complex', '0>15'),
            ('complex-custom-fill', 'complex', '*>015'),
            ('complex-invalid-type-before-padding', 'complex', '08d'),
            ('complex-alternate-default', 'complex', '#'),
            ('complex-grouped-default', 'complex_large', ',')):
        emit('array_protocol', 'ndarray', '__format__', label, protocol, format_kind=kind, spec=spec)


def generate_wrap_contexts():
    for name in ('negative', 'sqrt', 'tan', 'log', 'log2', 'log10', 'log1p', 'arcsin', 'arccos', 'arccosh', 'arctanh',
                 'divide', 'floor_divide', 'remainder', 'fmod', 'add', 'divmod'):
        emit('array_protocol', 'ma.MaskedArray', '__array_wrap__', name, protocol, ufunc=name, nin=getattr(np, name).nin,
             context_case='masked')
    for name, case in (('negative', 'plain'), ('add', 'plain'), ('sqrt', 'zero-masked'), ('sqrt', 'zero-nan'),
                       ('sqrt', 'in-place'), ('negative', 'in-place'), ('sqrt', 'read-only'), ('divide', 'broadcast'),
                       ('add', 'short-context'), ('add', 'no-inputs'), ('add', 'bad-operands'), ('equal', 'structured'),
                       ('negative', 'masked-constant'), ('sqrt', 'wide-output'), ('negative', 'wide-output'),
                       ('equal', 'unusual-bool-bytes')):
        emit('array_protocol', 'ma.MaskedArray', '__array_wrap__', f'{name}-{case}', protocol,
             ufunc=name, nin=getattr(np, name).nin, context_case=case, return_scalar=case.startswith('zero'))


def metadata(owner, member, p, path):
    if member == 'flush':
        mode = p['mode']
        path.write_bytes(bytes(24))
        value = np.memmap(path, dtype='i8', offset=8, shape=(2,), mode=mode)
        try:
            view = value[1:]
            view[0] = 7
            view.flush()
            return f'{int(value[1])}:{path.read_bytes().hex()}'
        finally:
            value._mmap.close()

    root = source(owner, path)
    try:
        value = root[:, ::-1] if p.get('reverse') else root
        if member == 'base':
            parent = value.base
            return ('mapped' if parent is root._mmap else f'array:{int(np.shares_memory(value, parent))}'
                    ) if isinstance(root, np.memmap) else f'array:{int(np.shares_memory(value, parent))}'
        if member == 'data':
            data = value.data
            if isinstance(data, memoryview):
                return f'buffer:{list(data.shape)!r}:{list(data.strides)!r}:{data.readonly!r}:{data.tobytes().hex()}'
            return describe(data, value)
        if member == 'flags':
            return str(value.flags.num)
        if member == 'dtype':
            return repr(dtype_to_descr(value.dtype))
        if member in ('shape', 'strides'):
            return repr(list(getattr(value, member)))
        if member == 'filename':
            return str(int(Path(value.filename) == path.absolute()))
        if member == 'baseclass':
            return value.baseclass.__name__
        if member in ('mask', 'recordmask'):
            return repr(getattr(value, member).tolist())
        if member in ('harden_mask', 'soften_mask', 'shrink_mask', 'unshare_mask'):
            if member == 'soften_mask':
                value.harden_mask()
            elif member == 'shrink_mask':
                value.mask = False
            elif member == 'unshare_mask':
                value = value.view()
            before = value.mask
            result = getattr(value, member)()
            return f'{result is value!r}:{value.hardmask!r}:{np.shares_memory(before, value.mask)!r}:{value.mask.tolist()!r}'
        return str(getattr(value, member))
    finally:
        if isinstance(root, np.memmap):
            root._mmap.close()


def generate_metadata():
    common = ('base', 'data', 'device', 'dtype', 'flags', 'itemsize', 'nbytes', 'ndim', 'shape', 'size', 'strides')
    masked = ('baseclass', 'harden_mask', 'hardmask', 'mask', 'recordmask', 'shrink_mask', 'soften_mask', 'unshare_mask')
    for owner in OWNERS[1:]:
        for member in common:
            if owner == 'matrix' and member == 'shape' or owner == 'ma.MaskedArray' and member == 'flags':
                continue
            emit('array_metadata', owner, member, 'root', metadata)
        for member in ('base', 'data', 'strides'):
            emit('array_metadata', owner, member, 'reverse', metadata, reverse=True)
    for member in masked:
        emit('array_metadata', 'ma.MaskedArray', member, 'masked', metadata)
    for member in ('filename', 'mode', 'offset'):
        emit('array_metadata', 'memmap', member, 'mapping', metadata)
    for mode in ('r+', 'c'):
        emit('array_metadata', 'memmap', 'flush', mode, metadata, mode=mode)


MUTATIONS = {
    'char.chararray': 'conj conjugate fill put resize setfield setflags tobytes tofile',
    'ma.MaskedArray': 'T conj conjugate copy fill flat getfield imag item mT put ravel real reshape resize setfield squeeze swapaxes tobytes tofile tolist transpose',
    'matrix': 'fill flat getfield item put resize setfield setflags tobytes tofile tolist',
    'memmap': 'T astype byteswap conj conjugate copy fill flat flatten getfield imag item mT put ravel real reshape resize setfield setflags squeeze swapaxes tobytes tofile tolist transpose view',
    'recarray': 'T astype byteswap conj conjugate copy fill flat flatten getfield imag item mT put ravel real reshape resize setfield setflags squeeze swapaxes tobytes tofile tolist transpose view',
}


def mutations(owner, member, p, path):
    if p.get('record_fill'):
        dtype = np.dtype({'names': ['x', 'y'], 'formats': ['i2', 'i4'], 'offsets': [0, 4], 'itemsize': 12})
        record = np.recarray((2,), dtype=dtype, buf=bytearray([90] * 24))
        record.fill(np.array(9.5, dtype='f4') if p.get('typed_fill') else 9)
        return describe(record, record)
    root = source(owner, path)
    if p.get('writable'):
        root._mmap.close()
        root = np.memmap(path, dtype='f8', shape=(2, 2), order='F', mode='r+')
    try:
        value = root[:, ::-1] if p.get('reverse') else root
        return run_mutation(value, member, path, p)
    finally:
        if isinstance(root, np.memmap):
            root._mmap.close()


def run_mutation(value, member, path, p):
    selected = getattr(value, member)
    field = 'U3' if isinstance(value, np.char.chararray) else 'i4' if value.dtype.names else value.dtype
    fill = 'xy' if isinstance(value, np.char.chararray) else (3, 5) if value.dtype.names else 3
    if member == 'item':
        return repr(clr_sequence(selected(1)))
    if member == 'tolist':
        return repr(clr_sequence(selected()))
    if member == 'flat':
        return repr([None if x is np.ma.masked else clr_sequence(x.tolist()) for x in selected])
    if member == 'tobytes':
        return selected(order=p.get('order', 'F')).hex()
    if member == 'tofile':
        output = path.with_suffix('.out')
        selected(output)
        return output.read_bytes().hex()
    if member in ('fill', 'put', 'resize', 'setfield', 'setflags'):
        if member == 'fill':
            selected(fill)
        elif member == 'put':
            incoming = np.array([fill], dtype=value.dtype)
            selected([1, -1], incoming)
        elif member == 'resize':
            selected((3, 2), refcheck=False)
        elif member == 'setfield':
            selected('xy' if isinstance(value, np.char.chararray) else 3, field)
        else:
            selected(write=False)
        return describe(value, value)
    if member in ('T', 'mT', 'real', 'imag'):
        result = selected
    elif member in ('copy', 'ravel', 'flatten'):
        result = selected(order='K')
    elif member == 'reshape':
        result = selected((4,), order='F')
    elif member == 'swapaxes':
        result = selected(-1, 0)
    elif member == 'getfield':
        result = selected(field)
    elif member == 'astype':
        result = selected(value.dtype if value.dtype.names else 'f4', order='K')
    elif member == 'view' and p.get('plain'):
        result = selected(type=np.ndarray)
    else:
        result = selected()
    return describe(result, value)


def clr_sequence(value):
    if isinstance(value, (list, tuple)):
        return [clr_sequence(item) for item in value]
    return value


def generate_mutations():
    for owner, members in MUTATIONS.items():
        for member in members.split():
            emit('array_mutation', owner, member, 'fortran', mutations)
    for owner in ('ma.MaskedArray', 'memmap', 'recarray'):
        for member in ('copy', 'getfield', 'ravel', 'tobytes', 'transpose'):
            emit('array_mutation', owner, member, 'reverse', mutations, reverse=True, order='C')
    for member in ('fill', 'put', 'setfield'):
        emit('array_mutation', 'memmap', member, 'shared', mutations, writable=True)
    for owner in ('memmap', 'recarray'):
        emit('array_mutation', owner, 'view', 'base-class', mutations, plain=True)
    emit('array_mutation', 'recarray', 'fill', 'padded-fill', mutations, record_fill=True)
    emit('array_mutation', 'recarray', 'fill', 'padded-typed-fill', mutations, record_fill=True, typed_fill=True)


def write_file(name):
    path = Path(surface.CORPUS) / (name + '.jsonl')
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        for entry in surface.CASES:
            stream.write(json.dumps(entry, separators=(',', ':')) + '\n')
    print(f'{len(surface.CASES)} cases written to {path}')
    surface.CASES.clear()


if __name__ == '__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        generate_protocols()
        write_file('array_protocols')
        generate_metadata()
        write_file('array_metadata')
        generate_mutations()
        write_file('array_mutations')
        generate_wrap_contexts()
        write_file('masked_array_wrap')
