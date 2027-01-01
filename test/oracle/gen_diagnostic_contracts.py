"""Portable contracts for info and the build/runtime reporting functions."""

import contextlib
import io
import json
import re
import warnings
from pathlib import Path

import numpy as np
import numpy.fft

import gen_surface_oracle as surface
from numpy_pin import require


def info_case(case):
    values = {
        'scalar': np.asarray(5, dtype='i4'),
        'row-major': np.arange(6, dtype='i8').reshape(2, 3),
        'fortran': np.asfortranarray(np.arange(6, dtype='f4').reshape(2, 3)),
        'swapped': np.arange(9, dtype='>i2')[::-2],
        'unaligned': np.ndarray((2,), dtype='i4', buffer=bytearray(9), offset=1),
        'structured-swapped-field': np.zeros(2, dtype=[('v', '>i4')]),
        'empty': np.arange(3, dtype='i8')[:0],
        'missing': 'numsharp_nonexistent',
        'named': 'fft',
        'poly-class': 'poly1d',
        'function': np.polyval,
        'self': None,
    }
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        result = np.info(values[case], maxwidth=40, output=output)
    assert result is None
    text = output.getvalue()
    if case == 'named':
        return str('*** Found in numpy.fft ***' in text and 'references found.' in text)
    if case == 'poly-class':
        return str('*** Found in numpy ***' in text and 'poly1d(' in text)
    if case in ('self', 'function'):
        return str(bool(text.strip()))
    return re.sub(r'data pointer: 0x[0-9a-f]+', 'data pointer: <address>', text)


def config_case(case):
    output = io.StringIO()
    mode = {'dicts': 'dicts', 'stdout': 'stdout', 'unknown': 'invalid', 'null': None}[case]
    with contextlib.redirect_stdout(output), warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        result = np.show_config(mode)
    sections = ['Compilers', 'Machine Information', 'Build Dependencies', 'SIMD Extensions']
    if mode == 'dicts':
        assert isinstance(result, dict) and not output.getvalue()
        return str(all(section in result for section in sections))
    assert result is None
    return str(all(section in output.getvalue() for section in sections))


def runtime_case(case):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        result = np.show_runtime()
    text = output.getvalue()
    return str({
        'result': result is None and bool(text.strip()),
        'version': np.__version__ in text,
        'platform': 'python' in text and 'uname' in text and 'machine=' in text,
        'simd': all(section in text for section in ('simd_extensions', 'found', 'not_found')),
    }[case])


def generate():
    for case in ('scalar', 'row-major', 'fortran', 'swapped', 'unaligned', 'structured-swapped-field',
                 'empty', 'missing', 'named', 'poly-class', 'function', 'self'):
        surface.emit('diagnostic_contracts', 'info', case, [], {'case': case}, 'text', lambda _: info_case(case))
    for case in ('dicts', 'stdout', 'unknown', 'null'):
        surface.emit('diagnostic_contracts', 'show_config', case, [], {'case': case}, 'text', lambda _: config_case(case))
    for case in ('result', 'version', 'platform', 'simd'):
        surface.emit('diagnostic_contracts', 'show_runtime', case, [], {'case': case}, 'text', lambda _: runtime_case(case))


if __name__ == '__main__':
    require(np, 'diagnostic contracts')
    generate()
    target = Path(surface.CORPUS) / 'diagnostic_contracts.jsonl'
    with target.open('w', encoding='utf-8', newline='\n') as stream:
        for case in surface.CASES:
            stream.write(json.dumps(case, separators=(',', ':')) + '\n')
    print(f'{len(surface.CASES)} cases written to {target}')
