"""MaskedRecords' inherited fill-value and real/imaginary compatibility methods."""

from pathlib import Path

import numpy as np
from numpy import ma
from numpy.ma import mrecords

import gen_surface_oracle as surface
from gen_masked_records import value_text


def run(method, layout, preset, value=None):
    owner = mrecords.fromarrays([ma.array([2, 4, 8], dtype='i4', mask=[True, False, False]),
                                 ma.array([3, 5, 9], dtype='i2', mask=[False, True, False])], names='x,y')
    if layout == 'reverse':
        owner = owner[::-1]
    elif layout == 'scalar':
        owner = owner[1]
    elif layout == 'empty':
        owner = owner[:0]
    if preset:
        owner.set_fill_value((30, 40))
        owner.harden_mask()
    if method == 'set_fill_value':
        owner.set_fill_value({'tuple': (90, 10), 'scalar': 5}.get(value))
        return repr(owner.get_fill_value().item())
    result = getattr(owner, method)()
    if method == 'get_fill_value':
        return repr(result.item())
    return ':'.join((type(result).__name__, value_text(result), repr(np.shares_memory(result, owner)),
                     repr(np.shares_memory(result.mask, owner.mask)), repr(result.hardmask), repr(result.fill_value.item())))


if __name__ == '__main__':
    for method in ('get_fill_value', 'get_real', 'get_imag', 'set_fill_value'):
        for layout, preset, value in [('vector', False, 'tuple'), ('vector', True, 'scalar'),
                                      ('reverse', True, None), ('scalar', True, 'tuple'), ('empty', False, None)]:
            api = f'ma.mrecords.MaskedRecords.{method}'
            fields = dict(api=api, layout=layout, value_methods=True)
            if preset:
                fields['preset'] = True
            if value is not None:
                fields['value'] = value
            surface.emit('masked-record-value-methods', 'mrecords', f'{method}-{layout}-{preset}', [], fields, 'text',
                         lambda _: run(method, layout, preset, value))
    surface.write_jsonl(Path(surface.CORPUS) / 'masked_record_value_methods.jsonl', surface.CASES)
