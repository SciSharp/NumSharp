"""NumPy's MaskedRecords constructors, field reads, writes and views."""

from io import StringIO
from pathlib import Path
import warnings

import numpy as np
from numpy.ma import mrecords

import gen_surface_oracle as surface
from gen_masked_records import value_text, array_text


def describe(a):
    return type(a).__name__ + ':' + value_text(a)


def make(p):
    if p.get('padding'):
        dtype = np.dtype({'names': ['x', 'y'], 'formats': ['i2', 'i4'], 'offsets': [0, 4], 'itemsize': 12})
        if p.get('padded_subarray'):
            dtype = np.dtype([('s', dtype, (2,))])
        return mrecords.MaskedRecords((2,), dtype=dtype, buf=bytearray([90] * (2 * dtype.itemsize)))
    if p.get('index_alias'):
        return mrecords.fromarrays([np.ma.array([1, 0, 2], dtype='i4', mask=[False, True, True]),
                                   np.ma.array([11, 22, 33], dtype='i4', mask=[True, False, True])], names='x,y')
    if p.get('columns'):
        values = np.arange(12, dtype='i2').reshape(3, 4)
        if p.get('sequence_refusal'):
            return mrecords.fromarrays([values, values + 20], names='x,y')
        result = mrecords.MaskedRecords((3, 4), dtype=[('x', 'i2'), ('y', 'i2')], buf=bytearray(48))
        result['x'] = values
        result['y'] = values + 20
        return result
    return mrecords.fromarrays([np.ma.array([1, 2], dtype='i2', mask=[True, False]),
                               np.ma.array([3, 4], dtype='i4' if p.get('packed') else 'i2', mask=[False, True])],
                               names='x,y', fill_value=p.get('fill'))


def run(api, p):
    name = api.rsplit('.', 1)[-1]
    if name == 'MaskedRecords':
        dtype = np.dtype('i2,i2')
        result = mrecords.MaskedRecords((2,), dtype=dtype, buf=bytes(8), mask=p.get('mask', np.ma.nomask),
                                        hard_mask=True, fill_value=12, copy=p.get('copy', False))
        return describe(result) + ':' + repr(result.hardmask) + ':' + repr(result.fill_value.item())
    if name == 'fromtextfile':
        return describe(mrecords.fromtextfile(StringIO(p['text']), delimiter=p.get('delimiter'),
                                             missingchar=p.get('missing', ''), vartypes=p.get('types')))
    if name == 'fromrecords':
        data = np.array([(1, 2), (3, 4)], dtype='i2,i2')
        return describe(mrecords.fromrecords(data, mask=p['mask']))
    a = make(p)
    if name == 'fromarrays':
        return describe(a)
    if name == 'addfield':
        extra = np.ma.array([12, 14], dtype='i2', mask=[False, True])
        return describe(mrecords.addfield(a, extra, p.get('field')))
    if name == '__getitem__':
        key = (slice(None), [3, 0]) if p.get('columns') else slice(1) if p.get('slice') else np.array(p['key']) if p.get('advanced') else p['key']
        result = a.__getitem__(key)
        return describe(result) + ':' + str(np.shares_memory(result, a)) + ':' + str(list(result.strides))
    if name == '__setitem__':
        if p.get('hard'):
            a.harden_mask()
        key = a['x'].data if p.get('index_alias') else np.array(p['key']) if p.get('advanced') else p['key']
        value = np.ma.masked if p.get('masked') else a[:2] if p.get('overlap') else p['value']
        if p.get('masked_values'):
            value = np.ma.array(value, mask=[True, False])
        a.__setitem__(key, value)
        return describe(a)
    if name == '__len__':
        return str(a.__len__())
    if name in ('harden_mask', 'soften_mask'):
        if name == 'soften_mask':
            a.harden_mask()
        getattr(a, name)()
        return str(a.hardmask)
    if name in ('copy', 'view'):
        result = getattr(a, name)()
        return describe(result) + ':' + str(np.shares_memory(a, result)) + ':' + str(np.shares_memory(a.mask, result.mask))
    if name == 'tolist':
        return repr(a.tolist())
    return getattr(a, name)()


def case(api, label, **p):
    p['api'] = 'ma.mrecords.' + api
    surface.emit('mrecords', 'mrecords', label, [], p, 'text', lambda _: run(api, p))


if __name__ == '__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        case('fromarrays', 'columns')
        case('fromarrays', 'multi-column-mask-sequence-refusal', columns=True, sequence_refusal=True)
        case('fromrecords', 'rows', mask=[[True, False], [False, True]])
        case('addfield', 'append', field='z')
        case('addfield', 'reserved-name', field='dtype')
        case('fromtextfile', 'infer-text', text='id weight label\n1 2.5 apple\n2 4.0 pear\n')
        case('fromtextfile', 'missing-token', text='id,weight\n1,2.5\n2,0\n', delimiter=',', missing='0', types=['i8', 'f8'])
        for name in ('__len__', '__repr__', '__str__', 'copy', 'harden_mask', 'soften_mask', 'tolist', 'view'):
            case('MaskedRecords.' + name, name)
        case('MaskedRecords.__getitem__', 'field', key='x')
        case('MaskedRecords.__getitem__', 'row', key=0)
        case('MaskedRecords.__getitem__', 'slice', slice=True)
        case('MaskedRecords.__getitem__', 'fancy', key=[1, 0, 1], advanced=True)
        case('MaskedRecords.__getitem__', 'boolean', key=[True, False], advanced=True)
        case('MaskedRecords.__getitem__', 'advanced-columns-fortran', columns=True)
        case('MaskedRecords.__setitem__', 'assign-field', key='x', value=8)
        case('MaskedRecords.__setitem__', 'assign-packed-field', key='y', value=8, packed=True)
        case('MaskedRecords.__setitem__', 'assign-row', key=0, value=8)
        case('MaskedRecords.__setitem__', 'assign-fancy', key=[0, 1], advanced=True, value=8)
        case('MaskedRecords.__setitem__', 'assign-boolean', key=[True, False], advanced=True, value=8)
        case('MaskedRecords.__setitem__', 'assign-masked-fancy', key=[0, 1], advanced=True, masked=True)
        case('MaskedRecords.__setitem__', 'assign-fancy-masked-values', key=[0, 1], advanced=True,
             value=[8, 9], masked_values=True)
        case('MaskedRecords.__setitem__', 'assign-overlapping-reverse', key=[1, 0], advanced=True, overlap=True)
        case('MaskedRecords.__setitem__', 'assign-with-aliased-index', value=2, index_alias=True)
        case('MaskedRecords.__setitem__', 'assign-padded-record', key=[0], advanced=True, value=9, padding=True)
        case('MaskedRecords.__setitem__', 'assign-padded-scalar', key=0, value=9, padding=True)
        case('MaskedRecords.__setitem__', 'assign-padded-subarray', key=[0], advanced=True,
             value=9, padding=True, padded_subarray=True)
        case('MaskedRecords.__setitem__', 'assign-hard-row', key=0, value=8, hard=True)
        case('MaskedRecords.__setitem__', 'assign-masked-field', key='x', masked=True)
        case('MaskedRecords.__repr__', 'repr-packed', packed=True)
        case('MaskedRecords.__repr__', 'repr-scalar-fill', fill=19)
        case('MaskedRecords.__repr__', 'repr-per-column-fill', fill=[90, 80])
        case('MaskedRecords.__str__', 'str-packed', packed=True)
        case('MaskedRecords', 'constructor-options')
        case('MaskedRecords', 'constructor-copy-refusal', mask=[True, False])
        case('MaskedRecords', 'constructor-copy-mask', mask=[True, False], copy=True)
    surface.write_jsonl(Path(surface.CORPUS) / 'mrecords.jsonl', surface.CASES)
