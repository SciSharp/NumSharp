"""NumPy masked-array container, conversion, field and interchange protocols."""

import json
from pathlib import Path
import warnings

import numpy as np

import gen_surface_oracle as surface


def flags(array):
    f = array.flags
    return repr([f.c_contiguous, f.f_contiguous, f.owndata, f.writeable, f.aligned, f.writebackifcopy])


def describe_array(a):
    return f"{a.dtype!s}:{list(a.shape)!r}:{a.tobytes().hex()}:{flags(a)}"


def run(member, p):
    if p.get('nested_mask'):
        data = np.zeros(3, dtype=[('r', [('a', 'i4'), ('b', 'i4')], (2,))])
        mask = np.zeros(3, dtype=[('r', [('a', '?')], (2,))])
        a = np.ma.array(data, hard_mask=True)
        a.__setmask__(mask)
        return a.mask.tobytes().hex()
    if p.get('asymmetric'):
        data_spec = [('a', 'i4'), ('b', 'i4')]
        mask_spec = [('a', '?')]
        data_field = ('r', data_spec) if p.get('reverse') else ('r', data_spec, (2,))
        mask_field = ('r', mask_spec, (2,)) if p.get('reverse') else ('r', mask_spec)
        a = np.ma.array(np.zeros(3, dtype=[data_field]))
        mask = np.zeros(3, dtype=[mask_field])
        mask['r']['a'][1] = True
        a.__setmask__(mask)
        return a.mask.tobytes().hex()
    if p.get('record'):
        shape = 4 if p.get('overlap') else 3
        data = np.zeros(shape, dtype='i4,i4')
        mask = np.array([(True, False), (False, True)] + [(False, False)] * (shape - 2), dtype='?,?')
        array = np.ma.array(data, mask=mask, hard_mask=True)
        if p.get('overlap'):
            array[1:].__setmask__(array.mask[:-1])
            return array.mask.tobytes().hex()
        if 'other_mask' in p:
            smaller = np.array([(True,), (False,), (True,)], dtype='?,')
            array.__setmask__(smaller[0] if p['other_mask'] == 'scalar' else smaller)
        else:
            array.__setmask__(mask[:2] if not p.get('higher_rank') else mask[None, :])
        return array.mask.tobytes().hex()
    data = np.array(p.get('data', [1, 2, 3]), dtype=p.get('dtype', 'i8'))
    if p.get('complex'):
        data = np.array([1 + 2j, 3 + 4j], dtype='c16')
    if p.get('scalar_record'):
        data = np.array((1, 2), dtype='i4,i4')
    if p.get('opaque'):
        data = np.array(b'12', dtype='V2') if 'opaque_length' not in p else np.zeros(p['opaque_length'], dtype='V2')
    if p.get('negative_zero_subarray'):
        data = np.array(([-0.0],), dtype=[('f0', 'f8', (1,))])
    if p.get('readonly'):
        data.setflags(write=False)
    options = {key: p[key] for key in ('mask', 'hard_mask') if key in p}
    a = np.ma.array(data, **options)
    if member == 'flags':
        live = a.flags
        if 'write' in p:
            live.writeable = p['write']
        if 'base_write' in p:
            data.setflags(write=p['base_write'], align=False)
        return flags(a) + ':' + flags(data) + ':' + str(live.num)
    if member == 'setflags':
        a.setflags(**p['options'])
        return flags(a) + ':' + flags(data)
    if member == '__setmask__':
        value = (np.ma.masked if p.get('masked') else np.ma.nomask if p.get('nomask')
                 else np.ma.array(p['value'], mask=p['value_mask']) if 'value_mask' in p else p['value'])
        a.__setmask__(value, copy=p.get('copy', False))
        return repr(a.mask.tolist()) + ':' + str(a.mask is np.ma.nomask)
    if member == '__contains__':
        key = (np.ma.masked if p.get('masked') else np.ma.array(p['value'], mask=p['key_mask'])
               if 'key_mask' in p else p['value'])
        return repr(bool(a.__contains__(key)))
    if member == '__iter__':
        return repr([x.tolist() for x in a.__iter__()])
    if member == '__array_priority__':
        return repr(a.__array_priority__)
    if member == '__dlpack__':
        if 'stream' in p:
            a.__dlpack__(stream=p['stream'])
        return describe_array(np.from_dlpack(a))
    if member in ('get_real', 'get_imag'):
        result = getattr(a, member)()
        return (describe_array(result.data) + ':' + repr(result.mask.tolist()) + ':' + str(result.hardmask)
                + ':' + str(np.shares_memory(result, a)))
    return repr(getattr(a, member)())


def case(member, label, **params):
    params['member'] = member
    surface.emit('masked_container', 'masked_container', label, [], params, 'text', lambda _: run(member, params))


def generate():
    case('__array_priority__', 'priority')
    for member in ('__bool__', '__int__', '__float__', '__complex__', '__index__', '__len__', '__iter__'):
        for label, data, mask in (('scalar', 3, False), ('masked', 3, True), ('one', [3], [True]),
                                  ('empty', [], []), ('vector', [1, 2], [True, False])):
            case(member, member + '-' + label, data=data, mask=mask)
    case('__int__', 'int-text', data='23', dtype='U2')
    case('__int__', 'int-large-text', data='18446744073709551617', dtype='U20')
    case('__int__', 'int-large-bytes', data='-18446744073709551617', dtype='S21')
    case('__float__', 'float-text', data='2.5', dtype='U3')
    case('__index__', 'index-float', data=3.1, dtype='f8')
    case('__complex__', 'complex-text', data='2.5', dtype='U3')
    for member in ('__bool__', '__int__', '__float__', '__complex__'):
        case(member, member + '-datetime-day', data=0, dtype='M8[D]')
        case(member, member + '-duration-ns', data=1, dtype='m8[ns]')
        case(member, member + '-nat', data=-(2**63), dtype='M8[D]')
    for item in (1, 2, 4):
        case('__contains__', f'contains-{item}', mask=[True, False, False], value=item)
    case('__contains__', 'contains-masked', mask=[True, False, False], masked=True)
    case('__contains__', 'contains-unmasked', masked=True)
    case('__contains__', 'contains-masked-scalar', data=3, mask=True, masked=True)
    case('__contains__', 'contains-masked-key', data=[1, 2], mask=[True, False], value=[99, 7], key_mask=[True, False])
    case('__contains__', 'contains-masked-record', scalar_record=True, masked=True)
    for member in ('__bool__', '__int__', '__float__', '__complex__'):
        case(member, member + '-record-scalar', scalar_record=True)
        case(member, member + '-opaque-scalar', opaque=True)
    case('__bool__', 'record-subarray-negative-zero', negative_zero_subarray=True)
    case('flags', 'flags')
    case('flags', 'flags-live', write=False)
    case('flags', 'flags-source-cleared', base_write=False)
    case('flags', 'flags-source-reenabled', readonly=True, base_write=True)
    case('setflags', 'setflags-write', options={'write': False})
    case('setflags', 'setflags-rollback', readonly=True, options={'align': False, 'write': True})
    case('setflags', 'setflags-align', options={'align': False})
    case('__setmask__', 'setmask-soft', mask=[True, False, False], value=[False, True])
    case('__setmask__', 'setmask-hard', mask=[True, False, False], hard_mask=True, value=[False, True, False])
    case('__setmask__', 'setmask-masked', masked=True)
    case('__setmask__', 'setmask-nomask', nomask=True)
    case('__setmask__', 'setmask-clear', mask=[True, False, False], nomask=True)
    case('__setmask__', 'setmask-none', value=None)
    case('__setmask__', 'setmask-hard-none', hard_mask=True, value=None)
    case('__setmask__', 'setmask-hard-float', hard_mask=True, value=1.5)
    case('__setmask__', 'setmask-hard-int', hard_mask=True, value=0)
    case('__setmask__', 'setmask-masked-value', value=[True, True, False], value_mask=[False, True, False])
    case('__setmask__', 'setmask-packed-invalid-shape', record=True)
    case('__setmask__', 'setmask-packed-output-shape', record=True, higher_rank=True)
    case('__setmask__', 'setmask-packed-overlap', record=True, overlap=True)
    case('__setmask__', 'setmask-packed-other-scalar', record=True, other_mask='scalar')
    case('__setmask__', 'setmask-packed-other-vector', record=True, other_mask='vector')
    case('__setmask__', 'setmask-nested-subarray-mismatch', nested_mask=True)
    case('__setmask__', 'setmask-mask-record-to-subarray', asymmetric=True)
    case('__setmask__', 'setmask-mask-subarray-to-record', asymmetric=True, reverse=True)
    case('__contains__', 'contains-opaque-scalar-masked', opaque=True, masked=True)
    case('__contains__', 'contains-opaque-vector-masked', opaque=True, masked=True, opaque_length=3)
    case('__contains__', 'contains-opaque-empty-masked', opaque=True, masked=True, opaque_length=0)
    case('__dlpack_device__', 'dlpack-device')
    case('__dlpack__', 'dlpack-masked', mask=[True, False, False])
    case('__dlpack__', 'dlpack-stream', stream=1)
    case('__dlpack__', 'dlpack-refusal', data=['a'], dtype='U1')
    for member in ('get_real', 'get_imag'):
        case(member, member + '-complex', complex=True, mask=[True, False], hard_mask=True)
        case(member, member + '-real', mask=[True, False, False])


if __name__ == '__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        generate()
    path = Path(surface.CORPUS) / 'masked_container.jsonl'
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        for entry in surface.CASES:
            stream.write(json.dumps(entry, separators=(',', ':')) + '\n')
    print(f'{len(surface.CASES)} cases written to {path}')
