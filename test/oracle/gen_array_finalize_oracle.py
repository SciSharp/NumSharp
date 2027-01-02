"""Direct use of ndarray and subclass __array_finalize__ with pinned NumPy."""

import json
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.ma import mrecords

import gen_surface_oracle as surface
from numpy_pin import require


def array_state(array):
    return (f"{array.dtype.str}:{list(array.shape)}:{list(array.strides)}:"
            f"{array.tobytes().hex()}:{int(array.flags.writeable)}")


def mask_state(array, template):
    mask = np.ma.getmask(array)
    mask_text = "-" if mask is np.ma.nomask else array_state(mask)
    fill = array._fill_value
    fill_text = "-" if fill is None else f"{fill.dtype.str}:{fill.tobytes().hex()}"
    return (f"{array_state(array.data)}:{mask_text}:{fill_text}:"
            f"{int(array.hardmask)}:{int(array._sharedmask)}:"
            f"{int(mask is not np.ma.nomask and np.shares_memory(mask, np.ma.getmask(template)))}")


def basic(owner, scenario):
    array = np.arange(6, dtype='i2')
    if owner == 'ndarray':
        receiver = array[::-2]
        receiver.setflags(write=False)
        template = {'none': None, 'scalar': 42, 'sibling': np.ma.array(array)}[scenario]
    elif owner == 'matrix':
        shapes = {'scalar': (), 'row': (6,), 'unit-axes': (1, 2, 3), 'empty': (0, 2, 1),
                  'too-many-axes': (2, 2, 2), 'strided-row': (3,)}

        class PendingMatrix(np.matrix):
            def __array_finalize__(self, obj):
                self._getitem = False

        shape = shapes[scenario]
        values = (array[::-2] if scenario == 'strided-row' else
                  np.arange(np.prod(shape, dtype=int), dtype='i2').reshape(shape))
        receiver = values.view(PendingMatrix)
        assert np.matrix.__array_finalize__(receiver, array) is None
        return array_state(receiver)
    elif owner == 'char.chararray':
        receiver = (np.array(['ab', 'cd'], dtype='U2').view(np.char.chararray) if scenario == 'U2' else
                    np.array([b'ab', b'cd'], dtype='S2').view(np.char.chararray).view(scenario))
        template = array
    else:
        descriptor = [('x', 'i2'), ('y', 'i2')] if scenario == 'fields' else scenario
        receiver = np.zeros(2, dtype=descriptor).view(np.recarray)
        if scenario == 'fields':
            np.ndarray._set_dtype(receiver, np.dtype(descriptor))
        template = None
    assert receiver.__array_finalize__(template) is None
    if owner == 'recarray':
        return f"{array_state(receiver)}:{int(receiver.dtype.type is np.record)}"
    return array_state(receiver)


def mapped(scenario):
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'mapped.bin'
        path.write_bytes(b'\0\0' + np.arange(6, dtype='i2').tobytes())
        origin = np.memmap(path, dtype='i2', mode='r+', offset=2, shape=(6,))
        second = None
        receiver = origin
        try:
            if scenario == 'shared':
                receiver = origin[::-2]
                template = origin
            elif scenario == 'restore':
                receiver = origin[1:]
                receiver.__array_finalize__(None)
                template = origin
            elif scenario == 'empty':
                second = np.memmap(path, dtype='i2', mode='r+', offset=2, shape=(0,))
                receiver = second
                template = origin
            elif scenario == 'independent-mapping':
                second = np.memmap(path, dtype='i2', mode='r+', offset=2, shape=(6,))
                template = second
            else:
                template = None if scenario == 'none' else np.zeros(6, dtype='i2')
            assert receiver.__array_finalize__(template) is None
            filename = '-' if receiver.filename is None else Path(receiver.filename).name
            mode = receiver.mode or '-'
            offset = '-' if receiver.offset is None else receiver.offset
            return f"{array_state(receiver)}:{filename}:{mode}:{offset}:{int(receiver.base is not None)}"
        finally:
            if second is not None:
                second.base.close()
            # Finalize can clear the root's metadata while its base still owns the mapping.
            origin.base.close()


def masked(scenario):
    data = np.arange(6, dtype='i2')
    source = np.ma.array(data, mask=[0, 1, 0, 1, 0, 1], fill_value=-8, hard_mask=True)
    fields = [('x', 'i2'), ('y', 'i2')]
    target = data.copy()
    if scenario == 'plain':
        source = data
    elif scenario == 'none':
        source = None
    elif scenario == 'same-address':
        target = data.reshape(2, 3)
    elif scenario == 'reverse':
        source = np.ma.array(data[::-1], mask=[1, 0, 1, 0, 0, 1], fill_value=-8, hard_mask=True)
        target = data[::-1].view()
    elif scenario == 'offset':
        target = data[1:]
    elif scenario == 'same-length-offset':
        source = np.ma.array(data[:4], mask=[0, 1, 0, 1], fill_value=-8, hard_mask=True)
        target = data[2:]
    elif scenario == 'f-copy':
        source = np.ma.array(data.reshape(2, 3), mask=[[0, 1, 0], [1, 0, 1]])
        target = data.reshape(2, 3).copy('F')
    elif scenario == 'dtype-change':
        target = data.astype('f4')
    elif scenario == 'plain-record-source':
        source = np.zeros(6, dtype=fields)
        target = source.copy()
    elif scenario == 'plain-record-target':
        source = data
        target = np.zeros(6, dtype=fields)
    elif scenario == 'bool-to-record-mask':
        target = np.zeros(6, dtype=fields)
    elif scenario in ('one-field-to-bool-mask', 'many-fields-to-bool-mask'):
        descriptor = fields[:1] if scenario == 'one-field-to-bool-mask' else fields
        source = np.ma.array(np.zeros(6, dtype=descriptor), mask=True)
        _ = source.fill_value
    elif scenario in ('packed-subarray-fill', 'empty-subarray-fill'):
        payload = [11, 12] if scenario == 'packed-subarray-fill' else []
        source = np.ma.array(np.zeros(6, dtype=[('x', '>i2', (len(payload),))]), fill_value=(payload,))
        target = data.astype('i4')
    receiver = np.ma.array(target, mask=True, fill_value=42, hard_mask=True)
    assert receiver.__array_finalize__(source) is None
    return mask_state(receiver, source)


def masked_records(scenario):
    receiver = mrecords.fromarrays([[1, 2], [3, 4]], names='x,y')
    source = mrecords.fromarrays([[5], [6]] if scenario == 'short' else [[5, 6], [7, 8]], names='x,y')
    source.x[0] = np.ma.masked
    if scenario == 'plain':
        source = np.zeros(2, dtype=[('x', 'i8'), ('y', 'i8')])
    elif scenario == 'none':
        source = None
    elif scenario == 'bool-mask':
        source = np.ma.array([5, 6], mask=[1, 0], fill_value=-9, hard_mask=True)
    elif scenario == 'nomask':
        source = np.ma.array(np.array([5, 6]))
    assert receiver.__array_finalize__(source) is None
    return mask_state(receiver, source)


def generate():
    cases = {
        'ndarray': ('none', 'scalar', 'sibling'),
        'matrix': ('scalar', 'row', 'unit-axes', 'empty', 'too-many-axes', 'strided-row'),
        'char.chararray': ('U2', 'S2', 'V2', 'i1', 'u1', 'i2'),
        'recarray': ('fields', 'V4', 'i2'),
        'memmap': ('shared', 'none', 'unrelated', 'empty', 'restore', 'independent-mapping'),
        'ma.MaskedArray': ('plain', 'none', 'same-address', 'reverse', 'copy', 'offset', 'same-length-offset', 'f-copy',
                           'dtype-change', 'plain-record-source', 'plain-record-target', 'bool-to-record-mask',
                           'one-field-to-bool-mask', 'many-fields-to-bool-mask', 'packed-subarray-fill', 'empty-subarray-fill'),
        'ma.mrecords.MaskedRecords': ('plain', 'none', 'matching', 'short', 'bool-mask', 'nomask'),
    }
    handlers = {'memmap': mapped, 'ma.MaskedArray': masked, 'ma.mrecords.MaskedRecords': masked_records}
    for owner, scenarios in cases.items():
        for scenario in scenarios:
            parameters = {'api': f'{owner}.__array_finalize__', 'member': '__array_finalize__',
                          'owner': owner, 'scenario': scenario}
            handler = handlers.get(owner)
            surface.emit('array_finalize', 'array_protocol', f'{owner}-{scenario}', [], parameters, 'text',
                         lambda _: basic(owner, scenario) if handler is None else handler(scenario))


if __name__ == '__main__':
    require(np, 'array finalize protocols')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', PendingDeprecationWarning)
        warnings.simplefilter('ignore', DeprecationWarning)
        generate()
    path = Path(surface.CORPUS) / 'array_finalize.jsonl'
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        for case in surface.CASES:
            stream.write(json.dumps(case, separators=(',', ':')) + '\n')
    print(f'{len(surface.CASES)} cases written to {path}')
