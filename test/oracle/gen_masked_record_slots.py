"""MaskedRecords numeric slots and inherited protocols, and MaskedArray container slots."""

from pathlib import Path
import operator

import numpy as np
from numpy import ma
from numpy.ma import mrecords

import gen_surface_oracle as surface
from gen_masked_records import array_text, value_text


BINARY = 'add and ge gt le lt mod mul or radd rand rmod rmul ror rsub rtruediv rxor sub truediv xor'.split()
ORDERING = ('lt', 'le', 'gt', 'ge')
EXPRESSIONS = {'and': operator.and_, 'or': operator.or_, **{
    name: getattr(operator, name) for name in 'add sub mul truediv mod xor lt le gt ge'.split()}}


def records(layout='vector', names='x,y'):
    a = mrecords.fromarrays([np.array([2, 4, 8], dtype='i4'),
                            ma.array([3, 5, 9], dtype='i2', mask=[True, False, False])], names=names)
    return {'reverse': lambda: a[::-1], 'empty': lambda: a[:0], 'scalar': lambda: a[1],
            'single': lambda: a[1:2], 'comparison': lambda: a.__eq__(other_operand('plain'))}.get(layout, lambda: a)()


def describe(value):
    if isinstance(value, tuple):
        return '|'.join(map(describe, value))
    return type(value).__name__ + ':' + value_text(value)


def other_operand(name):
    if name == 'record':
        return records()
    if name == 'different-mask':
        return records(names='p,q')
    if name == 'row':
        return records()[1]
    if name == 'plain':
        return np.array([(1, 3), (4, 5), (8, 9)], dtype=[('x', 'i4'), ('y', 'i2')])
    if name == 'text':
        return np.array(['a'], dtype='T')
    if name == 'scalar16':
        return np.int16(3)
    if name == 'integer':
        return 3
    if name == 'masked-integer':
        return ma.array([2, 2, 2], mask=[True, False, False])
    if name == 'object':
        return object()
    return None


def run(api, params):
    member = api.rsplit('.', 1)[1]
    layout = params['layout']
    if '.MaskedArray.' in api:
        a = ma.array([2, 4, 8], dtype='i4', mask=[True, False, False])
        if member == '__getitem__':
            if layout == 'reverse':
                return describe(a.__getitem__(slice(None, None, -1)))
            return 'masked singleton' if a.__getitem__(0) is ma.masked else 'unmasked'
        if member == '__setitem__':
            if layout == 'hard':
                a.harden_mask()
            a.__setitem__(slice(0, 2), 10)
            return describe(a)
        return getattr(a, member)()

    a = records(layout)
    if 'inherited_mask' in params:
        inherited = [True, False, True] if params['inherited_mask'] == 'bool' else ma.nomask
        a.__array_finalize__(ma.array([0, 0, 0], mask=inherited))
    if params.get('metadata'):
        a.fill_value = (30, 40)
        a.harden_mask()
    other = other_operand(params.get('other'))
    if params.get('expression'):
        name = member.strip('_')
        if name in ('neg', 'invert'):
            return describe(getattr(operator, name)(a))
        reflected = name.startswith('r')
        function = EXPRESSIONS[name[1:] if reflected else name]
        return describe(function(other, a) if reflected else function(a, other))
    slot = getattr(a, member)
    if member in ('__array_priority__', '__dlpack_device__'):
        return repr(slot if member == '__array_priority__' else slot())
    if member == '__array__':
        result = slot(copy=False)
        return type(result).__name__ + ':' + array_text(result) + ':' + repr(np.shares_memory(a, result))
    if member == '__array_wrap__':
        result = slot(a)
        return describe(result) + ':' + repr(result is a)
    if member in ('__copy__', '__deepcopy__'):
        memo = {}
        result = slot(memo) if member == '__deepcopy__' else slot()
        return ':'.join((describe(result), repr(result.fill_value.item()), repr(result.hardmask),
                         repr(np.shares_memory(a, result)), repr(np.shares_memory(a.mask, result.mask)),
                         repr(memo.get(id(a)) is result)))
    if member == '__iter__':
        return '|'.join(describe(row) + ':' + repr(np.shares_memory(a, row)) for row in slot())
    if member == '__setmask__':
        slot(params['mask'])
        return describe(a)
    if member == '__format__':
        return slot(params['format'])
    noarg = ('__abs__', '__bool__', '__complex__', '__dlpack__', '__float__', '__index__', '__int__',
             '__invert__', '__neg__', '__pos__')
    result = slot() if member in noarg else slot(other)
    return repr(result) if result is NotImplemented or isinstance(result, (bool, int, float)) else describe(result)


def main():
    def case(member, variant, *, masked_array=False, layout='vector', **params):
        owner = 'ma.MaskedArray' if masked_array else 'ma.mrecords.MaskedRecords'
        api = f'{owner}.__{member}__'
        options = dict(api=api, record_slots=True, layout=layout, **params)
        surface.emit('masked-record-slots', 'mrecords', f'{member}-{variant}', [], options, 'text',
                     lambda _: run(api, options))

    for name in BINARY:
        for operand in ('record', 'plain', 'scalar16', 'integer', 'none', 'object', 'text'):
            case(name, operand, other=operand)
        case(name, 'reverse-mismatched', other='different-mask', layout='reverse')
        case(name, 'empty', other='record', layout='empty')
        case(name, 'numeric-comparison-result', other='integer', layout='comparison')
        if name in ('add', 'sub', 'rsub', 'mul', 'rmul', 'mod', 'rmod', 'and', 'rand', 'or', 'ror', 'xor', 'rxor',
                    'truediv', 'rtruediv', 'radd', *ORDERING):
            case(name, 'expression', other='integer', expression=True)
            case(name, 'plain-expression', other='plain', expression=True)
    for name in ('neg', 'invert'):
        for layout in ('vector', 'reverse', 'scalar', 'empty'):
            case(name, layout, layout=layout)
        case(name, 'expression', expression=True)
        case(name, 'numeric-comparison-result', layout='comparison', expression=True)

    for name in ('abs', 'pos', 'bool', 'complex', 'float', 'index', 'int', 'dlpack', 'dlpack_device', 'array_priority'):
        case(name, 'vector')
    for layout in ('empty', 'single', 'scalar'):
        case('bool', layout, layout=layout)
    for layout in ('vector', 'reverse', 'scalar'):
        for name in ('array', 'array_wrap', 'copy', 'deepcopy'):
            case(name, layout, layout=layout, metadata=True)
    for layout in ('vector', 'reverse', 'scalar', 'empty'):
        case('iter', layout, layout=layout)
    for name in ('divmod', 'rdivmod', 'floordiv', 'rfloordiv', 'pow', 'rpow', 'matmul', 'rmatmul', 'lshift', 'rlshift',
                 'rshift', 'rrshift', 'iadd', 'iand', 'ifloordiv', 'ilshift', 'imatmul', 'imod', 'imul', 'ior', 'ipow',
                 'irshift', 'isub', 'itruediv', 'ixor', 'eq', 'ne', 'contains'):
        case(name, 'record', other='record')
        case(name, 'mismatched', other='different-mask')
    case('contains', 'row', other='row', layout='reverse')
    case('contains', 'empty', other='row', layout='empty')
    case('format', 'default', format='', layout='reverse')
    case('format', 'unsupported', format='s')
    case('setmask', 'clear', mask=False)
    case('setmask', 'fill', mask=True)
    for mask in ('none', 'bool'):
        for name in ('lt', 'eq', 'ne'):
            for operand in ('plain', 'record', 'none', 'integer'):
                case(name, 'inherited-' + mask, inherited_mask=mask, other=operand)
        for name in ('iadd', 'isub', 'imul'):
            case(name, 'inherited-' + mask, inherited_mask=mask, other='integer')
        case('ipow', 'inherited-' + mask, inherited_mask=mask, other='record')
    for name in ('abs', 'pos', 'neg', 'lshift', 'rlshift', 'rshift', 'rrshift', 'divmod', 'rdivmod', 'rpow', 'eq', 'ne'):
        case(name, 'numeric-comparison-result', layout='comparison', other='integer')
    for name in ('rlshift', 'rrshift', 'rdivmod'):
        case(name, 'numeric-with-masked-operand', layout='comparison', other='masked-integer')
    for name in ('add', 'radd', 'rpow'):
        case(name, 'numeric-with-none', layout='comparison', other='none')
    for member, layout in [('getitem', 'reverse'), ('getitem', 'scalar'), ('setitem', 'vector'), ('setitem', 'hard'),
                           ('str', 'vector'), ('repr', 'vector')]:
        case(member, layout, masked_array=True, layout=layout)
    surface.write_jsonl(Path(surface.CORPUS) / 'masked_record_slots.jsonl', surface.CASES)


if __name__ == '__main__':
    main()
