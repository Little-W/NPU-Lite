"""Compile-time memory effects for static, indirect activation lookup tables."""
from copy import deepcopy
import hashlib
import json


def fields_digest(operation):
    return hashlib.sha256(json.dumps(operation.get('fields', {}), sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


def attach_static_activation_table(operation, *, table_address, table_bytes=256):
    """Bind the table pointer known by the parameter-image builder, not guessed by a scheduler."""
    if operation['engine'] != 'complex' or operation['opcode'] != 'ACT':
        raise ValueError('static lookup effects require Complex ACT')
    f = operation['fields']['complex']
    c = operation['fields']['common']
    if f.get('function') not in ('silu', 'silu_stream') or int(f.get('rows', 1)) != 1:
        raise ValueError('unsupported activation lookup contract')
    source, output, params = (deepcopy(c[k]) for k in ('src0', 'dst', 'quant_params'))
    if source.get('dtype') != 'int8' or output.get('dtype') != 'int8':
        raise ValueError('static lookup effects require matching INT8 operands')
    for item, size in ((source, int(f['length'])), (output, int(f['length'])), (params, 64)):
        if item.get('space') != 'l1' or not 0 <= int(item['addr']) < 2**21-size+1:
            raise ValueError('activation memory effect leaves L1')
        item['region_bytes'] = size
    if table_bytes != 256 or table_address < 0 or table_address+table_bytes > 2**21:
        raise ValueError('invalid static QLT1 table extent')
    operation['memory_effects'] = dict(schema='transformer_npu.memory_effects.v1',
        fields_sha256=fields_digest(operation),
        reads=[source, params, dict(space='l1', addr=table_address, dtype='int8', region_bytes=table_bytes)],
        writes=[output])


def declared_effects(operation):
    effects = operation.get('memory_effects')
    if not effects:
        return None
    if (effects.get('schema') != 'transformer_npu.memory_effects.v1'
            or effects.get('fields_sha256') != fields_digest(operation)):
        raise ValueError('stale or unsupported memory effect contract')
    regions = []
    for role in ('reads', 'writes'):
        items = []
        for ref in effects[role]:
            lo, size = int(ref['addr']), int(ref['region_bytes'])
            if ref['space'] != 'l1' or size < 1 or lo < 0 or lo+size > 2**21:
                raise ValueError('memory effect leaves L1')
            items.append(('l1', lo, lo+size))
        regions.append(tuple(items))
    return regions[0], regions[1], True
