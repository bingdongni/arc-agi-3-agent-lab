"""Bounded, typed data transfer between isolated Python calls.

Only exact inert builtin types are copied. No pickle, object constructors,
user-defined conversion methods, code, modules or live runtime handles run
during serialization. Aliasing is preserved for acyclic container graphs.
This module is also embedded into the isolated runner; keep it stdlib-only.
"""
import json as _rd_json
import math as _rd_math
import types as _rd_types

_RD_MAX_BYTES = 262_144
_RD_MAX_NODES = 16_384
_RD_MAX_NAMES = 64
_RD_MAX_DEPTH = 32


def encode_data_namespace(namespace, excluded=()):
    """Copy eligible top-level data; a rejected root leaves no partial graph."""
    nodes, memo, roots, rejected, heights = [], {}, {}, [], []
    excluded = set(excluded)
    budget = [64]

    def charge(amount):
        budget[0] += amount
        if budget[0] > _RD_MAX_BYTES:
            raise ValueError('256 KiB namespace limit')

    def encode(value, active, depth=0):
        if depth > _RD_MAX_DEPTH:
            raise ValueError('nesting limit')
        kind = type(value)
        charge(20)
        if value is None:
            return ['none']
        if kind is bool:
            return ['bool', value]
        if kind is int:
            if value.bit_length() > 4096:
                raise ValueError('integer size limit')
            text = str(value)
            charge(len(text))
            return ['int', text]
        if kind is float:
            if not _rd_math.isfinite(value):
                raise ValueError('nonfinite float')
            return ['float', value]
        if kind is str:
            if len(value) > 65_536:
                raise ValueError('string size limit')
            # Bound allocation before JSON serialization, including escapes.
            charge(6 * len(value))
            return ['str', value]
        if kind is bytes:
            if len(value) > 32_768:
                raise ValueError('bytes size limit')
            charge(2 * len(value))
            return ['bytes', value.hex()]
        if kind not in (list, tuple, dict, set, frozenset):
            raise ValueError('unsupported type; only inert builtin data is retained')
        identity = id(value)
        if identity in active:
            raise ValueError('cyclic container')
        if identity in memo:
            return ['ref', memo[identity]]
        if len(nodes) >= _RD_MAX_NODES or len(value) > _RD_MAX_NODES:
            raise ValueError('container size limit')
        index = len(nodes)
        memo[identity] = index
        nodes.append(None)
        heights.append(None)
        active = active | {identity}
        if kind is dict:
            content = [[encode(k, active, depth+1), encode(v, active, depth+1)]
                       for k, v in value.items()]
        else:
            content = [encode(v, active, depth+1) for v in value]
        children = (token for pair in content for token in pair) if kind is dict else iter(content)
        graph_height = 1 + max((heights[token[1]] if token[0] == 'ref' else 0
                                for token in children), default=0)
        if graph_height > _RD_MAX_DEPTH:
            raise ValueError('nesting limit, including shared subgraphs')
        heights[index] = graph_height
        nodes[index] = [kind.__name__, content]
        return ['ref', index]

    for name, value in namespace.items():
        if (type(name) is not str or not name.isidentifier() or name.startswith('_')
                or name in excluded):
            continue
        # Functions and imports have their own source-only retention path.
        if type(value) in (_rd_types.FunctionType, _rd_types.BuiltinFunctionType, _rd_types.ModuleType, type):
            continue
        old_nodes, old_memo, old_budget = len(nodes), dict(memo), budget[0]
        try:
            if len(roots) >= _RD_MAX_NAMES:
                raise ValueError('64-name limit')
            charge(6 * len(name) + 12)
            token = encode(value, set())
            proposal = {'version': 1, 'roots': {**roots, name: token}, 'nodes': nodes}
            if len(_rd_json.dumps(proposal, ensure_ascii=True, separators=(',', ':')).encode()) > _RD_MAX_BYTES:
                raise ValueError('256 KiB namespace limit')
            roots[name] = token
        except (ValueError, TypeError, OverflowError, RecursionError) as exc:
            del nodes[old_nodes:]
            del heights[old_nodes:]
            memo = old_memo
            budget[0] = old_budget
            rejected.append({'name': name, 'reason': str(exc)})
    return {'version': 1, 'roots': roots, 'nodes': nodes}, rejected


def decode_data_namespace(payload, excluded=()):
    """Validate the complete graph before exposing any restored root."""
    if (type(payload) is not dict or set(payload) != {'version', 'roots', 'nodes'}
            or payload['version'] != 1 or type(payload['version']) is not int
            or type(payload['roots']) is not dict or type(payload['nodes']) is not list
            or len(payload['roots']) > _RD_MAX_NAMES or len(payload['nodes']) > _RD_MAX_NODES):
        raise ValueError('invalid data namespace envelope')
    if len(_rd_json.dumps(payload, ensure_ascii=True, separators=(',', ':')).encode()) > _RD_MAX_BYTES:
        raise ValueError('data namespace exceeds byte limit')
    built, active = {}, set()
    excluded = set(excluded)
    heights, checking = {}, set()

    def height(token, depth=0):
        if depth > _RD_MAX_DEPTH or type(token) is not list or not token:
            raise ValueError('invalid data token depth')
        if token[0] != 'ref':
            return 0
        if len(token) != 2 or type(token[1]) is not int or not 0 <= token[1] < len(payload['nodes']):
            raise ValueError('invalid data reference')
        index = token[1]
        if index in checking:
            raise ValueError('cyclic data graph')
        if index in heights:
            return heights[index]
        node = payload['nodes'][index]
        if type(node) is not list or len(node) != 2 or type(node[1]) is not list:
            raise ValueError('invalid data node')
        kind, content = node
        if kind == 'dict':
            if any(type(pair) is not list or len(pair) != 2 for pair in content):
                raise ValueError('invalid dictionary pair')
            children = (token for pair in content for token in pair)
        elif kind in ('list','tuple','set','frozenset'):
            children = iter(content)
        else:
            raise ValueError('invalid data container tag')
        checking.add(index)
        result = 1 + max((height(child, depth+1) for child in children),default=0)
        checking.remove(index)
        if result > _RD_MAX_DEPTH:
            raise ValueError('nesting limit, including shared subgraphs')
        heights[index] = result
        return result

    for token in payload['roots'].values():
        height(token)

    def decode(token, depth=0):
        if depth > _RD_MAX_DEPTH or type(token) is not list or not token:
            raise ValueError('invalid data token')
        tag = token[0]
        if tag == 'none' and len(token) == 1:
            return None
        if len(token) != 2:
            raise ValueError('invalid data token arity')
        value = token[1]
        if tag == 'bool' and type(value) is bool:
            return value
        if tag == 'int' and type(value) is str and len(value) <= 1235:
            result = int(value)
            if result.bit_length() <= 4096:
                return result
        if tag == 'float' and type(value) in (float, int) and _rd_math.isfinite(value):
            return float(value)
        if tag == 'str' and type(value) is str and len(value) <= 65_536:
            return value
        if tag == 'bytes' and type(value) is str and len(value) <= 65_536:
            return bytes.fromhex(value)
        if tag != 'ref' or type(value) is not int or not 0 <= value < len(payload['nodes']):
            raise ValueError('invalid data tag or reference')
        if value in active:
            raise ValueError('cyclic data graph')
        if value in built:
            return built[value]
        node = payload['nodes'][value]
        if (type(node) is not list or len(node) != 2 or type(node[1]) is not list
                or len(node[1]) > _RD_MAX_NODES):
            raise ValueError('invalid data node')
        active.add(value)
        try:
            kind, content = node
            if kind == 'dict':
                result = {}
                for pair in content:
                    if type(pair) is not list or len(pair) != 2:
                        raise ValueError('invalid dictionary pair')
                    key, item = decode(pair[0], depth+1), decode(pair[1], depth+1)
                    if key in result:
                        raise ValueError('duplicate dictionary key')
                    result[key] = item
            elif kind in ('list', 'tuple', 'set', 'frozenset'):
                parts = [decode(item, depth+1) for item in content]
                result = {'list': list, 'tuple': tuple, 'set': set, 'frozenset': frozenset}[kind](parts)
            else:
                raise ValueError('invalid data container tag')
            built[value] = result
            return result
        finally:
            active.remove(value)

    result = {}
    for name, token in payload['roots'].items():
        if (type(name) is not str or not name.isidentifier() or name.startswith('_')
                or name in excluded):
            raise ValueError('reserved or invalid data name')
        result[name] = decode(token)
    # Reject disconnected material as well, rather than hiding malformed nodes.
    if len(built) != len(payload['nodes']):
        raise ValueError('unreachable data node')
    return result


def data_scope(frame, history):
    """A game session owns the journal; level/RESET boundaries invalidate it."""
    reset_step = 0
    for entry in history:
        action = str(getattr(entry, 'action', '') or '').upper()
        result = getattr(entry, 'result', {}) or {}
        if action == 'RESET' or str(result.get('action_name', '')).upper() == 'RESET':
            reset_step = int(entry.frame.step)
    return (int(frame.level), reset_step)
