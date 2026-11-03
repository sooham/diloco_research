"""Exact application framing. No sockets or physical network measurements."""
from hashlib import sha256
import json
import math
import struct
from .manifest import SCHEMA, canonical


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def tensor_bytes(values):
    return struct.pack('<' + 'f' * len(values), *values)


def tensor_hash(values):
    return sha256(tensor_bytes(values)).hexdigest()


def encode(header, payload=b''):
    header = dict(header, payload_length=len(payload), payload_hash=sha256(payload).hexdigest())
    text = canonical(header)
    return struct.pack('>Q', len(text)) + text + payload


def decode(raw):
    if not isinstance(raw, bytes) or len(raw) < 8:
        raise ValueError('short frame')
    length, = struct.unpack('>Q', raw[:8])
    if length > len(raw) - 8:
        raise ValueError('truncated header')
    header = json.loads(raw[8:8 + length])
    if not isinstance(header, dict) or set(header) != set(SCHEMA['header']) or canonical(header) != raw[8:8 + length]:
        raise ValueError('noncanonical header or wrong fields')
    payload = raw[8 + length:]
    if type(header['payload_length']) is not int or header['payload_length'] != len(payload) or header['payload_hash'] != sha256(payload).hexdigest():
        raise ValueError('payload length/hash mismatch')
    for key in ('round', 'chunk_id', 'holder_count'):
        if type(header[key]) is not int:
            raise ValueError('invalid integer field')
    if not isinstance(header['shape'], list) or any(type(d) is not int or d <= 0 for d in header['shape']):
        raise ValueError('invalid shape')
    if not isinstance(header['metadata'], dict):
        raise ValueError('invalid metadata')
    if header['phase'] in SCHEMA['controls']:
        if set(header['metadata']) != set(SCHEMA['controls'][header['phase']]) or payload or header['dtype'] != 'none' or header['shape'] != [] or header['component_id'] != '' or header['chunk_id'] != -1 or header['holder_count'] != 0:
            raise ValueError('invalid control')
    elif header['phase'] in ('DELTA', 'MEAN', 'SNAPSHOT'):
        if header['metadata'] or header['dtype'] != 'float32' or len(payload) % 4 or not payload:
            raise ValueError('invalid tensor envelope')
        if not all(math.isfinite(x) for x in values(payload)):
            raise ValueError('nonfinite payload')
    else:
        raise ValueError('unknown phase')
    return header, payload


def values(payload):
    return struct.unpack('<' + 'f' * (len(payload) // 4), payload)
