"""Pinned SentencePiece artifacts and document encoding, used only in preparation.

Training reads packed integer IDs; it never loads a tokenizer or contacts a Hub.
Byte tokenization remains the default when a dataset has no tokenizer section.
"""
from pathlib import Path
import re
import shutil
import urllib.request

from .utils import file_hash


def tokenizer_config(options):
    cfg = dict(options)
    if set(cfg) != {'type', 'url', 'sha256', 'vocab_size', 'add_eos'}:
        raise ValueError('tokenizer requires type, url, sha256, vocab_size, add_eos')
    if cfg['type'] != 'sentencepiece' or not isinstance(cfg['url'], str) or not cfg['url'].startswith('https://'):
        raise ValueError('tokenizer must be a SentencePiece artifact at an HTTPS URL')
    if not isinstance(cfg['sha256'], str) or not re.fullmatch('[0-9a-f]{64}', cfg['sha256']):
        raise ValueError('tokenizer requires a pinned SHA256')
    if type(cfg['vocab_size']) is not int or not 2 <= cfg['vocab_size'] <= 2**32:
        raise ValueError('invalid tokenizer vocabulary size')
    if type(cfg['add_eos']) is not bool:
        raise ValueError('add_eos must be boolean')
    return cfg


def load_tokenizer(cfg, directory):
    import sentencepiece as spm
    path = Path(directory) / 'tokenizer.model'
    partial = path.with_suffix('.partial')
    with urllib.request.urlopen(cfg['url'], timeout=60) as response, partial.open('wb') as output:
        shutil.copyfileobj(response, output, 1024 * 1024)
    if file_hash(partial) != cfg['sha256']:
        raise ValueError('tokenizer artifact hash mismatch')
    tokenizer = spm.SentencePieceProcessor(model_file=str(partial))
    if tokenizer.get_piece_size() != cfg['vocab_size']:
        raise ValueError('tokenizer vocabulary differs from configuration')
    if cfg['add_eos'] and tokenizer.eos_id() < 0:
        raise ValueError('requested EOS is absent from tokenizer')
    partial.replace(path)
    return tokenizer


def storage_dtype(dataset):
    tokenizer = dataset.get('tokenizer')
    return ('<u2' if tokenizer['vocab_size'] <= 65536 else '<u4') if tokenizer else '|u1'
