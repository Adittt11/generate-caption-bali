"""Small decoding options; cleanup removes dangling connectors, never adds facts."""
import hashlib
import json
from pathlib import Path

LEGACY_OPTIONS = {'no_repeat_ngram_size': 3, 'trim_incomplete_ending': False}
CONNECTORS = {'dan', 'atau', 'serta', 'di', 'ke', 'dari', 'dengan', 'yang'}


def trim_incomplete_ending(caption):
    words = caption.split()
    while words:
        ending = words[-1].casefold().strip('.,!?;:')
        after_near = len(words) > 1 and [w.casefold() for w in words[-2:]] == ['di', 'dekat']
        if ending not in CONNECTORS and not after_near:
            break
        words.pop()
    return ' '.join(words)


def load_options(checkpoint):
    path = Path(checkpoint).with_name('decoding_config.json')
    if not path.is_file():
        return dict(LEGACY_OPTIONS)
    saved = json.loads(path.read_text(encoding='utf-8'))
    digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    if saved.get('model_sha256') != digest:
        raise ValueError('decoding_config.json berasal dari checkpoint berbeda; kalibrasi ulang atau pindahkan sidecar lama.')
    return {**LEGACY_OPTIONS, **saved['options']}
