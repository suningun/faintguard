"""Project-relative prepared inputs, provenance checks and result writing."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
OUTPUTS = ROOT / 'outputs'


def read_csv(path):
    path = Path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError('Cannot infer CSV schema from empty rows')
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


def configuration():
    return json.loads((DATA / 'config.json').read_text())


def load_split(split):
    if split not in {'train', 'val', 'test'}:
        raise ValueError('Expected train, val or test')
    folder = DATA / split
    with np.load(folder / 'features.npz') as source:
        arrays = {key: source[key] for key in source.files}
    rows = read_csv(folder / 'metadata.csv.gz')
    for row in rows:
        for key in ['scorable', 'history_ready']:
            row[key] = row[key] == 'True'
        for key in ['vector_index', 'advanced_index']:
            row[key] = int(row[key])
        row['end_seconds'] = float(row['end_seconds'])
    return dict(rows=rows, **arrays)


def verify_inputs():
    manifest = json.loads((DATA / 'provenance.json').read_text())
    for relative, expected in manifest['files'].items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT.resolve()):
            raise ValueError('Invalid artifact path')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Prepared artifact hash mismatch: {relative}')
    return manifest
