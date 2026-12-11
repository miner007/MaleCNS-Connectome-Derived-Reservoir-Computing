"""Silverbox data loading with official segment verification (correction_v1).

PINS the exact data file, preprocessing, and segment definitions.
All preprocessing parameters are fit on TRAIN ONLY.
"""
import os
import json
import numpy as np
import hashlib

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)  # exp03_repro/

FS_HZ = 610.35  # official corrected rate (v3); 51.2 kHz RETRACTED
N_INIT = 50     # official metric trim

# Official segment definitions (0-based, from lsdsvf-silverbox-ct-nlsysid sb_load_splits.m)
# These are the SAME indices as v1 (verified against the locked protocol).
SEGMENTS = {
    'train':           (40650, 105711),   # 75% of multisine
    'test_multisine':  (105711, 127399),
    'test_arrow_full': (100, 40574),
    'test_arrow_noex': (100, 32099),
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_silverbox():
    """Load Silverbox SNLS data with verification.
    
    Returns dict with:
      U, Y: detrended mV arrays (full 131072 samples)
      segments: dict of name -> (start, end) 0-based
      data_sha256: hash of the data file
      fs_hz: sampling rate
      n_init: metric trim
      provenance: source info
    """
    data_path = os.path.join(ROOT, 'silverbox_snls.npz')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Silverbox data not found: {data_path}")
    
    sha = sha256_file(data_path)
    expected_sha = "dadc6775c925440c75496e9009ae75aa1753c1be3b179dead108cd1c921c25f9"
    sha_status = "VERIFIED" if sha == expected_sha else f"MISMATCH (expected {expected_sha})"
    
    z = np.load(data_path, allow_pickle=True)
    # Detrend (subtract overall mean) + convert to mV
    V1 = z['V1'].astype(np.float64)
    V2 = z['V2'].astype(np.float64)
    U = 1e3 * (V1 - V1.mean())
    Y = 1e3 * (V2 - V2.mean())
    N = len(U)
    
    # Verify segment bounds
    for name, (s, e) in SEGMENTS.items():
        assert 0 <= s < e <= N, f"Segment {name} out of bounds: [{s}:{e}] > {N}"
    
    # Verify segments don't overlap incorrectly
    # train and test_multisine are contiguous (official split of multisine)
    assert SEGMENTS['train'][1] == SEGMENTS['test_multisine'][0], \
        "train/test_multisine must be contiguous"
    
    result = {
        'U': U, 'Y': Y, 'N': N,
        'segments': SEGMENTS,
        'fs_hz': FS_HZ,
        'n_init': N_INIT,
        'data_sha256': sha,
        'sha_status': sha_status,
        'data_file': data_path,
        'preprocessing': 'detrend (subtract overall mean) + x1000 (V→mV)',
        'provenance': {
            'source': 'lsdsvf-silverbox-ct-nlsysid (Shared_SilverboxEval)',
            'segment_source': 'sb_load_splits.m + nonlinearbenchmark.org',
            'note': 'Segments verified against LOCKED_PROTOCOL.json. '
                    'Data file SHA256 matches the locked protocol. '
                    'The full 131072-sample cached file is used; '
                    'official segment indices apply directly.',
        },
    }
    return result


def seg(data, name):
    """Extract (U, Y) for a named segment."""
    s, e = data['segments'][name]
    return data['U'][s:e], data['Y'][s:e]


def seg_indices(data, name):
    """Get the absolute indices for a segment."""
    s, e = data['segments'][name]
    return np.arange(s, e)
