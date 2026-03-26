"""
seed_utils.py
=============
Deterministic helpers for turning structured metadata into integer seeds.

Python's built-in hash() is salted per process, so it is unsuitable for
scientific seeding. These helpers provide stable alternatives.
"""

from __future__ import annotations

import hashlib
import json


def stable_int_seed(*parts, modulus: int = 2**31 - 1) -> int:
    """
    Map arbitrary JSON-serializable parts to a deterministic non-negative seed.

    Parameters
    ----------
    parts:
        Components that uniquely define the random object being seeded.
    modulus:
        Positive modulus used to bound the output for NumPy / PyTorch seeding.
    """
    if modulus <= 0:
        raise ValueError("modulus must be positive")

    payload = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) % modulus
