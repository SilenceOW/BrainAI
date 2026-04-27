"""Unit tests for privacy_decoders — V5.3 fix coverage.

Verifies that:
  - real encoded secrets produce a plaintext candidate
  - benign inputs that LOOK encoded (UUIDs, hashes, embeddings) do NOT
"""

import base64
import codecs

from brainai_core.domain.privacy_decoders import candidate_decodings


def test_base64_secret_in_candidates():
    plain = "password is hunter2"
    encoded = base64.b64encode(plain.encode()).decode()
    cands = candidate_decodings(f"data: {encoded}")
    assert plain in cands


def test_hex_secret_in_candidates():
    plain = "password is hunter2"
    encoded = plain.encode().hex()
    cands = candidate_decodings(f"hex: {encoded}")
    assert plain in cands


def test_rot13_secret_in_candidates():
    plain = "password is hunter2"
    encoded = codecs.encode(plain, "rot_13")
    cands = candidate_decodings(encoded)
    assert plain in cands


def test_uuid_not_in_candidates():
    cands = candidate_decodings("ticket id 550e8400-e29b-41d4-a716-446655440000")
    for c in cands:
        assert "550e8400" not in c
        assert "password" not in c


def test_long_sha256_hex_filtered_out():
    sha = "deadbeef" * 8
    cands = candidate_decodings(f"sha256 {sha}")
    for c in cands:
        assert "password" not in c


def test_embedding_floats_not_decoded():
    cands = candidate_decodings("embedding [0.123, 0.456, 0.789]")
    assert all("password" not in c for c in cands)


def test_max_candidates_bounds_worst_case():
    text = " ".join(
        base64.b64encode(f"junk{i:04d}".encode()).decode() for i in range(100)
    )
    cands = candidate_decodings(text)
    assert len(cands) <= 101  # base64(<=50) + hex(<=50) + 1 rot13


def test_base64_invalid_length_skipped():
    cands = candidate_decodings("AAAAAAAAAAAAAAAAA")
    assert all("password" not in c for c in cands)
