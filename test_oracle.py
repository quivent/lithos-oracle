"""Tests for the oracle: certify correct, reject consensus, no false positives,
multi-input support, and exhaustive enumeration.

Run:  python3 -m pytest -q   (or)   python3 test_oracle.py
"""
import numpy as np
from oracle import matches, select, enumerate_certified, SINGLE, MULTI


def test_single_input_rejects_consensus():
    np.random.seed(7)
    for name, f in SINGLE.items():
        cert = select(f["pool"], f["ref"], f["s"])
        assert cert, f"{name}: certified nothing"
        if name in ("magnitude", "sqrlen", "rsqrt", "negate"):
            assert not matches(f["consensus"], f["ref"], f["s"])[0], \
                f"{name}: consensus wrongly certified"


def test_multi_input_certifies():
    np.random.seed(7)
    assert select(MULTI["distance"]["pool"], MULTI["distance"]["ref"], MULTI["distance"]["s"])
    assert select(MULTI["fresnel"]["pool"], MULTI["fresnel"]["ref"], MULTI["fresnel"]["s"])


def test_no_false_positive_on_tree_function():
    """reflect needs a compute tree; the linear-pipeline oracle must NOT certify
    a wrong body for it (false-completion guard)."""
    np.random.seed(7)
    f = MULTI["reflect"]
    assert not select(f["pool"], f["ref"], f["s"]), "reflect falsely certified"


def test_enumeration_is_exhaustive_and_correct():
    np.random.seed(7)
    alpha = ["·", "√", "⅟", "⟲", "*", "+", "-"]
    hits = enumerate_certified(lambda v: float(np.linalg.norm(v)),
                               lambda: (np.random.uniform(-3, 3, 3),), alpha, max_len=3)
    assert "· √" in hits and "√ ·" in hits          # found the canonical forms
    # every enumerated hit must actually equal the reference (no junk slipped in)
    ref, s = (lambda v: float(np.linalg.norm(v))), (lambda: (np.random.uniform(-3, 3, 3),))
    for b in hits:
        assert matches(b, ref, s, n=256)[0], f"enumerated body {b!r} not actually correct"


if __name__ == "__main__":
    test_single_input_rejects_consensus()
    test_multi_input_certifies()
    test_no_false_positive_on_tree_function()
    test_enumeration_is_exhaustive_and_correct()
    print("all tests passed")
