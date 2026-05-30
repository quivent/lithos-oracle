"""Tests for the oracle.

Key invariant: a candidate is certified iff some *single* interpretation
(eval order × parse × input-assignment) matches the reference on ALL samples.
Soundness rests on (a) every token being used and (b) cross-sample consistency.

Run:  python3 -m pytest -q   (or)   python3 test_oracle.py
"""
import numpy as np
from oracle import matches, select, enumerate_certified, SINGLE, MULTI


def test_wrong_consensus_is_rejected():
    """For functions whose best-of-N consensus is genuinely wrong, no
    interpretation should certify it."""
    np.random.seed(7)
    for name in ("magnitude", "sqrlen", "negate"):
        f = SINGLE[name]
        assert not matches(f["consensus"], f["ref"], f["s"])[0], \
            f"{name}: wrong consensus '{f['consensus']}' was certified"


def test_correct_forms_certify():
    np.random.seed(1)
    v = lambda: (np.random.uniform(-3, 3, 3),)
    x = lambda: (np.array(float(np.random.uniform(0.1, 9.0))),)
    assert matches("· √", lambda a: float(np.linalg.norm(a)), v)[0]   # magnitude
    assert matches("·",   lambda a: float(a @ a), v)[0]               # sqrlen
    assert matches("√ ⅟", lambda a: float(1/np.sqrt(a)), x)[0]        # rsqrt
    assert matches("⟲",   lambda a: -a, v)[0]                         # negate


def test_tree_functions_certify():
    """reflect (leaf − subtree) and mix (input reused) need the tree model."""
    np.random.seed(7)
    for name in ("distance", "fresnel", "reflect", "mix"):
        f = MULTI[name]
        assert select(f["pool"], f["ref"], f["s"]), f"{name}: certified nothing"


def test_genuine_garbage_rejected():
    """A body with no valid interpretation must stay rejected (no false positive)."""
    np.random.seed(2)
    v = lambda: (np.random.uniform(-3, 3, 3),)
    mag = lambda a: float(np.linalg.norm(a))
    assert not matches("+", mag, v)[0]          # v+v ≠ |v|
    assert not matches("√ · * *", mag, v)[0]    # the wrong consensus
    assert not matches("· √", lambda a: float(a @ a), v)[0]   # magnitude ≠ sqrlen


def test_enumeration_sound():
    """Every enumerated hit must really equal the reference on a large grid."""
    np.random.seed(7)
    alpha = ["·", "√", "⅟", "⟲", "*", "+", "-"]
    ref, s = (lambda v: float(np.linalg.norm(v))), (lambda: (np.random.uniform(-3, 3, 3),))
    hits = enumerate_certified(ref, s, alpha, max_len=3)
    assert "· √" in hits
    for b in hits:
        assert matches(b, ref, s, n=256)[0], f"enumerated {b!r} fails re-check"


if __name__ == "__main__":
    for fn in [test_wrong_consensus_is_rejected, test_correct_forms_certify,
               test_tree_functions_certify, test_genuine_garbage_rejected,
               test_enumeration_sound]:
        fn()
    print("all tests passed")
