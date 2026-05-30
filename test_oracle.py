"""Tests: the oracle must certify the correct body and REJECT the consensus pick.

Run:  python3 -m pytest -q   (or)   python3 test_oracle.py
"""
import numpy as np
from oracle import matches, select, SUITE


def test_certifies_correct_rejects_consensus():
    """For every suite function: a candidate is certified, and the
    best-of-N consensus pick is rejected (the whole point of the oracle)."""
    np.random.seed(7)
    for name, f in SUITE.items():
        cert = select(f["pool"], f["ref"], f["sampler"])
        cons_ok, _ = matches(f["consensus"], f["ref"], f["sampler"])
        assert cert, f"{name}: oracle certified nothing"
        assert not cons_ok, f"{name}: consensus '{f['consensus']}' wrongly certified"


def test_known_correct_forms():
    """Sanity: hand-verified correct bodies certify."""
    np.random.seed(1)
    v = lambda: np.random.uniform(-3, 3, 3)
    x = lambda: np.array(float(np.random.uniform(0.1, 9.0)))
    assert matches("· √", lambda a: float(np.linalg.norm(a)), v)[0]      # magnitude
    assert matches("·",   lambda a: float(a @ a), v)[0]                  # sqrlen
    assert matches("√ ⅟", lambda a: float(1.0 / np.sqrt(a)), x)[0]       # rsqrt
    assert matches("⟲",   lambda a: -a, v)[0]                            # negate


def test_garbage_rejected():
    """A clearly wrong body must NOT certify (false-completion guard)."""
    np.random.seed(2)
    v = lambda: np.random.uniform(-3, 3, 3)
    assert not matches("√ · * *", lambda a: float(np.linalg.norm(a)), v)[0]
    assert not matches("-",       lambda a: -a, v)[0]   # v-v = 0, not -v


if __name__ == "__main__":
    test_certifies_correct_rejects_consensus()
    test_known_correct_forms()
    test_garbage_rejected()
    print("all tests passed")
