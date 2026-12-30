"""Executable common specification. Native drivers read identical input records."""
import math
import random
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import layerops as lo

# First six SplitMix64 words for a zero initial state.
WORDS = (0xe220a8397b1dcdaf, 0x6e789e6aa1b965f4, 0x06c45d188009454f,
         0xf88bb8a8724c81ec, 0x1b39896a51a8749b, 0x53cb9f0c747ea2ea)


def flat(m):
    return [v for row in m for v in row]


def run(case):
    seed, p, training, v = case
    x, g, b, dy = (v[:3], v[3:6]), v[6:9], v[9:12], (v[12:15], v[15:])
    result = flat(lo.initialize(2, 3, "xavier", seed)) + flat(lo.initialize(2, 3, "he", seed))
    result.extend(flat(lo.layer_norm(x, g, b)))
    dx, dg, db = lo.layer_norm_backward(x, g, dy)
    result.extend(flat(dx) + list(dg) + list(db))
    out, m = lo.dropout(x, p, seed, training)
    result.extend(flat(out) + flat(m) + flat(lo.dropout_backward(dy, m)))
    u, w = lo.residual_backward(dy)
    return result + flat(lo.residual(x, dy)) + flat(u) + flat(w)


def numeric(f, v):
    result = []
    for i in range(len(v)):
        a, b = list(v), list(v)
        a[i] += 1e-7
        b[i] -= 1e-7
        result.append((f(a)-f(b))/(a[i]-b[i]))
    return result


def uniform_at(seed, k):
    # Direct indexing gives a separate oracle for the state transition.
    modulus = 2**64
    value = (seed + k*11400714819323198485) % modulus
    for shift, multiplier in ((30, 13787848793156543929), (27, 10723151780598845931)):
        value = ((value ^ (value // 2**shift))*multiplier) % modulus
    return ((value ^ (value // 2**31)) // 2048) / 2**53


def reference(case):
    seed, p, training, v = case
    x, dy = v[:6], v[12:]
    rand = [uniform_at(seed, i) for i in range(1, 7)]
    if seed == 0 and rand != [(w >> 11)/2**53 for w in WORDS]:
        raise RuntimeError("SplitMix64 known-answer test failed")
    result = [(2*u-1)*math.sqrt(6/d) for d in (5, 2) for u in rand]

    def dot(values):
        return math.fsum(a*b for a, b in zip(values, dy))

    def norm(t):
        out = []
        for row in (t[:3], t[3:6]):
            mean = math.fsum(row)/3
            denom = math.sqrt(math.fsum((a-mean)**2 for a in row)/3 + 1e-5)
            out.extend((a-mean)/denom*t[6+j]+t[9+j] for j, a in enumerate(row))
        return out

    result.extend(norm(v))
    result.extend(numeric(lambda t: dot(norm(t)), v[:12]))
    mask = [float(u >= p)/(1-p) if training else 1.0 for u in rand]

    def drop(t):
        return [a*m for a, m in zip(t, mask)]

    def add(t):
        return [a+b for a, b in zip(t[:6], t[6:])]

    result.extend(drop(x) + mask + numeric(lambda t: dot(drop(t)), x))
    result.extend(add(x+dy) + numeric(lambda t: dot(add(t)), x+dy))
    return result


class Checks(unittest.TestCase):
    def test_common(self):
        rng = random.Random(7625)
        fixed = [2]*6 + [1, 2, 3, 1, 0, 0] + [1, 2, 3, -2, 0, 4]
        cases = [(0, 0.5, True, fixed), (2**64-1, 0.9, False, fixed)]
        for i in range(48):
            cases.append((rng.getrandbits(64), (i % 4)*0.25, bool(i % 5),
                          [rng.uniform(-2, 2) for _ in range(18)]))
        lines = [f"{s} {p} {int(t)} " + " ".join(map(str, v)) for s, p, t, v in cases]
        py = list(map(run, cases))
        refs = list(map(reference, cases))
        results = {"Python": py}
        for driver in DRIVERS:
            proc = subprocess.run([driver], input="\n".join(lines)+"\n", check=True,
                                  text=True, stdout=subprocess.PIPE)
            results[driver] = [list(map(float, line.split())) for line in proc.stdout.splitlines()]
        for name, rows in results.items():
            self.assertEqual(len(rows), len(cases))
            for i, (row, target, baseline) in enumerate(zip(rows, refs, py)):
                self.assertEqual(len(row), 66)
                self.assertEqual(len(target), 66)
                for j, (v, truth, other) in enumerate(zip(row, target, baseline)):
                    msg = (name, i, j, v, truth, other)
                    self.assertTrue(math.isclose(v, truth, abs_tol=2e-7, rel_tol=2e-7), msg)
                    self.assertTrue(math.isclose(v, other, abs_tol=1e-12, rel_tol=1e-12), msg)
        print("PASS 50 cases x 66 values, 1500 numerical derivative checks per language")

    def test_edges(self):
        x = [[1, 2]]
        self.assertEqual(lo.layer_norm([[4]], [5], [7]), ((7,),))
        self.assertEqual(lo.layer_norm_backward([[4]], [5], [[3]]), (((0,),), (0,), (3,)))
        self.assertEqual(lo.layer_norm([[1e200, -1e200]], [1, 1], [0, 0]), ((1, -1),))
        self.assertEqual(lo.dropout(x, 0.75, 0, False), (((1, 2),), ((1, 1),)))
        self.assertEqual(lo.dropout(x, 0, 0), (((1, 2),), ((1, 1),)))
        self.assertEqual(lo.dropout(x, 0.5, 0), (((2, 0),), ((2, 0),)))
        self.assertEqual(lo.dropout(x, 0.5, 0), lo.dropout(x, 0.5, 0))
        w = flat(lo.initialize(256, 256, "he", 2**64-1))
        self.assertTrue(all(-math.sqrt(6/256) <= a < math.sqrt(6/256) for a in w))
        self.assertNotEqual(lo.initialize(1, 1, "he", 0), lo.initialize(1, 1, "he", 1))

    def test_invalid(self):
        x = [[1, 2]]
        for args in ((0, 2, "he", 0), (1, 65537, "he", 1), (1, 1, "bad", 1),
                     (1, 1, "he", -1), (1, 1, "he", 2**64), (True, 1, "he", 1)):
            self.assertRaises(ValueError, lo.initialize, *args)
        for bad in ([], [[]], [[1], [1, 2]], [[math.inf]], [[math.nan]]):
            self.assertRaises(ValueError, lo.residual_backward, bad)
        for p in (-1, 1, math.nan, math.inf):
            self.assertRaises(ValueError, lo.dropout, x, p, 0)
        for mask in ([[0.5, 0]], [[1, 2]], [[0]], [[-1, 0]]):
            self.assertRaises(ValueError, lo.dropout_backward, x, mask)
        self.assertRaises(ValueError, lo.dropout, x, 0.5, 1, 2)
        self.assertRaises(ValueError, lo.residual, x, [[1], [2]])
        self.assertRaises(ValueError, lo.layer_norm, x, [1, 2], [1, 1], 0)
        self.assertRaises(ValueError, lo.layer_norm, x, [1], [1, 1])
        self.assertRaises(ValueError, lo.layer_norm_backward, x, [1, 2], [[1]])
        self.assertRaises(TypeError, lo.residual_backward, [[True]])
        high = sys.float_info.max
        self.assertRaises(OverflowError, lo.residual, [[high]], [[high]])
        self.assertRaises(OverflowError, lo.dropout, [[high]], 0.5, 0)
        self.assertRaises(OverflowError, lo.layer_norm, [[high, -high]], [1, 1], [0, 0])


def bench():
    start = time.process_time()
    total = sum(lo.layer_norm([[-1, 0, 1], [0, 0, 0]], [0, 0, 1], [0, 0, 0])[0][2]
                for _ in range(10000))
    elapsed = time.process_time()-start
    if abs(total-10000/math.sqrt(2/3+1e-5)) > 1e-6:
        raise RuntimeError("benchmark checksum failed")
    print(f"Python 10000 layer norms {elapsed:.6f} CPU seconds checksum {total:.10g}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--bench"]:
        bench()
    elif len(sys.argv) == 3:
        DRIVERS = sys.argv[1:]
        unittest.main(argv=[sys.argv[0]])
    else:
        sys.exit("Use make test or make bench")
