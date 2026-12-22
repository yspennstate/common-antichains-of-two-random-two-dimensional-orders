"""Certificate for the lower bound in the strip: integer arithmetic only, apart from the search for the test function.

Cells of side h = 1/7, m = 14 cells in the window. A state is the set of occupied cells of the window (bit j = cell j).
One step: K points fall one after another in uniform cells of the window, K Poisson with mean LAM; then the window moves by one cell.
A point in an empty cell j moves the next occupied cell to the right to j, or adds a new one (gain 1) if there is none.
A point in an occupied cell does nothing with probability 1/2, and otherwise acts as a point in cell j+1 if that cell
is in the window and empty.
Checked: for a nonnegative function f and every state s, E[gain + f(next state)] >= f(s) + GAMMA.
"""
from fractions import Fraction as Fr
import math
import numpy as np

M, H = 14, Fr(1, 7)
LAM = Fr(40406, 100000)
assert LAM**2 <= 4*M*H*H*H            # LAM <= 2 sqrt(M h) h
KMAX = 9
GAMMA = Fr(1664, 1000)*H              # rate 1.664 for one unit of length
F, Q = 24, 32                         # f is a multiple of 2^-F, the Poisson weights of 2^-Q

e_low = sum((-LAM)**i/math.factorial(i) for i in range(30))      # odd last index: below exp(-LAM)
assert 0 < e_low
p = [e_low*LAM**k/math.factorial(k) for k in range(KMAX)]
e_high = e_low + LAM**30/math.factorial(30)                      # above exp(-LAM)
p.append(1 - e_high*sum(LAM**k/math.factorial(k) for k in range(KMAX)))   # at least KMAX points: keep the first KMAX
q = [int(x*2**Q) for x in p]                                     # rounded down
assert min(q) >= 0 and sum(q) <= 2**Q

N = 1 << M
s = np.arange(N, dtype=np.int64)
moves = []
for j in range(M):
    hi = s >> (j+1)
    low = (hi & -hi) << (j+1)
    moves.append(((s | (1 << j)) ^ low, (hi == 0).astype(np.int64), (s >> j) & 1 == 1))

def T(f, one, twice):
    """twice(f) summed over cells and halves: 2M times the mean after one point."""
    out = 0*f
    for j in range(M):
        t, g, occ = moves[j]
        a = f[t] + g*one
        b = f
        if j+1 < M:
            t1, g1, occ1 = moves[j+1]
            b = np.where(occ1, f, f[t1] + g1*one)
        out += np.where(occ, f + b, 2*a)
    return out

# search for f in floating point; nothing is claimed for this part
w = [float(x) for x in p]
f = np.zeros(N)
for _ in range(80):
    g = f[s >> 1]
    tot = w[0]*g
    for k in range(1, KMAX+1):
        g = T(g, 1.0, 2)/(2*M)
        tot += w[k]*g
    d = tot - f
    f = tot - tot.min()
print("floating point: increments per unit length between %.6f and %.6f" % (d.min()/float(H), d.max()/float(H)))

# exact check
f = np.floor(f*2**F).astype(np.int64)
assert f.min() >= 0
top = int(f.max()) + KMAX*2**F
assert 2*M*top < 2**62 and top*2**Q < 2**62
g = f[s >> 1]
tot = q[0]*g
for k in range(1, KMAX+1):
    g = T(g, 2**F, 2)//(2*M)          # rounded down; the step is monotone in f
    tot += q[k]*g
need = Fr(2**(F+Q))*GAMMA
slack = min(int(x) for x in (tot - f*2**Q)) - need
assert slack >= 0
print("exact: inequality holds in all %d states, rate %s = %.4f, max f = %.4f, slack %.2e"
      % (N, GAMMA/H, float(GAMMA/H), int(f.max())/2**F, float(slack)/2**(F+Q)))
