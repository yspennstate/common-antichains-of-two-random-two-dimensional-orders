# Common antichains of two random two-dimensional orders

Zenodo: [doi:10.5281/zenodo.25565357](https://doi.org/10.5281/zenodo.25565357) (all versions).

Yitzchak Shmalo

Two independent random two-dimensional partial orders are given on the same n elements. Z_n is the largest size of a
set that is an antichain in both. The size of Z_n was asked for by Aldous and Brightwell. The paper proves that
Z_n lies between 1.66 n^(1/3) and 2.59 n^(1/3) with probability tending to one, and that the greedy rule proposed by
Aldous and Brightwell finds a common antichain of size c n^(1/3), where c is given by an integral equation
(about 1.56 numerically). For X_n, the largest size of a set on which the two orders coincide, the bounds are
1.66 n^(1/3) and 2.669 n^(1/3).

## Contents

- `paper.tex`, [`paper.pdf`](paper.pdf): the paper.
- `src/upper.py`: the exponents in Table 3 (upper bound) and the values of s and theta in Table 2.
- `src/lower.py`: the inequality in Lemma 8 (lower bound), checked for all 16384 states in integer arithmetic.
- `src/strip_simulation.py`: simulation of the longest chain in strips along the diagonal.
- `src/greedy_equation.py`: numerical solution of the integral equation.
- `src/greedy_simulation.py`: simulation of the greedy rule.
- `src/local_search.py`: search for large common antichains.
- `src/figure.py`, `src/figure.tex`: Figure 1.
- `src/*_output.txt`: the output of these programs.

## Running the programs

Python 3 and numpy are needed.

```
cd src
python upper.py 2.59 0.025
python lower.py
python strip_simulation.py
python greedy_equation.py 4,3.5,3.5 4,3.5,5 5,3.4,4 6,3.5,4
python greedy_simulation.py
python local_search.py 100 1 3 60000
python local_search.py 200 2 2 120000
```

The programs for the two bounds take a few minutes on a laptop. The simulations and the programs for the greedy rule use
floating point numbers, and the proofs do not depend on them.
