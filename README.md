# XPv4 D=128 on the ROCS / Tanimoto-3D lifting

**Global Tanimoto-ratio maximization over 2^20 conformers at D = 128**, with
the XPv4 dual AABB/ball page hierarchy, Dinkelbach iteration and a
brute-force FP32 oracle.

127-d feature vectors `x_t` are lifted to 128 dims:

```
K_t     = [ x_t , -||x_t||^2 ]
Q(tau)  = [ (1+tau) q , tau ]
<Q(tau),K_t> = (1+tau)<q,x_t> - tau||x_t||^2
<Q(tau),K_t> > tau||q||^2  <=>  ROCS(q,x_t) > tau
ROCS(q,x) = <q,x> / (||q||^2 + ||x||^2 - <q,x>)
```

Dinkelbach iterates `tau <- ROCS(argmax_t <Q(tau),K_t>)` until it stops moving,
which converges to the global best ratio. Each argmax is an XPv4 query over
pages of 256 and chunks of 16; each block stores the float box `[L,U]`, the
centroid `mu` and the exact radius `R = max_t ||K_t-mu||`, and prunes with

```
UB(B) = min( sum_d max(Q_d L_B[d], Q_d U_B[d]),  <Q,mu_B> + |Q| R_B )
```

both provably `>= max_t <Q,K_t>`. Pages below `m_best-DP` contribute through
their mean, chunks below `m_best-DC` through theirs, the rest exactly.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

```
Build+index: 4943.9 ms (D=128=127+norm, N=1048576, sigma=0.100)
Brute force Tanimoto: 121.4 ms  max_ratio=1.000000 arg=123456 (needle=123456)
XPv4 Dinkelbach: 7.3 ms | 3 iters tau=1.000000 arg=123456 | hits=1/1 | dtau=0.00e+00
Softmax at tau: cos=1.000000 dlogZ=0.000000
Bound check (UB >= true max): 0 violations over 69632 blocks
exit 0
```

- **Global optimum exact**: 3 Dinkelbach iterations reach `tau = 1.0`, the same
  best ratio and token as the exhaustive oracle.
- **Partition function at the final tau**: XPv4 softmax matches brute force
  (`cos = 1.0`, `dlogZ = 0`).
- **Bound safety**: 0 violations over 4,096 pages + 65,536 chunks.

## Honest limits

- The bounds are evaluated in exact FP32 real arithmetic. This is the XPv4
  *algebra* (dual bound + hierarchy), not the int8 quantized production kernel.
- `DP`/`DC` are heuristic pruning margins, not a fidelity guarantee. The needle
  is the exact query here (ratio 1.0), so agreement is easy; perturb the needle
  to stress the Dinkelbach + pruning path.
- One synthetic dataset (non-negative, page-clustered features). It is not a
  claim about real ROCS conformer databases.
- Dinkelbach convergence is empirical here (3 iterations); there is no
  worst-case bound in this program.

## Build and run

Linux or WSL (POSIX):

```bash
gcc -O3 -march=native xp_rocs_d128.c -o xp_rocs_d128 -lm
./xp_rocs_d128               # DP=1 DC=0.5 SIGMA=0.1
SIGMA=0.3 DP=0.5 DC=0.25 ./xp_rocs_d128
```

or `./run.sh` / `make run`.

## License

MIT.
