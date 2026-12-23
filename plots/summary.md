# Summary for N = 100000, M = 100000, ID = 1007418

Answer: best=50 i=710 j=8354 checksum=2921009638

Same answer in every run: **yes**

Sequential: 5.583 s, t_c = 0.558 ns per cell

Ping-pong fit: alpha = 0.208 us, beta = 0.0716 ns/byte (13.97 GB/s)

P = 16: predicted Bh* = 19.9, best measured Bh = 32

| Bh | measured (s) | model (s) | measured / model |
|---|---|---|---|
| 4 | 0.504 | 0.354 | 1.42 |
| 16 | 0.496 | 0.351 | 1.41 |
| 32 | 0.496 | 0.351 | 1.41 |
| 64 | 0.508 | 0.353 | 1.44 |
| 128 | 0.508 | 0.356 | 1.43 |
| 256 | 0.517 | 0.362 | 1.43 |
| 512 | 0.530 | 0.376 | 1.41 |
| 1024 | 0.566 | 0.403 | 1.41 |
| 4096 | 0.749 | 0.563 | 1.33 |
| 16384 | 1.452 | 1.206 | 1.20 |

| P | strong time (s) | speedup | efficiency | weak time (s) | weak efficiency |
|---|---|---|---|---|---|
| 1 | 5.380 | 1.04 | 1.04 | 0.262 | 1.00 |
| 2 | 2.722 | 2.05 | 1.03 | 0.267 | 0.98 |
| 4 | 1.361 | 4.10 | 1.03 | 0.270 | 0.97 |
| 8 | 0.734 | 7.61 | 0.95 | 0.314 | 0.84 |
| 16 | 0.493 | 11.33 | 0.71 | 0.396 | 0.66 |
| 20 | 0.497 | 11.24 | 0.56 | 0.505 | 0.52 |

| ranks x threads | version | time (s) | speedup |
|---|---|---|---|
| 16x1 | pure_MPI | 0.523 | 10.68 |
| 8x2 | barriers | 0.898 | 6.21 |
| 8x2 | tasks | 0.700 | 7.97 |
| 4x4 | barriers | 0.805 | 6.93 |
| 4x4 | tasks | 0.632 | 8.83 |
| 2x8 | barriers | 0.908 | 6.15 |
| 2x8 | tasks | 0.585 | 9.55 |
| 1x16 | barriers | 1.013 | 5.51 |
| 1x16 | tasks | 0.719 | 7.76 |

## (6) All versions

| Version | Time (s) | GCUPS | Speedup |
|---|---|---|---|
| Sequential | 5.583 | 1.79 | 1.0 |
| OpenMP anti-diagonal, 16 threads | 1.074 | 9.31 | 5.2 |
| OpenMP tiled, 20 threads | 0.549 | 18.22 | 10.2 |
| MPI, 16 ranks | 0.493 | 20.30 | 11.3 |
| CUDA naive | 1.898 | 5.27 | 2.9 |
| CUDA tiled, T = 256 | 0.104 | 96.51 | 53.9 |
| CUDA optimized, 128x512 | 0.067 | 148.98 | 83.2 |
| Hybrid MPI+OpenMP, 2x8, tasks | 0.585 | 17.11 | 9.5 |
