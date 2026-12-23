# Benchmarks

Measured on our own machines, with the command that produced each table. Times are the median of several runs. Nobody has measured an integrated GPU yet.

## Grid

Building a grid with `ferron-grid`, and then searching it: for every particle, count the neighbours within the radius. The search stands in for the forces of a simulation, which do at least as much work for each pair. The box has one cell for each 4 particles, and the particles crowd together in part of it until each cell they fill holds the number shown.

`make grid-bench`, 23 December 2026, version 0.9.0.

NVIDIA GeForce RTX 4080, driver 620.85.02:

|  | Particles | In each cell | Build (ms) | Search (ms) |
| --- | --- | --- | --- | --- |
| 2D | 1,000,000 | 2 | 0.064 | 0.175 |
| 3D | 1,000,000 | 2 | 0.061 | 0.515 |
| 2D | 1,000,000 | 8 | 0.067 | 0.286 |
| 3D | 1,000,000 | 8 | 0.066 | 0.897 |
| 2D | 1,000,000 | 32 | 0.104 | 0.670 |
| 3D | 1,000,000 | 34 | 0.099 | 2.352 |
| 2D | 1,000,000 | 129 | 0.175 | 2.220 |
| 3D | 1,000,000 | 125 | 0.168 | 7.376 |
| 2D | 1,000,000 | 977 | 0.835 | 13.883 |
| 3D | 1,000,000 | 1,000 | 0.852 | 46.309 |
| 2D | 100,000 | 100,000 | 10.853 | 22.857 |
| 3D | 100,000 | 100,000 | 10.843 | 28.677 |

lavapipe (Mesa 26.3.2) on a Ryzen 9 5950X, with `ARGS=--software`:

|  | Particles | In each cell | Build (ms) | Search (ms) |
| --- | --- | --- | --- | --- |
| 2D | 100,000 | 2 | 0.697 | 3.010 |
| 3D | 100,000 | 2 | 0.637 | 7.559 |
| 2D | 100,000 | 8 | 0.623 | 5.099 |
| 3D | 100,000 | 8 | 0.625 | 13.423 |
| 2D | 100,000 | 32 | 0.864 | 12.670 |
| 3D | 100,000 | 30 | 0.846 | 29.439 |
| 2D | 10,000 | 10,000 | 11.367 | 30.855 |
| 3D | 10,000 | 10,000 | 11.331 | 38.862 |

## Counting sort against radix sort

Why `ferron-grid` uses a counting sort. Both sorts were stable and gave the same buffers. The radix sort took 8 bits at a time, which was as fast as 4 bits or faster in most cases. The last column compares building and searching together: below zero, the counting sort is faster. Its time includes finding the cell of each particle, which the radix sort was given for free.

The radix sort is gone since. The commit "feat: sort particles into a grid, with two sorts to compare" has both: `cargo run --release -p ferron-grid --example build_and_search`, 23 December 2026, on the RTX 4080:

|  | Particles | In each cell | Counting (ms) | Radix (ms) | Search (ms) | Difference |
| --- | --- | --- | --- | --- | --- | --- |
| 2D | 1,000,000 | 2 | 0.065 | 0.193 | 0.191 | -33.5% |
| 3D | 1,000,000 | 2 | 0.064 | 0.188 | 0.517 | -17.6% |
| 2D | 1,000,000 | 8 | 0.069 | 0.168 | 0.286 | -21.8% |
| 3D | 1,000,000 | 8 | 0.068 | 0.168 | 0.897 | -9.4% |
| 2D | 1,000,000 | 32 | 0.106 | 0.183 | 0.672 | -9.1% |
| 3D | 1,000,000 | 34 | 0.103 | 0.180 | 2.355 | -3.0% |
| 2D | 1,000,000 | 129 | 0.213 | 0.192 | 2.115 | +0.9% |
| 3D | 1,000,000 | 125 | 0.186 | 0.179 | 7.032 | +0.1% |
| 2D | 1,000,000 | 517 | 0.555 | 0.212 | 7.449 | +4.5% |
| 3D | 1,000,000 | 579 | 0.560 | 0.186 | 27.631 | +1.3% |
| 2D | 1,000,000 | 1,041 | 1.014 | 0.237 | 14.988 | +5.1% |
| 3D | 1,000,000 | 1,000 | 0.919 | 0.201 | 46.035 | +1.6% |
| 2D | 100,000 | 100,000 | 10.726 | 0.086 | 23.542 | +45.0% |
| 3D | 100,000 | 100,000 | 10.804 | 0.079 | 29.690 | +36.0% |

On lavapipe the counting sort was also ahead up to 32 particles in each cell, by 1% to 15%.
