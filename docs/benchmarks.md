# Benchmarks

Measured on our own machines, with the command that produced each table. Times are the median of several runs. Nobody has measured an integrated GPU yet.

## Grid

Building a grid with `ferron-grid`, and then searching it: for every particle, count the neighbours within the radius. The search stands in for the forces of a simulation, which do at least as much work for each pair. The box has one cell for each 4 particles, and the particles crowd together in part of it until each cell they fill holds the number shown.

`make grid-bench`, 23 December 2026, version 0.10.0.

NVIDIA GeForce RTX 4080, driver 620.85.02:

|  | Particles | In each cell | Build (ms) | Search (ms) |
| --- | --- | --- | --- | --- |
| 2D | 1,000,000 | 2 | 0.058 | 0.125 |
| 3D | 1,000,000 | 2 | 0.056 | 0.300 |
| 2D | 1,000,000 | 8 | 0.061 | 0.204 |
| 3D | 1,000,000 | 8 | 0.060 | 0.580 |
| 2D | 1,000,000 | 32 | 0.093 | 0.514 |
| 3D | 1,000,000 | 34 | 0.088 | 1.703 |
| 2D | 1,000,000 | 129 | 0.155 | 1.755 |
| 3D | 1,000,000 | 125 | 0.149 | 5.606 |
| 2D | 1,000,000 | 977 | 0.837 | 12.718 |
| 3D | 1,000,000 | 1,000 | 0.854 | 41.223 |
| 2D | 100,000 | 100,000 | 10.850 | 21.165 |
| 3D | 100,000 | 100,000 | 10.855 | 25.429 |

lavapipe (Mesa 26.3.2) on a Ryzen 9 5950X, with `ARGS=--software`:

|  | Particles | In each cell | Build (ms) | Search (ms) |
| --- | --- | --- | --- | --- |
| 2D | 100,000 | 2 | 0.608 | 1.658 |
| 3D | 100,000 | 2 | 0.624 | 4.391 |
| 2D | 100,000 | 8 | 0.611 | 3.463 |
| 3D | 100,000 | 8 | 0.630 | 8.855 |
| 2D | 100,000 | 32 | 0.866 | 9.105 |
| 3D | 100,000 | 30 | 0.850 | 22.524 |
| 2D | 10,000 | 10,000 | 11.446 | 25.291 |
| 3D | 10,000 | 10,000 | 11.394 | 32.960 |

Neighbouring cells along x are next to each other in memory, so the search walks them as one range instead of three. In version 0.9.0, which took them one by one, the search took 8% to 72% longer on the RTX 4080, and up to 82% longer on lavapipe.

## Particles

One step of `ferron-particles`: moving, building the grid, and looking at the neighbours.

Particle life, flocks and the Vicsek model start out evenly, with 8 particles for each square or cube as wide as the radius. After 390 steps they have formed clusters, flocks or bands, so most have more neighbours to look at. Particle Lenia looks much further for its size: about 90 neighbours are in reach in 2D, and 280 in 3D. Springs are one block of jelly, with 6 bonds for each particle inside it in 2D and 12 in 3D.

`make particles-bench`, 23 December 2026, version 0.12.0.

NVIDIA GeForce RTX 4080, driver 620.85.02:

| Rules |  | Particles | At the start (ms) | After 390 steps (ms) |
| --- | --- | --- | --- | --- |
| Particle life | 2D | 10,000 | 0.065 | 0.087 |
| Particle life | 3D | 10,000 | 0.101 | 0.163 |
| Particle life | 2D | 100,000 | 0.091 | 0.114 |
| Particle life | 3D | 100,000 | 0.187 | 0.297 |
| Particle life | 2D | 1,000,000 | 0.446 | 0.592 |
| Particle life | 3D | 1,000,000 | 1.196 | 1.696 |
| Flock | 2D | 10,000 | 0.060 | 0.078 |
| Flock | 3D | 10,000 | 0.102 | 0.163 |
| Flock | 2D | 100,000 | 0.079 | 0.116 |
| Flock | 3D | 100,000 | 0.170 | 0.298 |
| Flock | 2D | 1,000,000 | 0.352 | 0.514 |
| Flock | 3D | 1,000,000 | 1.023 | 1.767 |
| Vicsek | 2D | 10,000 | 0.092 | 0.095 |
| Vicsek | 3D | 10,000 | 0.117 | 0.100 |
| Vicsek | 2D | 100,000 | 0.101 | 0.149 |
| Vicsek | 3D | 100,000 | 0.239 | 0.177 |
| Vicsek | 2D | 1,000,000 | 0.460 | 0.690 |
| Vicsek | 3D | 1,000,000 | 1.198 | 1.155 |
| Particle Lenia | 2D | 10,000 | 0.094 | 0.095 |
| Particle Lenia | 3D | 10,000 | 0.343 | 0.346 |
| Particle Lenia | 2D | 100,000 | 0.149 | 0.144 |
| Particle Lenia | 3D | 100,000 | 0.806 | 0.777 |
| Particle Lenia | 2D | 1,000,000 | 0.835 | 0.877 |
| Particle Lenia | 3D | 1,000,000 | 5.447 | 5.421 |
| Springs | 2D | 10,000 | 0.042 | 0.042 |
| Springs | 3D | 10,000 | 0.059 | 0.057 |
| Springs | 2D | 100,000 | 0.071 | 0.069 |
| Springs | 3D | 100,000 | 0.132 | 0.130 |
| Springs | 2D | 1,000,000 | 0.440 | 0.440 |
| Springs | 3D | 1,000,000 | 0.852 | 0.846 |

lavapipe (Mesa 26.3.2) on a Ryzen 9 5950X, with `ARGS=--software`:

| Rules |  | Particles | At the start (ms) | After 390 steps (ms) |
| --- | --- | --- | --- | --- |
| Particle life | 2D | 10,000 | 1.052 | 0.990 |
| Particle life | 3D | 10,000 | 1.940 | 2.100 |
| Flock | 2D | 10,000 | 0.984 | 1.193 |
| Flock | 3D | 10,000 | 2.017 | 2.995 |
| Vicsek | 2D | 10,000 | 1.248 | 1.097 |
| Vicsek | 3D | 10,000 | 2.007 | 1.765 |
| Particle Lenia | 2D | 10,000 | 1.459 | 1.467 |
| Particle Lenia | 3D | 10,000 | 8.234 | 8.214 |
| Springs | 2D | 10,000 | 0.797 | 0.771 |
| Springs | 3D | 10,000 | 1.104 | 1.070 |

## Bodies

One step of `ferron-bodies` of 1/60 s, once things have fallen for two seconds. Nothing is allowed to sleep. A pyramid is one wall of boxes. A pile is made of boxes, balls and capsules between walls. Chains have ten links each, held by joints, and the table counts links. Blocks of jelly have 100 particles in 2D and 125 in 3D, and the table counts blocks.

`make bodies-bench`, 23 December 2026, version 0.13.0, on a Ryzen 9 5950X (16 cores, 32 threads), while another program used four to five of the cores:

| Scene |  | Things | 1 thread (ms) | 4 threads (ms) | 8 threads (ms) | 16 threads (ms) | 32 threads (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pyramid | 2D | 1,035 | 0.72 | 0.57 | 0.62 | 0.69 | 1.27 |
| Pyramid | 2D | 10,011 | 14.01 | 6.12 | 5.05 | 5.18 | 6.87 |
| Pile | 2D | 1,000 | 0.67 | 0.53 | 0.54 | 0.72 | 1.35 |
| Pile | 2D | 10,000 | 16.02 | 7.04 | 5.49 | 5.52 | 7.10 |
| Chains | 2D | 1,000 | 1.54 | 0.96 | 1.19 | 1.43 | 2.41 |
| Chains | 2D | 10,000 | 50.05 | 19.58 | 19.15 | 17.09 | 20.01 |
| Jelly | 2D | 10 | 1.32 | 0.86 | 1.40 | 1.81 | 2.66 |
| Jelly | 2D | 100 | 19.61 | 7.69 | 7.09 | 7.88 | 13.93 |
| Pyramid | 3D | 1,035 | 2.02 | 1.10 | 0.89 | 0.93 | 1.49 |
| Pyramid | 3D | 10,011 | 35.73 | 13.04 | 10.50 | 9.79 | 12.85 |
| Pile | 3D | 1,000 | 2.68 | 1.41 | 1.24 | 1.51 | 2.13 |
| Pile | 3D | 10,000 | 58.18 | 18.01 | 13.90 | 12.40 | 16.85 |
| Chains | 3D | 1,000 | 3.76 | 1.89 | 1.79 | 2.08 | 2.94 |
| Chains | 3D | 10,000 | 60.74 | 23.39 | 18.85 | 18.57 | 23.00 |
| Jelly | 3D | 10 | 1.21 | 1.33 | 2.55 | 3.21 | 3.44 |
| Jelly | 3D | 100 | 97.37 | 36.35 | 28.60 | 28.39 | 40.83 |

More than 8 threads rarely help, and Rapier's default, one for each of the 32, is slower than 8 in all of these scenes. The studio takes 8 at most. Results are the same with any number.

The same command also compares the 8 threads with the GPU, an RTX 4080, in its repeatable mode and with our passes for free spin and for lost contacts. The time ends when the GPU is done. Version 0.14.0, while a game used the same processor and GPU:

| Scene |  | Things | 8 threads (ms) | GPU (ms) |
| --- | --- | --- | --- | --- |
| Pyramid | 2D | 1,035 | 0.30 | 7.29 |
| Pyramid | 2D | 10,011 | 4.87 | 7.55 |
| Pyramid | 2D | 50,086 | 32.76 | 9.13 |
| Pile | 2D | 1,000 | 0.59 | 7.90 |
| Pile | 2D | 10,000 | 3.65 | 9.08 |
| Pile | 2D | 50,000 | 16.62 | 9.26 |
| Pyramid | 3D | 1,035 | 0.73 | 9.98 |
| Pyramid | 3D | 10,011 | 10.04 | 10.07 |
| Pyramid | 3D | 50,086 | 87.30 | 12.12 |
| Pile | 3D | 1,000 | 1.13 | 10.41 |
| Pile | 3D | 10,000 | 14.34 | 10.13 |
| Pile | 3D | 50,000 | 132.36 | 12.22 |

On the GPU the number of things hardly matters up to 50,000, because a step is made of many small passes, and there are as many of them for a small scene.

`enhanced-determinism` costs nothing here. A program that only steps a solid 3D pyramid of 9,455 boxes, with Rapier 0.36.1 and one of its features at a time, took 73 ms for a step without any, 69 ms with `enhanced-determinism`, and 88 ms with `simd8`, which can't be combined with it. With `parallel` it took 21 ms, and 22 ms with `enhanced-determinism` as well.

## Counting sort against radix sort

Why `ferron-grid` uses a counting sort. Both sorts were stable and gave the same buffers. The radix sort took 8 bits at a time, which was as fast as 4 bits or faster in most cases. The last column compares building and searching together: below zero, the counting sort is faster. Its time includes finding the cell of each particle, which the radix sort was given for free.

The radix sort is gone since, and the search has become faster. The commit "feat: sort particles into a grid, with two sorts to compare" has both: `cargo run --release -p ferron-grid --example build_and_search`, 23 December 2026, on the RTX 4080:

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
