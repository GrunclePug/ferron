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

One step of `ferron-particles`: moving, building the grid, and looking at the neighbours. The particles start out evenly, 8 for each square or cube as wide as the radius. After 390 steps they have formed clusters, flocks or bands, so most have more neighbours to look at.

`make particles-bench`, 23 December 2026, version 0.11.0.

NVIDIA GeForce RTX 4080, driver 620.85.02:

| Rules |  | Particles | At the start (ms) | After 390 steps (ms) |
| --- | --- | --- | --- | --- |
| Particle life | 2D | 10,000 | 0.064 | 0.083 |
| Particle life | 3D | 10,000 | 0.110 | 0.173 |
| Particle life | 2D | 100,000 | 0.089 | 0.117 |
| Particle life | 3D | 100,000 | 0.186 | 0.314 |
| Particle life | 2D | 1,000,000 | 0.448 | 0.568 |
| Particle life | 3D | 1,000,000 | 1.203 | 1.704 |
| Flock | 2D | 10,000 | 0.060 | 0.077 |
| Flock | 3D | 10,000 | 0.102 | 0.157 |
| Flock | 2D | 100,000 | 0.080 | 0.118 |
| Flock | 3D | 100,000 | 0.171 | 0.298 |
| Flock | 2D | 1,000,000 | 0.347 | 0.511 |
| Flock | 3D | 1,000,000 | 1.043 | 1.751 |
| Vicsek | 2D | 10,000 | 0.093 | 0.104 |
| Vicsek | 3D | 10,000 | 0.118 | 0.096 |
| Vicsek | 2D | 100,000 | 0.099 | 0.150 |
| Vicsek | 3D | 100,000 | 0.256 | 0.174 |
| Vicsek | 2D | 1,000,000 | 0.450 | 0.711 |
| Vicsek | 3D | 1,000,000 | 1.280 | 1.219 |

lavapipe (Mesa 26.3.2) on a Ryzen 9 5950X, with `ARGS=--software`:

| Rules |  | Particles | At the start (ms) | After 390 steps (ms) |
| --- | --- | --- | --- | --- |
| Particle life | 2D | 10,000 | 1.002 | 0.996 |
| Particle life | 3D | 10,000 | 1.820 | 2.089 |
| Flock | 2D | 10,000 | 0.995 | 1.274 |
| Flock | 3D | 10,000 | 1.944 | 2.943 |
| Vicsek | 2D | 10,000 | 1.367 | 1.078 |
| Vicsek | 3D | 10,000 | 1.974 | 1.720 |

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
