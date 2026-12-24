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

`make bodies-bench`, 23 December 2026, version 0.14.0, on a Ryzen 9 5950X (16 cores, 32 threads). Each number is the median of three runs. Three quarters of them differ by less than 20% between runs. The shortest steps vary most, by up to 79%:

| Scene |  | Things | 1 thread (ms) | 4 threads (ms) | 8 threads (ms) | 16 threads (ms) | 32 threads (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pyramid | 2D | 1,035 | 0.66 | 0.61 | 0.48 | 0.56 | 0.90 |
| Pyramid | 2D | 10,011 | 15.46 | 4.30 | 3.75 | 3.71 | 4.10 |
| Pile | 2D | 1,000 | 0.57 | 0.58 | 0.59 | 0.63 | 0.92 |
| Pile | 2D | 10,000 | 11.96 | 4.33 | 3.71 | 3.94 | 4.67 |
| Chains | 2D | 1,000 | 1.23 | 1.05 | 0.82 | 1.22 | 1.68 |
| Chains | 2D | 10,000 | 35.26 | 15.27 | 14.13 | 13.69 | 14.25 |
| Jelly | 2D | 10 | 1.22 | 0.76 | 0.82 | 1.61 | 2.23 |
| Jelly | 2D | 100 | 16.80 | 5.76 | 4.79 | 6.21 | 8.33 |
| Pyramid | 3D | 1,035 | 1.61 | 1.00 | 0.82 | 0.86 | 1.06 |
| Pyramid | 3D | 10,011 | 25.32 | 9.94 | 7.85 | 7.01 | 7.94 |
| Pile | 3D | 1,000 | 1.96 | 1.15 | 1.15 | 1.28 | 1.68 |
| Pile | 3D | 10,000 | 36.16 | 13.06 | 10.10 | 9.93 | 11.30 |
| Chains | 3D | 1,000 | 3.00 | 1.60 | 1.65 | 1.87 | 2.13 |
| Chains | 3D | 10,000 | 41.24 | 18.66 | 16.96 | 17.63 | 28.17 |
| Jelly | 3D | 10 | 1.08 | 1.76 | 1.71 | 2.93 | 3.10 |
| Jelly | 3D | 100 | 78.51 | 30.12 | 25.35 | 26.54 | 34.34 |

More than 8 threads rarely help, and Rapier's default, one for each of the 32, is never faster than 8 here. The studio takes 8 at most. Results are the same with any number.

The same command also compares the 8 threads with the GPU, an RTX 4080, in its repeatable mode and with our passes for free spin and for lost contacts. The time ends when the GPU is done. These are also medians of three runs:

| Scene |  | Things | 8 threads (ms) | GPU (ms) |
| --- | --- | --- | --- | --- |
| Pyramid | 2D | 1,035 | 0.31 | 5.57 |
| Pyramid | 2D | 10,011 | 2.85 | 5.70 |
| Pyramid | 2D | 50,086 | 27.39 | 6.40 |
| Pile | 2D | 1,000 | 0.36 | 6.46 |
| Pile | 2D | 10,000 | 2.26 | 7.79 |
| Pile | 2D | 50,000 | 13.23 | 6.63 |
| Pyramid | 3D | 1,035 | 0.68 | 6.96 |
| Pyramid | 3D | 10,011 | 7.85 | 8.15 |
| Pyramid | 3D | 50,086 | 69.43 | 8.44 |
| Pile | 3D | 1,000 | 0.85 | 7.38 |
| Pile | 3D | 10,000 | 12.35 | 8.65 |
| Pile | 3D | 50,000 | 107.44 | 8.82 |

On the GPU the number of things hardly matters up to 50,000, because a step is made of many small passes, and there are as many of them for a small scene.

`enhanced-determinism` costs nothing here. A program that only steps a solid 3D pyramid of 9,455 boxes, with Rapier 0.36.1 and one of its features at a time, took 73 ms for a step without any, 69 ms with `enhanced-determinism`, and 88 ms with `simd8`, which can't be combined with it. With `parallel` it took 21 ms, and 22 ms with `enhanced-determinism` as well.

## Gravity

Orbits that `ferron-gravity` follows with [IAS15](design.md#gravity-ferron-gravity) on one thread, next to leapfrog, the usual simple method, with a fixed step and no relativity.

`make gravity-bench`, 23 December 2026, version 0.15.0, on a Ryzen 9 5950X. Times are the median of three runs, which differ by 3% at most.

The Sun, the planets, the Moon and Pluto for 100 years. For leapfrog, the error is how far Mercury is from where the exact orbit has it. For IAS15 it is how far Mercury ends up from its start after 100 years there and 100 years back:

| Method | Time (ms) | Mercury is off by (km) |
| --- | --- | --- |
| IAS15 | 437 | 0.000044 |
| Leapfrog, steps of 24 h | 8 | 117,349,573 |
| Leapfrog, steps of 6 h | 33 | 16,502,052 |
| Leapfrog, steps of 1 h | 199 | 459,175 |
| Leapfrog, steps of 15 min | 797 | 28,697 |

A comet with an eccentricity of 0.99 for 100 turns. The error is the distance from its true place, in half long axes:

| Method | Time (ms) | Off by |
| --- | --- | --- |
| IAS15 | 20 | 7.3e-13 |
| Leapfrog, 10,000 steps a turn | 13 | 6.7 |
| Leapfrog, 100,000 steps a turn | 129 | 0.18 |
| Leapfrog, 1,000,000 steps a turn | 1,287 | 0.0018 |

The Sun, Jupiter and Saturn for a long time, at about 450,000 steps a second:

| Turns of Jupiter | Relative error of the energy |
| --- | --- |
| 10 | 4.4e-16 |
| 100 | 1.6e-15 |
| 1,000 | 3.8e-15 |
| 10,000 | 1.4e-14 |
| 100,000 | 8.2e-14 |

### Against NASA

The same bodies start where JPL Horizons has them on 1 January 2000 at noon. The table says how many km they are from where Horizons has them 10 and 100 years later, seen from the Sun, and for the Moon from Earth. `cargo test -p ferron-gravity --test planets -- --nocapture` prints it:

| | Newton, 10 years | Newton, 100 years | With relativity, 10 years | With relativity, 100 years |
| --- | --- | --- | --- | --- |
| Mercury | 1,823 | 7,375 | 0.9 | 9.8 |
| Venus | 900 | 9,147 | 0.2 | 0.8 |
| Earth | 612 | 6,113 | 3.2 | 30 |
| Moon | 156 | 1,590 | 197 | 1,996 |
| Mars | 343 | 4,086 | 0.9 | 26 |
| Jupiter | 68 | 465 | 0.6 | 34 |
| Saturn | 19 | 220 | 4.6 | 16 |
| Uranus | 4.0 | 200 | 3.6 | 154 |
| Neptune | 5.5 | 1,000 | 5.2 | 960 |
| Pluto | 5.3 | 759 | 5.2 | 739 |

What is left is what we leave out and NASA counts, such as asteroids, small worlds beyond Neptune, and that Earth isn't a perfect ball and has tides. For the Moon, that matters more than relativity, so it isn't closer to its place with it.

### Many bodies

Steps of `ManyBodies` on the GPU, with the [fast multipole method](design.md#gravity-ferron-gravity) and by adding up each pair. `make gravity-bench`, 23 December 2026, version 0.16.0, on an RTX 4080. Each time is the median of 7 times 3 steps, and the shortest of four runs, because other programs used the card now and then. The two shortest runs differ by a few percent.

How exact the forces are on 131,072 bodies that are spread like a normal distribution, compared with adding up each pair. Half of the bodies are off by less than the number under `Half`, and 99 in 100 by less than the one under `99%`. The opening says how large two groups can be for their distance:

|  | Order | Opening | Time (ms) | Half | 99% |
| --- | --- | --- | --- | --- | --- |
| 2D | each pair | | 14.53 | | |
| 2D | 3 | 0.6 | 0.78 | 1.0% | 9.3% |
| 2D | 3 | 0.8 | 0.63 | 2.1% | 22% |
| 2D | 4 | 0.6 | 0.81 | 0.18% | 1.7% |
| 2D | 4 | 0.8 | 0.65 | 0.49% | 4.3% |
| 2D | 5 | 0.6 | 0.83 | 0.099% | 0.93% |
| 2D | **5** | **0.8** | 0.66 | 0.32% | 3.2% |
| 2D | 6 | 0.6 | 0.88 | 0.023% | 0.26% |
| 2D | 6 | 0.8 | 0.71 | 0.11% | 1.0% |
| 3D | each pair | | 16.53 | | |
| 3D | 3 | 0.6 | 2.32 | 0.15% | 1.7% |
| 3D | 3 | 0.8 | 1.29 | 0.44% | 4.5% |
| 3D | 4 | 0.6 | 2.49 | 0.038% | 0.45% |
| 3D | 4 | 0.8 | 1.38 | 0.14% | 1.6% |
| 3D | 5 | 0.6 | 3.04 | 0.012% | 0.13% |
| 3D | **5** | **0.8** | 1.67 | 0.058% | 0.62% |
| 3D | 6 | 0.6 | 3.87 | 0.0039% | 0.041% |
| 3D | 6 | 0.8 | 2.04 | 0.027% | 0.27% |

The time for a step in ms, with an opening of 0.8. `Even` is a ball that is the same everywhere, `Normal` is the one from above, and `Steep` has ever more bodies towards the middle, as an elliptical galaxy does:

|  | Bodies |  | Each pair | Order 3 | Order 4 | Order 5 |
| --- | --- | --- | --- | --- | --- | --- |
| 2D | 10,000 | Even | 0.24 | 0.37 | 0.39 | 0.40 |
| 2D | 10,000 | Normal | 0.24 | 0.40 | 0.40 | 0.41 |
| 2D | 10,000 | Steep | 0.23 | 0.39 | 0.41 | 0.42 |
| 2D | 30,000 | Even | 1.00 | 0.48 | 0.50 | 0.50 |
| 2D | 30,000 | Normal | 1.01 | 0.52 | 0.52 | 0.54 |
| 2D | 30,000 | Steep | 1.00 | 0.51 | 0.50 | 0.51 |
| 2D | 100,000 | Even | 9.38 | 0.58 | 0.60 | 0.62 |
| 2D | 100,000 | Normal | 9.44 | 0.65 | 0.68 | 0.67 |
| 2D | 100,000 | Steep | 9.46 | 0.62 | 0.65 | 0.66 |
| 2D | 1,000,000 | Even |  | 2.29 | 2.34 | 2.41 |
| 2D | 1,000,000 | Normal |  | 2.48 | 2.51 | 2.63 |
| 2D | 1,000,000 | Steep |  | 2.23 | 2.28 | 2.37 |
| 2D | 4,000,000 | Even |  | 12.12 | 12.37 | 12.64 |
| 2D | 4,000,000 | Normal |  | 12.27 | 13.02 | 12.62 |
| 2D | 4,000,000 | Steep |  | 11.83 | 12.65 | 12.38 |
| 3D | 10,000 | Even | 0.26 | 0.57 | 0.61 | 0.65 |
| 3D | 10,000 | Normal | 0.26 | 0.60 | 0.61 | 0.72 |
| 3D | 10,000 | Steep | 0.26 | 0.91 | 0.89 | 1.04 |
| 3D | 30,000 | Even | 1.12 | 0.79 | 0.80 | 0.84 |
| 3D | 30,000 | Normal | 1.18 | 0.86 | 0.91 | 1.00 |
| 3D | 30,000 | Steep | 1.12 | 1.14 | 1.23 | 1.52 |
| 3D | 100,000 | Even | 10.72 | 1.05 | 1.12 | 1.29 |
| 3D | 100,000 | Normal | 10.75 | 1.25 | 1.29 | 1.49 |
| 3D | 100,000 | Steep | 10.76 | 1.65 | 1.74 | 2.09 |
| 3D | 1,000,000 | Even |  | 5.07 | 5.76 | 6.46 |
| 3D | 1,000,000 | Normal |  | 5.41 | 6.06 | 6.82 |
| 3D | 1,000,000 | Steep |  | 4.89 | 5.43 | 6.54 |
| 3D | 4,000,000 | Even |  | 20.06 | 22.29 | 27.83 |
| 3D | 4,000,000 | Normal |  | 21.68 | 24.04 | 29.75 |
| 3D | 4,000,000 | Steep |  | 20.72 | 23.28 | 28.74 |

Up to about 20,000 bodies it is faster to add up each pair, and up to 40,000 if most of them are in the middle. With a million that would take more than a second for a step. How a million bodies are spread hardly matters, because the tree follows them.
## Fields

One step of each simulation in `ferron-fields`. "Simple" and "wide" are the two [ways to take slopes](design.md#fields-ferron-fields), from one value on each side and from four. Heat takes many stages for each step, and the table has the time of one.

`make fields-bench`, 23 December 2026, version 0.15.0. Other programs kept the machine busy, so these are the medians of ten runs, of which some took several times as long. The errors were the same in all ten.

NVIDIA GeForce RTX 4080, driver 620.85.02:

| Field | Cells | Step (ms) | Billion cells a second |
| --- | --- | --- | --- |
| Sound, simple | 2048 × 2048 | 0.226 | 18.6 |
| Sound, wide | 2048 × 2048 | 0.256 | 16.4 |
| Sound, wide, open edges | 2048 × 2048 | 0.270 | 15.5 |
| Light, simple | 2048 × 2048 | 0.152 | 27.6 |
| Light, wide | 2048 × 2048 | 0.191 | 22.0 |
| Light, wide, open edges | 2048 × 2048 | 0.198 | 21.2 |
| Sound, simple | 256 × 256 × 256 | 1.625 | 10.3 |
| Sound, wide | 256 × 256 × 256 | 1.586 | 10.6 |
| Sound, wide, open edges | 256 × 256 × 256 | 2.054 | 8.2 |
| Light, simple | 256 × 256 × 256 | 2.258 | 7.4 |
| Light, wide | 256 × 256 × 256 | 2.362 | 7.1 |
| Light, wide, open edges | 256 × 256 × 256 | 3.375 | 5.0 |
| Heat, one stage | 2048 × 2048 | 0.193 | 21.7 |
| Heat, one stage | 256 × 256 × 256 | 0.928 | 18.1 |
| Shallow water, simple | 2048 × 2048 | 1.258 | 3.3 |
| Shallow water, sharp | 2048 × 2048 | 2.265 | 1.9 |
| Deep water | 2048 × 2048 | 0.982 | 4.3 |

lavapipe (Mesa 26.3.2) on a Ryzen 9 5950X, with `ARGS=--software`, from a single run on the busy machine:

| Field | Cells | Step (ms) | Billion cells a second |
| --- | --- | --- | --- |
| Sound, simple | 256 × 256 | 0.274 | 0.24 |
| Sound, wide | 256 × 256 | 0.551 | 0.12 |
| Sound, wide, open edges | 256 × 256 | 0.513 | 0.13 |
| Light, simple | 256 × 256 | 0.445 | 0.15 |
| Light, wide | 256 × 256 | 0.676 | 0.10 |
| Light, wide, open edges | 256 × 256 | 0.672 | 0.10 |
| Sound, simple | 48 × 48 × 48 | 0.463 | 0.24 |
| Sound, wide | 48 × 48 × 48 | 1.080 | 0.10 |
| Sound, wide, open edges | 48 × 48 × 48 | 1.157 | 0.10 |
| Light, simple | 48 × 48 × 48 | 0.999 | 0.11 |
| Light, wide | 48 × 48 × 48 | 2.541 | 0.04 |
| Light, wide, open edges | 48 × 48 × 48 | 3.107 | 0.04 |
| Heat, one stage | 256 × 256 | 0.353 | 0.19 |
| Heat, one stage | 48 × 48 × 48 | 0.994 | 0.11 |
| Shallow water, simple | 256 × 256 | 0.549 | 0.12 |
| Shallow water, sharp | 256 × 256 | 1.546 | 0.04 |
| Deep water | 256 × 256 | 1.565 | 0.04 |

How the better methods compare with the simple ones, on the RTX 4080:

A wave that goes 12 times its length, in a square 128 waves wide or a cube 32 waves wide. The error is how far it is from where it should be, as a part of the way, for the worse of two directions:

|  | Slopes | Cells in a wave | Million cells | Steps | Off by | Time (ms) |
| 2D | simple | 8 | 1.0 | 170 | 1.78% | 5 |
| 2D | simple | 12 | 2.4 | 255 | 0.78% | 14 |
| 2D | simple | 16 | 4.2 | 339 | 0.44% | 76 |
| 2D | simple | 24 | 9.4 | 509 | 0.19% | 437 |
| 2D | simple | 32 | 16.8 | 678 | 0.11% | 879 |
| 2D | wide, for 2.5 cells and more | 3 | 0.1 | 103 | 0.40% | 2 |
| 2D | wide, for 4 cells and more | 4 | 0.3 | 137 | 0.34% | 4 |
| 2D | wide, for 5 cells and more | 5 | 0.4 | 171 | 0.21% | 4 |
| 2D | wide, for 6 cells and more | 6 | 0.6 | 205 | 0.15% | 6 |
| 3D | simple | 6 | 7.1 | 154 | 3.64% | 130 |
| 3D | simple | 8 | 16.8 | 205 | 2.04% | 330 |
| 3D | simple | 12 | 56.6 | 308 | 0.90% | 1,732 |
| 3D | wide, for 2.5 cells and more | 3 | 0.9 | 124 | 0.37% | 13 |
| 3D | wide, for 4 cells and more | 4 | 2.1 | 165 | 0.31% | 23 |
| 3D | wide, for 5 cells and more | 5 | 4.1 | 206 | 0.20% | 114 |
| 3D | wide, for 6 cells and more | 6 | 7.1 | 247 | 0.14% | 230 |

On lavapipe, in a smaller space, 3 cells for each wave with wide slopes took 17 ms in 2D, and 16 with simple ones 83 ms. In 3D it was 32 ms, against 483 ms for 12 cells.

A spot that is one degree warmer spreads next to a metal ball, on 128 × 128 cells. The error is the largest difference from 1,600 steps of RKG2:

| Steps by | Steps | Passes | Off by at most | Time (ms) |
| --- | --- | --- | --- | --- |
| Simple (Euler) | 128 | 32,128 | 4.4e-5 | 94.3 |
| RKL2 | 2 | 506 | 5.7e-2 | 1.9 |
| RKL2 | 8 | 1,016 | 7.3e-4 | 3.5 |
| RKL2 | 32 | 2,016 | 2.5e-5 | 7.2 |
| RKL2 | 128 | 4,224 | 1.3e-5 | 15.7 |
| RKG2(3/2) | 2 | 618 | 2.7e-2 | 2.1 |
| RKG2(3/2) | 8 | 1,240 | 4.8e-4 | 4.2 |
| RKG2(3/2) | 32 | 2,464 | 1.7e-5 | 8.4 |
| RKG2(3/2) | 128 | 4,992 | 1.1e-5 | 18.4 |

Water that sways in a bowl, after two turns. The error is how much of the water is in the wrong place:

| Flow | Cells | Steps | Off by | Time (ms) |
| --- | --- | --- | --- | --- |
| simple | 64 × 64 | 697 | 57.47% | 6.2 |
| simple | 128 × 128 | 1,393 | 33.80% | 13.9 |
| simple | 256 × 256 | 2,786 | 17.75% | 43.8 |
| simple | 512 × 512 | 5,572 | 8.87% | 205.2 |
| simple | 1024 × 1024 | 11,144 | 4.34% | 1,413.9 |
| sharp | 32 × 32 | 349 | 25.91% | 6.2 |
| sharp | 64 × 64 | 697 | 6.45% | 11.8 |
| sharp | 128 × 128 | 1,393 | 1.68% | 24.9 |
| sharp | 256 × 256 | 2,786 | 0.63% | 68.0 |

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
