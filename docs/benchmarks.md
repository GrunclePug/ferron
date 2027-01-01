# Benchmarks

Measured on our own machines, with the command that produced each table. Times are the median of several runs. Nobody has measured an integrated GPU yet.

## Grid

Building a grid with `ferron-grid`, and then searching it: for every particle, count the neighbours within the radius. The search stands in for the forces of a simulation, which do at least as much work for each pair. The box has one cell for each 4 particles, and the particles crowd together in part of it until each cell they fill holds the number shown.

`make grid-bench`, 28 December 2026, version 0.35.0.

NVIDIA GeForce RTX 4080, driver 620.85.02:

|  | Particles | In each cell | Build (ms) | Search (ms) |
| --- | --- | --- | --- | --- |
| 2D | 1,000,000 | 2 | 0.062 | 0.117 |
| 3D | 1,000,000 | 2 | 0.059 | 0.274 |
| 2D | 1,000,000 | 8 | 0.063 | 0.175 |
| 3D | 1,000,000 | 8 | 0.061 | 0.542 |
| 2D | 1,000,000 | 32 | 0.085 | 0.469 |
| 3D | 1,000,000 | 34 | 0.080 | 1.628 |
| 2D | 1,000,000 | 129 | 0.105 | 1.596 |
| 3D | 1,000,000 | 125 | 0.100 | 5.249 |
| 2D | 1,000,000 | 977 | 0.426 | 10.078 |
| 3D | 1,000,000 | 1,000 | 0.384 | 34.076 |
| 2D | 100,000 | 100,000 | 4.382 | 17.528 |
| 3D | 100,000 | 100,000 | 4.401 | 22.188 |

lavapipe (Mesa 26.3.2) on a Ryzen 9 5950X, with `ARGS=--software`:

|  | Particles | In each cell | Build (ms) | Search (ms) |
| --- | --- | --- | --- | --- |
| 2D | 100,000 | 2 | 0.665 | 1.646 |
| 3D | 100,000 | 2 | 0.592 | 4.359 |
| 2D | 100,000 | 8 | 0.528 | 3.421 |
| 3D | 100,000 | 8 | 0.545 | 8.668 |
| 2D | 100,000 | 32 | 0.687 | 9.705 |
| 3D | 100,000 | 30 | 0.643 | 23.007 |
| 2D | 10,000 | 10,000 | 5.776 | 24.432 |
| 3D | 10,000 | 10,000 | 5.778 | 32.254 |

Neighbouring cells along x are next to each other in memory, so the search walks them as one range instead of three. In version 0.9.0, which took them one by one, the search took 8% to 72% longer on the RTX 4080, and up to 82% longer on lavapipe.

## Surfaces from particles

Ways to turn the particles of a liquid into a surface on a grid, for `surface` in `ferron-grid`. [The design](design.md#surfaces-from-particles-ferron-grid) says what each does, and why it uses two widths. Lengths are in particle spacings, and the nodes are 0.7 apart unless the table says something else. The command prints all methods at 1, 0.7 and 0.5.

The pool is 12 particles deep. The wave is 16 long and 2 high from its middle, the ripple 8 long and 0.7 high. Sheets have 1 to 3 layers, balls a radius of 8, 3 and 1.5, and the jet 1.5. A single particle is a drop. All particles come out of `ferron-fluids`, at rest or, for the jet, before it falls apart.

`make surface-bench`, 24 December 2026, version 0.23.0, NVIDIA GeForce RTX 4080, driver 620.85.02.

Error of the normals in degrees, the root of the mean square. "Lost" means that there was no surface within 1.5 spacings:

| Method | Nodes | pool | wave | ripple | sheet 1 | sheet 2 | sheet 3 | ball | drop 3 | drop 1.5 | drop | jet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fullness | 0.7 | 1.07 | 1.37 | 1.93 | 1.73 | 0.70 | 0.74 | 6.14 | 6.29 | 4.10 | lost | 7.92 |
| Mean place | 0.7 | 0.78 | 1.77 | 3.03 | 0.78 | 0.74 | 0.70 | 4.96 | 4.39 | 4.41 | 1.77 | 8.97 |
| Mean place, hollows fixed | 0.7 | 1.28 | 2.41 | 3.29 | 1.27 | 1.10 | 1.08 | 7.34 | 5.75 | 4.68 | 1.77 | 11.66 |
| Mean place, 5 rounds | 0.7 | 0.68 | 1.62 | 2.66 | 0.67 | 0.62 | 0.63 | 4.76 | 4.35 | 4.03 | 2.39 | 7.83 |
| Mean place, 20 rounds | 0.7 | 0.55 | 1.59 | 2.74 | 0.49 | 0.47 | 0.51 | 4.37 | 3.79 | 3.07 | lost | 6.27 |
| Fullness, 5 rounds | 0.7 | 0.87 | 1.12 | 2.09 | 1.57 | 0.53 | 0.59 | 5.58 | 5.62 | 3.48 | lost | 7.17 |
| Anisotropic | 0.7 | 0.13 | 5.61 | 10.26 | 0.14 | 0.09 | 0.06 | 5.10 | 7.12 | 8.38 | 3.63 | 9.55 |
| Counting | 0.7 | 3.75 | 4.20 | 6.70 | lost | 6.21 | 4.50 | 5.65 | 5.07 | 9.04 | lost | lost |
| **Two widths** | 1 | 0.41 | 1.85 | 4.51 | 1.44 | 0.38 | 1.12 | 3.48 | 2.33 | 4.01 | 2.12 | 7.30 |
| **Two widths** | 0.7 | 0.46 | 1.37 | 3.47 | 2.46 | 0.48 | 0.87 | 3.82 | 2.73 | 5.46 | 1.64 | 8.79 |
| **Two widths** | 0.5 | 0.49 | 1.28 | 3.03 | 2.11 | 0.49 | 0.98 | 4.16 | 3.08 | 6.07 | 1.61 | 10.66 |

Error of the volume in percent:

| Method | Nodes | pool | wave | ripple | sheet 1 | sheet 2 | sheet 3 | ball | drop 3 | drop 1.5 | drop | jet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fullness | 0.7 | +0.7 | -0.2 | -0.3 | -13.1 | -3.1 | -0.7 | -1.3 | -11.1 | -34.9 | -100.0 | -39.2 |
| Mean place | 0.7 | +3.7 | +4.7 | +4.2 | +40.6 | +22.7 | +11.2 | +1.4 | -7.4 | -36.1 | -28.2 | +21.2 |
| Mean place, hollows fixed | 0.7 | +2.7 | +3.1 | +2.7 | +29.8 | +22.7 | +11.0 | -0.9 | -9.8 | -36.5 | -28.2 | +6.9 |
| Mean place, 5 rounds | 0.7 | +3.7 | +4.4 | +4.0 | +40.4 | +22.7 | +11.0 | +1.2 | -7.9 | -37.1 | -62.5 | +19.7 |
| Mean place, 20 rounds | 0.7 | +3.7 | +3.9 | +3.6 | +40.2 | +22.7 | +11.0 | +0.4 | -10.0 | -41.0 | -100.0 | +15.7 |
| Fullness, 5 rounds | 0.7 | +0.7 | -0.2 | -0.2 | -16.8 | +0.6 | -0.7 | -1.4 | -11.5 | -37.0 | -100.0 | -40.2 |
| Anisotropic | 0.7 | -3.6 | -3.4 | -2.9 | +92.3 | -3.6 | -29.9 | -12.3 | -37.8 | +17.4 | +178.7 | +18.6 |
| Counting | 0.7 | -1.0 | -0.2 | -0.2 | -100.0 | -12.6 | +2.0 | -5.2 | -28.8 | -84.0 | -100.0 | -100.0 |
| **Two widths** | 1 | +0.0 | -0.2 | -0.2 | +24.6 | +25.0 | +7.3 | +1.0 | +0.6 | -22.6 | -3.1 | -10.1 |
| **Two widths** | 0.7 | +0.8 | -0.0 | -0.0 | +10.7 | +14.3 | +10.7 | +1.1 | +0.8 | -11.1 | -1.9 | -5.4 |
| **Two widths** | 0.5 | -0.3 | -0.2 | -0.3 | +14.1 | +18.6 | +5.3 | +1.1 | +0.6 | -8.6 | -1.4 | -2.7 |

How much the surface changes from one picture to the next, at 60 pictures a second. At rest it is the pool, whose particles still move a little. The moving one is the wave, with all of its particles pushed along by about a quarter of a node distance for each picture:

| Method | Nodes | Height at rest | Normal at rest | Height moving | Normal moving |
| --- | --- | --- | --- | --- | --- |
| Fullness | 0.7 | 0.0038 | 0.12 | 0.0072 | 0.32 |
| Mean place | 0.7 | 0.0039 | 0.10 | 0.0070 | 0.28 |
| Mean place, hollows fixed | 0.7 | 0.0039 | 0.13 | 0.0118 | 1.08 |
| Mean place, 5 rounds | 0.7 | 0.0037 | 0.09 | 0.0074 | 0.26 |
| Mean place, 20 rounds | 0.7 | 0.0035 | 0.08 | 0.0076 | 0.27 |
| Fullness, 5 rounds | 0.7 | 0.0038 | 0.11 | 0.0067 | 0.22 |
| Anisotropic | 0.7 | 0.0014 | 0.02 | 0.0434 | 1.62 |
| Counting | 0.7 | 0.0232 | 1.20 | 0.0962 | 5.85 |
| **Two widths** | 1 | 0.0047 | 0.07 | 0.0124 | 0.45 |
| **Two widths** | 0.7 | 0.0043 | 0.07 | 0.0047 | 0.18 |
| **Two widths** | 0.5 | 0.0041 | 0.09 | 0.0024 | 0.10 |

Two widths on matter at rest in a tank, water with a ball in it and blocks of sand and jelly. Gaps are places on the walls and the ball, 1.5 or more below the surface, that aren't wet. Hidden air is nodes in the air that can't be reached from above:

| Matter | Nodes | Gaps on walls and solids | Hidden air | Climbs walls by | Rough | Rough along walls |
| --- | --- | --- | --- | --- | --- | --- |
| Water around a ball | 1 | 0 of 12731 | 0 nodes | +0.094 | 0.059 | 0.132 |
| Water around a ball | 0.7 | 0 of 12731 | 0 nodes | +0.105 | 0.050 | 0.085 |
| Water around a ball | 0.5 | 0 of 12731 | 0 nodes | +0.089 | 0.052 | 0.081 |
| Sand | 1 | 0 of 12000 | 0 nodes | -0.031 | 0.067 | 0.092 |
| Sand | 0.7 | 0 of 12000 | 0 nodes | -0.060 | 0.061 | 0.068 |
| Sand | 0.5 | 0 of 12000 | 0 nodes | -0.060 | 0.060 | 0.093 |
| Jelly | 1 | 0 of 12000 | 0 nodes | -0.125 | 0.056 | 0.100 |
| Jelly | 0.7 | 0 of 12000 | 0 nodes | -0.090 | 0.058 | 0.108 |
| Jelly | 0.5 | 0 of 12000 | 0 nodes | -0.070 | 0.060 | 0.077 |

Time in milliseconds for a splash that fills a quarter of a tank. Nodes 0.5 apart would need more than 256 along each side with 986,000 particles:

| Method | 60,000, nodes at 1 | 0.7 | 0.5 | 986,000, nodes at 1 | 0.7 |
| --- | --- | --- | --- | --- | --- |
| Fullness | 0.25 | 0.42 | 0.87 | 1.63 | 3.33 |
| Mean place | 0.27 | 0.47 | 1.02 | 1.78 | 3.60 |
| Mean place, hollows fixed | 0.19 | 0.27 | 0.48 | 0.94 | 1.93 |
| Mean place, 5 rounds | 0.40 | 0.64 | 1.20 | 2.31 | 5.04 |
| Mean place, 20 rounds | 0.64 | 0.93 | 2.12 | 3.47 | 10.00 |
| Fullness, 5 rounds | 0.35 | 0.56 | 1.36 | 1.95 | 4.76 |
| Anisotropic | 5.04 | 8.44 | 38.16 | 45.99 | 102.50 |
| Counting | 0.24 | 0.44 | 1.18 | 1.86 | 4.92 |
| **Two widths** | 0.16 | 0.24 | 0.40 | 0.77 | 1.42 |
| **Two widths**, with colours and velocities | 0.48 | 0.42 | 0.52 | 1.67 | 2.10 |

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

Steps of `ManyBodies` on the GPU, with the [fast multipole method](design.md#gravity-ferron-gravity) and by adding up each pair. `make gravity-bench`, 28 December 2026, version 0.36.0, on an RTX 4080. Each time is the median of 7 times 3 steps, and the shortest of four runs.

How exact the forces are on 131,072 bodies that are spread like a normal distribution, compared with adding up each pair. Half of the bodies are off by less than the number under `Half`, and 99 in 100 by less than the one under `99%`. The opening says how large two groups can be for their distance:

|  | Order | Opening | Time (ms) | Half | 99% |
| --- | --- | --- | --- | --- | --- |
| 2D | each pair |  | 13.52 |  |  |
| 2D | 3 | 0.6 | 0.66 | 1.0% | 9.3% |
| 2D | 3 | 0.8 | 0.53 | 2.1% | 22% |
| 2D | 4 | 0.6 | 0.71 | 0.18% | 1.7% |
| 2D | 4 | 0.8 | 0.54 | 0.49% | 4.3% |
| 2D | 5 | 0.6 | 0.75 | 0.099% | 0.93% |
| 2D | **5** | **0.8** | 0.59 | 0.32% | 3.2% |
| 2D | 6 | 0.6 | 0.79 | 0.023% | 0.26% |
| 2D | 6 | 0.8 | 0.63 | 0.11% | 1.0% |
| 3D | each pair |  | 16.01 |  |  |
| 3D | 3 | 0.6 | 2.12 | 0.15% | 1.7% |
| 3D | 3 | 0.8 | 1.14 | 0.44% | 4.5% |
| 3D | 4 | 0.6 | 2.26 | 0.038% | 0.45% |
| 3D | 4 | 0.8 | 1.25 | 0.14% | 1.6% |
| 3D | 5 | 0.6 | 2.70 | 0.012% | 0.13% |
| 3D | **5** | **0.8** | 1.49 | 0.058% | 0.62% |
| 3D | 6 | 0.6 | 3.74 | 0.0039% | 0.041% |
| 3D | 6 | 0.8 | 1.94 | 0.027% | 0.27% |

The time for a step in ms, with an opening of 0.8. `Even` is a ball that is the same everywhere, `Normal` is the one from above, and `Steep` has ever more bodies towards the middle, as an elliptical galaxy does:

|  | Bodies |  | Each pair | Order 3 | Order 4 | Order 5 |
| --- | --- | --- | --- | --- | --- | --- |
| 2D | 10,000 | Even | 0.22 | 0.31 | 0.32 | 0.34 |
| 2D | 10,000 | Normal | 0.22 | 0.32 | 0.33 | 0.35 |
| 2D | 10,000 | Steep | 0.21 | 0.31 | 0.33 | 0.35 |
| 2D | 30,000 | Even | 0.92 | 0.41 | 0.42 | 0.44 |
| 2D | 30,000 | Normal | 0.92 | 0.41 | 0.43 | 0.44 |
| 2D | 30,000 | Steep | 0.92 | 0.41 | 0.42 | 0.44 |
| 2D | 100,000 | Even | 8.67 | 0.51 | 0.52 | 0.55 |
| 2D | 100,000 | Normal | 8.69 | 0.53 | 0.55 | 0.57 |
| 2D | 100,000 | Steep | 8.72 | 0.52 | 0.55 | 0.57 |
| 2D | 1,000,000 | Even |  | 2.13 | 2.17 | 2.26 |
| 2D | 1,000,000 | Normal |  | 2.17 | 2.23 | 2.32 |
| 2D | 1,000,000 | Steep |  | 2.05 | 2.11 | 2.20 |
| 2D | 4,000,000 | Even |  | 11.75 | 11.89 | 12.15 |
| 2D | 4,000,000 | Normal |  | 11.78 | 12.02 | 12.22 |
| 2D | 4,000,000 | Steep |  | 11.47 | 11.70 | 11.87 |
| 3D | 10,000 | Even | 0.24 | 0.46 | 0.49 | 0.55 |
| 3D | 10,000 | Normal | 0.24 | 0.52 | 0.54 | 0.60 |
| 3D | 10,000 | Steep | 0.24 | 0.79 | 0.78 | 0.88 |
| 3D | 30,000 | Even | 1.08 | 0.65 | 0.64 | 0.74 |
| 3D | 30,000 | Normal | 1.08 | 0.75 | 0.78 | 0.88 |
| 3D | 30,000 | Steep | 1.08 | 1.01 | 1.08 | 1.33 |
| 3D | 100,000 | Even | 10.34 | 0.92 | 0.96 | 1.12 |
| 3D | 100,000 | Normal | 10.32 | 1.06 | 1.12 | 1.31 |
| 3D | 100,000 | Steep | 10.32 | 1.38 | 1.49 | 1.78 |
| 3D | 1,000,000 | Even |  | 4.50 | 4.97 | 5.97 |
| 3D | 1,000,000 | Normal |  | 4.78 | 5.26 | 6.30 |
| 3D | 1,000,000 | Steep |  | 4.39 | 4.93 | 6.00 |
| 3D | 4,000,000 | Even |  | 19.45 | 21.11 | 25.07 |
| 3D | 4,000,000 | Normal |  | 20.91 | 22.66 | 26.55 |
| 3D | 4,000,000 | Steep |  | 19.97 | 21.73 | 25.71 |

Up to about 20,000 bodies it is faster to add up each pair, and up to about 35,000 if most of them are in the middle. With a million that would take more than a second for a step. How a million bodies are spread hardly matters, because the tree follows them.
## Fields

One step of each simulation in `ferron-fields`. "Simple" and "wide" are the two [ways to take slopes](design.md#fields-ferron-fields), from one value on each side and from four. Heat takes many stages for each step, and the table has the time of one.

`make fields-bench`, 23 December 2026, version 0.22.0, and heat on the RTX 4080 on 24 December with version 0.25.0. Each time is the median of three runs with only the desktop running. The errors were the same in all three.

NVIDIA GeForce RTX 4080, driver 620.85.02:

| Field | Cells | Step (ms) | Billion cells a second |
| --- | --- | --- | --- |
| Sound, simple | 2048 × 2048 | 0.248 | 16.9 |
| Sound, wide | 2048 × 2048 | 0.269 | 15.6 |
| Sound, wide, open edges | 2048 × 2048 | 0.287 | 14.6 |
| Light, simple | 2048 × 2048 | 0.163 | 25.7 |
| Light, wide | 2048 × 2048 | 0.197 | 21.2 |
| Light, wide, open edges | 2048 × 2048 | 0.212 | 19.8 |
| Sound, simple | 256 × 256 × 256 | 1.580 | 10.6 |
| Sound, wide | 256 × 256 × 256 | 1.662 | 10.1 |
| Sound, wide, open edges | 256 × 256 × 256 | 2.114 | 7.9 |
| Light, simple | 256 × 256 × 256 | 2.300 | 7.3 |
| Light, wide | 256 × 256 × 256 | 2.243 | 7.5 |
| Light, wide, open edges | 256 × 256 × 256 | 3.408 | 4.9 |
| Heat, one stage | 2048 × 2048 | 0.151 | 27.8 |
| Heat, one stage | 256 × 256 × 256 | 0.819 | 20.5 |
| Shallow water, simple | 2048 × 2048 | 1.240 | 3.4 |
| Shallow water, sharp | 2048 × 2048 | 2.256 | 1.9 |
| Deep water | 2048 × 2048 | 0.932 | 4.5 |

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
| --- | --- | --- | --- | --- | --- | --- |
| 2D | simple | 8 | 1.0 | 170 | 1.78% | 5 |
| 2D | simple | 12 | 2.4 | 255 | 0.78% | 13 |
| 2D | simple | 16 | 4.2 | 339 | 0.44% | 84 |
| 2D | simple | 24 | 9.4 | 509 | 0.19% | 438 |
| 2D | simple | 32 | 16.8 | 678 | 0.11% | 863 |
| 2D | wide, for 2.5 cells and more | 3 | 0.1 | 103 | 0.40% | 1 |
| 2D | wide, for 4 cells and more | 4 | 0.3 | 137 | 0.34% | 2 |
| 2D | wide, for 5 cells and more | 5 | 0.4 | 171 | 0.21% | 4 |
| 2D | wide, for 6 cells and more | 6 | 0.6 | 205 | 0.15% | 6 |
| 3D | simple | 6 | 7.1 | 154 | 3.64% | 133 |
| 3D | simple | 8 | 16.8 | 205 | 2.04% | 328 |
| 3D | simple | 12 | 56.6 | 308 | 0.90% | 1,798 |
| 3D | wide, for 2.5 cells and more | 3 | 0.9 | 124 | 0.37% | 13 |
| 3D | wide, for 4 cells and more | 4 | 2.1 | 165 | 0.31% | 24 |
| 3D | wide, for 5 cells and more | 5 | 4.1 | 206 | 0.20% | 120 |
| 3D | wide, for 6 cells and more | 6 | 7.1 | 247 | 0.14% | 241 |

On lavapipe, in a smaller space, 3 cells for each wave with wide slopes took 17 ms in 2D, and 16 with simple ones 83 ms. In 3D it was 32 ms, against 483 ms for 12 cells.

A spot that is one degree warmer spreads next to a metal ball, on 128 × 128 cells. The error is the largest difference from 1,600 steps of RKG2:

| Steps by | Steps | Passes | Off by at most | Time (ms) |
| --- | --- | --- | --- | --- |
| Simple (Euler) | 128 | 32,128 | 4.4e-5 | 99.8 |
| RKL2 | 2 | 506 | 5.7e-2 | 1.8 |
| RKL2 | 8 | 1,016 | 7.3e-4 | 3.6 |
| RKL2 | 32 | 2,016 | 2.5e-5 | 7.1 |
| RKL2 | 128 | 4,224 | 1.3e-5 | 15.7 |
| RKG2(3/2) | 2 | 618 | 2.7e-2 | 1.9 |
| RKG2(3/2) | 8 | 1,240 | 4.8e-4 | 3.9 |
| RKG2(3/2) | 32 | 2,464 | 1.7e-5 | 8.0 |
| RKG2(3/2) | 128 | 4,992 | 1.1e-5 | 17.2 |

Water that sways in a bowl, after two turns. The error is how much of the water is in the wrong place:

| Flow | Cells | Steps | Off by | Time (ms) |
| --- | --- | --- | --- | --- |
| simple | 64 × 64 | 697 | 57.47% | 5.5 |
| simple | 128 × 128 | 1,393 | 33.80% | 12.8 |
| simple | 256 × 256 | 2,786 | 17.75% | 39.7 |
| simple | 512 × 512 | 5,572 | 8.87% | 198.9 |
| simple | 1024 × 1024 | 11,144 | 4.34% | 1,529.1 |
| sharp | 32 × 32 | 349 | 25.91% | 5.7 |
| sharp | 64 × 64 | 697 | 6.45% | 11.8 |
| sharp | 128 × 128 | 1,393 | 1.68% | 23.8 |
| sharp | 256 × 256 | 2,786 | 0.63% | 68.7 |

### Strong and fast light

One step of light in matter that fills the whole grid, with closed edges and wide slopes, and one step ahead of a beam. What each kind of matter does is in the [design](design.md#strong-and-fast-light-ferron-fields).

`make fields-bench`, 25 December 2026, version 0.26.0, on an RTX 4080 with driver 620.85.02. The machine was busy that day. These are from the only run in which nothing else used the card from start to end, so they are less sure than the others:

| Field | Cells | Step (ms) | Billion cells a second |
| --- | --- | --- | --- |
| Light, glass | 2048 × 2048 | 0.203 | 20.7 |
| Light, glass with a pole | 2048 × 2048 | 0.444 | 9.4 |
| Light, an index that grows | 2048 × 2048 | 0.207 | 20.3 |
| Light, an index that grows late | 2048 × 2048 | 0.424 | 9.9 |
| Light, an index that changes | 2048 × 2048 | 0.214 | 19.6 |
| Light, atoms | 2048 × 2048 | 0.601 | 7.0 |
| Light, atoms that glow | 2048 × 2048 | 0.603 | 7.0 |
| Light, slanted crystal | 2048 × 2048 | 0.525 | 8.0 |
| Light, slanted in both fields | 2048 × 2048 | 0.883 | 4.8 |
| Light, nothing, with a box that measures forces | 2048 × 2048 | 0.234 | 17.9 |
| Light, glass | 256 × 256 × 256 | 2.086 | 8.0 |
| Light, glass with a pole | 256 × 256 × 256 | 3.414 | 4.9 |
| Light, an index that grows | 256 × 256 × 256 | 4.314 | 3.9 |
| Light, an index that grows late | 256 × 256 × 256 | 5.723 | 2.9 |
| Light, an index that changes | 256 × 256 × 256 | 2.111 | 7.9 |
| Light, atoms | 256 × 256 × 256 | 5.742 | 2.9 |
| Light, atoms that glow | 256 × 256 × 256 | 5.384 | 3.1 |
| Light, slanted crystal | 256 × 256 × 256 | 4.334 | 3.9 |
| Light, slanted in both fields | 256 × 256 × 256 | 6.605 | 2.5 |
| Light, nothing, with a box that measures forces | 256 × 256 × 256 | 2.844 | 5.9 |
| Beam | 512 × 512 | 0.136 | 1.9 |
| Beam | 1024 × 1024 | 0.402 | 2.6 |
| Beam | 2048 × 2048 | 1.388 | 3.0 |

Matter that isn't on the map costs nothing. In the same run a step of light with simple slopes took 0.117 ms with 2048 × 2048 cells and 2.06 ms with 256 × 256 × 256. Before this matter was built, the same card took 0.122 ms and 2.19 ms. Four runs of the old and the new program in turn, on the busy card, were equal within the noise as well. 36 results of light and one of sound are the same to the last bit, on the card and on lavapipe.

## Airflow

Steps of `ferron-fluids::air`, and how close its results are to exact or published ones. The [design](design.md#fluids-ferron-fluids) says what the kinds of collisions are, and has the sources with their numbers. Lengths are in cells.

`make air-bench`, 23 December 2026, on an NVIDIA GeForce RTX 4080, driver 620.85.02. `ARGS=waves`, for example, only measures one part. Times come from the GPU's own clock, with version 0.22.0, and the rest was measured with version 0.15.0.

Millions of cells that take a step in a second, in a box of 2,048 x 2,048 cells in 2D and 192 x 192 x 192 in 3D (`ARGS=speed`). Each number is the median of three runs with only the desktop running:

| Collisions | 2D, 32 bits | 3D, 32 bits | 2D, 16 bits | 3D, 16 bits |
| --- | --- | --- | --- | --- |
| `OneRate` | 7,437 | 2,402 | 11,432 | 4,819 |
| `TwoRates` | 7,179 | 2,406 | 14,850 | 1,761 |
| `CentralMoments` | 7,228 | 2,471 | 7,400 | 4,825 |
| `Regularized` | 7,508 | 2,386 | 11,064 | 4,805 |
| `Cumulants` | 7,284 | 2,374 | 8,063 | 4,771 |
| `Sharp` | 7,523 | 2,372 | 14,619 | 4,677 |

Memory is the limit, so half the bits give nearly twice the speed. In 2D, `Sharp` is the same as `Cumulants`. With 16 bits in 2D, the speed jumps between 7,000 and 14,900 from run to run, whatever the kind, so the differences in that column mean nothing. We haven't found out why. `TwoRates` in 3D with 16 bits was as slow in every run.

What bodies and pushes cost, in a box of 192 x 192 x 192 cells with 16 bits (`ARGS=bodies`):

| What | Time (ms) |
| --- | --- |
| A step | 1.60 |
| Finding out where 1 block is now | 0.95 |
| The same for 8 blocks | 1.29 |
| The same for 64 blocks | 4.56 |
| A step with a push for every cell | 1.60 |

**Eddies that fade** until half of their speed is left (`ARGS=waves`). The table says how far the velocity is from the exact one. The viscosity is 0.002 in 2D and 0.02 in 3D, and wind moves 0.1 cells in a step along each axis:

| Collisions | Bits |  | Wind | 16 cells | 32 cells | 64 cells |
| --- | --- | --- | --- | --- | --- | --- |
| `OneRate` | 32 | 2D | no | 0.049% | 0.037% | 0.16% |
| `TwoRates` | 32 | 2D | no | 4.9% | 0.26% | 0.032% |
| `CentralMoments` | 32 | 2D | no | 0.097% | 0.0041% | 0.00072% |
| `Regularized` | 32 | 2D | no | 0.097% | 0.0056% | 0.00095% |
| `Cumulants` | 32 | 2D | no | 0.093% | 0.0056% | 0.00095% |
| `Cumulants` | 16 | 2D | no | 0.097% | 0.23% | 0.1% |
| `OneRate` | 32 | 2D | yes | 74% | 37% | 7.6% |
| `TwoRates` | 32 | 2D | yes | 140% | 84% | blew up |
| `CentralMoments` | 32 | 2D | yes | 73% | 38% | 19% |
| `Regularized` | 32 | 2D | yes | 73% | 38% | 19% |
| `Cumulants` | 32 | 2D | yes | 73% | 38% | 19% |
| `Cumulants` | 16 | 2D | yes | 72% | 38% | 19% |
| `OneRate` | 32 | 3D | no | 0.95% | 0.22% | 0.022% |
| `TwoRates` | 32 | 3D | no | 0.4% | 0.1% | 0.032% |
| `CentralMoments` | 32 | 3D | no | 0.76% | 0.18% | 0.045% |
| `Regularized` | 32 | 3D | no | 0.76% | 0.18% | 0.045% |
| `Cumulants` | 32 | 3D | no | 0.76% | 0.18% | 0.045% |
| `Sharp` | 32 | 3D | no | 0.15% | 0.016% | 0.0028% |
| `Cumulants` | 16 | 3D | no | 0.76% | 0.18% | 0.046% |
| `OneRate` | 32 | 3D | yes | 0.92% | 0.33% | 2.2% |
| `TwoRates` | 32 | 3D | yes | 17% | 8.3% | 4.1% |
| `CentralMoments` | 32 | 3D | yes | 0.73% | 0.18% | 0.046% |
| `Regularized` | 32 | 3D | yes | 0.73% | 0.18% | 0.046% |
| `Cumulants` | 32 | 3D | yes | 0.73% | 0.18% | 0.046% |
| `Sharp` | 32 | 3D | yes | 0.23% | 0.24% | 0.15% |
| `Cumulants` | 16 | 3D | yes | 0.73% | 0.33% | 0.61% |

In 2D with wind, the air goes through the box 7, 14 and 28 times until then. The eddies come 1.2%, 0.3% and 0.08% slower, which is what a calculation for small waves says, too, and that adds up on the way. In 3D the waves run along the axes, where they don't lag. `Sharp` needs a third direction, so it is not in the rows for 2D.

**Eddies that break up** (Taylor and Green, Reynolds number 1,600, `ARGS=breakup`). The largest difference of the energy from a run with 256 cells along each axis, as a part of the energy at the start, and when it falls fastest and how fast:

| Collisions | Bits | Cells | Off by | Fastest at | Loss there |
| --- | --- | --- | --- | --- | --- |
| `Sharp` | 16 | 256 | compared with | 8.75 | 0.0127 |
| `OneRate` | 32 | 128 | 0.6% | 8.75 | 0.0126 |
| `Cumulants` | 32 | 128 | 1.1% | 8.75 | 0.0119 |
| `Sharp` | 32 | 128 | 0.32% | 8.75 | 0.0127 |
| `Sharp` | 16 | 128 | 0.33% | 8.75 | 0.0127 |
| `OneRate` | 32 | 64 | 3.2% | 8.25 | 0.0111 |
| `TwoRates` | 32 | 64 | blew up |  |  |
| `CentralMoments` | 32 | 64 | 14% | 8.25 | 0.0129 |
| `Regularized` | 32 | 64 | 5.9% | 8.25 | 0.0123 |
| `Cumulants` | 32 | 64 | 6% | 8.25 | 0.0123 |
| `Sharp` | 32 | 64 | 3% | 8.25 | 0.0124 |
| `Cumulants`, `small_eddies` 0.1 | 32 | 64 | 9.4% | 8.25 | 0.0118 |

**A cylinder in a channel** (Schäfer and Turek, `ARGS=channel`). The lift at a Reynolds number of 100 goes up and down by this much, and the frequency is for a unit of time:

| Reynolds number | Cells across | Bits | Drag | Lift | Frequency |
| --- | --- | --- | --- | --- | --- |
| 20 | published |  | 5.5795 | 0.0106 |  |
| 20 | 10 | 32 | 5.7808 | 0.0134 |  |
| 20 | 20 | 32 | 5.6641 | 0.0112 |  |
| 20 | 40 | 32 | 5.6395 | 0.0107 |  |
| 100 | published |  | 3.1884 | 1.0033 | 3.0189 |
| 100 | 10 | 32 | 3.4615 | 0.8361 | 2.9465 |
| 100 | 20 | 32 | 3.2242 | 0.9222 | 3.0138 |
| 100 | 20 | 16 | 3.2242 | 0.9255 | 3.0138 |
| 100 | 40 | 16 | 3.2137 | 1.0060 | 3.0186 |

**Open wind** at a Reynolds number of 100 (`ARGS=wind`). The box is 40 diameters long and 30 wide for the cylinder, and 16 and 10 for the ball. Published are a frequency of 0.164 for the cylinder, and a drag of 1.092 for the ball:

| In the wind | Collisions | Cells across | Drag | Lift up and down | Frequency |
| --- | --- | --- | --- | --- | --- |
| Cylinder | `Cumulants` | 20 | 1.371 | 0.326 | 0.1672 |
| Ball | `Cumulants` | 10 | 1.199 |  |  |
| Ball | `Sharp` | 10 | 1.165 |  |  |
| Ball | `Cumulants` | 16 | 1.135 |  |  |
| Ball | `Sharp` | 16 | 1.125 |  |  |

**What comes back from open sides,** as a part of what was there (`ARGS=sides`). The wind blows in at the low side, or the side is open, and the high side is open. An eddy that leaves with the wind disturbs the flow while it goes through, and a little afterwards:

| Low side | `settle_time` in steps | Sound | Eddy, half out | Eddy, gone |
| --- | --- | --- | --- | --- |
| `Open` | 0 | 65% | 11% | 2.6% |
| `Open` | 100 | 6.9% | 19% | 0.8% |
| `Open` | 1,000 | 2.5% | 21% | 1.1% |
| `Wind` | 0 | 65% | 11% | 2.5% |
| `Wind` | 100 | 8.1% | 19% | 0.8% |
| `Wind` | 1,000 | 3.9% | 21% | 1.2% |

**A box with a moving lid** (Ghia, Ghia and Shin, `ARGS=cavity`). The largest error of the speed across the middle, as a part of the speed of the lid:

| Reynolds number | 64 cells | 128 cells | 256 cells |
| --- | --- | --- | --- |
| 100 | 0.53% | 0.48% | 0.48% |
| 1,000 | 2.9% | 1.2% | 0.55% |

## Smoke and fire

Steps of `ferron-fluids::smoke`, with 4 rounds for the pressure in each step. All tables are from `make smoke-bench`, 24 December 2026, version 0.25.0, on an NVIDIA GeForce RTX 4080, driver 620.85.02, with times from the GPU's own clock. The card gets work for 0.7 seconds before each time is taken, because it is slow after a rest.

**The time for a step** (`ARGS=speed`), for air that only rises when it is hot, and for air that also gets thin. Each number is the median of three runs with only the desktop running. For version 0.23.0 we took the times in the same way:

| Cells | Usual (ms) | `thin` (ms) | Usual in 0.23.0 (ms) | `thin` in 0.23.0 (ms) |
| --- | --- | --- | --- | --- |
| 256 x 256 | 0.50 | 0.49 | 0.54 | 0.57 |
| 512 x 512 | 0.72 | 0.75 | 0.87 | 0.88 |
| 1,024 x 1,024 | 1.87 | 1.89 | 2.04 | 2.24 |
| 64 x 64 x 64 | 0.94 | 1.03 | 1.83 | 1.84 |
| 128 x 128 x 128 | 6.30 | 6.78 | 12.57 | 13.02 |
| 192 x 192 x 192 | 25.89 | 26.32 | 44.86 | 45.08 |

**Moving smoke** (`ARGS=moving`). Two blobs in eddies that stay the same, one with a soft edge and one with a sharp one, for half of the time that the fastest air needs to cross the box. The table says how far they are from where that air took them, as a part of all smoke, and how long all steps took. "Steps for a cell" is for the fastest air. The way of version 0.23.0 moved smoke along all axes at once, with the slopes of Koren in two stages, and needed 2 of those rounds for each cell and axis:

|  | Cells | Steps for a cell | Soft edge | Sharp edge | All steps (ms) | Soft edge in 0.23.0 | Sharp edge | All steps (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2D | 128 | 2 | 3.6% | 21% | 55 | 3.6% | 22% | 57 |
| 2D | 128 | 1 | 3.6% | 21% | 26 | 3.6% | 22% | 28 |
| 2D | 128 | 0.5 | 3.7% | 21% | 13 | 3.7% | 22% | 15 |
| 2D | 256 | 2 | 0.88% | 17% | 122 | 1.0% | 17% | 133 |
| 2D | 256 | 1 | 0.87% | 17% | 65 | 1.1% | 17% | 73 |
| 2D | 256 | 0.5 | 0.91% | 17% | 34 | 1.1% | 17% | 40 |
| 3D | 64 | 2 | 5.5% | 32% | 63 | 7.6% | 33% | 108 |
| 3D | 64 | 1 | 4.8% | 30% | 32 | 7.7% | 33% | 61 |
| 3D | 64 | 0.5 | 5.0% | 30% | 15 | 7.8% | 33% | 39 |
| 3D | 128 | 2 | 0.89% | 24% | 891 | 1.7% | 26% | 1,628 |
| 3D | 128 | 1 | 0.80% | 24% | 381 | 1.7% | 26% | 887 |
| 3D | 128 | 0.5 | 0.85% | 24% | 232 | 1.7% | 26% | 543 |

Smoke moves with the speeds in the middle of the step. In 2D it takes two rounds for each cell. With one, the soft edge was 1.5% off with 256 cells, because the order of the axes shows.

**Ways to move swirls** (`ARGS=swirls`). The same rough flow with a finer grid counts as right: 1,024 cells along each axis in 2D, and 240 in 3D, moved by `Halves`. The table says how far the speed is from that at the end, and "steps for a cell" how many steps air at the typical speed takes to cross one. Some goes two or three times as fast. Reflection finds the pressure twice in each step and took about twice the time:

|  | Cells | Steps for a cell | `Simple` [85] | `Corrected` [86] | Reflection [87] | Lines [88] | `Halves` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2D | 128 | 0.5 | 30% | 29% |  |  | 3.2% |
| 2D | 128 | 1 | 23% | 18% | 3.3% | 0.93% | 1.1% |
| 2D | 128 | 2 | 25% | 10% | 2.4% | 1.4% | 1.2% |
| 2D | 256 | 0.5 | 19% | 18% |  |  | 0.82% |
| 2D | 256 | 1 | 14% | 10% | 1.6% | 0.27% | 0.3% |
| 2D | 256 | 2 | 14% | 5.5% | 0.98% | 0.41% | 0.39% |
| 3D | 40 | 0.5 | 57% | 56% |  |  | 49% |
| 3D | 40 | 1 | 54% | 43% | 37% | 57% | 33% |
| 3D | 40 | 2 | 58% | 39% | 38% | 31% | 32% |
| 3D | 80 | 0.5 | 47% | 45% |  |  | 30% |
| 3D | 80 | 1 | 43% | 33% | 22% | 29% | 18% |
| 3D | 80 | 2 | 47% | 26% | 22% | 18% | 17% |

A step of one cell at the typical speed is about as exact as half of one, and a longer one is not.

With reflection for the finer grid, too, `Halves` stays ahead of it: 1.0% against 3.1% with 128 cells in 2D, and 16% against 20% with 80 cells in 3D, with one step for a cell. Lines made energy out of nothing in 3D with one step for a cell, 5% to 16% too much at the end, and blew up in longer runs.

Smoke that goes with this flow was off by 22% instead of 24% with 80 cells in 3D and one step for a cell, compared with version 0.23.0, and by 4.7% instead of 6.5% with 256 cells in 2D.

Reflection and lines are gone from the crate since. The commit "feat: smoke, heat and fire on a grid, with six ways to move the air compared" has them, with `cargo run --release -p ferron-fluids --example bench_smoke -- swirls`, against 160 cells in 3D. For this table we changed that to 240.

**Finding the pressure** (`ARGS=pressure`). After a push that gives a speed of 1, how much air is missing or too much in the worst cell, for a different number of rounds:

| Box | 1 round | 2 rounds | 4 rounds | 8 rounds |
| --- | --- | --- | --- | --- |
| 2D, 128 cells | 18% | 4.6% | 0.13% | 0.00044% |
| 2D, 512 cells | 11% | 8.6% | 0.16% | 0.0023% |
| 3D, 64 cells | 130% | 28% | 1.5% | 0.0089% |
| 3D, 128 cells | 180% | 34% | 2.6% | 0.032% |

## Liquids

One step of `Liquid`: sorting, the lists of neighbours, both solves for the pressure, and viscosity. Water fills a quarter of a tank with a side of 1 m, 0.5 m high, and is let go. Steps are 1.5 times as long as `good_time_step` says, as in the studio, or 1 time with surface tension. "First" is right after the start, and "later" is when the water has come back from the other side, or after 800 steps. More particles also need more steps, so the last column says how long the card works for one second of water, without drawing it.

`make liquids-bench`, 28 December 2026, version 0.36.0. Each number is the median of four runs with only the desktop running.

NVIDIA GeForce RTX 4080, driver 620.85.02:

|  |  | Particles | Time step (ms) | First steps (ms) | Later steps (ms) | Rounds for speeds and shifts, later | One second takes (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Water | 2D | 10,000 | 0.96 | 0.59 | 0.75 | 30 + 6 | 0.8 |
| Water | 2D | 99,856 | 0.30 | 1.68 | 2.09 | 30 + 30 | 6.9 |
| Water | 2D | 299,209 | 0.17 | 2.22 | 5.49 | 30 + 30 | 31 |
| Water | 3D | 9,826 | 5.60 | 1.20 | 0.93 | 11 + 3 | 0.2 |
| Water | 3D | 94,608 | 2.60 | 1.86 | 1.69 | 14 + 4 | 0.6 |
| Water | 3D | 297,754 | 1.80 | 5.65 | 5.32 | 12 + 4 | 3.0 |
| Water | 3D | 986,078 | 1.21 | 19.33 | 24.67 | 17 + 6 | 20 |
| Honey | 3D | 94,608 | 2.60 | 2.19 | 1.90 | 6 + 2, and 4 for viscosity | 0.7 |
| Water with surface tension | 3D | 9,826 | 3.73 | 1.03 | 0.94 | 11 + 3 | 0.3 |

2D has far more particles along each side for the same number, so its steps are shorter and pressure has further to go.

lavapipe (Mesa 26.3.2) on a Ryzen 9 5950X, with `ARGS=--software`, 23 December 2026, version 0.22.0. This is one run, and other programs were busy, too:

|  |  | Particles | First steps (ms) | Later steps (ms) |
| --- | --- | --- | --- | --- |
| Water | 2D | 10,000 | 13 | 16 |
| Water | 3D | 9,826 | 25 | 21 |
| Honey | 3D | 9,826 | 23 | 16 |
| Water with surface tension | 3D | 9,826 | 24 | 22 |

The same command also lets 18,000 particles of water stand in a tank for a second in 3D, 0.4 m deep, with each way to find the pressure. "Sinks" is how much lower the water ends up than it was filled, in distances between particles, and "moves" is how fast the particles still are on average (RMS). On the RTX 4080, the median of four runs:

| Pressure | Sinks by | Moves at (m/s) | Step (ms) |
| --- | --- | --- | --- |
| Divergence-free, 0.1% | 0.26 | 0.120 | 0.79 |
| Divergence-free, 0.01%, the default | 0.33 | 0.032 | 0.69 |
| Divergence-free, 0.001% | 0.35 | 0.030 | 0.83 |
| Position-based, 3 rounds | 0.95 | 0.278 | 0.31 |
| Position-based, 10 rounds | -1.35 | 0.615 | 0.55 |
| Position-based, 30 rounds | -7.24 | 1.665 | 1.15 |

The divergence-free ones stop after 30 rounds at most, and the percentages are how much denser the water may get in a step. How right both are when water moves is in the [design](design.md#fluids-ferron-fluids).

## Materials

One step of `ferron-materials`, wall time from recording ten steps until the GPU is done with them, divided by ten. Each number is the middle one of nine. A block of matter falls over on the floor of a box, with 4 grains for each cell in 2D and 8 in 3D.

`make materials-bench`, 23 December 2026, before version 0.16.0.

NVIDIA GeForce RTX 4080, driver 620.85.02:

| Material | Grains | 2D (ms) | 3D (ms) |
| --- | --- | --- | --- |
| Jelly | 100,000 | 0.144 | 0.240 |
| Jelly | 300,000 | 0.223 | 0.373 |
| Jelly | 1,000,000 | 0.560 | 1.084 |
| Sand | 100,000 | 0.125 | 0.238 |
| Sand | 300,000 | 0.196 | 0.402 |
| Sand | 1,000,000 | 0.552 | 1.186 |
| Snow | 100,000 | 0.160 | 0.253 |
| Snow | 300,000 | 0.221 | 0.443 |
| Snow | 1,000,000 | 0.628 | 1.200 |
| Mud | 100,000 | 0.181 | 0.278 |
| Mud | 300,000 | 0.245 | 0.450 |
| Mud | 1,000,000 | 0.593 | 1.153 |
| Water | 100,000 | 0.171 | 0.286 |
| Water | 300,000 | 0.244 | 0.477 |
| Water | 1,000,000 | 0.624 | 1.304 |

lavapipe (Mesa 26.3.2) on a Ryzen 9 5950X, with `ARGS=--software`:

| Material | Grains | 2D (ms) | 3D (ms) |
| --- | --- | --- | --- |
| Jelly | 10,000 | 1.192 | 2.484 |
| Jelly | 50,000 | 3.165 | 7.245 |
| Sand | 10,000 | 1.351 | 2.306 |
| Sand | 50,000 | 3.023 | 7.151 |
| Snow | 10,000 | 1.108 | 2.349 |
| Snow | 50,000 | 2.922 | 6.634 |
| Mud | 10,000 | 1.201 | 2.189 |
| Mud | 50,000 | 3.025 | 7.589 |
| Water | 10,000 | 1.201 | 2.633 |
| Water | 50,000 | 3.849 | 9.666 |

How much simulated time a step covers depends on the size of the cells and on how fast sound is in the material. With cells of 1 cm it is 0.71 ms for the jelly here, 0.70 ms for water, 0.38 ms for sand, 0.32 ms for mud and 0.13 ms for snow. So a million grains of water in 3D run at half the speed of real time, and 300,000 can keep up.

**A picture in the studio**, at 1600x900 and with the grains that each scene starts with: the time for all of its steps and for drawing it, on average over the 200 pictures after the first 30. A screen that shows 60 pictures a second leaves 16.7 ms. Each is the shortest of several runs, because other programs used the graphics card too:

| Scene | 2D (ms) | Steps in 2D | 3D (ms) | Steps in 3D |
| --- | --- | --- | --- | --- |
| Sand column | 7.6 | 100 | 12.7 | 26 |
| Hourglass | 13.0 | 108 | 11.5 | 32 |
| Snowballs | 9.4 | 116 | 13.8 | 46 |
| Ball on snow | 8.7 | 98 | 14.4 | 38 |
| Jelly in sand | 4.0 | 52 | 8.7 | 18 |
| Thrown mud | 7.4 | 79 | 14.7 | 38 |
| Stretched jelly | 4.9 | 63 | 9.0 | 32 |
| Water on sand | 5.5 | 67 | 10.6 | 24 |

### Our own steps against Nexus

The material point method of Nexus 0.7.0 on the same RTX 4080, with as many grains in each cell and also a block that falls over. The first number is from the start, the second from 1,500 steps later, except without coupling, where it is from 20 steps later. "Coupled" is what lets matter and solid things push each other, which ours always does. "Repeatable" makes Nexus sort its grains, so that two runs give the same result, as ours always do. This was a program of its own for the decision, which isn't in the repository:

| Grains of sand |  | Ours (ms) | Nexus (ms) | Coupled (ms) | Repeatable (ms) | Both (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 100,000 | 2D | 0.12 | 0.21, 0.21 | 0.27, 0.24 | 0.23, 0.23 | 0.32, 0.30 |
| 100,000 | 3D | 0.24 | 0.52, 0.54 | 0.65, 0.71 | 0.75, 0.78 | 1.02, 0.90 |
| 300,000 | 2D | 0.20 | 0.41, 0.41 | 0.50, 0.53 | 0.49, 0.48 | 0.57, 0.57 |
| 300,000 | 3D | 0.40 | 0.95, 0.99 | 1.30, 1.23 | 1.39, 1.41 | 1.61, 1.72 |
| 1,000,000 | 2D | 0.55 | 1.34, 1.34 | 1.65, 1.77 | 1.46, 1.45 | 1.88, 1.92 |
| 1,000,000 | 3D | 1.19 | 2.88, 2.91 | 3.34, 3.66 | 3.77, 3.67 | 4.89, 4.48 |

### Ways to add grains to a grid

The slowest part of the method, for a million grains whose cells hold the number in the heading. `make materials-transfer-bench` prints it, with 100,000 grains too, and how far apart the results are. All but the two with atomics on fixed-point numbers add the same floats in the same order, and are off by less than 0.0006 of the largest value from them:

| How | 2D, 4 (ms) | 3D, 8 (ms) | 3D, 32 (ms) |
| --- | --- | --- | --- |
| Atomics on the grid | 0.480 | 2.115 | 2.428 |
| Atomics in the memory of a workgroup, for each block | 0.090 | 0.299 | 0.577 |
| Each node goes through the grains around it | 0.285 | 1.232 | 2.091 |
| Sums for each cell first | 0.234 | 1.475 | 0.563 |
| Turns, where each grain adds to the block's memory | 0.104 | 0.317 | 0.321 |
| Turns, where each cell does | 0.211 | 0.775 | 0.534 |

We use the turns of each grain: all first grains of the cells in a block, then all second ones, and so on. Atomics in each block are as fast until the cells get full, but round every value to fixed point. Reading back from the grid takes 0.131, 0.222 and 0.221 ms when each grain reads for itself, and 0.137, 0.253 and 0.320 ms when a block's nodes are loaded once for all of its grains, so each reads for itself.

### Materials against what is known

`make materials-answers` prints these tables on the GPU, and takes the names of the parts to run less.

The speed of a pressure wave, by the known one:

| Cells in a wave | Jelly 2D | Jelly 3D | Mud 3D |
| --- | --- | --- | --- |
| 16 | 0.986 | 0.985 | 0.985 |
| 32 | 0.996 | 0.996 | 0.996 |
| 64 | 0.999 | 0.999 | 0.999 |

A bar that is held at one end, six times as long as thick, by the period and sag of a beam that can bend and shear:

| Cells across | Period 2D | Sag 2D | Period 3D | Sag 3D |
| --- | --- | --- | --- | --- |
| 2 | 1.048 | 1.040 | 1.043 | 1.032 |
| 4 | 1.016 | 1.002 | 1.013 | 0.996 |
| 8 | 1.007 | 0.995 | 1.004 | 0.989 |

Mud between two walls, pulled along with twice what it takes to move it. How fast it is in the middle, by the known speed, and the largest difference anywhere by the same:

| Exponent | Cells across | In the middle | Largest difference |
| --- | --- | --- | --- |
| 1 | 8 | 0.977 | 0.106 |
| 1 | 16 | 1.059 | 0.059 |
| 1 | 32 | 1.047 | 0.047 |
| 1 | 64 | 1.028 | 0.029 |
| 0.6 | 16 | 0.986 | 0.054 |
| 0.6 | 32 | 1.041 | 0.041 |
| 1.5 | 32 | 1.036 | 0.036 |

A layer of sand on a slope that it can't slide on, 20 cells thick, half a second after it was let go. A friction of 33° holds up to a slope of 28.6°. The drag is the force along the slope by the force into it. 2D and 3D agree in all digits:

| Friction | Holds up to | Slope | Speed (m/s) | Known | Drag | Known |
| --- | --- | --- | --- | --- | --- | --- |
| 20° | 18.9° | 16.9° | 0.000 | 0 | 0.303 | 0.303 |
| 20° | 18.9° | 20.9° | 0.171 | 0.181 | 0.349 | 0.342 |
| 20° | 18.9° | 24.9° | 0.475 | 0.542 | 0.362 | 0.342 |
| 33° | 28.6° | 26.6° | 0.041 | 0 | 0.492 | 0.500 |
| 33° | 28.6° | 30.6° | 0.197 | 0.195 | 0.550 | 0.545 |
| 33° | 28.6° | 34.6° | 0.518 | 0.584 | 0.568 | 0.545 |
| 40° | 32.7° | 30.7° | 0.066 | 0 | 0.584 | 0.595 |
| 40° | 32.7° | 34.7° | 0.223 | 0.203 | 0.645 | 0.643 |
| 40° | 32.7° | 38.7° | 0.550 | 0.609 | 0.667 | 0.643 |

Two rows should be at rest and aren't. That is the [creep](design.md#materials-ferron-materials) of this kind of law. By how many degrees a slope has to be flatter than the limit for moving sand to stop on it within 0.8 s:

| Friction | 10 cells thick | 20 | 40 |
| --- | --- | --- | --- |
| 20° | 1° | 1° | 2° |
| 33° | 2° | 3° | 5° |
| 40° | 2° | 6° | more than 7° |

A column of sand that is let go. Run-outs and heights are by the half width or the radius of the column at the start. The known ones are fits to experiments, by Lube et al. for [round columns](https://doi.org/10.1017/S0022112004009036) and for [channels](https://doi.org/10.1103/PhysRevE.72.041301), as later papers cite them. We couldn't check the factor of 0.88 for the height of round ones:

| Height at the start | Cells | Friction | Run-out in a channel | Known | Height | Known |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 32 | 33° | 0.55 | 0.60 | 0.50 | 0.50 |
| 1 | 32 | 33° | 1.45 | 1.20 | 0.89 | 1.00 |
| 1 | 64 | 33° | 1.56 | 1.20 | 0.88 | 1.00 |
| 2 | 32 | 33° | 2.98 | 2.40 | 1.16 | 1.32 |
| 4 | 32 | 33° | 5.54 | 4.79 | 1.50 | 1.74 |
| 4 | 48 | 33° | 5.84 | 4.79 | 1.52 | 1.74 |
| 8 | 32 | 33° | 9.69 | 7.60 | 1.89 | 2.30 |
| 0.5 | 32 | 37° | 0.47 | 0.60 | 0.50 | 0.50 |
| 1 | 32 | 37° | 1.23 | 1.20 | 0.94 | 1.00 |
| 1 | 64 | 37° | 1.45 | 1.20 | 0.94 | 1.00 |
| 2 | 32 | 37° | 2.81 | 2.40 | 1.22 | 1.32 |
| 4 | 32 | 37° | 4.91 | 4.79 | 1.61 | 1.74 |
| 4 | 48 | 37° | 5.17 | 4.79 | 1.61 | 1.74 |
| 8 | 32 | 37° | 8.51 | 7.60 | 2.04 | 2.30 |

| Height at the start | Cells | Friction | Run-out when round | Known | Height | Known |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 16 | 33° | 0.41 | 0.62 | 0.50 | 0.50 |
| 1 | 16 | 33° | 0.94 | 1.24 | 0.69 | 0.88 |
| 1 | 32 | 33° | 1.16 | 1.24 | 0.70 | 0.88 |
| 2 | 16 | 33° | 1.90 | 2.26 | 0.78 | 0.99 |
| 4 | 16 | 33° | 3.33 | 3.20 | 0.89 | 1.11 |
| 4 | 24 | 33° | 3.53 | 3.20 | 0.91 | 1.11 |
| 8 | 16 | 33° | 5.12 | 4.53 | 0.93 | 1.24 |
| 0.5 | 16 | 37° | 0.37 | 0.62 | 0.50 | 0.50 |
| 1 | 16 | 37° | 0.86 | 1.24 | 0.73 | 0.88 |
| 1 | 32 | 37° | 1.02 | 1.24 | 0.75 | 0.88 |
| 2 | 16 | 37° | 1.69 | 2.26 | 0.84 | 0.99 |
| 4 | 16 | 37° | 2.93 | 3.20 | 0.98 | 1.11 |
| 4 | 24 | 37° | 3.20 | 3.20 | 1.00 | 1.11 |
| 8 | 16 | 37° | 4.54 | 4.53 | 1.06 | 1.24 |

The cells are for the half width or radius. Afterwards the sand fills between 98% and 104% of the room that it had.

## Coupling

What it costs that [things push each other](design.md#coupling-ferron-coupling).

`make coupling-bench ARGS="cost floating"`, 28 December 2026, version 0.36.0, on an NVIDIA GeForce RTX 4080, driver 620.85.02, and a Ryzen 9 5950X. Each number is the median of four runs with only the desktop running.

A step of the air with a ball in it, whose radius is an eighth of the box. Either the program moves the ball, or the air does, both with 20 steps in one submission. In the last column the air moves it and the program reads the push after every step, as Rapier needs it:

| Cells | Moved by the program (ms) | Moved by the air (ms) | And read after each step (ms) |
| --- | --- | --- | --- |
| 256 × 256 | 0.013 | 0.054 | 0.123 |
| 1,024 × 1,024 | 0.042 | 0.076 | 0.145 |
| 64 × 64 × 64 | 0.067 | 0.139 | 0.207 |
| 128 × 128 × 128 | 0.786 | 0.932 | 1.016 |

Waiting for the result costs about as much for a large box as for a small one. Adding up what the surface does takes longer for a larger ball.

A block of 24 cm by 12 cm that floats in 4,000 particles of a liquid in 2D, 1 cm apart, with 240 steps a second for the block. Waiting for the graphics card, reading back and the step in Rapier all count. "Alone" is the same liquid with a block that doesn't move:

| Density (kg/m³) | Viscosity (Pa s) | Block that floats (ms) | Alone (ms) |
| --- | --- | --- | --- |
| 900 | 0.001 | 4.6 | 3.2 |
| 500 | 0.001 | 4.5 | 3.0 |
| 100 | 0.001 | 4.5 | 3.1 |
| 10 | 0.001 | 4.4 | 3.2 |
| 500 | 1 | 8.7 | 3.2 |
| 50 | 1 | 8.6 | 3.1 |
| 50 | 100 | 9.1 | 5.8 |

The same command also prints where the block floats. How exact all of this is stands in the [design](design.md#coupling-ferron-coupling).

## Light in 3D

How far the pictures of `ferron-photons` in 3D are from the right one after 250 ms of work on the GPU, for [each way to join paths](design.md#light-in-3d-ferron-photons): the mean difference of the pixels, over their brightness. The right picture is the mean of 1,500 passes of our own way with everything, which [gives the same light as the plain way](design.md#light-in-3d-ferron-photons) in the tests. The number in brackets is how many milliseconds a pass takes at 480x270, with one path from the lamps for each pixel.

* **Plain** starts paths at the eye and aims at lamps. It is the reference.
* **Eye** also starts paths at the lamps, and aims them at the eye.
* **Lines** joins the two kinds of paths by lines, and **meeting** joins them where they meet.
* **All** is the default.

`make light-bench`, 24 December 2026, version 0.25.0, on an NVIDIA GeForce RTX 4080, driver 620.85.02. Each number is the median of three runs with only the desktop running:

| Scene | Plain | Eye | Eye, lines | Meeting | Eye, meeting | All | For a denoiser |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `balls` | 0.069 (0.07) | 0.022 (0.24) | 0.023 (0.39) | 0.017 (0.53) | 0.018 (0.55) | 0.018 (0.52) | 0.11 |
| `wine` | 0.039 (0.15) | 0.015 (0.57) | 0.018 (0.77) | 0.009 (1.02) | 0.011 (1.06) | 0.011 (1.05) | 0.15 |
| `diamond` | 0.131 (0.48) | 0.155 (1.64) | 0.172 (1.81) | 0.148 (2.78) | 0.160 (3.34) | 0.162 (3.43) | 0.30 |
| `pool` | 0.709 (0.92) | 0.716 (2.71) | 0.505 (4.06) | 0.116 (2.79) | 0.129 (3.82) | 0.149 (5.12) | 0.50 |
| `prism` | 0.166 (0.22) | 0.039 (0.73) | 0.047 (1.17) | 0.212 (1.19) | 0.052 (1.39) | 0.056 (1.81) | 0.11 |
| `disco` | 1.499 (0.24) | 0.096 (0.89) | 0.094 (1.47) | 0.761 (1.45) | 0.125 (1.74) | 0.116 (2.41) | 0.14 |
| `telescope` | 0.376 (0.27) | 0.072 (0.87) | 0.060 (1.46) | 0.551 (1.15) | 0.087 (1.36) | 0.068 (1.87) | 0.12 |
| `room` | 0.028 (0.18) | 0.015 (0.61) | 0.015 (0.74) | 0.027 (1.13) | 0.018 (1.25) | 0.017 (1.40) | 0.11 |
| `metals` | 0.015 (0.17) | 0.018 (0.46) | 0.021 (0.68) | 0.021 (0.66) | 0.022 (0.76) | 0.024 (0.91) | 0.17 |
| `rainbow` | 0.032 (0.28) | 0.026 (0.51) | 0.034 (1.04) | 0.029 (0.67) | 0.029 (0.70) | 0.035 (1.13) | 0.34 |
| `ring` | 0.018 (0.43) | 0.022 (0.96) | 0.022 (0.96) | 0.023 (1.04) | 0.023 (1.03) | 0.022 (0.96) | 4.55 |

After the same time, ours is 1.6 to 13 times closer than the plain way where light goes through glass or from mirrors to walls, except in the diamond. There, and where a lamp or a sky shines on simple things, it is level or loses, by up to 1.6 times. It isn't the best way in every scene, but at most 1.6 times behind the best, while plain, eye, eye with lines, and meeting alone are each 4 to 16 times behind somewhere. Eye with meeting is about as good without the lines.

The last column is what `Guides` take at 1920x1080 for the colours, normals, depth and motion that a denoiser wants.

On lavapipe (Mesa 26.3.2, Ryzen 9 5950X), a pass of `balls` with everything takes 20 ms.

**Surfaces on a grid** ([method](design.md#light-in-3d-ferron-photons)). A pass over a small pool whose water is a formula, or numbers on the nodes of a grid that say the same. It is seen from above at 960x540, with one path from the lamps for each pixel. `make light-bench ARGS=levels`, 24 December 2026, version 0.24.0, on the same card. A pass takes up to 15% longer or shorter from run to run:

| Nodes | A pass (ms) | With new numbers for each (ms) |
| --- | --- | --- |
| Formula | 18.2 | 18.9 |
| 65 x 20 x 65 | 27.4 | 30.3 |
| 129 x 39 x 129 | 34.6 | 31.0 |
| 257 x 76 x 257 | 35.4 | 36.0 |

All four are equally bright within 0.1%. Four times as many nodes along each side cost about a quarter more.

**Light as a wave** ([method](design.md#light-as-a-wave-ferron-photons)). Scenes that don't need it take as long as before: over all 11 scenes above, a pass with everything takes from 1% less to 3% more than right before this was added, and on lavapipe the light is the same to the last bit. What it costs to carry the polarisation of light through scenes where nothing needs it, in milliseconds for a pass at 480x270 with everything. `make light-bench ARGS=times`, 25 December 2026, version 0.26.0, on an NVIDIA GeForce RTX 4080, driver 620.85.02:

| Scene | Without | With |
| --- | --- | --- |
| `balls` | 0.52 | 0.60 |
| `wine` | 0.89 | 0.99 |
| `diamond` | 2.65 | 2.98 |
| `pool` | 4.69 | 5.34 |
| `prism` | 1.84 | 2.45 |
| `disco` | 2.34 | 3.05 |
| `telescope` | 1.91 | 2.53 |
| `room` | 1.31 | 1.54 |
| `metals` | 0.84 | 1.19 |
| `rainbow` | 1.13 | 1.43 |
| `ring` | 0.96 | 1.03 |

A pass of the scenes where light is a wave, at 1600x900 with 480,000 paths from the lamps, in milliseconds. *With an opening* also spreads the light at the opening of the camera. `make light-bench ARGS="waves sheets pond"` with the names of the scenes, on the same day and card:

| Scene | What it has | A pass | With an opening | For a denoiser |
| --- | --- | --- | --- | --- |
| `sheets` | polarising sheets | 3.8 | 6.4 | 0.16 |
| `pond` | a filter in front of the camera, waves | 17.8 | 20.5 | 0.69 |
| `bubble` | a film in air that flows | 6.6 | 10.6 | 0.37 |
| `oil` | a film on water | 2.7 | 5.2 | 1.15 |
| `newton` | a film between a lens and a plate | 9.2 | 11.9 | 0.53 |
| `beetle` | many layers on something rough | 20.8 | 22.9 | 0.58 |
| `lenses` | a coat on glass | 10.6 | 13.2 | 0.23 |
| `stress` | plastic under load | 3.1 | 5.6 | 0.28 |
| `ruler` | stress from a map | 2.8 | 5.3 | 0.36 |
| `calcite` | a crystal on a page | 21.7 | 24.3 | 0.33 |
| `cross` | a crystal between polarisers | 2.1 | 4.6 | 0.21 |
| `discs` | grooves | 9.3 | 12.3 | 0.14 |
| `fog` | small drops everywhere | 35.3 | 38.0 | 0.39 |
| `corona` | small drops in front of the Moon | 7.2 | 9.8 | 0.26 |
| `halo` | crystals of ice | 11.0 | 13.6 | 0.23 |
| `night` | small lamps, and an opening | 10.6 | 13.1 | 0.45 |
| `laser` | light of a laser | 5.7 | 8.5 | 0.15 |

How far these pictures are from the right one after 250 ms, as in the first table of this part, at 480x270. `make light-bench ARGS="sheets pond"` with the names of the scenes, on the same day and card. Other programs used the card too, so each number is from the fastest of two to four runs:

| Scene | Plain | Eye | Eye, lines | Meeting | Eye, meeting | All | For a denoiser |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `sheets` | 0.010 (0.09) | 0.013 (0.28) | 0.016 (0.45) | 0.016 (0.47) | 0.017 (0.52) | 0.017 (0.56) | 0.16 |
| `pond` | 0.168 (0.64) | 0.192 (1.45) | 0.192 (1.90) | 0.123 (1.79) | 0.126 (1.92) | 0.135 (2.25) | 0.68 |
| `bubble` | 0.018 (0.19) | 0.025 (0.55) | 0.029 (0.79) | 0.033 (1.10) | 0.034 (1.19) | 0.036 (1.31) | 0.37 |
| `oil` | 0.052 (0.28) | 0.053 (0.30) | 0.053 (0.30) | 0.053 (0.30) | 0.053 (0.30) | 0.053 (0.30) | 1.16 |
| `newton` | 0.027 (0.27) | 0.041 (0.81) | 0.046 (1.07) | 0.047 (1.40) | 0.049 (1.51) | 0.051 (1.61) | 0.52 |
| `beetle` | 0.015 (0.31) | 0.022 (0.87) | 0.026 (1.31) | 0.037 (2.77) | 0.038 (3.01) | 0.040 (3.35) | 0.58 |
| `lenses` | 0.015 (0.23) | 0.025 (0.89) | 0.027 (1.16) | 0.028 (1.28) | 0.030 (1.45) | 0.031 (1.60) | 0.23 |
| `stress` | 0.007 (0.22) | 0.010 (0.70) | 0.011 (0.82) | 0.011 (0.85) | 0.011 (0.89) | 0.011 (0.91) | 0.28 |
| `ruler` | 0.009 (0.18) | 0.014 (0.71) | 0.015 (0.80) | 0.015 (0.80) | 0.015 (0.79) | 0.015 (0.79) | 0.36 |
| `calcite` | 0.021 (0.47) | 0.027 (1.40) | 0.029 (1.65) | 0.014 (1.89) | 0.016 (2.16) | 0.017 (2.30) | 0.33 |
| `cross` | 0.007 (0.07) | 0.009 (0.23) | 0.010 (0.41) | 0.010 (0.38) | 0.011 (0.46) | 0.011 (0.56) | 0.28 |
| `discs` | 0.046 (1.09) | 0.044 (1.14) | 0.047 (1.28) | 0.047 (1.58) | 0.048 (1.59) | 0.051 (1.80) | 0.14 |
| `fog` | 0.084 (0.60) | 0.081 (1.54) | 0.096 (3.44) | 0.094 (1.43) | 0.085 (1.80) | 0.098 (3.67) | 0.38 |
| `corona` | 0.025 (0.21) | 0.019 (0.51) | 0.023 (0.86) | 0.020 (0.57) | 0.021 (0.64) | 0.024 (0.92) | 0.26 |
| `halo` | 0.035 (1.14) | 0.019 (1.47) | 0.021 (2.08) | 0.020 (1.56) | 0.020 (1.65) | 0.022 (2.14) | 0.23 |
| `night` | 0.049 (0.87) | 0.048 (1.62) | 0.051 (2.00) | 0.040 (1.59) | 0.038 (1.93) | 0.039 (2.09) | 0.45 |
| `laser` | 0.040 (0.38) | 0.016 (0.58) | 0.017 (0.81) | 0.020 (1.05) | 0.019 (1.08) | 0.019 (1.22) | 0.15 |

In about half of these scenes one looks through something thin at a large lamp or a sky. There the plain way is best, and ours is up to 2.7 times behind, because most of its time goes into paths that aren't needed. Ours is up to 2.1 times closer where light first goes through or off something, as in `pond`, `calcite`, `halo`, `night` and `laser`.

The opening costs 2.2 to 4.0 ms at this size, whatever the scene. Showing a picture takes 0.07 ms, and 2.1 ms with the grains of a laser.

The same command prints what the processor does. These are the best of several runs while other programs were busy too, on a Ryzen 9 5950X. A step of 1/60 s for the film of a bubble takes 1.5 ms with 64 rows, 3.1 ms with 128, as in the studio, and 10 ms with 256. The table for a cloud of small drops is made once, when the drops change:

| Radius of the drops (micrometres) | Time (ms) |
| --- | --- |
| 2 | 190 |
| 8 | 480 |
| 20 | 750 |
| 100 | 810 |
| 300 | 2250 |

## Ray reconstruction

How long `ferron-denoise` takes to make [a noisy picture clear](design.md#ray-reconstruction-ferron-denoise) and to enlarge it. `make denoise-bench`, 24 December 2026, version 0.23.0, on an NVIDIA GeForce RTX 4080, driver 620.85.02:

| From | To | Time (ms) |
| --- | --- | --- |
| 1280x720 | 1280x720 | 5.2 |
| 960x540 | 1920x1080 | 11.3 |
| 1280x720 | 1920x1080 | 11.0 |
| 1920x1080 | 1920x1080 | 10.9 |
| 1280x720 | 2560x1440 | 19.1 |
| 1920x1080 | 3840x2160 | 44.3 |

Only the size of the result matters. Getting the shaders ready takes 0.7 s once.

NVIDIA's DLSS 310.9.1 with the same command and version 0.26.0, after `make dlss-sdk`. In milliseconds, for each part of the pixels along each side that it can start from:

| To | A third | Half | 0.58 | Two thirds | All |
| --- | --- | --- | --- | --- | --- |
| 1280x720 | 0.5 | 0.7 | 0.8 | 0.9 | 1.6 |
| 1920x1080 | 0.9 | 1.2 | 1.5 | 1.8 | 3.5 |
| 2560x1440 | 1.3 | 2.1 | 2.6 | 3.1 | 6.1 |
| 3840x2160 | 2.9 | 4.5 | 5.7 | 7.0 | 13.8 |

How close the pictures come to the right one while the camera goes around the scene, by a quarter of a degree from picture to picture. In `waves`, the water of the pool moves instead. Each number is the root of the mean square of the difference on the screen, of 255, after 40 pictures of 1280x720. The right picture is that of 40 seconds of light. In brackets are the milliseconds for the light and for cleaning it. From `make denoise-compare` with version 0.25.0 on the same day and card. The times go up and down by a third from run to run:

* **Half the size** follows light for 640x360 pixels, and the network enlarges the picture.
* **Whole** follows light for all pixels.
* **SVGF** is the filter without a network, on the same light as *whole*.
* **Raw** is the film alone after the time that *whole* takes for light and cleaning.
* **32 passes** is the film after 32 paths for each pixel.

| Scene | Half the size | Whole | SVGF | Raw | 32 passes |
| --- | --- | --- | --- | --- | --- |
| `prism` | 4.2 (3.1 + 5.0) | 4.0 (10.6 + 5.1) | 6.1 (12.0 + 1.7) | 22.3 | 7.6 |
| `balls` | 2.6 (0.7 + 5.0) | 2.1 (1.4 + 5.1) | 4.0 (1.4 + 1.7) | 12.6 | 6.4 |
| `wine` | 2.8 (1.4 + 5.2) | 2.4 (2.1 + 5.6) | 4.1 (2.1 + 1.7) | 14.3 | 4.5 |
| `diamond` | 4.4 (3.5 + 5.1) | 4.0 (5.8 + 5.1) | 5.4 (5.9 + 1.7) | 83.4 | 19.6 |
| `rainbow` | 2.2 (1.7 + 5.0) | 1.9 (6.1 + 5.1) | 4.2 (6.5 + 1.7) | 18.1 | 7.0 |
| `pool` | 9.9 (11.6 + 5.6) | 9.6 (32.6 + 5.2) | 11.0 (29.9 + 2.3) | 56.2 | 25.2 |
| `waves` | 11.1 (10.2 + 5.2) | 10.5 (36.0 + 5.4) | 12.5 (36.9 + 2.2) | 56.1 | 25.3 |
| `disco` | 5.4 (4.0 + 5.5) | 4.3 (14.6 + 5.5) | 9.4 (12.5 + 1.7) | 26.6 | 11.0 |
| `telescope` | 3.2 (3.1 + 5.1) | 2.9 (10.3 + 5.2) | 5.0 (10.3 + 1.7) | 20.5 | 12.2 |
| `room` | 2.6 (2.0 + 5.5) | 2.0 (4.7 + 5.1) | 5.6 (4.6 + 1.7) | 18.0 | 5.0 |
| `metals` | 3.4 (1.4 + 5.4) | 2.6 (3.0 + 5.1) | 5.5 (3.0 + 1.7) | 17.4 | 5.2 |
| `ring` | 11.5 (1.5 + 5.0) | 8.0 (3.4 + 5.2) | 17.3 (3.3 + 1.7) | 7.4 | 3.9 |

One path for each pixel with the network is 1.5 to 5 times closer to the right picture than 32 paths without it, except in `ring`, where a mass bends the light. There the film alone is better, so the studio leaves the network out. Half the pixels on each side are nearly as good as all of them. SVGF loses everywhere, also because it doesn't smooth edges.

The same with DLSS, from `make denoise-compare ARGS=--dlss` with version 0.26.0. The last three columns are for half the size when everything rests, after some pictures:

| Scene | A third of the size | Half the size | Whole | 4 pictures | 16 | 64 |
| --- | --- | --- | --- | --- | --- | --- |
| `prism` | 4.2 (1.6 + 0.7) | 4.2 (3.1 + 0.8) | 4.3 (10.9 + 1.6) | 4.2 | 4.1 | 4.1 |
| `balls` | 3.3 (0.5 + 0.6) | 3.1 (0.8 + 0.8) | 3.0 (1.4 + 1.5) | 2.9 | 2.6 | 2.5 |
| `wine` | 2.9 (0.8 + 0.6) | 2.8 (1.4 + 0.7) | 2.5 (2.1 + 1.6) | 2.5 | 2.3 | 2.2 |
| `diamond` | 5.2 (2.5 + 0.7) | 4.5 (3.6 + 0.8) | 4.0 (6.0 + 1.6) | 5.0 | 4.4 | 4.0 |
| `rainbow` | 1.8 (1.1 + 0.7) | 1.7 (1.8 + 0.8) | 1.7 (7.0 + 1.7) | 2.4 | 2.0 | 1.6 |
| `pool` | 10.6 (4.6 + 0.7) | 10.0 (10.2 + 0.9) | 9.8 (31.6 + 1.7) | 11.1 | 10.1 | 9.7 |
| `waves` | 12.2 (4.7 + 0.7) | 11.4 (10.4 + 0.8) | 11.3 (31.7 + 1.7) | | | |
| `disco` | 5.7 (1.9 + 0.7) | 4.5 (4.2 + 0.8) | 3.9 (12.8 + 1.6) | 4.8 | 4.2 | 3.9 |
| `telescope` | 3.4 (1.5 + 0.6) | 3.1 (3.2 + 0.8) | 3.0 (10.5 + 1.6) | 3.1 | 2.9 | 3.0 |
| `room` | 3.0 (1.4 + 0.6) | 2.3 (2.0 + 0.8) | 2.1 (4.8 + 1.6) | 2.7 | 1.9 | 1.6 |
| `metals` | 4.2 (0.8 + 0.7) | 3.3 (1.4 + 0.8) | 2.3 (3.1 + 1.6) | 3.4 | 2.5 | 2.0 |
| `ring` | 17.5 (0.8 + 0.7) | 12.1 (1.5 + 0.8) | 8.4 (3.3 + 1.6) | 12.8 | 8.7 | 6.3 |

At half the size, DLSS is closer in five scenes by up to 0.9, our network in five by up to 0.6, and two are the same.

The same with everything at rest, on the left after some live pictures of the whole size, and on the right for the film after some passes:

| Scene | 4 pictures | 16 | 64 | 16 passes | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `prism` | 4.1 | 3.9 | 3.9 | 9.8 | 7.6 | 6.1 | 5.1 | 4.4 |
| `balls` | 2.0 | 1.7 | 1.6 | 8.3 | 6.4 | 4.8 | 3.8 | 3.0 |
| `wine` | 2.2 | 2.3 | 2.2 | 5.8 | 4.5 | 3.3 | 2.6 | 2.0 |
| `diamond` | 4.8 | 3.7 | 3.5 | 29.0 | 19.6 | 13.6 | 9.6 | 6.9 |
| `rainbow` | 2.0 | 2.1 | 1.9 | 9.0 | 7.0 | 5.3 | 3.9 | 2.9 |
| `pool` | 10.0 | 9.6 | 9.4 | 28.7 | 25.2 | 20.9 | 18.3 | 15.7 |
| `disco` | 4.1 | 3.6 | 3.8 | 14.3 | 11.0 | 8.5 | 6.6 | 5.1 |
| `telescope` | 2.9 | 2.8 | 2.8 | 15.3 | 12.2 | 9.5 | 7.3 | 5.7 |
| `room` | 1.9 | 1.8 | 2.0 | 7.1 | 5.0 | 3.6 | 2.7 | 1.9 |
| `metals` | 2.5 | 2.0 | 2.0 | 7.3 | 5.2 | 3.7 | 2.7 | 1.9 |
| `ring` | 6.3 | 5.8 | 6.0 | 4.7 | 3.9 | 3.2 | 2.7 | 2.2 |

More than 16 pictures gain nothing, while the film goes on getting better and passes them after 250 to 1,000 passes. That is why the studio stops after 16 and lets the film take over.

How far pictures of simulations in the studio are from the right one while everything moves, at 1920x1080 and with light for half the pixels along each side. For example `ferron materials view --scene mud-3d --width 1920 --height 1080 --frames 60 --headless DIR` with and without `--no-dlss`. The right picture is from `--raw`, paused at the same frame for 80 more. 24 December 2026, version 0.26.0, on the same card:

| Scene | DLSS | Our network |
| --- | --- | --- |
| `dam-3d` | 8.9 | 9.2 |
| `fountain-3d` | 6.1 | 6.2 |
| `honey-3d` | 4.1 | 4.3 |
| `hourglass-3d` | 5.7 | 5.7 |
| `snowball-3d` | 1.8 | 2.1 |
| `mud-3d` | 1.3 | 1.5 |
| `stretch-3d` | 3.4 | 3.7 |
| `bucket-3d` | 2.5 | 2.7 |
| `smoke-3d` | 1.4 | 1.5 |
| `campfire` | 7.2 | 6.5 |
| `firelight` | 4.3 | 3.4 |

**In the studio**, with a simulation. How long a whole frame of 1920x1080 takes in scenes that start with followed light, and drawn the quick way. All settings are the defaults, with 30,000 to 200,000 particles, or 1.3 million cells for smoke and fire. `ferron liquids view --scene dam-3d --width 1920 --height 1080 --frames 240 --headless DIR --times`, and the same for the others with `materials` or `air`, 200 frames, and `--quick`. 24 December 2026, version 0.25.0, on the same card, and version 0.24.0 for liquids and matter drawn the quick way, where nothing has changed since. The column for DLSS is from version 0.26.0. Each number is the median of the last half of the frames, in milliseconds. In brackets is what 95 in 100 stay below:

| Scene | Followed light | With DLSS | Quick |
| --- | --- | --- | --- |
| `dam-3d` | 22 (24) | 18 (20) | 14 (15) |
| `drop-3d` | 19 (21) | 19 (20) | 12 (12) |
| `fountain-3d` | 24 (26) | 23 (25) | 14 (15) |
| `honey-3d` | 36 (41) | 32 (37) | 23 (27) |
| `oil-3d` | 28 (30) | 27 (30) | 14 (16) |
| `waves-3d` | 19 (20) | 17 (19) | 10 (11) |
| `column-3d` | 25 (26) | 18 (20) | 15 (17) |
| `hourglass-3d` | 25 (27) | 23 (25) | 14 (16) |
| `snowball-3d` | 28 (31) | 23 (25) | 17 (18) |
| `roller-3d` | 28 (31) | 22 (24) | 20 (21) |
| `sandpit-3d` | 22 (25) | 21 (24) | 12 (13) |
| `mud-3d` | 29 (31) | 23 (24) | 18 (20) |
| `stretch-3d` | 21 (26) | 19 (20) | 11 (12) |
| `bucket-3d` | 30 (33) | 29 (31) | 13 (15) |
| `smoke-3d` | 15 (21) | 11 (15) | 7.4 (12) |
| `campfire` | 21 (27) | 19 (24) | 14 (20) |

A frame here stands for a sixtieth of a second, however long it takes. In a window, time slows down when the frames get too long. Nearly all of the quick way is the simulation. Some frames of smoke and fire need a step more than others. In version 0.24.0 `smoke-3d` took 42 ms and `campfire` 67, or 34 and 60 the quick way. Followed light adds 7 to 18 ms to it: finding the surfaces, the light, and making it clear.

## Lighting for games

How close the light of [`ferron-light`](design.md#lighting-for-games-ferron-light) in a game is to that of its exact tracer, and how long it takes. All numbers are from 27 December 2026, version 0.34.0, on an RTX 4080 with driver 620.85.02. Other windows on the same card can only make a time longer, so those of whole pictures with DLSS and of the [places](#places-made-in-code) were taken twice, and the shorter one counts.

Rooms at 960x540, whose walls, lamps and glass each test something. The light is the mean of 256 pictures with an eye that rests, against 4,096 paths for each pixel. The other columns say by how much half of the pixels, and 90% of them, are off at most, and how long the light of one picture takes (`make light-compare ROOMS="evening morning"` prints the same with 64 pictures, and `target/release/examples/compare target/light 256 4096` with these):

| Room | Light on the whole | Half of the pixels | 90% | Time |
| --- | ---: | ---: | ---: | ---: |
| `evening`: warm lamps, wood, a mirror | 1.0000 | 2.2% | 6.1% | 3.2 ms |
| `morning`: the Sun through a window | 1.0008 | 5.7% | 17.7% | 2.2 ms |
| `glass`: glass, water and metal under a spotlight | 1.0027 | 0.9% | 11.5% | 3.0 ms |
| `pool`: a lamp under water | 1.0009 | 5.6% | 14.2% | 3.5 ms |
| `corner`: a lamp behind a wall | 1.0032 | 2.1% | 6.0% | 2.7 ms |
| `hall`: 120 lamps | 1.0001 | 5.5% | 15.1% | 3.5 ms |
| `small`: a window, and one thing of each kind | 0.9980 | 4.8% | 17.6% | 3.5 ms |
| `surfaces`: varnish, velvet, brushed metal, thin films | 0.9995 | 0.7% | 2.2% | 3.9 ms |
| `soft`: marble, skin and wax | 0.9997 | 0.3% | 6.9% | 3.1 ms |
| `evening` with a camp fire (`FIRE=0,0,0.5`) | 1.0035 | 2.9% | 8.5% | 4.8 ms |

**In fog and smoke**, the light of the whole picture in the live way, as a part of that of the exact tracer. The number after the kind of fog says how far one can see. `make light-haze` prints it, here in version 0.40.0 on 29 December 2026, with a ground under it:

| Light | Fog, 15 m | Fog, 60 m | Fog, 1 km | Smoke, 60 m |
| --- | ---: | ---: | ---: | ---: |
| In the open, light of the sky | 1.009 | 1.002 | 1.000 | 1.001 |
| In the open, only the Sun | 0.991 | 1.009 | 0.996 | 1.001 |
| A room with a small window, light of the sky | 1.004 | 1.001 | 1.000 | 1.003 |
| The room, only the Sun | 1.037 | 0.979 | 1.002 | 0.996 |
| The room, a lamp | 1.013 | 1.004 | 1.001 | 1.002 |
| The room, the Sun through a glass ball | 1.033 | 0.989 | 1.011 | 0.996 |

**Whole pictures of the studio** at 2560x1440, with everything: physics of loose things, light for 1280x720 pixels, DLSS, the eye, and the window. `ferron lighting view --scene house --view living --hour 14.2 --width 2560 --height 1440 --headless <folder> --frames 300 --times` prints them, here once for a camera that rests, and once for one that walks and looks around (with a script for `--input`). The slow ones are the slowest 5%. In these runs, the graphics card waits for the processor. In a window, both work at the same time, so the card alone decides how many pictures there are in a second:

| Place | At rest | Slow ones | The card alone | Walking | Slow ones | With ferron's own network, at rest | Slow ones |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| House, `living`, 14:12 | 10.5 ms | 11.0 ms | 8.4 ms | 11.0 ms | 11.7 ms | 27.8 ms | 28.6 ms |
| House, `kitchen`, 21:30 | 11.0 ms | 11.5 ms | 8.9 ms | 11.8 ms | 12.4 ms | 28.4 ms | 29.0 ms |
| House, `terrace`, 16:36 | 10.9 ms | 11.5 ms | 8.8 ms | 12.0 ms | 12.6 ms | 28.3 ms | 28.8 ms |
| Church, `nave`, 10:36 | 9.3 ms | 9.8 ms | 8.3 ms | 9.7 ms | 10.2 ms | 26.6 ms | 27.4 ms |
| Church, `south`, 10:36 | 8.4 ms | 8.9 ms | 7.4 ms | 8.9 ms | 9.3 ms | 25.8 ms | 26.6 ms |
| Street, `street`, 21:00 | 10.1 ms | 10.6 ms | 9.0 ms | 10.5 ms | 11.0 ms | 27.5 ms | 28.1 ms |
| Street, `puddle`, 21:00 | 9.4 ms | 10.0 ms | 8.3 ms | 9.8 ms | 10.3 ms | 26.8 ms | 27.5 ms |
| Street, `bar`, 21:00 | 11.9 ms | 12.5 ms | 10.7 ms | 12.7 ms | 13.3 ms | 30.1 ms | 42.6 ms |

A picture at 60 a second has 16.7 ms. With DLSS, 4.8 to 8.3 ms of them are left for the rest of a game, even if nothing works at the same time. In version 0.33.0, the same pictures took 18.4 to 39.4 ms at rest.

**With fog or a fire**, with DLSS and at rest (`--fog 60`, which is how far one can see in metres, or `--fire`):

| Place | Fog | Slow ones | The card alone | A camp fire | Slow ones | The card alone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| House, `living`, 14:12 | 14.3 ms | 14.8 ms | 11.7 ms | 15.4 ms | 16.0 ms | 12.4 ms |
| House, `kitchen`, 21:30 | 15.3 ms | 16.1 ms | 12.6 ms | 16.4 ms | 17.0 ms | 13.3 ms |
| House, `terrace`, 16:36 | 17.6 ms | 18.3 ms | 14.9 ms | 16.0 ms | 16.7 ms | 12.9 ms |
| Church, `nave`, 10:36 | 13.5 ms | 14.0 ms | 11.9 ms | 13.7 ms | 14.4 ms | 11.7 ms |
| Church, `south`, 10:36 | 12.2 ms | 12.7 ms | 10.7 ms | 13.0 ms | 13.7 ms | 11.0 ms |
| Street, `street`, 21:00 | 14.3 ms | 14.9 ms | 12.6 ms | 15.2 ms | 15.9 ms | 13.1 ms |
| Street, `puddle`, 21:00 | 13.6 ms | 13.9 ms | 11.9 ms | 14.4 ms | 15.1 ms | 12.3 ms |
| Street, `bar`, 21:00 | 16.5 ms | 17.1 ms | 14.8 ms | 22.7 ms | 23.5 ms | 20.5 ms |

These runs keep to light for 1280x720 pixels, however long it takes. In a window, the studio follows light for 853x480 instead if it takes more than 13.7 ms, so that there are 60 pictures a second. Of all these places, that is only so for the fire in front of the bar, where flames cover much of the picture with panes of glass before and behind them. There, a picture takes 14.6 ms then, and the card 12.4 ms.

**Version 0.35.0 is faster.** It leaves out [checks of `wgpu` that a shader doesn't need](design.md#speed). The same pictures, with a camera that rests, in both versions on 28 December 2026. Each was taken twice, one version after the other, and the shorter time counts:

| Place | Light | Whole picture | Light in fog | Whole picture in fog |
| --- | ---: | ---: | ---: | ---: |
| House, `living`, 14:12 | 6.0 → 5.8 ms | 10.5 → 10.3 ms | 9.2 → 8.4 ms | 14.4 → 13.6 ms |
| House, `kitchen`, 21:30 | 6.4 → 6.3 ms | 11.0 → 10.8 ms | 10.1 → 9.3 ms | 15.3 → 14.5 ms |
| House, `terrace`, 16:36 | 6.3 → 6.0 ms | 11.0 → 10.7 ms | 12.2 → 11.2 ms | 17.7 → 16.5 ms |
| Church, `nave`, 10:36 | 6.2 → 6.0 ms | 9.3 → 9.0 ms | 9.8 → 9.2 ms | 13.5 → 12.9 ms |
| Church, `south`, 10:36 | 5.5 → 5.2 ms | 8.5 → 8.2 ms | 8.6 → 8.0 ms | 12.2 → 11.6 ms |
| Street, `street`, 21:00 | 6.9 → 6.6 ms | 10.1 → 9.8 ms | 10.5 → 9.8 ms | 14.2 → 13.5 ms |
| Street, `puddle`, 21:00 | 6.3 → 6.1 ms | 9.5 → 9.2 ms | 9.8 → 9.2 ms | 13.5 → 12.9 ms |
| Street, `bar`, 21:00 | 8.7 → 8.0 ms | 11.9 → 11.2 ms | 12.7 → 11.4 ms | 16.5 → 15.2 ms |

So 5.5 to 8.5 ms of a picture at 60 a second are left at rest, and all of these places keep to 60 in fog as well, even if nothing works at the same time. How far the light is off in the rooms above didn't change in any digit of the table.

**Version 0.37.0 is calmer**, and takes as long. Lamps that one ray in a hundred meets made the whole glow around them flash, and single photons that moving water had sent somewhere were coloured spots ([how both are gone](design.md#lighting-for-games-ferron-light)). A flash is a spot of 320 pixels or more that is brighter by 25 of 255 than anything around it in the picture before and in the next one. That is also so for glowing balls that someone throws past the eye, which make three of them in each walk. A spot has another colour than the same place usually has, by 14 of 255, on 192 pixels or more. 28 December 2026, at 2560x1440 with DLSS:

| Pictures | 0.36.0 | 0.37.0 |
| --- | ---: | ---: |
| Flashes in a walk through the street at night, 480 pictures | 27 | 10 |
| The same in fog, 60 m | 97 | 10 |
| Coloured spots in the `living` room at 21:30, 182 pictures | in about 90 | 0 |
| Whole picture, `living`, 14:12 | 10.7 ms | 10.4 ms |
| `kitchen`, 21:30 | 11.0 ms | 11.0 ms |
| `terrace`, 16:36 | 10.9 ms | 10.8 ms |
| `terrace` in fog, 60 m | 16.7 ms | 16.5 ms |
| `nave`, 10:36 | 9.3 ms | 9.3 ms |
| `street`, 21:00 | 10.0 ms | 10.0 ms |
| `bar`, 21:00 | 11.4 ms | 11.3 ms |
| `bar` in fog, 60 m | 15.5 ms | 15.2 ms |

A little light goes missing where few photons come through moving water. Measured once, in a scene that isn't in the repository, with a lamp in a small pool that never rests: the ceiling above it has 1.032 cd/m² in 0.37.0 and 1.041 in 0.36.0, with the 131,072 photons of a normal picture. With only 1,024 photons, it is 0.943 and 1.052. The exact tracer has 1.074.

**Version 0.38.0 has less noise**, because its rays know [where small bright things are](design.md#lighting-for-games-ferron-light). The noise is how much a pixel differs from picture to picture before DLSS makes it clear, over its light, for the middle one of all blocks of 16x16 pixels that are darker than white. The mesh is how strong the pattern is that DLSS repeats every 8 pixels on even surfaces, in steps of 255. 28 December 2026, at 2560x1440 with DLSS, first the number of 0.37.0 and then that of 0.38.0:

| View | Noise | Mesh | Whole picture |
| --- | ---: | ---: | ---: |
| `living`, 21:30 | 3.93, 2.13 | 0.80, 0.20 | 10.7 ms, 10.9 ms |
| `kitchen`, 21:30 | 0.96, 0.93 | 0.00, 0.00 | 11.1 ms, 11.5 ms |
| `terrace`, 16:36 | 1.17, 1.19 | 0.06, 0.06 | 10.9 ms, 11.1 ms |
| `terrace` in fog, 60 m | | | 16.6 ms, 16.7 ms |
| `nave`, 10:36 | 3.05, 2.87 | 0.18, 0.18 | 9.3 ms, 9.6 ms |
| `street`, 21:00 | 8.75, 7.33 | 0.37, 0.28 | 10.0 ms, 10.6 ms |
| `bar`, 21:00 | 8.76, 7.73 | 0.21, 0.15 | 11.4 ms, 12.1 ms |
| `bar` in fog, 60 m | | | 15.2 ms, 15.9 ms |

A wall that only gets light from a paper lamp 10 cm wide, 1 m away, shows the most: the noise falls from 38 to 4.1 (`cargo test --release -p ferron-light --test live rays_find -- --nocapture`). To get there without spots would take 80 times as many rays. The light stays as it was. Over 17 views of the church by day and 19 of the street, it is off from the exact light by 1.39% and 0.78% on average on the whole, and by 1.40% and 0.84% in 0.37.0 (`PICTURES=600 target/release/examples/places compare target/places 1024 hall`, and `street`).

**Version 0.39.0 is faster in fog.** Light that glass sends into fog no longer gets cells of its own where nobody could see a difference, and there are fewer rays to the Sun and to lamps ([how](design.md#haze-in-games-ferron-light)). 28 December 2026, at 2560x1440 with DLSS and at rest, in fog of 60 m. In clear air, all of them take as long as in 0.38.0:

| Place | 0.38.0 | 0.39.0 | Slow ones | The card alone | In clear air |
| --- | ---: | ---: | ---: | ---: | ---: |
| House, `living`, 14:12 | 13.5 ms | 12.3 ms | 12.8 ms | 9.9 ms | 10.6 ms |
| House, `kitchen`, 21:30 | 14.8 ms | 14.2 ms | 14.8 ms | 11.8 ms | 11.3 ms |
| House, `terrace`, 16:36 | 16.6 ms | 14.0 ms | 14.9 ms | 11.6 ms | 11.1 ms |
| Church, `nave`, 10:36 | 13.3 ms | 11.7 ms | 12.3 ms | 10.3 ms | 9.6 ms |
| Church, `south`, 10:36 | 12.0 ms | 10.8 ms | 11.4 ms | 9.5 ms | 8.8 ms |
| Street, `street`, 21:00 | 14.0 ms | 13.3 ms | 14.0 ms | 11.8 ms | 10.4 ms |
| Street, `puddle`, 21:00 | 13.4 ms | 12.7 ms | 13.2 ms | 11.2 ms | 9.8 ms |
| Street, `bar`, 21:00 | 15.8 ms | 14.9 ms | 15.4 ms | 13.4 ms | 12.0 ms |

The noise stays the same within 3% in all of the five places where it was measured, and a walk through the foggy street has 12 flashes in 482 pictures, and had 13. The foggy sky over the terrace had about 25 bright dots in each picture in 0.38.0, and has none now. Before, light in fog grew while someone stood still: by 21% on the street within 40 seconds, and up to twice in places. Now it stays the same (`cargo test -p ferron-light --test hazes fog_stays`).

**Version 0.40.0 has more accurate light in fog.** The fog lies on a ground, and cells in the air know better from where their light comes ([how](design.md#haze-in-games-ferron-light)). This is the light of `Live` against the exact tracer of the same version, on the whole and for the middle one and nine of ten blocks of 60x60 pixels (`FOG=60 PICTURES=500 target/release/examples/places compare target/places 512 day terrace`, 29 December 2026):

| View | 0.39.0 | Middle block | 9 of 10 | 0.40.0 | Middle block | 9 of 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `terrace` in fog, 15 m | +2.6% | 4.0% | 13.0% | +1.8% | 3.1% | 9.2% |
| `terrace` in fog, 60 m | -2.0% | 3.7% | 9.2% | +0.7% | 2.1% | 7.0% |
| `nave` in fog, 60 m | +4.7% | 14.5% | 32.9% | +2.0% | 9.8% | 24.3% |
| `street` in fog, 60 m | -4.8% | 7.3% | 18.3% | -5.6% | 6.5% | 18.0% |
| `nave` in clear air | +1.6% | 2.3% | 6.0% | +1.5% | 2.3% | 5.3% |

The exact light of the nave in fog is still off by 7% in the middle block itself, with 1,024 paths for each pixel. It also changed: in 0.39.0, the fog went on below the ground for ever, and the nave had 132 cd/m² on average. With a ground, it has 95.

That takes up to 0.4 ms of a picture, at 2560x1440 with DLSS and at rest. In clear air, nothing changes:

| Place in fog, 60 m | 0.39.0 | 0.40.0 | Slow ones | The card alone |
| --- | ---: | ---: | ---: | ---: |
| House, `living`, 14:12 | 12.0 ms | 12.4 ms | 12.7 ms | 10.1 ms |
| House, `kitchen`, 21:30 | 14.0 ms | 14.3 ms | 14.7 ms | 11.9 ms |
| House, `terrace`, 16:36 | 13.9 ms | 13.9 ms | 14.4 ms | 11.6 ms |
| Church, `nave`, 10:36 | 11.6 ms | 11.8 ms | 11.9 ms | 10.4 ms |
| Church, `south`, 10:36 | 10.8 ms | 10.8 ms | 11.0 ms | 9.5 ms |
| Street, `street`, 21:00 | 13.2 ms | 13.5 ms | 14.0 ms | 12.1 ms |
| Street, `puddle`, 21:00 | 12.7 ms | 13.0 ms | 13.2 ms | 11.5 ms |
| Street, `bar`, 21:00 | 14.9 ms | 15.1 ms | 15.5 ms | 13.7 ms |

**Version 0.41.0 has light that glides with the sky.** Before, it jumped every two seconds, and all cells in fog began anew when the Sun came out of a cloud ([how it works now](design.md#lighting-for-games-ferron-light)). This is how much blocks of 80x80 pixels differ between runs with other random numbers, 15 pictures after the Sun came out, on the `terrace` at 16:36 in fog of 15 m, at 2560x1440 with DLSS on an RTX 4080 (29 December 2026, a copy that takes the seed from outside):

| Version | On average | 99 of 100 are too bright by less than | The brightest one |
| --- | ---: | ---: | ---: |
| 0.39.0, 6 runs | 10.8% | 42% | 2.6 times |
| 0.40.0, 9 runs | 10.8% | 40% | 2.8 times |
| 0.41.0, 8 runs | 2.9% | 8% | 1.2 times |

When the Sun gets ten times as bright within two seconds, this is how much light a picture on the way has, over the same picture after it has stood still (`make card-test`):

| Place | Halfway up | Nearly up | Halfway down | Nearly down |
| --- | ---: | ---: | ---: | ---: |
| A yard in fog, 20 m | 0.988 | 0.956 | 1.024 | 1.018 |
| A room with a hole in its roof | 1.002 | 0.988 | 1.012 | 0.997 |

The graphics card takes as long as before. The processor takes 0.1 to 0.3 ms more for a picture, and works on the next one while the card is busy. A new sky in fog, every two seconds, takes it 2.2 ms instead of 5.9 ms, because four threads share the work.

**Version 0.42.0 has no bright dots when a thin cloud is in front of the Sun,** because the light right around the Sun counts as light of the Sun ([why](design.md#the-sky-ferron-light)). In a small scene with two walls and a ground, whose Sun shines through a layer of clouds with a depth of 1.5, 71% of that light doesn't come from the disc itself (`cargo test -p ferron-light look_tests -- --nocapture`). The table is from `make card-test` on an RTX 4080 (29 December 2026), and its rows for 0.41.0 are from a copy of this version without that change. A dot is a pixel with more than eight times the light it should have, in a picture of 64x48 pixels without a denoiser:

| Air | Version | Light over that of the exact tracer | Blocks of 16x16 pixels | Dots in a picture |
| --- | --- | ---: | ---: | ---: |
| Clear | 0.41.0 | 0.997 | -1.9% to +1.6% | 11.3 |
| | 0.42.0 | 1.000 | -0.4% to +0.4% | 0.07 |
| Fog, 60 m | 0.41.0 | 0.970 | -9.0% to -0.6% | 3.3 |
| | 0.42.0 | 1.020 | -2.4% to +4.6% | 0.17 |

On the `terrace` with clouds on 40% of the sky, ten moments between 14:00 and 14:16 had 92 small bright dots on a part of the wall with version 0.41.0, 45 of them in one picture. Now they have 15, and no picture has more than 5. Whole pictures take as long as before on the graphics card, and about 0.1 ms longer on the processor.

**Version 0.43.0 blinks less, and is a bit faster.** Walks through the places had patches of light that came and went, dots at lamps, and lamps that flashed in fog ([what caused it](design.md#lighting-for-games-ferron-light), and [in fog](design.md#haze-in-games-ferron-light)). These walks have 480 pictures at 2560x1440 with DLSS. Six of them go the same way with other random numbers, and each is compared with the median of the other five of the same version, as the mean over all six. Both numbers are per picture. A dot is a place where the picture, made smaller to 640x360, is suddenly brighter by at least 40 of 255 than it should be, within an even area, and wasn't in the picture before. A patch is a group of blocks of 16x16 pixels of that size whose brightness jumps by at least 3 of 255 from one picture to the next, and shouldn't. 29 December 2026, on the RTX 4080, measured with a copy that takes the seed from outside:

| Walk | Dots in a picture | Patches in a picture |
| --- | ---: | ---: |
| House, `living`, by day | 1.65 → 0.20 | 2.13 → 1.79 |
| The same at 21:30 | 0.01 → 0.03 | 1.13 → 1.18 |
| The same by day in fog | 0.58 → 0.20 | 3.47 → 2.43 |
| Garden with clouds | 0.20 → 0.08 | 0.98 → 0.66 |
| Its sky | 0.08 → 0.01 | 0.15 → 0.10 |
| Terrace in fog | 0.61 → 0.18 | 2.51 → 2.07 |
| Church | 0.06 → 0.02 | 0.31 → 0.16 |
| Church in fog | 0.28 → 0.04 | 2.06 → 0.61 |
| Street at night | 0.06 → 0.10 | 2.29 → 2.11 |
| The same in fog | 0.29 → 0.26 | 3.73 → 1.24 |
| Bar behind windows | 0.42 → 0.48 | 11.40 → 11.26 |

The bar still has as many as before. Its patches are the shine of a hundred bottles, and its dots are images of lamps in them ([what is left](design.md#lighting-for-games-ferron-light)). In the room and the street at night there were few dots before, and now there are 0.02 and 0.04 more in a picture.

The bounced light takes less time at the same noise, because a ray from a place where no lamp is bright enough to notice doesn't ask for six of them any more, because rays that hardly bring anything stop, and because matte light and rough shine share their rays. First 0.42.0 and then 0.43.0, each taken twice in turns, and the shorter time counts. Fog is 60 m. For the last column, 95 of 100 pictures in fog are faster than that. 30 December 2026:

| Place | Bounced light | All light | Whole picture | In fog: all light | Whole picture | Slow ones |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| House, `living`, 14:12 | 3.24 → 2.91 ms | 5.9 → 5.4 ms | 10.7 → 10.3 ms | 7.7 → 7.4 ms | 12.7 → 12.4 ms | 13.4 → 12.9 ms |
| House, `kitchen`, 21:30 | 3.35 → 3.24 ms | 6.5 → 6.4 ms | 11.4 → 11.3 ms | 9.2 → 9.7 ms | 14.1 → 14.6 ms | 15.6 → 15.1 ms |
| House, `terrace`, 16:36 | 3.04 → 2.75 ms | 6.3 → 5.9 ms | 11.1 → 10.9 ms | 9.1 → 8.8 ms | 14.0 → 14.0 ms | 14.6 → 14.3 ms |
| Church, `nave`, 10:36 | 3.66 → 3.04 ms | 6.4 → 5.7 ms | 9.8 → 9.0 ms | 8.5 → 7.8 ms | 12.1 → 11.3 ms | 12.7 → 11.6 ms |
| Church, `south`, 10:36 | 3.19 → 2.70 ms | 5.6 → 4.9 ms | 9.0 → 8.3 ms | 7.5 → 6.9 ms | 11.1 → 10.5 ms | 11.7 → 10.7 ms |
| Street, `street`, 21:00 | 4.41 → 3.69 ms | 7.2 → 6.5 ms | 10.7 → 10.0 ms | 10.3 → 10.2 ms | 14.0 → 13.9 ms | 15.4 → 14.2 ms |
| Street, `puddle`, 21:00 | 3.91 → 3.47 ms | 6.6 → 6.2 ms | 10.0 → 9.7 ms | 9.7 → 9.8 ms | 13.3 → 13.5 ms | 14.6 → 13.8 ms |
| Street, `bar`, 21:00 | 5.46 → 4.12 ms | 8.8 → 7.7 ms | 12.3 → 11.3 ms | 12.0 → 11.8 ms | 15.7 → 15.6 ms | 17.6 → 15.9 ms |

The bounced light takes 3 to 25% less time. In fog, a part of that goes to the lists of lamps, and the kitchen at night takes 0.5 ms longer than before.

While the eye walks, a part of it goes to cells that are new, where rays look further, and in the bar to windows that always show their lamps. In the second half of the walks above, whole pictures take 11.1 → 10.7 ms in `living`, 12.9 → 12.9 ms there in fog, 12.3 → 12.5 ms in the bar, and about 15 ms in the foggy street, as before. In all of them, 95 of 100 are ready within 15.8 ms.

**Version 0.44.0 has far fewer sparkles and patches.** While one walks, 0.43.0 still had white dots on sunlit walls and grass, coloured ones on dark walls in fog, and patches and glows that came and went ([what they were](design.md#ray-reconstruction-ferron-denoise)). The numbers are from walks like those above, three times each with other random numbers, 480 pictures at 2560x1440 with DLSS, looked at in 1280x720. All that only one of the three shows is wrong:

* A sparkle is a spot of a few pixels, brighter than all around it by at least 25 of 255. It counts once for as long as it is there. In brackets are those of 60 or more.
* A patch is a group of blocks of 16x16 pixels whose mean is off by 8 of 255 or more, while the other two agree. It counts once until it is gone for 12 pictures. In brackets are those of 16 or more.
* The glow is how many of the 3,600 blocks of a picture are off by 12 of 255 or more in brightness, however slowly that came.
* The light is the mean of all pictures against that of 0.43.0.

31 December 2026, on the RTX 4080:

| Walk | Sparkles in a second | Patches in a second | Glow | Light |
| --- | ---: | ---: | ---: | ---: |
| House, `living`, by day | 18.5 (3.9) → 3.8 (0.1) | 11.8 (0.3) → 11.2 (0.1) | 0.55 → 0.05 | 0.993 |
| The same at 21:30 | 6.3 (0.4) → 2.2 (0.1) | 8.4 (0.2) → 7.0 (0.2) | 0.19 → 0.11 | 0.996 |
| Garden with clouds | 20.8 (3.3) → 0.4 (0.0) | 2.8 (0.1) → 1.5 (0.0) | 0.08 → 0.01 | 0.999 |
| Its sky | 6.6 (1.4) → 0.6 (0.0) | 2.0 (0.1) → 1.2 (0.0) | 0.05 → 0.00 | 1.002 |
| Church in fog | 12.9 (1.6) → 1.8 (0.1) | 23.1 (0.3) → 9.0 (0.0) | 12.6 → 0.82 | 0.988 |
| Street at night | 46.9 (4.2) → 22.7 (1.8) | 28.5 (1.0) → 22.5 (0.3) | 2.44 → 1.19 | 0.999 |
| The same in fog | 40.5 (5.5) → 9.6 (0.8) | 21.6 (1.1) → 12.3 (0.2) | 0.76 → 0.07 | 0.994 |

We looked at the 28 strongest sparkles that are left in the clear street. All of them are images of lamps and neon signs in car paint, glass and window frames, which one walk finds a picture or two earlier than another ([what is left](design.md#lighting-for-games-ferron-light)).

That costs a bit of light where few rays bring most of it. For an eye that rests, with all light that came into DLSS in 0.43.0 as 1, the finished picture had 0.994 of it in `living` and now has 0.978. In fog, that is 0.956 → 0.930 in the street and 0.994 → 0.933 in the church, where 0.02 are gone before DLSS already.

It also costs a bit of time. First 0.43.0 and then 0.44.0, each taken twice in turns, and the shorter time counts. Fog is 60 m:

| Place | Whole picture | Slow ones | In fog: whole picture | Slow ones |
| --- | ---: | ---: | ---: | ---: |
| House, `living`, 14:12 | 10.5 → 10.6 ms | 11.5 → 11.3 ms | 12.6 → 12.9 ms | 13.7 → 13.6 ms |
| House, `kitchen`, 21:30 | 11.6 → 11.7 ms | 12.4 → 12.3 ms | 15.3 → 15.6 ms | 16.5 → 16.3 ms |
| House, `terrace`, 16:36 | 11.1 → 11.1 ms | 12.2 → 11.8 ms | 14.3 → 14.7 ms | 15.4 → 15.6 ms |
| Church, `nave`, 10:36 | 9.1 → 9.3 ms | 9.8 → 10.0 ms | 11.5 → 12.1 ms | 12.6 → 12.8 ms |
| Church, `south`, 10:36 | 8.4 → 8.6 ms | 9.0 → 9.3 ms | 10.6 → 11.1 ms | 11.5 → 12.0 ms |
| Street, `street`, 21:00 | 10.2 → 10.4 ms | 10.9 → 11.0 ms | 14.0 → 14.7 ms | 15.8 → 15.7 ms |
| Street, `puddle`, 21:00 | 9.7 → 9.9 ms | 10.4 → 10.6 ms | 13.5 → 14.3 ms | 14.2 → 15.4 ms |
| Street, `bar`, 21:00 | 11.4 → 11.6 ms | 12.1 → 12.3 ms | 15.6 → 16.7 ms | 18.2 → 17.5 ms |

In fog, the bar is now right at the limit for 60 pictures a second. The time goes to many small steps, most of it to the looks through glass and to the light that places take from the cells around them.

**Version 0.44.1 has no windows that go out for a picture.** Two faults came with 0.44.0. In the foggy church, parts of the windows behind the altar were dark for a single picture while the eye walked towards them, at three moments in eight seconds. And candles in cups of glass had no flames in fog, only a glow ([why](design.md#lighting-for-games-ferron-light)). The counts above can't show either, because they only see what the runs of a version differ in, and this was the same in all of them.

So there is one more count now. It compares the means of all three runs of two versions on the same walk, so that all that moves cancels out. A blink is a group of blocks of 16x16 pixels where that difference is off by 6 of 255 or more for one to four pictures, and is as before after that. In the church in fog, there are 7 between 0.44.0 and 0.44.1 where 0.44.0 is the one that changes, with up to 54 of 255, and one where 0.44.1 is, with 6 of 255. We looked at the largest ones between 0.43.0 and 0.44.1 in all seven walks. None of them is a blink: they are edges and stained glass that pass by, which one version shows more clearly, or the Sun that goes behind a cloud.

At night in fog, what the brightest pixels at the rack with the candles bring to DLSS was 2.56 times what looks white in 0.43.0, 0.21 times in 0.44.0, and is 2.53 times now, as a mean over the place around the rack. The counts of the table above are about the same as in 0.44.0: at most 0.9 in a second lower, and 0.3 higher for patches in the church in fog.

It takes about as long as 0.44.0. In the eight places above, clear and in fog, and each taken twice in turns, the difference is between -0.5 and +0.1 ms. The bar in fog is still at the limit, with 16.9 ms.

**In version 0.45.0, what windows and chrome mirror stays sharp while one walks past, and lamps in them leave no trail.** DLSS and the eye used to hear only how the glass moves, and not how the image in it does ([how it works](design.md#lighting-for-games-ferron-light)). On the street at night, the mirrored sign of the pharmacy was a white bar for up to 30 pictures in two of three runs with 0.44.4, and can be read in all three now. The image of a lamp in the side window of the red car had a tail up to as long as two lamps, and now has none. Each lamp in a shop window had a second, pale one that stuck to the door frame, which is gone. The chrome around the windows of the car is a clean edge instead of a row of dots.

Sparkles in the seven walks, first 0.44.4 and then 0.45.0, 1 January 2027, counted as for 0.44.3 below. Without the street, the differences are chance, and a part of those on the street may be, too: an earlier build of 0.45.0 had 18.1 there.

| Walk | Sparkles a second | By 60 of 255 or more, in all | Coloured spots of 5 a second | Patches a second |
| --- | ---: | ---: | ---: | ---: |
| House, `living`, by day | 2.6 → 2.4 | 2 → 2 | 1.46 → 1.25 | 8.8 → 8.9 |
| The same at 21:30 | 1.8 → 2.0 | 6 → 7 | 1.21 → 1.29 | 7.2 → 7.2 |
| Garden with clouds | 0.4 → 0.3 | 0 → 0 | 0.17 → 0.08 | 1.5 → 1.3 |
| Its sky | 0.6 → 0.3 | 0 → 0 | 0.25 → 0.21 | 1.1 → 0.7 |
| Church in fog | 2.5 → 2.5 | 3 → 1 | 0.54 → 0.54 | 8.9 → 7.3 |
| Street at night | 20.0 → 16.4 | 33 → 23 | 3.42 → 3.21 | 22.2 → 23.1 |
| The same in fog | 10.1 → 8.6 | 19 → 16 | 2.75 → 3.00 | 8.8 → 8.1 |
| All | 38.0 → 32.5 | 63 → 49 | 9.8 → 9.6 | 58.4 → 56.6 |

This costs 0.1 ms of a whole picture, as a mean of the eight places above in the clear and in fog, each taken twice in turns with 0.44.4. In the clear it is 0.3 ms at most, and in fog 0.4 ms. Along the street it is 0.1 ms in the clear (11.3 ms) and 0.4 ms in fog (16.1 ms). The bar in fog now takes 17.3 ms instead of 16.9, so it is the only one of these places without 60 pictures a second.

**Version 0.44.4 has no green spots around neon signs any more, and their light on wet roads is there from the start.** Both faults were new in 0.44.3, and its counts below didn't show them ([why](design.md#lighting-for-games-ferron-light)). Behind the thick glass of a bus stop and at the bar, bright green spots stood around the signs, most of them in the first 20 pictures after a start, and some were still there after 15 seconds. And after a start, the red shine of a neon sign on the wet road took about four seconds to get bright. This is how bright its red is at the bus stop, as it is in the finished picture, of 255:

| Picture after a start | 3 | 10 | 20 | 60 | 240 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.44.2 | 76 | 88 | 85 | 74 | 56 |
| 0.44.3 | 15 | 27 | 29 | 36 | 56 |
| 0.44.4 | 71 | 78 | 64 | 60 | 56 |

The counts missed it because our seven walks never begin at a neon sign, and because all of them compare how three runs of the same version differ. So there are two more checks now. One starts in 50 views of the house, the street and the church, and the other goes along the walks. Both compare the colour and brightness of blocks of 8x8 pixels with those of another version. Of 14,400 blocks in each view, this many are off by 25 of 255 or more in all 50 views together, as the mean of three runs, and in brackets are those that one run of 0.44.2 is off from its others:

| Picture after a start | Redder | Greener | Bluer | Brighter | Darker |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 13.3 (18.7) | 3.7 (4.3) | 11.7 (13.3) | 55.7 (81.3) | 14.0 (8.3) |
| 10 | 13.3 (10.3) | 1.3 (4.3) | 2.7 (3.3) | 53.7 (44.0) | 28.0 (0.7) |
| 20 | 4.7 (4.0) | 0.3 (0.3) | 4.7 (4.7) | 19.3 (15.3) | 33.0 (0.3) |
| 60 | 0.3 (0.3) | 0.3 (1.7) | 1.3 (0.0) | 7.0 (4.0) | 29.0 (2.3) |
| 240 | 0.0 (0.0) | 0.0 (1.0) | 0.0 (0.3) | 3.0 (1.0) | 7.3 (0.0) |

So the colours are as in 0.44.2. In six views of the street, 5829 blocks were greener in the third picture of 0.44.3, and 3 are now. Most of the darker ones are one white post at the bar. One pixel in 400 has its light, 400 times white, and now it takes some seconds to get as bright as it was. At rest it is as in 0.44.2, which is darker than it should be.

A part of what 0.44.3 gained is gone again, because a spark now may stay where tiles around have some, too. First 0.44.3 and then 0.44.4, 1 January 2027, counted as for 0.44.3 below:

| Walk | Sparkles a second | By 60 of 255 or more, in all | Coloured spots of 5 a second | Patches a second |
| --- | ---: | ---: | ---: | ---: |
| House, `living`, by day | 2.8 → 2.6 | 1 → 2 | 1.88 → 1.46 | 9.5 → 8.8 |
| The same at 21:30 | 1.4 → 1.8 | 3 → 6 | 1.21 → 1.21 | 7.3 → 7.2 |
| Garden with clouds | 0.3 → 0.4 | 0 → 0 | 0.17 → 0.17 | 1.6 → 1.5 |
| Its sky | 0.2 → 0.6 | 0 → 0 | 0.21 → 0.25 | 1.0 → 1.1 |
| Church in fog | 2.5 → 2.5 | 5 → 3 | 0.50 → 0.54 | 7.7 → 8.9 |
| Street at night | 18.1 → 20.0 | 23 → 33 | 3.58 → 3.33 | 21.5 → 22.7 |
| The same in fog | 9.4 → 10.1 | 16 → 19 | 2.46 → 2.75 | 9.8 → 8.8 |
| All | 34.7 → 38.0 | 48 → 63 | 10.0 → 9.7 | 58.4 → 58.9 |

In 0.44.2, all sparkles were 42.9 a second, and 77 of them strong.

For an eye that rests for 3000 pictures, the garden, the evening in the living room, and the street and church in fog are as bright as with 0.44.3, within 1%.

There is one more pass over the picture. In the eight places above, each taken twice in turns, it takes 0.16 ms longer on average in the clear and 0.11 ms in fog, and 0.3 ms at most. The bar in fog still takes 16.9 ms.

**Version 0.44.3 has fewer sparkles and no glows that come out of nowhere in the street at night.** In 0.44.2, an orange glow stood on the black wall of an alley for six pictures, and a yellow dot on a shop front. Both came from the step that takes single bright rays away before DLSS gets the light ([why](design.md#lighting-for-games-ferron-light)). Sparkles are pixels that are much brighter than before and after in only one of three runs. Blinks are blocks of 16x16 pixels that jump in all three runs at once, compared with the other version on the same walk. First 0.44.2 and then 0.44.3, 1 January 2027, each from 24 seconds:

| Walk | Sparkles a second | By 60 of 255 or more, in all | Coloured spots of 5 a second | Patches a second |
| --- | ---: | ---: | ---: | ---: |
| House, `living`, by day | 2.9 → 2.8 | 0 → 1 | 1.88 → 1.88 | 9.0 → 9.5 |
| The same at 21:30 | 2.5 → 1.4 | 4 → 3 | 1.21 → 1.21 | 7.0 → 7.3 |
| Garden with clouds | 0.4 → 0.3 | 0 → 0 | 0.33 → 0.17 | 1.4 → 1.6 |
| Its sky | 0.5 → 0.2 | 0 → 0 | 0.21 → 0.21 | 1.0 → 1.0 |
| Church in fog | 2.6 → 2.5 | 7 → 5 | 0.58 → 0.50 | 8.2 → 7.7 |
| Street at night | 23.7 → 18.1 | 49 → 23 | 3.38 → 3.58 | 22.3 → 21.5 |
| The same in fog | 10.3 → 9.4 | 17 → 16 | 2.92 → 2.46 | 9.8 → 9.8 |
| All | 42.9 → 34.7 | 77 → 48 | 10.5 → 10.0 | 58.7 → 58.4 |

There were 113 blinks in the street and now are 54, and 13 and now 6 in fog. We looked at 28 strong sparkles of the street. Nearly all of them are glints on chrome and polished frames, which the other runs show weaker or a few pictures later. Coloured spots and patches are as frequent as before, because those come from the light itself. In the church in fog, a floor cell gets a third of its light from a single ray that has met one of the coloured windows.

It costs a bit of light where a place has just come into view. After a quick turn, the street in fog is 3% darker than in 0.44.2 at first, 2% after 24 pictures and 1% after 300. In the church in fog and in the living room, it is up to 1% at first and less than 0.1% at rest. A room in fog is 2 to 3% darker for the first 24 pictures after a start. Around neon signs it did worse than that, and there it also made green spots (see 0.44.4 above).

It takes as long as 0.44.2. In the eight places above, clear and in fog, and each taken twice in turns, the difference is between -0.2 and +0.3 ms. A walk through the street in fog takes either 14.7 or 16.0 ms, by chance for each start of the program and with both versions. We don't know yet why.

**Version 0.44.2 has no strong coloured patches on the walls and curtains of the living room any more.** While one walked through the living room, a green or yellow patch stood on a white curtain for up to a second, or a pale one on a wall, in some runs and always elsewhere. Single photons and rays made them, and there were several ways to do that ([why](design.md#lighting-for-games-ferron-light)). A coloured spot is a group of blocks of 16x16 pixels whose colour changes within six pictures in only one of three runs, by this many of 255 or more. Each number is per second and from 24 seconds, so a fifth of it is chance. First 0.44.1 and then 0.44.2, 31 December 2026:

| Walk | Coloured spots of 5 | Of 8 | Patches | Sparkles | Light |
| --- | ---: | ---: | ---: | ---: | ---: |
| House, `living`, by day | 2.33 → 1.88 | 0.42 → 0.58 | 10.3 → 9.0 | 3.5 → 2.9 | 1.001 |
| The same at 21:30 | 1.58 → 1.21 | 0.29 → 0.25 | 6.7 → 7.0 | 2.2 → 2.5 | 1.002 |
| Garden with clouds | 0.21 → 0.33 | 0.04 → 0.00 | 1.2 → 1.4 | 0.3 → 0.4 | 1.001 |
| Its sky | 0.29 → 0.21 | 0.04 → 0.00 | 1.0 → 1.0 | 0.5 → 0.5 | |
| Church in fog | 1.25 → 0.83 | 0.38 → 0.04 | 10.0 → 7.8 | 1.9 → 2.2 | 0.999 |
| Street at night | 2.83 → 3.54 | 0.96 → 1.33 | 23.8 → 23.2 | 23.1 → 24.5 | 1.003 |
| The same in fog | 3.67 → 2.58 | 1.33 → 0.54 | 11.8 → 9.3 | 10.2 → 10.4 | 0.998 |
| All | 12.2 → 10.6 | 3.5 → 2.7 | 64.7 → 58.7 | 41.7 → 43.4 | |

So the numbers only change a bit. Strong spots got rarer in fog and no rarer in the clear street, and there aren't fewer sparkles. Most of what they count is at the edges of the picture, where something has just come into view, and in the pool, in the lampshade, and in car paint and glass of the street. We looked at the 24 strongest coloured spots in the living room and at the 10 to 12 strongest in the other six walks. In 0.44.1, the strongest in the living room were patches on the curtain and on the wall. Now none of them is. Two reddish glints on dark brick in the street are left, pale blobs on the lampshade, and at dusk faint tints on door frames, by up to 6 of 255. We didn't look at the weaker spots one by one.

**The air in fog is as bright while one walks as when one rests.** When the eye stops in the street in fog, the light that goes into DLSS is 1.00 of what it is after resting. It was 0.99 on the whole, and 0.95 where the fog is most of the picture.

Believing less costs a bit of light. In the 124 views that we compare with the exact tracer for an eye that rests, pictures are 0.2% darker than in 0.44.1, and off by 1.12% on average instead of 1.06%. The church loses most, up to 1.1% in its aisle.

For an eye that rests, it takes as long as 0.44.1. In the eight places above, clear and in fog, and each taken twice in turns, the difference is between -0.3 and +0.1 ms. The bar in fog still takes 16.9 ms. While one walks through the street in fog, it takes 0.3 ms longer, 15.2 instead of 14.9 ms (the mean of eight walks each).

**Without a limit for single rays**, pictures flicker about as much as with one. (Since 0.44.2 there is one again, but only for the first rays of a cell, because the eye sees the spots that a mean doesn't show.) This is how much a pixel of the finished picture changes from one picture to the next on average, for an eye that rests, measured once with a copy of version 0.34.0 that has the limit of 0.33.0:

| View | DLSS, with the limit | Without | ferron's network, with the limit | Without |
| --- | ---: | ---: | ---: | ---: |
| House at night, `living` | 0.61% | 0.64% | 1.67% | 1.67% |
| `kitchen` | 0.50% | 0.50% | 1.45% | 1.45% |
| `mirror` | 0.66% | 0.74% | 1.48% | 1.56% |
| `pool` | 0.88% | 1.15% | 1.81% | 2.08% |
| Street, `bar` | 1.32% | 1.50% | 3.50% | 3.60% |
| `alley` | 0.79% | 0.82% | 2.55% | 3.03% |
| Church in the evening, `nave` | 0.59% | 0.55% | 2.35% | 2.38% |
| `aisle` | 0.54% | 0.84% | 1.88% | 1.91% |

## The sky

`make light-sky-report` prints all of this in 12 seconds. With `SKY_MEASURED`, it also compares with the measured skies of Kider and others, whose folders one has to download. How the sky works, and what it was compared with, is in [the design](design.md#the-sky-ferron-light). These numbers are from a desktop with an RTX 4080 and 32 threads that did other work at the same time, so the times are rather too long than too short.

**Speed.** On the thread that draws, for a map with 65 pixels on each side:

| Work | Time | 1 in 100 takes longer than |
| --- | ---: | ---: |
| `Air::new`: other air, on 32 threads | 368 ms | |
| The same on 4 threads | 1,017 ms | |
| `Air::sky` by day | 0.17 ms | 0.19 ms |
| at dusk | 0.23 ms | 0.25 ms |
| at night, with the Moon and stars | 0.38 ms | 0.40 ms |
| by day with clouds | 0.84 ms | 0.90 ms |

**The sky for each pixel.** What an RTX 4080 needs for a picture with 1920x1080 pixels that all see the sky at full detail, by `make light-sky-speed`. Doing nothing takes 0.018 ms of it, and reading the map instead 0.037 ms:

| Sky | Time |
| --- | ---: |
| Noon | 0.058 ms |
| Low Sun | 0.057 ms |
| Dusk | 0.121 ms |
| Full Moon | 0.122 ms |
| Stars without the Moon | 0.092 ms |
| Noon, between two heights for which there are tables | 0.086 ms |
| Some clouds | 0.192 ms |
| Nearly all clouds | 0.290 ms |
| High red clouds after sunset | 0.250 ms |
| Clouds with the full Moon | 0.248 ms |
| Heaps with a depth, on top of the work below | 0.150 ms |

**Clouds with a depth** are made on the graphics card, a little in each frame. A picture of them takes 49 frames. `make light-clouds-report` prints this in two and a half minutes, and compares them with random walks (see [the design](design.md#clouds-with-a-depth-ferron-light)). For heaps of 600 m:

| Work for one picture | High Sun | Low Sun | Nearly all of the sky |
| --- | ---: | ---: | ---: |
| The plan from above | 0.07 ms | 0.07 ms | 0.07 ms |
| Sunlight in the clouds | 0.59 ms | 1.76 ms | 0.92 ms |
| How dense each cell is, and its sunlight | 2.53 ms | 2.66 ms | 3.66 ms |
| Light that is scattered on, for all cells once | 8.85 ms | 8.82 ms | 12.79 ms |
| The picture of half the sky | 8.18 ms | 11.46 ms | 8.95 ms |
| **In one frame, on average** | **0.41 ms** | **0.51 ms** | **0.54 ms** |
| in the longest one | 0.81 ms | 0.81 ms | 1.17 ms |

When nothing changes for 48 pictures, this work stops. How much of their light the clouds have after so many pictures from darkness:

| Clouds | 6 pictures | 12 | 24 | 48 | 96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Heaps, 700 m tall and 20 deep | 74% | 87% | 95% | 99% | 100% |
| Nearly all of the sky | 57% | 75% | 90% | 98% | 100% |
| Towers, 2,200 m tall and 60 deep | 56% | 68% | 80% | 90% | 97% |

**Light on flat ground**, all of it with the Sun, for clear air with the usual haze of the country:

| Sun | Light | By the formula of the U.S. Naval Observatory | From the sky alone | Colour of the sky alone | Colour of all light |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 90° | 124,400 lux | 123,800 lux | 21,700 lux | 9,750 K | 5,840 K |
| 60° | 105,800 lux | 102,900 lux | 20,500 lux | 9,650 K | 5,810 K |
| 30° | 55,400 lux | 51,300 lux | 16,200 lux | 9,320 K | 5,690 K |
| 10° | 13,400 lux | 11,100 lux | 8,150 lux | 8,230 K | 5,700 K |
| 5° | 5,290 lux | 4,090 lux | 4,510 lux | 7,730 K | 6,390 K |
| 0° | 924 lux | 757 lux | 924 lux | 9,060 K | 9,060 K |
| -4° | 43.8 lux | 24.4 lux | 43.8 lux | 12,900 K | 12,900 K |
| -6° | 4.62 lux | 2.99 lux | 4.62 lux | 14,400 K | 14,400 K |
| -12° | 0.0093 lux | 0.0044 lux | 0.0093 lux | 37,400 K | 37,400 K |
| -18° | 0.0010 lux | | 0.0010 lux | 4,060 K | 4,060 K |

**Ways to scatter light more than once.** The mean error over the sky, against following single pieces of light backwards. What is left at -3° is mostly the noise of that:

| Sun | Only once | More often, evenly from all sides | Six times, with its direction (ours) | Noise |
| ---: | ---: | ---: | ---: | ---: |
| 60° | 44.9% | 7.8% | 0.5% | 0.3% |
| 20° | 48.4% | 7.1% | 0.7% | 0.4% |
| 5° | 50.8% | 8.3% | 0.9% | 0.5% |
| 0° | 53.1% | 9.1% | 1.0% | 0.8% |
| -3° | 58.9% | 13.1% | 2.5% | 2.1% |

**Against the model of Wilkie and others.** Their air has rays that don't bend, and no acid high up. The first column has the same air, the others show what the difference does:

| Sun | Their air | With rays that bend | And with haze high up |
| ---: | ---: | ---: | ---: |
| 60° | 1.3% | 1.3% | 1.8% |
| 30° | 1.4% | 1.3% | 1.8% |
| 10° | 2.2% | 2.1% | 2.0% |
| 0° | 6.3% | 7.5% | 8.0% |
| -2° | 7.8% | 14.2% | 18.0% |
| -4° | 8.4% | 23.6% | 39.7% |

**Wavelengths.** 16 are within 0.63% of 64 in brightness and 0.0011 in x and y, at its worst with the Sun at -5°. Light of the Sun alone when it only has our four bands from the start:

| Sun | 16 wavelengths | Four bands |
| ---: | ---: | ---: |
| 30° | 78,100 lux, 4,835 K | 78,200 lux, 4,834 K |
| 5° | 8,510 lux, 2,663 K | 8,950 lux, 2,743 K |
| 1° | 124 lux, 851 K | 283 lux, 1,146 K |

## Surfaces

What [varnish, velvet, brushed metal and thin films](design.md#surfaces-ferron-light) cost. `cargo run --release -p ferron-light --example compare -- <folder> 24 16 <rooms>` prints it, for pictures of 960x540 on an RTX 4080. The room `surfaces` has eight balls with all of these, and the others have none of them:

| Room | Before there were these surfaces | With them in the shaders, but not in the room | With their parts in use everywhere |
| --- | ---: | ---: | ---: |
| `evening`, a room with lamps | 3.91 ms | 3.98 ms | 4.19 ms |
| `hall`, with many lamps | 5.20 ms | 5.05 ms | 5.61 ms |
| `surfaces` | | | 5.19 ms |

In `surfaces`, the live picture has 0.9998 of the light of the exact one after 64 pictures. Half of its pixels are off by less than 1.3%, 90% by less than 4.0%, and 99% by less than 11.5% (`compare <folder> 64 1024 surfaces`).

**Light under a surface** (`Matter::under`). In the room `soft`, a tenth of the picture is marble, skin and wax. In the other rows, a block of one of them fills all of it, which is the most that it can cost. The numbers are the milliseconds for the paths of light (`gather`), of which each pixel has one:

| Picture | Matte | Formula and rays through the surface nearby | **Eight steps and a leap** | The exact walk |
| --- | ---: | ---: | ---: | ---: |
| `soft` | 2.08 | 2.26 | **2.67** | 2.68 |
| Marble | 1.28 | 2.03 | **2.52** | 13.36 |
| Skin | 1.38 | 2.08 | **2.56** | 2.81 |
| Milk | 1.43 | 2.26 | **2.54** | 31.07 |

After 64 pictures, the live picture of `soft` has 1.0003 of the exact light. Half of its pixels are off by less than 0.5%, 90% by less than 10.3%, and 99% by less than 36.6%. With the exact walk in its place, these numbers are the same but for 0.1% (`compare <folder> 64 1500 soft`).

**Compiling.** When a world gets its first thing of a new kind, the graphics driver has to translate the programs again. Once it has them in its cache, the first picture is there after 0.5 s. Without the cache, it took 71 s on a desktop that was busy with other work. These surfaces are 11% of what there is to translate, as counted in instructions of the processor.

## Pictures on surfaces

How well the graphics card [packs pictures](design.md#surfaces-ferron-light), and how long that takes. `FERRON_FILES=<files> cargo test --release -p ferron-light --lib -- --ignored --nocapture picture::tests::report` prints it, here for the pictures of 6 files of `make light-assets` on an RTX 4080: Water Bottle, Toy Car, Lantern, Power plant, A Beautiful Game and Sheen Chair. The numbers are the signal over the noise in decibels, for the numbers as a texture stores them, against the same picture that isn't packed. More is better, and 48 is one step of 255 for each pixel.

| Pictures | How many | Median | Worst | Worst, a quarter as large |
| --- | ---: | ---: | ---: | ---: |
| Colours, BC7 | 87 | 52.3 | 43.0 | 39.8 |
| How rough and how much metal, BC5 | 14 | 55.0 | 44.3 | 42.0 |
| Bumps, BC5 | 15 | 49.9 | 42.7 | 46.6 |
| Rougher from afar, BC4 | 15 | 56.5 | 55.4 | 47.3 |

A picture of 4096x4096 takes 24 ms for colours and 13 to 17 ms for the others, with its way to the card and all smaller ones. A hundred of them, a third each for colours, for how rough things are, and for bumps, take 1.53 s and 2.33 GB. As they were, with four bytes for each pixel, they took 8.95 GB.

## Worlds from files

`examples/look` says how long reading a file took: `cargo run --release -p ferron-light --example look -- file <file> <folder> passes=0`. The files are those of `make light-assets`. The times are the fastest of at least seven tries on a desktop with 32 threads that did other work at the same time. Nearly all of the time goes into the pictures, which up to 8 threads decode.

| File | Size | Things | `Model::open` | `Model::put` |
| --- | ---: | ---: | ---: | ---: |
| Power plant | 43.7 MB | 285 | 194 ms | 42 ms |
| A Beautiful Game | 43.0 MB | 49 | 547 ms | 73 ms |
| Flight Helmet | 48.4 MB | 6 | 177 ms | 44 ms |
| Commercial Refrigerator | 10.1 MB | 8 | 244 ms | 18 ms |
| Pirate fort | 8.2 MB | 9 | 61 ms | 7 ms |
| Space Ship Hallway | 2.9 MB | 8 | 42 ms | 1 ms |
| Fox | 0.2 MB | 1 | 8 ms | 1 ms |

Packed files, with the fastest of at least seven tries again, and other work on the desktop. The lamp is Khronos' `StainedGlassLamp`, once as it is with KTX2 (UASTC and Zstandard), and once with the PNG and JPEG pictures from its other folder. The other two are test files of three.js:

| File | Packed | Size | `Model::open` | `Model::put` |
| --- | --- | ---: | ---: | ---: |
| Lamp, 19 pictures | KTX2 with UASTC | 10.9 MB | 93 ms | 6 ms |
| The same | JPEG and PNG | 11.5 MB | 256 ms | 6 ms |
| `coffeemat.glb`, 5 pictures | meshopt, KTX2 with ETC1S | 4.8 MB | 200 ms | 17 ms |
| `facecap.glb`, with morph targets | meshopt, KTX2 with ETC1S | 0.3 MB | 18 ms | 1 ms |

The exact pictures of the two lamps have the same light within 0.2 %.

Working out where the corners of a thing with a skin or morph targets are takes 0.05 ms for the 1,728 corners of the fox, and 0.01 ms for the 1,528 corners of the morph test. `World::bend` and the next `Stage::update` come on top of that.

## Places made in code

The places of the feature `craft`, whose parts are described in [the design](design.md#places-made-in-code-ferron-light). `make light-places-compare` prints a row for each view of a place, `ARGS` names it, and `make light-places` says how long it took to make. 26 December 2026, on a desktop with an RTX 4080 and 32 threads. The first table is from version 0.30.0. Others used the computer, too, with a load of 6 to 26, so its times are a bit too long.

| Place | Triangles one can see | In memory | Things | Shining triangles | Parts to change | Made in | On the card in |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| House | 45,534,874 | 2,124,280 | 3,700 | 5,076 by day, 5,580 later | 107 | 6.3 s | 4.1 s |
| Street | 5,829,108 | 1,517,978 | 5,438 | 51,120 | 134 | 9.4 s | 6.1 s |
| Church | 6,159,286 | 1,942,200 | 4,004 | 8,568 | 51 | 5.0 s | 4.7 s |

Pictures of one of the 67 surfaces take between 11 ms and 1.1 s with all threads, and 0.1 s for the middle one.

**The light of a game against the exact one**, at 960x540 with an eye that rests, version 0.44.0. "On the whole" compares the mean light of the picture. Then the picture is cut into blocks of 60x60 pixels, and the table has the difference of the middle one, and of the one that is worse than 9 of 10, as the median over all views. The exact picture has 512 paths for each pixel. Its own noise is in these numbers, too: up to 0.8% by day and in the evening, 3.8% in the street, and 4.9% in the house at night. The time is for the light of a picture, without making it clear, and slow pictures are the slowest 5 of the first 100. 31 December 2026 (`PICTURES=600 target/release/examples/places compare target/places 512 day`, and for the times `PICTURES=100` and 1 instead of 512):

| Place | Views | Furthest off on the whole | Middle block | Block worse than 9 of 10 | `Live` | Slow pictures |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| House by day | 18 | -4.0% (kitchen) | 1.2% | 3.8% | 4.9 ms | 7.3 ms |
| House at sunset | 18 | +1.8% (hall) | 1.6% | 4.2% | 5.0 ms | 7.6 ms |
| House at night | 18 | +2.6% (front) | 2.5% | 7.5% | 5.4 ms | 7.4 ms |
| Street | 19 | -2.5% (puddle) | 2.1% | 8.3% | 5.5 ms | 7.9 ms |
| Church by day | 17 | +2.4% (choir) | 2.1% | 4.8% | 5.1 ms | 7.8 ms |
| Church in the evening | 17 | -9.3% (stalls) | 1.6% | 4.8% | 5.3 ms | 8.4 ms |
| Church at night | 17 | -1.5% (stalls) | 3.3% | 9.9% | 5.6 ms | 8.5 ms |

Of the 124 views, 117 are within 2% of the exact light on the whole, and 123 within 5%. In version 0.43.0, these were 116 and 123, and in 0.42.0 107 and 122. On average, a view is off by 0.87%, and was by 0.84% and 1.08%. The slow pictures are those right after the start, when cells know little and rays look further instead of trusting them. The first 30 take 2 to 3 ms longer than the later ones (0.42.0: 1 ms).

These are the furthest off:

* **The choir of the church in the evening** (-9.3% at the stalls, and -7.3% in version 0.43.0), where the low Sun comes through windows of uneven, coloured glass and shines on a polished floor. A cell knows only the mean direction of such light, so the shine on the floor has the wrong shape. Few photons come there, too, and since 0.44.0 a cell needs more than a few to believe that light is sharp. Without that, it would be -7.8%. Most blocks of this picture are within 2%.
* **The kitchen by day** (-4.0% as in 0.43.0, and -3.1% in version 0.42.0).

The comparison reads every fifth picture. With every fourth one, the same thin wires of bulbs fell between the pixels each time, and the light at night looked up to 10% too weak.

## Space in 3D

Pictures of the solar system by `ferron-space` at 1920x1080. A sample is one ray for each pixel. A picture at rest gathers many, and looks finished after about 16. The longest piece is the longest time that one submission kept the card busy.

`make space-bench`, 23 December 2026, version 0.15.0, on the RTX 4080:

| Scene | ms a sample | Longest piece (ms) | Going to a date (ms) | A new view (ms) |
| --- | --- | --- | --- | --- |
| `system` | 0.07 | 0.09 | 0.0 | 0.133 |
| `earthrise` | 0.12 | 0.14 | 17.7 | 0.214 |
| `shadow` | 1.03 | 1.04 | 7.1 | 0.185 |
| `totality` | 2.45 | 4.16 | 31.8 | 0.253 |
| `redmoon` | 0.46 | 0.47 | 10.2 | 0.241 |
| `ring` | 0.35 | 0.37 | 0.0 | 0.227 |
| `crescent` | 0.47 | 0.48 | 2.7 | 0.220 |
| `transit` | 2.92 | 3.30 | 8.3 | 0.214 |
| `jupiter` | 0.11 | 0.13 | 38.9 | 0.208 |
| `saturn` | 0.08 | 0.08 | 6.8 | 0.223 |

Dates are times on one thread of a Ryzen 9 5950X. Going to a date means to follow the planets from the closest date for which NASA's places are built in, at most two years away. Finding the next eclipse of the Sun takes 27 ms.

## Black holes

Pictures of black holes by `ferron-blackhole`, live and without anything from the picture before. A picture at 60 a second has 16.7 ms.

`make hole-bench`, 25 December 2026, version 0.26.0, on the RTX 4080. The numbers are the median of five runs during which no other program used the card, apart from the desktop. They differed by up to 3%, by up to 13% for a few with a blob, a jet or one hole that is left, and by up to 17% on the clock. Next to a program that keeps the card busy, what takes longer than a few milliseconds took twice as long.

What an eye would see, at 1920x1080. Rays are one for each pixel with all of their gas. Edges are the pixels that get 16 or 64 more:

| Scene | All (ms) | Rays | Edges | Stars and Milky Way |
| --- | --- | --- | --- | --- |
| Stars behind one hole | 0.77 | 0.41 | 0.00 | 0.36 |
| Smooth disk, seen from 36 `M` | 2.51 | 1.29 | 1.01 | 0.20 |
| Disk with clouds, from 36 `M` | 6.53 | 3.33 | 3.00 | 0.20 |
| Disk with clouds, from 12 `M` | 10.69 | 6.86 | 3.71 | 0.13 |
| Falling, at 6 `M` | 0.75 | 0.39 | 0.00 | 0.36 |
| Falling, at the horizon | 0.63 | 0.44 | 0.00 | 0.19 |
| The same with a disk | 7.89 | 5.01 | 2.74 | 0.14 |
| Two holes 13 `M` apart | 6.79 | 4.40 | 2.06 | 0.34 |
| The same with a disk around each | 10.67 | 5.00 | 5.34 | 0.34 |
| Two holes as they merge | 7.79 | 4.63 | 2.81 | 0.35 |
| The hole that is left | 7.12 | 5.26 | 1.48 | 0.36 |

Radio waves at 1920x1080 with one ray for each pixel, in ms. Coarse steps are twice as long as those of the studio:

| Gas | Steps | Only light | With polarisation | And its turning in the gas |
| --- | --- | --- | --- | --- |
| Hot flow | coarse | 1.13 | 1.67 | 2.18 |
| Hot flow | as in the studio | 2.24 | 3.30 | 4.33 |
| Hot flow with a blob | coarse | 2.21 | 2.79 | 3.32 |
| Hot flow with a blob | as in the studio | 4.00 | 5.49 | 6.73 |
| Jet | coarse | 1.48 | 2.09 | 2.37 |
| Jet | as in the studio | 2.87 | 4.17 | 4.69 |

A picture as in the scene for M87\*, with 1080x1080 pixels, takes 1.32 ms for its rays and 0.36 ms for its thin rings. Blurring it and drawing the streaks takes 2.3 ms on the clock. The curves of a flare are 72 small pictures, which take 28 ms on the clock. They are made again only when something about the flare changes.

`make blackhole-bench ARGS="--spin 0.9"` has the oldest renderer, with its flat disk. Pixels on its thin ring now get 64 rays, which is most of the second pass:

| Pixels | Rays (ms) | Light and edges (ms) |
| --- | --- | --- |
| 1280x720 | 1.67 | 2.33 |
| 2560x1440 | 6.58 | 4.30 |
| 3840x2160 | 14.78 | 6.58 |

## Magnetised gas

`make plasma-bench ARGS="flat hole"`, 26 December 2026, version 0.28.0, on the RTX 4080 with driver 620.85.02. Each number is the shortest of 15 times that the graphics card gives for ten steps, because other programs used the card, too, and only ever add time. Linear and curved are the slopes. Linear ones come with half a step and then a whole one, and curved ones with three parts for each step.

| Gas | Cells | Linear, HLL (ms) | Linear, HLLD (ms) | Curved, HLLD (ms) | Million cells in a second, linear with HLLD |
| --- | --- | --- | --- | --- | --- |
| Slow, 2D | 512 × 512 | 0.211 | 0.207 | 0.363 | 1264 |
| As fast as light, 2D | 512 × 512 | 0.210 | 0.276 | 0.491 | 948 |
| Slow, 2D | 1024 × 1024 | 1.660 | 1.656 | 2.597 | 633 |
| As fast as light, 2D | 1024 × 1024 | 1.636 | 1.593 | 2.547 | 658 |
| Slow, 3D | 128 × 128 × 128 | 5.070 | 5.055 | 7.836 | 415 |
| As fast as light, 3D | 128 × 128 × 128 | 4.956 | 4.820 | 8.038 | 435 |
| Around a hole, 2D | 512 × 512 | 0.197 | 0.213 | 0.391 | 1228 |
| Around a hole, 3D | 128 × 96 × 128 | 4.253 | 3.948 | 6.479 | 398 |

Around a hole, all cells next to the axis are joined to larger ones, which is part of these times. In 2D the grid has only one cell around the axis.

A grid of 1024 × 1024 takes eight times as long as one of 512 × 512, although it has four times the cells. The smaller one probably fits into the cache of the card.

How wrong each method is after the same time is in the [design](design.md#magnetised-gas-ferron-plasma), from `make plasma-bench ARGS=choices`.

**A run as long as those of Porth et al.** (10,000 units of time) takes about 460,000 steps with 64 × 64 × 64 cells and 690,000 with 96 × 96 × 96. The first 32,000 of `make plasma-accretion` took 22 and 76 seconds with everything around them, which makes about 5 and 27 minutes with the card to itself.

**Frames of the studio** at 1920x1080 in a release build, with `ferron plasma view --scene <scene> --width 1920 --height 1080 --headless out --frames 150 --times`. All settings are the defaults, and the grids are what the scenes open with. The median of the last half of the frames, and in brackets what 95 in 100 stay below:

| Scene | Cells | A frame (ms) |
| --- | --- | --- |
| `vortices-2d` | 512 × 512 | 1.5 (1.8) |
| `rotor-2d` | 512 × 512 | 1.4 (1.6) |
| `blast-2d` | 512 × 512 | 1.6 (1.8) |
| `blast-3d` | 112 × 112 × 112 | 9.2 (12.8) |
| `fast-jet-2d` | 720 × 288 | 1.9 (2.0) |
| `fast-jet-3d` | 162 × 54 × 54 | 3.0 (3.4) |
| `islands-2d` | 768 × 384 | 2.9 (3.2) |
| `arch-3d` | 96 × 64 × 64 | 4.1 (4.4) |
| `shear-2d` | 256 × 256 | 2.5 (2.7) |
| `ring-2d` | 256 × 192 | 6.3 (6.8) |
| `ring-3d` | 80 × 53 × 48 | 6.3 (9.0) |
| `spokes-2d` | 160 × 120 | 2.0 (2.2) |
| `jets-2d` | 192 × 144 | 6.3 (6.8) |
| `strong-ring-3d` | 80 × 53 × 48 | 7.9 (9.2) |
| `gas-telescope-3d` | 72 × 48 × 48 | 14.4 (17.2) |

## Single photons and matter waves

What the methods of `ferron-quantum` cost, and how they do against simpler ones at the same error. What they are and how exact the results are stands in the [design](design.md#single-photons-and-matter-waves-ferron-quantum).

`make quantum-bench`, 25 December 2026, version 0.26.0, on a Ryzen 9 5950X and an NVIDIA GeForce RTX 4080, driver 620.85.02. Other programs kept both busy, so the times should be measured again on a quiet computer. Errors don't depend on that.

**Permanents**, which are the amplitudes for several photons at once:

| Photons | Glynn's formula with Gray's code (ms) | Sum over all orders (ms) | Relative difference |
| --- | --- | --- | --- |
| 4 | 0.00007 | 0.0004 | 5.7e-17 |
| 7 | 0.0006 | 0.073 | 2.7e-16 |
| 10 | 0.007 | 101 | 1.8e-15 |
| 16 | 0.72 |  |  |
| 20 | 15 |  |  |

**Tables.** All chances of a table from scratch, as after each part that a user moves, and then drawing pulses from them:

| Table | Parts | All chances (ms) | Pulses drawn in a second (millions) |
| --- | --- | --- | --- |
| One photon | 8 | 0.002 | 222 |
| Delayed choice | 8 | 0.004 | 180 |
| Eraser | 15 | 0.014 | 118 |
| Two photons meet | 7 | 0.002 | 226 |
| Bell's test | 9 | 0.020 | 120 |
| Bomb | 8 | 0.004 | 149 |
| Six bombs in a row | 24 | 0.024 | 80 |
| Three photons | 19 | 2.1 | 80 |
| Teleportation | 16 | 0.083 | 99 |
| Boson sampler | 43 | 0.088 | 78 |

**Steps of a matter wave.** A packet swings in a bowl that isn't round. The error for equal work, which is the number of times that the wave goes to its momenta and back:

| Step | 96 | 192 | 384 | 768 | 1,536 |
| --- | --- | --- | --- | --- | --- |
| Strang | 6.0e-3 | 1.5e-3 | 3.7e-4 | 9.3e-5 | 2.3e-5 |
| Yoshida | 4.5e-3 | 2.8e-4 | 1.7e-5 | 1.1e-6 | 6.8e-8 |
| Blanes and Moan | 1.9e-5 | 1.1e-6 | 6.9e-8 | 4.3e-9 | 2.7e-10 |
| Chin and Chen | 5.3e-6 | 3.3e-7 | 2.0e-8 | 1.3e-9 | 8.0e-11 |

**Split steps against differences between neighbours.** A free packet flies 15 wavelengths along a line, on one thread:

| Method | Cells for each wavelength | Error | Time (ms) |
| --- | --- | --- | --- |
| Differences between neighbours, a leap at a time | 32 | 0.16 | 21 |
| Differences between neighbours, a leap at a time | 64 | 0.041 | 172 |
| Differences between neighbours, a leap at a time | 128 | 0.010 | 1,300 |
| Split steps, 100 of them | 4 | 1.6e-14 | 1.0 |

In 2D and 3D the number of cells grows with a higher power, so the difference gets even larger.

**The pull of a nucleus.** The lowest level of hydrogen in 3D, which is −0.5 hartrees, on 32 × 32 × 32 cells. The spacing is in Bohr radii:

| How the potential is sampled | 0.6 | 0.5 | 0.4 |
| --- | --- | --- | --- |
| In the middle of each cell | −0.4484 | −0.4605 | −0.4723 |
| Mean over each cell | −0.4569 | −0.4678 | −0.4781 |
| Mean over the sharpest packet of the grid (Feng, Chan and Tew) | −0.3745 | −0.3903 | −0.4079 |
| From the lowest state, as we do | −0.5000 | −0.5000 | −0.5001 |

**An atom in light of 16 photons that leaks out**, for a time of 5 couplings, with room for 48 photons. The error is that of the atom's excitation or of the number of photons, whichever is larger:

| Steps | Exact parts in turn |  | Runge and Kutta, fourth order |  |
| --- | --- | --- | --- | --- |
| 25 | 5.8e-6 | 3.1 ms | 1.3e-4 | 4.7 ms |
| 50 | 1.3e-6 | 5.9 ms | 3.1e-6 | 9.3 ms |
| 100 | 3.3e-7 | 11 ms | 1.2e-7 | 19 ms |
| 200 | 8.1e-8 | 22 ms | 6.2e-9 | 37 ms |
| 400 | 2.0e-8 | 42 ms | 3.4e-10 | 75 ms |

Ours is faster down to errors of about 3e-7, and Runge and Kutta's method below that.

| Room for photons | A step of all runs at once (µs) | A step of a single run (µs) |
| --- | --- | --- |
| 16 | 10 | 0.23 |
| 32 | 50 | 0.41 |
| 64 | 270 | 0.80 |
| 128 | 1,700 | 1.8 |

A picture of Wigner's function with 256 × 256 cells takes 1.9 ms with room for 32 photons and 3.3 ms for 64.

**How entangled two particles are.** A count of the states that each one is in takes 0.9 ms with 128 places for each, 7.5 ms with 256 and 59 ms with 512. The studio looks at 256 places, about 13 times in a second.

**On the graphics card.** Milliseconds for one step of a matter wave, and for the wave of a photon at another time. Each number is the fastest of 25, because other programs only ever add time:

| Cells | Strang | Strang, with a magnet | Chin and Chen | Yoshida | Blanes and Moan | A photon |
| --- | --- | --- | --- | --- | --- | --- |
| 1,024 × 1,024 | 0.16 | 0.26 | 0.33 | 0.47 | 0.95 | 0.28 |
| 2,048 × 2,048 | 0.50 | 0.89 | 1.09 | 1.49 | 3.0 | 0.88 |
| 128 × 128 × 128 | 0.40 | 0.91 | 0.83 | 1.21 | 2.4 | 0.96 |
| 256 × 256 × 256 | 3.2 | 7.5 | 6.7 | 9.6 | 19 | 7.2 |

On lavapipe (Mesa 26.3.2), a step after Strang takes 0.9 ms with 256 × 256 cells and 3.2 ms with 64 × 64 × 64.

**Frames of the studio** at 1600x900 in a release build on the same card, with `ferron quantum view --scene <scene> --headless out --frames 90 --times`: at most 3 ms for the tables, the flat waves and two atoms (4 ms for frames that count their states), 1 to 7 ms for hydrogen, bowls and light between mirrors, 9 ms for the corral while it goes through its energies, and 10 to 12 ms for a photon in space.

## Radiation

How fast `ferron-radiation` follows particles and light, and takes X-ray and PET pictures. `make radiation-bench`, 25 December 2026, version 0.26.0, on an NVIDIA GeForce RTX 4080, driver 620.85.02, and a Ryzen 9 5950X. Each number is the best of three runs, and nothing else was using the graphics card when they began.

**Photons of visible light**, in millions a second, by how a ray finds [what it meets](design.md#radiation-ferron-radiation) (`ARGS=rays`):

* **The tank** has 11,129 sensors on its walls, and is 34 m wide and 36 m high. The light is that of 40 muons with 1 GeV, 7.5 million photons with wavelengths of 300 to 700 nm. A photon meets a few things before it ends.
* **The ice** has 5,160 sensors in a cubic kilometre. The light is that of one shower, 4 million photons. One is turned dozens of times before it ends.

| Scene | Trying everything | Tree of boxes | Ray tracing hardware |
| --- | --- | --- | --- |
| Tank | 0.46 | 489 | 763 |
| Ice | 0.05 | 39 | 50 |

All of them give every photon the same end. Trying everything was measured with fewer photons, because it takes so long.

The same by the order of the work (`ARGS=orders`). Rounds follow all photons for so many events, and then pack those that still go on together:

| Scene | Way | Each to its end | Rounds of 1 | of 4 | of 16 | of 64 |
| --- | --- | --- | --- | --- | --- | --- |
| Tank | Tree | 531 | 38 | 133 | 296 | 457 |
| Tank | Hardware | 764 | 39 | 152 | 356 | 542 |
| Ice | Tree | 39 | 13 | 45 | 63 | 56 |
| Ice | Hardware | 49 | 10 | 63 | 113 | 92 |

The studio uses the tree, and rounds of 16 in ice. From run to run the numbers differ by up to 10%, and far more when something else uses the card: then rounds of 1 took up to twice as long.

**Particles** on all 32 threads of the processor (`ARGS=particles`), until each electron has less than 50 keV and each photon less than 10 keV:

| What | A second | Million steps a second |
| --- | --- | --- |
| Electrons of 10 GeV in lead tungstate, with their whole shower | 7 | 38 |
| Gamma rays of 662 keV in sodium iodide | 40,000 | 30 |
| Electrons of 10 MeV in water | 39,000 | 31 |

**X-ray pictures** (`ARGS=pictures`). A ray goes from the tube to a pixel, through 2 kinds of matter and with 40 energies:

| What | Result |
| --- | --- |
| Pictures of 1024x1024 with 1, 64, 512 and 1,728 balls | 860 to 880 million rays a second |
| A scan: 360 pictures of 512x512, and all of them spread over 256³ cells | 212 ms, or 28 billion cells a second |
| The glow of a reactor at 1600x900 | 142 million rays a second |

**PET** (`ARGS=pet`): decays in a bottle of water with six balls that hold more, and the picture that the pairs of photons make. The bottle has 0.8 MBq in 2D and 39.6 MBq in 3D. The best of three runs, during which nothing else used the graphics card:

| What | 2D | 3D |
| --- | --- | --- |
| Decays | 474 million a second | 742 million a second |
| Cells of a picture, 2 mm wide | 200 x 200 | 200 x 200 x 131 |
| Until a picture can begin: how well each cell is seen | 0.30 s | 0.26 s |
| A step of a picture, with the times of the photons | 2.9 ms, 362 million pairs a second | 3.8 ms, 273 million pairs a second |
| The same without times | 7.3 ms, 143 million pairs a second | 10.2 ms, 103 million pairs a second |

How good these pictures are with 8.4 million pairs, which is 17 s of a scan in 3D. Contrast says how much of the difference between a ball and the water around it is left:

| Picture | Water with 5 kBq/ml | Noise from cell to cell | Contrast of balls of 10 | 13 | 17 | 22 | 28 | 37 mm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2D, with times | 4.93 | 6% | 68% | 72% | 76% | 81% | 85% | 87% |
| 2D, without | 4.97 | 7% | 55% | 61% | 70% | 75% | 81% | 86% |
| 3D, with times | 4.97 | 23% | 51% | 71% | 69% | 75% | 82% | 84% |
| 3D, without | 5.05 | 22% | 29% | 59% | 62% | 67% | 73% | 81% |

**Neutrons** in water (`ARGS=neutrons`), a million at a time on all 32 threads, until each is caught. This was measured while other work kept the processor busy, so an idle one is faster:

| Neutrons | A second | Million hits a second |
| --- | --- | --- |
| From the fission of uranium, in 3D | 470,000 | 84 |
| The same in 2D | 530,000 | 95 |
| Of 2.45 MeV, from fusion | 440,000 | 80 |
| As warm as the water | 420,000 | 68 |

**In the studio**, a frame of 1600x900 takes 1 to 5 ms in most scenes, 7 to 13 ms for `neutrons`, `neutrons-2d`, `pet` and `pet-2d`, 10 ms for `pool` and up to 16 ms for `scanner-2d`. `ferron radiation view --scene pool --frames 150 --width 1600 --height 900 --headless DIR --times`, with a debug build while other work kept the processor busy.

## Without needless checks

What it brings that shaders keep [only the checks of `wgpu` that they need](design.md#speed). Two copies of version 0.36.0 differ only in that: one keeps all checks. Milliseconds on an RTX 4080 with driver 620.85.02, 28 December 2026, each measured once by the benchmark of its crate, one copy after the other:

| Step | All checks (ms) | Only those needed (ms) |
| --- | --- | --- |
| Water, 2D, 10,000 particles | 1.12 | 0.79 |
| Water, 3D, 94,608 particles | 2.10 | 1.78 |
| Water, 3D, 297,754 particles | 5.98 | 5.67 |
| Water, 3D, 986,078 particles | 26.45 | 26.11 |
| Honey, 3D, 94,608 particles | 3.07 | 2.00 |
| Honey, 3D, 297,754 particles | 7.62 | 6.49 |
| Air that moves a ball, 256 × 256 cells | 0.090 | 0.049 |
| Air that moves a ball, 64 × 64 × 64 cells | 0.287 | 0.135 |
| Smoke, 1,024 × 1,024 cells | 1.74 | 1.71 |
| Smoke, 64 × 64 × 64 cells | 0.93 | 0.86 |
| Gravity, 2D, 131,072 bodies | 0.64 | 0.57 |
| Gravity, 3D, 131,072 bodies | 1.68 | 1.52 |
| Particle life, 2D, 1,000,000 particles | 0.442 | 0.399 |
| Particle life, 3D, 1,000,000 particles | 1.158 | 1.071 |

In the median of all numbers that they print, the benchmarks of sand, light in 3D, black holes and waves of matter take 2 to 5% less time. For fields, airflow, plasma, space and radiation it is about 1% or nothing. Single scenes of light in 3D go from 23% less to 12% more. Smoke with 192 × 192 × 192 cells took 4% less in the median of twelve runs, but once 14% more.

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
