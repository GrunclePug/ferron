# Design

ferron is a modular physics engine for 2D and 3D. Each kind of physics is its own crate. A program depends on the crates it needs and gets nothing else. The `ferron` studio is one such program: it uses all of them.

This file records what ferron is for, how the crates fit together, how accuracy and speed are checked, and what gets built in which order. Methods marked *candidate* have not been built or measured here yet.

## Goals

1. **Pick and choose.** Using one crate never pulls in an unrelated one.
2. **2D and 3D.** New crates support both from their first release. The existing exceptions are listed under [Two and three dimensions](#two-and-three-dimensions).
3. **Accurate, and shown to be.** Every method is tested against a known answer.
4. **Fast, and shown to be.** Every method has a benchmark. A complicated method replaces a simple one only when it wins here, on our hardware.
5. **Usable inside another program.** ferron may become part of a game engine one day (oxel). No crate depends on that engine, and it isn't a test target. It is the reason crates must run on a GPU device they didn't create.

Not goals: a general game engine, engineering certification, or one framework that every simulation has to fit.

## Crates

| Crate | What it does | Runs on | Dimensions |
| --- | --- | --- | --- |
| `ferron-gpu` | GPU device, timing, buffer helpers, shader assembly, prefix sum and sort | GPU | n/a |
| `ferron-view` | Colour science, tone mapping, point drawing, PNG output | both | both |
| `ferron-grid` | Finds which particles are near each other | GPU | both |
| `ferron-particles` | Particle life, flocking, springs | GPU | both |
| `ferron-bodies` | Rigid and soft bodies, joints, contacts | CPU, then GPU | both |
| `ferron-gravity` | Orbits and N-body gravity | CPU `f64`, then GPU | both |
| `ferron-fluids` | Liquids, smoke, fire, airflow | GPU | both |
| `ferron-materials` | Sand, snow, mud, elastic solids | GPU | both |
| `ferron-fields` | Heat, sound, water waves, electromagnetism | GPU | both |
| `ferron-photons` | Light: refraction, scattering, curved space | GPU | 2D, 3D in stage 7 |
| `ferron-blackhole` | Rotating black hole renderer | GPU | 3D |
| `ferron-space` | The solar system as a scene for `ferron-photons` | CPU | 2D, 3D in stage 7 |
| `ferron-app` | The `ferron` binary: studio and command line | both | both |

`ferron-gpu` and `ferron-view` replace `ferron-core`. `ferron-space` is split out of `ferron-photons`. A crate is created when its first simulation is, not before.

### Dependency rules

```
tools         ferron-gpu    ferron-view
methods       ferron-grid
simulations   particles  bodies  gravity  fluids  materials  fields  photons  blackhole
scenes        ferron-space
programs      ferron-app
```

* A crate may depend on layers above it in this list, never on its own layer or a lower one. Tests may break this rule: `ferron-photons` checks itself against `ferron-blackhole`.
* Only `ferron-app` depends on a window, `egui`, `clap` or `anyhow`. Other crates return their own error type.
* A simulation depends on `ferron-view` only if colour is part of its physics, as in `ferron-photons` and `ferron-blackhole`. The others expose their buffers, and the program draws them.
* Two simulations that affect each other are joined in stage 9 by code above both, not by a dependency between them.

### How a simulation crate looks

There is no shared `Simulation` trait. GPU simulations follow the same shape instead, so a program can use any of them the same way:

* `new(&GpuContext, settings)` checks its settings and returns an error for bad ones.
* `encode(&mut encoder, steps)` records work into the caller's encoder. It never submits, waits or reads the clock.
* Buffers are readable through methods that document their layout.
* Settings that change between steps are recorded in the encoder. `Queue::write_buffer` is not used for them, because all of its writes land before the whole submission runs, so two steps in one submission would both see the last value.
* The time step is a setting. The caller decides how many steps to run, so results don't depend on the frame rate.

If three finished simulations turn out to share real code, that code moves into a tool crate then.

### Sharing a GPU device

`GpuContext` can create a device or wrap an existing one:

```rust
GpuContext::from_wgpu(instance, adapter, device, queue)
```

Each GPU crate publishes the `wgpu` features and limits it needs, so a host can ask for them when it creates its device. Constructors return an error if the device lacks one. All crates use one `wgpu` version, which `ferron-gpu` re-exports. A host has to use the same major version.

The minimum hardware is a laptop's integrated GPU. Everything must also run on lavapipe, Mesa's software Vulkan driver, because that is what CI has. Optional features such as subgroups may speed something up but can't be required.

## Two and three dimensions

One crate holds both versions, chosen by a type parameter such as `ParticleLife<D2>`. `D2` and `D3` implement a sealed `Dim` trait in `ferron-gpu`. They are not cargo features, because a program may want both at once.

Shaders are written once. A short prelude is placed in front of the shared code:

```wgsl
alias Vec = vec3<f32>;      // vec2<f32> in 2D
const DIM: u32 = 3u;        // 2u
const NEIGHBOURS: u32 = 27u; // 9u
```

Positions are stored as plain `array<f32>` with `DIM` values each, because `array<vec3<f32>>` wastes a quarter of its memory on padding. This has been checked with `naga` 30 for both preludes. Uniform structs containing a `Vec` have a different layout in each dimension, so shared structs avoid them, and each Rust mirror has a compile-time size check.

A method that is really different in 2D and 3D gets two shaders.

`ferron-photons` and `ferron-space` stay 2D until stage 7. `ferron-blackhole` is 3D only.

## Accuracy

Each method ships with the tests that apply to it:

1. **Reference.** The GPU result matches a slow, obvious CPU version within a stated tolerance.
2. **Known answer.** The result matches a formula or a published measurement.
3. **Conservation.** Energy, momentum and mass drift stay within a stated bound over a long run, for physics that conserves them.
4. **Convergence.** Halving the time step or cell size reduces the error by the amount the method promises.
5. **Repeatability.** Two runs give the same bytes.

Some simulations have no real-world counterpart. Particle life breaks Newton's third law on purpose, so energy and momentum aren't conserved. It gets tests 1 and 5, plus a check that halving the time step converges to the same path over a short run. The documentation of each crate says what is physical and what isn't.

### Precision

* Orbits and black hole references use `f64` on the CPU.
* GPU work uses `f32`. A position near 1,000 has a resolution of about 0.00006, which is fine for a bounded box and useless for a solar system.
* Storing positions relative to their grid cell keeps small numbers small, and allows 16-bit storage. One SPH study measured a 1.5x speedup from 16-bit neighbour search, and a further 2.7x from better memory layout [1]. *Candidate* for `ferron-grid`, once a benchmark or a large domain asks for it.

### Repeatability

* **CPU crates:** the same bytes on every machine. They use `libm` and avoid hash maps, clocks and platform maths functions. Clippy enforces this.
* **GPU crates:** the same bytes for the same adapter, driver and build. WGSL lets drivers reorder and fuse floating-point maths, so different GPUs agree only within a tolerance.

Atomic counters hand out slots in whatever order threads arrive, and adding floats in a different order gives a different sum. Grid sorting therefore has to be stable.

## Speed

`make bench` runs every benchmark and reports median GPU time per step with particle count, adapter and driver. Results go in `docs/benchmarks.md` with the command that produced them. Published numbers from papers are never listed as ours.

The simple version is written first and stays as the test reference. A replacement has to be faster at the same measured error on a discrete GPU, and must not be slower on an integrated one, or it becomes an option instead of the default.

## Methods

### Finding neighbours (`ferron-grid`)

Particles are sorted by grid cell, so neighbours sit next to each other in memory. One small open project measured this at 2.7 to 3.7 times faster than scattering with atomics, on one integrated GPU and for one 2D material simulation [2]. We measure it ourselves on both kinds of GPU.

* The first version covers a box with walls or wrap-around on each axis, and particles of similar size.
* Two stable sorts are compared: a radix sort, and a counting sort that then orders each cell by previous index. The faster one is kept.
* Prefix sums start with the simple two-pass version. Decoupled Fallback, a one-pass version that works without special GPU guarantees, reached 133% to 149% of the two-pass throughput [3]. *Candidate*, only if the prefix sum shows up in a profile.

### Particles (`ferron-particles`)

* **Particle life:** attraction and repulsion between coloured species, with exact friction decay so the time step doesn't change the behaviour. Particle Lenia [4] is a variant that follows an energy function.
* **Flocking:** Reynolds' rules [5], plus the Vicsek model [6], whose change from order to disorder has published values to test against.
* **Springs:** tested against the exact period of an oscillator.

### Bodies (`ferron-bodies`)

[Rapier](https://rapier.rs) is the default. It covers 2D and 3D, `f32` and `f64`, joints, and since 0.36 ropes, cloth and soft volumes. It can give identical results across machines. Writing our own would take years to match it.

[Nexus](https://github.com/dimforge/nexus), from the same authors, runs rigid bodies on the GPU and accepts Rapier scenes and an existing `wgpu` device. It is the backend for very large counts, and part of the normal studio build. Its shaders are compiled with a pinned nightly Rust and `cargo-gpu`, which a `make` target installs. The library crate puts it behind a cargo feature, so other programs can leave it out.

Rapier's types are used directly instead of being wrapped. `ferron-bodies` adds what neither has: moving a scene between the two, exposing buffers, and the hooks for coupling.

Augmented Vertex Block Descent solved 110,000 stacked blocks in 3.5 ms on an RTX 4090 [7]. It loses energy over time, and forces need many iterations to travel through long chains. *Candidate* only if a scene is too much for both.

### Gravity (`ferron-gravity`)

* **Few bodies:** IAS15 [8] with the improved step size rule of 2024 [9], which holds energy error near the limit of `f64`. TRACE [10] was 15 times faster at similar accuracy in the authors' scattering tests. *Candidate* for long runs.
* **Many bodies:** direct summation on the GPU first, as the reference, then a tree. Stochastic Barnes-Hut [11] took up to 9.4 times less time at equal median error, but its worst errors were about 10 times larger. *Candidate* for pictures, not measurements.
* **Tests:** Kepler orbits, the figure-eight orbit, and Mercury's 43 arcseconds of extra precession per century.

### Fluids (`ferron-fluids`)

* **Liquids:** divergence-free SPH [12] against Implicit Position-Based Fluids [13]. The second is stable at any step size, but took 159 ms per frame for a million particles on an RTX 4090. We build both and compare them at equal error.
* **Airflow:** lattice Boltzmann with in-place streaming [14] and 16-bit storage [15]. Both cut memory use, which is what limits its size.
* **Smoke and fire:** a grid solver, chosen when the stage starts.
* **Tests:** Taylor-Green vortex, lid-driven cavity [16], dam break [17], and the shedding rate of eddies behind a cylinder.

### Materials (`ferron-materials`)

The moving least squares material point method [18]. Nexus includes a GPU version, which is measured before we write one. Tests: collapse of a sand column [19] and bending of an elastic beam.

### Fields (`ferron-fields`)

Finite differences on a grid, with Yee's scheme [20] for electromagnetism. Tests: spreading of a heat pulse, wave speed at several wavelengths, resonances of a metal box, and the double slit pattern compared with `ferron-photons`.

### Light, relativity and space

`ferron-photons`, `ferron-blackhole` and `ferron-space` keep their current methods and tests. Stage 7 takes photons and the solar system to 3D. Stage 4 lets the solar system run on real gravity instead of fixed orbits.

## Order of work

Each stage is finished, tested, benchmarked and usable in the studio before the next one starts. The research for a stage is checked again when it begins.

1. **Foundation.** See below.
2. **Particles.** Particle life, flocking, springs.
3. **Bodies.** Rapier, then Nexus.
4. **Gravity.** Accurate orbits, then galaxies.
5. **Fluids.** Liquids, smoke, fire, airflow.
6. **Materials.** Sand, snow, mud.
7. **Light.** Photons and the solar system in 3D.
8. **Fields.** Heat, sound, water waves, electromagnetism.
9. **Coupling.** A boat that floats, wind on cloth, hot gas that glows. Momentum and energy are checked across each join, as well as inside each side.

### Foundation

1. **Reference images.** `make golden` stores small renders of every existing scene from lavapipe, and `make golden-check` compares against them. CI runs the check with a tolerance, because its Mesa version differs.
2. **Split the crates.** `ferron-core` becomes `ferron-gpu` and `ferron-view`. The solar system and planet images move to `ferron-space`. Today `PhotonScene` and `SolarSystem` depend on each other, and the pipeline asks which scene it is drawing. Afterwards the pipeline takes a plain description of a frame (emitters, surfaces, images, black hole, brightness, step size), and `ferron-space` produces one. Images must stay identical on the same machine.
3. **Open up the studio.** Black hole, space and sandbox become separate modules behind one small trait inside `ferron-app`, with input, stepping, drawing, controls and state dump. Adding a simulation means adding a module and one line to a list. Images stay identical.
4. **Grid.** `ferron-grid` in 2D and 3D, with its CPU reference and benchmarks.

## Sources

1. Mao et al. 2024, [arXiv:2401.08586](https://arxiv.org/abs/2401.08586). Mixed-precision SPH with cell-relative positions.
2. [salitre](https://github.com/edwin042331-hue/salitre). Benchmarks from a personal project, not peer reviewed.
3. Smith, Levien and Owens, SPAA 2025, [Decoupled Fallback](https://escholarship.org/uc/item/0bk9z4bt).
4. Mordvintsev, Niklasson and Randazzo 2022, [Particle Lenia](https://google-research.github.io/self-organising-systems/particle-lenia/).
5. Reynolds 1987, Flocks, herds and schools, SIGGRAPH.
6. Vicsek et al. 1995, Physical Review Letters 75, 1226.
7. Giles, Diaz and Yuksel, SIGGRAPH 2025, [Augmented Vertex Block Descent](https://graphics.cs.utah.edu/research/projects/avbd/).
8. Rein and Spiegel 2015, [arXiv:1409.4779](https://arxiv.org/abs/1409.4779). IAS15.
9. Pham, Rein and Spiegel 2024, [arXiv:2401.02849](https://arxiv.org/abs/2401.02849).
10. Lu, Hernandez and Rein 2024, [arXiv:2405.03800](https://arxiv.org/abs/2405.03800). TRACE.
11. Stochastic Barnes-Hut, SIGGRAPH 2025, [arXiv:2506.02219](https://arxiv.org/abs/2506.02219).
12. Bender and Koschier 2017, Divergence-free SPH for incompressible and viscous fluids, IEEE TVCG 23(3).
13. [Implicit Position-Based Fluids](https://graphics.cs.utah.edu/research/projects/ipbf/), SIGGRAPH Asia 2025.
14. Lehmann 2022, Esoteric Pull and Esoteric Push, Computation 10(6), 92.
15. Lehmann et al. 2022, Physical Review E 106, 015308.
16. Ghia, Ghia and Shin 1982, Journal of Computational Physics 48, 387.
17. Martin and Moyce 1952, Philosophical Transactions of the Royal Society A 244, 312.
18. Hu et al. 2018, A moving least squares material point method, ACM TOG 37(4).
19. Lube et al. 2004, Journal of Fluid Mechanics 508, 175.
20. Yee 1966, IEEE Transactions on Antennas and Propagation 14, 302.
