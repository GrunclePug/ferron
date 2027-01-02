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
| `ferron-core` | 2D and 3D types, random numbers. No GPU code | CPU | both |
| `ferron-gpu` | GPU device, timing, buffer helpers, shader assembly, random numbers, prefix sum and sort | GPU | n/a |
| `ferron-view` | Colour science, tone mapping, drawing points, solid shapes, things that glow, fields, volumes, water, flows, liquids, matter made of grains, smoke and fire, magnetised gas, PNG output | both | both |
| `ferron-grid` | Finds which particles are near each other, and the surface around them | GPU | both |
| `ferron-denoise` | Makes clear pictures from a few paths of light for each pixel, and larger ones | GPU | pictures |
| `ferron-particles` | Particle life, flocking, Particle Lenia, springs | GPU | both |
| `ferron-bodies` | Rigid and soft bodies, joints, contacts | CPU, rigid bodies also GPU | both |
| `ferron-gravity` | Orbits, and gravity between many bodies | CPU `f64`, many bodies on the GPU | both |
| `ferron-fluids` | Liquids, smoke, fire, airflow | GPU | both |
| `ferron-materials` | Sand, snow, mud, elastic solids, simple liquids | GPU | both |
| `ferron-fields` | Heat, sound, water waves, electromagnetism, lasers and other strong light | GPU | both |
| `ferron-photons` | Light: refraction, scattering, curved space | GPU | both |
| `ferron-blackhole` | Rotating black holes: glowing gas, polarised light, two that merge, and falling into one | GPU, checked on the CPU in `f64` | 3D |
| `ferron-plasma` | Gas that conducts, in magnetic fields: slow, as fast as light, and around a rotating black hole | GPU, checked on the CPU in `f64` | both |
| `ferron-quantum` | Single photons on an optical table and in space, matter waves, atoms with light | CPU `f64`, waves also on the GPU | both |
| `ferron-radiation` | Fast particles, the light they make, X-rays, gamma rays and neutrons, and what detects them | CPU `f64`, light and pictures on the GPU | both |
| `ferron-light` | Lighting for games by photons: triangle meshes, pictures, lamps, the sky, and what an eye makes of it. Reads glTF | GPU | 3D |
| `ferron-space` | The solar system: a flat one as a scene for `ferron-photons`, and one in space with its own pictures | CPU, pictures on the GPU | both |
| `ferron-coupling` | Joins simulations that affect each other: bodies with liquids, air and matter, cloth with air, and smoke with light | both | both |
| `ferron-app` | The `ferron` binary: studio and command line | both | both |

`ferron-gpu` and `ferron-view` replace the old `ferron-core`, whose name moves to the new crate above. `ferron-space` is split out of `ferron-photons`. A crate is created when something first needs it, not before.

### Dependency rules

```
base          ferron-core
gpu           ferron-gpu
view          ferron-view
methods       ferron-grid  ferron-denoise
simulations   particles  bodies  gravity  fluids  materials  fields  photons  blackhole  plasma  quantum
              radiation  light
scenes        ferron-space  ferron-coupling
programs      ferron-app
```

* A crate may depend on layers above it in this list, never on its own layer or a lower one. Tests may break this rule: `ferron-photons` checks itself against `ferron-blackhole`, `ferron-denoise` is compared on pictures of `ferron-photons`, and `ferron-grid` finds surfaces around liquids of `ferron-fluids` and matter of `ferron-materials`. `ferron-plasma` fills the cells that `ferron-blackhole` reads.
* A crate that also works without a GPU puts its GPU half behind a `gpu` feature. A program that only wants accurate orbits doesn't build `wgpu`.
* Only `ferron-app` depends on a window, `egui`, `clap` or `anyhow`. Other crates return typed errors.
* A simulation depends on `ferron-view` only if colour is part of its physics, as in `ferron-photons` and `ferron-blackhole`. The others expose their buffers, and the program draws them.
* Two simulations that affect each other are joined by `ferron-coupling`, not by a dependency between them. Each pairing there is a cargo feature, so a boat on water doesn't pull in light.

### How a simulation crate looks

There is no shared `Simulation` trait. GPU simulations follow the same shape instead, so a program can use any of them the same way:

* `new(&GpuContext, settings)` checks its settings and returns an error for bad ones.
* `encode(&gpu, &mut encoder, steps)` records work into the caller's encoder. It never submits, waits or reads the clock.
* Buffers are readable through methods that document their layout.
* Settings are recorded in the encoder too, by copying from a small upload buffer made for that call. `Queue::write_buffer` isn't used for them, because all of its writes land before the whole submission runs, so two calls in one submission would both see the last value.
* Recorded work has to be submitted, in order. A program that throws an encoder away has to reset the simulation itself, because its counters and caches have already moved on.
* The time step is a setting. The caller decides how many steps to run, so results don't depend on the frame rate.

`ferron-photons` and `ferron-blackhole` move to these rules when the crates are split, except that they draw a frame instead of taking steps. The GPU backend of `ferron-bodies` is an exception, described [below](#bodies-ferron-bodies).

Kinds of particles that differ only in how they react to their neighbours share one simulation, `Particles<R>`. `R` is a struct with the settings, such as `ParticleLife<D2>` or `Vicsek<D3>`, and brings its own shader for the reaction. The trait behind it is sealed, so other programs can't add rules, and it can still change.

If three finished simulations turn out to share real code, that code moves into a tool crate then.

### Sharing a GPU device

`GpuContext` can create a device or wrap an existing one:

```rust
GpuContext::from_wgpu(instance, adapter, device, queue)
```

Each GPU crate publishes the `wgpu` limits it needs, so a host can ask for them when it creates its device. Constructors return an error if the device falls short. What a device can do is read from the device, not from its adapter, because a host may not have enabled everything the hardware offers. A test runs each crate on a separately created device with no optional features. All crates use one `wgpu` version, which `ferron-gpu` re-exports. A host has to use the same major version.

The minimum hardware is a laptop's integrated GPU. Everything must also run on lavapipe, Mesa's software Vulkan driver, because that is what CI has. Optional features such as subgroups may speed something up but can't be required.

## Two and three dimensions

One crate holds both versions, chosen by a type parameter, as in `ParticleLife<D2>`. `D2` and `D3` implement a sealed `Dim` trait in `ferron-core`. They are not cargo features, because a program may want both at once. `ferron-bodies` is the exception, since its 2D and 3D engines are separate dependencies.

Shaders are written once. A prelude is placed in front of the shared code. In part:

```wgsl
alias Vec = vec3<f32>;      // vec2<f32> in 2D
const DIM: u32 = 3u;        // 2u
const NEIGHBOURS: u32 = 27u; // 9u
```

Positions are stored as plain `array<f32>` with `DIM` values each, because `array<vec3<f32>>` wastes a quarter of its memory on padding. This has been checked with `naga` 30 for both preludes. Uniform structs containing a `Vec` have a different layout in each dimension, so shared structs avoid them, and each Rust mirror has a compile-time size check.

A method that is really different in 2D and 3D gets two shaders.

`ferron-photons` and `ferron-space` have a method for each: the 3D ones are in their modules `volume`. `ferron-blackhole` is 3D only.

## Accuracy

Each method ships with the tests that apply to it:

1. **Reference.** The GPU result matches a slow, obvious CPU version within a stated tolerance.
2. **Known answer.** The result matches a formula or a published measurement.
3. **Conservation.** Energy, momentum and mass drift stay within a stated bound over a long run, for physics that conserves them.
4. **Convergence.** Halving the time step or cell size reduces the error by the amount the method promises.
5. **Repeatability.** Two runs give the same bytes.

Some simulations have no real-world counterpart. Particle life, boids and Particle Lenia break Newton's third law on purpose, so energy and momentum aren't conserved. They get tests 1 and 5, plus a check that halving the time step converges to the same path over a short run. The documentation of each crate says what is physical and what isn't.

### Precision

* Orbits and black hole references use `f64` on the CPU.
* GPU work uses `f32`. A position near 1,000 has a resolution of about 0.00006, which is fine for a bounded box and useless for a solar system.
* Storing positions relative to their grid cell keeps small numbers small, and allows 16-bit storage. One SPH study measured 16-bit neighbour search at 1.5 times the speed of 64-bit, and a further 2.7 times from better memory layout [1]. *Candidate* for `ferron-grid`, once a benchmark or a large domain asks for it.

### Repeatability

* **CPU crates:** the same bytes on every machine. They use `libm` and avoid hash maps, clocks and platform maths functions. Clippy enforces this in our code. Rapier needs its `enhanced-determinism` feature for this, so `ferron-bodies` turns it on. That rules out Rapier's 8-lane SIMD, which [would not have been faster](benchmarks.md#bodies). It also leaves [a few gaps](#bodies-ferron-bodies). The promise covers processors with standard floating point, and scenes whose bodies are added and removed in the same order. Results recorded on a developer's machine are compared again on CI, which has another processor and C library.
* **GPU crates:** the same bytes for the same adapter, driver and build. WGSL lets drivers reorder and fuse floating-point maths, so different GPUs agree only within a tolerance. Even one driver can do it in two ways: with NVIDIA's (620.85.02), two shaders for liquids went back and forth between two results that were rounded differently, while other programs kept the card busy, too. With `fma`, which rounds once by definition, that is gone. To find such places, do the same step over and over on a busy card, as `a_step_is_the_same_every_time` in `ferron-fluids` does.

Atomic counters hand out slots in whatever order threads arrive, and adding floats in a different order gives a different sum. Grid sorting therefore has to be stable, and lists built with atomics have to be put in order before they are summed.

Random numbers on the GPU come from Threefry-2x32 with 20 rounds [21]. It turns a seed, a step and a particle into random bits, with no state to store and no order to keep, so a run doesn't depend on how many steps go into one encoder. The CPU version in `ferron-core` gives the same bits. Both are checked against the authors' test vectors.

## Speed

`make bench` covers every simulation, and reports the median time per step with particle count, adapter and driver. Results go in [benchmarks.md](benchmarks.md) with the command that produced them. Published numbers from papers are never listed as ours.

The simple version is written first and stays as the test reference. A replacement has to be faster at the same measured error on a discrete GPU, and must not be slower on an integrated one, or it becomes an option instead of the default.

**Checks that a shader doesn't need.** `wgpu` is made for browsers, where a shader can come from anyone. So it puts checks into each one, and most of them cost nothing here. Two do: one counts the rounds of every loop, to stop one that never ends, and one watches every ray that goes to the hardware. `GpuContext::shader`, through which nearly all our shaders go, leaves those two out where the shader itself shows that they could never find anything. That takes `unsafe` code, so it doesn't rest on a promise by whoever wrote the shader:

* **Loops.** It reads the shader with the parser of `wgpu`. A loop ends for sure if each round begins with the question whether a counter is less than something, and ends by adding one to the counter, which nothing else changes. Counting down is the same. Larger steps and `<=` could jump over the largest number, so they need a limit that is known. It doesn't matter what is in any buffer. Loops that wait for something else count as well: a search by halves takes at most 32 rounds, and steps through a box of smoke are no more than fit into it. That one was a real mistake, because far away a step can get lost in rounding, and `wgpu` only stops a loop after 2^64 rounds. Only what a pass calls counts, because many passes often share one text.
* **Rays.** The search among triangles is one short text in `ferron-gpu`, `rays_hardware.wgsl`, which looks at its ray first: a number that isn't finite, or an end before the start, meets nothing. If all ray queries of a shader are in this text, they keep the rules. Rays among boxes ask the shader back, which is harder to show, and stay watched.
* **Everything else stays checked.** A loop or a ray that can't be shown to be right only costs time, and `RUST_LOG=ferron_gpu=debug` names it. A test makes all shaders of the light, for the hardware and for the tree, and fails if any keeps a check. In the other crates only a few do: rays among boxes, and 16 passes of liquids that go through the neighbours of each particle. Those keep their counters on purpose. In two of them, which find the pressure, the driver of the RTX 4080 writes the loop out if nothing counts, and a step with 300,000 particles or more then takes 14 to 18% longer. In the others it makes no difference.

On an RTX 4080, the light of whole places takes 3 to 8% less time, and 5 to 10% less in fog. To sort a million particles into a grid takes half as long where 1,000 share a cell ([light](benchmarks.md#lighting-for-games), [grid](benchmarks.md#grid)). Honey takes a third less, and [most other crates gain as well](benchmarks.md#without-needless-checks). To clear the memory that a group of threads shares, and to keep indices within arrays and divisions away from zero, takes no time that we could measure.

Leaving out checks may not change what a shader does, so we compared pictures with all checks and without these two, one by one and pixel by pixel. On lavapipe, all are the same to the last bit, and on an RTX 4080 they are without the watch over rays. Without the counters, the compiler of its driver writes loops out and rounds the last digit of about 5 in 1,000 sums in another way, which WGSL allows. In clear air, that moves up to 18 of 230,400 pixels in some pictures. In fog, such a digit can decide where light turns, so nearly all pixels have other noise, as if with other random numbers. Fog that is thinner by a two-millionth does just the same with all checks on: as many pixels change by as much, and so does the mean of a picture. Neither way is closer to the truth. Against the exact tracer, the errors in clear air are the same in every digit of [the table](benchmarks.md#lighting-for-games), and those in fog by up to 0.005 larger or smaller. In the other crates, many loops had to be written in another way first. After that, 287 of the 289 reference pictures were the same to the last bit, and the other two had 12 and 15 pixels that were one step brighter or darker.

**Loops that are written out.** With such a counter, a driver can't write a loop out by itself, and arrays that the loop indexes stay in memory. Without one it could, but often doesn't. `write_out_loops` in `ferron-gpu` does it in the source, for loops of up to 8 rounds, such as those over the axes. The results are the same but for rounding. It isn't done for every shader, because it only pays off for some: a step of smoke with 128 x 128 x 128 cells went from 11.4 to 7.2 ms on an RTX 4080, a pass of light in 3D became 1.1 to 2.3 times as fast in nearly all scenes, and heat 1.1 to 1.2 times. For sand, airflow, particles, sound and shallow water it changed nothing, and liquids took 5% longer. All of this was measured with the counters. Without them, smoke in 3D would still take 26 to 31% longer if its loops weren't written out, and light in 3D up to 1.75 times as long, although it makes no difference in 22 of its 30 scenes.

## Methods

### Finding neighbours (`ferron-grid`)

Particles are sorted by grid cell, so neighbours sit next to each other in memory. The crate returns where each cell starts and the order the particles were sorted into. The simulation uses that order to rearrange its own data, so a particle keeps its identity.

* The first version covers a box with walls or wrap-around on each axis, and particles of similar size.
* The grid picks its cells: as small as the interaction radius allows, with a margin for the rounding of `f32`, and wider if there would be more than four million. A wrapped axis has at least three cells, because with fewer the same cell would be visited twice. The constructor rejects a box that is too small for that. Distances across a wrapped edge use the nearest copy.
* The sort is a counting sort that then orders each cell by previous index. It was compared with a radix sort. Building and searching together were 3% to 34% faster with it up to 32 particles in each cell, up to 5% slower at a thousand, and 36% to 45% slower with 100,000 in a single cell ([benchmarks](benchmarks.md#counting-sort-against-radix-sort)). Ordering a cell takes time that grows with the square of its particles, but so does the search. A simulation that stops at a fixed number of neighbours doesn't have that growth, and should measure again.
* Prefix sums start with the simple two-pass version. Decoupled Fallback, a one-pass version that works without special GPU guarantees, reached 133% to 149% of the two-pass throughput [2]. *Candidate*, only if the prefix sum shows up in a profile.
* The reference is a brute-force search over all pairs, including small wrapped boxes.
* Tests and benchmarks include crowded cells, up to every particle in one, because particle life and flocking clump.

### Surfaces from particles (`ferron-grid`)

The module `surface` turns the particles of a liquid, or grains of sand, snow or jelly, into one smooth surface: the distance to it at every node of a grid, below zero inside. Light that is really followed needs that. Water bends light by its normals, so those matter most, and a denoiser takes everything that flickers for something real, so the surface has to be calm, too.

* **Method.** Particles add to the nodes around them, which gives how full each node is. Blurs along one axis after the other make that smooth, 0.8 and 1.4 particle spacings wide. The edge of something that was blurred has a known form, the normal distribution, so its inverse turns how full a node is into how far away the surface is.
* **Two widths.** The wide field is calm, but loses thin sheets. The narrow one keeps them, but shows the particles. So the wide one decides, except where the two differ by more than the noise of the particles.
* **Bent surfaces.** A blur pulls a bent surface inwards by half the square of its width times the bend, and the straight lines between nodes do it a bit more. Both are taken back, with the bend measured on the grid.
* **Single drops.** A particle that isn't inside of what the two fields show gets a ball with its own volume. It grows as the particle comes out, so nothing pops up.
* **Walls and solids** count as unknown instead of empty. Particles stay half a spacing away from them, and light would show that gap as a film of air. First the narrow field finds how full the known part around a node is. Then matter goes on into the solid wherever the narrow field says that it is wet, and the wide field sees the result. So matter that isn't close to a solid isn't drawn to it, and a dry solid stays dry. In the end the matter reaches half a node distance into what it touches.
* **Only what is close to the surface is worked out.** Bricks of 64 nodes that are full or empty, like all around them, just get the largest distance with the right sign. That saves most of the work in a tank.
* **The same bytes in every run.** Particles add whole numbers, and a ball keeps the smallest whole number.
* **Colours and velocities** at the nodes next to the surface are the mean of the particles within about 2 spacings, on request. With `inside`, all nodes in the matter get colours, for something that light goes through.
* **Calmer for grains.** Sand, snow and jelly don't lie as evenly as water, and look bumpy with the widths of a liquid. `calm` makes both widths larger, up to twice. It costs small things: sharp edges get rounder.

**How it was chosen.** `make surface-bench` compares nine ways on liquids whose surface is known: a pool, waves, sheets of one to three layers, balls, drops and a jet. The particles are where `ferron-fluids` leaves them, and the nodes 0.5, 0.7 and 1 spacing apart ([benchmarks](benchmarks.md#surfaces-from-particles)).

| Method | What spoke against it |
| --- | --- |
| How full a node is, cut at a level | Normals are off by more than twice as much on a pool, and by 1.6 times on a ball. Single drops are gone |
| Distance to the mean place of the particles [179] | Sheets are 11% to 45% too thick. Normals are worse on the pool, on balls and in motion, and it takes two and a half times as long with a million particles |
| The same with a fix for hollows [180] | Fast, but the normals flicker three to seven times as much when a liquid moves |
| Rounds of smoothing on the grid that keep the volume [185], after either | 20 rounds are smoother on jets and small drops, but lose single ones with nodes 0.7 or more apart, and take seven times as long |
| Anisotropic kernels [181] | The calmest on water at rest, with normals within 0.2 degrees. But the normals of waves are two to four times as wrong, a ball loses up to 15% of its volume, and it takes 30 to 100 times as long |
| Counting particles in cells [182] | Fast to write, but made for more than one particle in each cell. Shows them, and loses sheets, drops and jets |

* **Two widths** loses nothing at any node distance. With nodes 0.5 or 0.7 spacings apart it has the best normals on balls, the best on the pool apart from anisotropic kernels, and flickers least when a liquid moves. It is also the fastest with a million particles. Others are better in places: fullness on short ripples, and the smoothed ones on jets, single layers and small drops.
* **Weighted smoothing** of a mesh [183] is made for bumps like ours, but needs a mesh and tens of rounds. Fitting the smoothest surface between two sizes of balls [184] takes hundreds. Neither fits into a picture. Nothing from 2024 to 2026 that we found promises more at this speed.
* **Tried in a prototype and left out:** the next term for bent surfaces, lower limits for the noise, other widths, and a third, wider field. Each made something else worse, most often thin jets or a moving liquid.

**How it is checked.** Every node that the slopes at the surface depend on is within 0.01 spacings of a slow version on the CPU in `f64` that takes no shortcuts, in 2D and 3D, with walls, solids that are turned, and particles that move. Shapes with a known surface have bounds for height, normals and volume. Other tests look for gaps on walls and solids, for holes in a full tank, for matter that is drawn to a dry solid, and for traces of kinds that are left out. On water around a ball, sand and jelly, as the simulations leave them, none of 12,000 places that should be wet was dry, and there was no air inside.

**What it gets wrong.** Lengths are in particle spacings.

* A sheet of one to three layers comes out 5% to 25% too thick.
* Ripples 8 long are about 12% too flat. Waves 16 long are right to 0.03.
* A jet as wide as three particles loses 3% to 5% of its volume and is bumpy, with normals off by 9 to 11 degrees. A drop with a radius of 1.5 loses 9% to 11%. With nodes 1 apart they lose 10% and 23%.
* Water stands 0.1 higher along walls than in the open, and its surface is a bit rougher there.
* A slit about 1 wide between two solids can show air, because hardly a row of particles fits in.
* Matter that is spread much thinner than at rest falls apart into balls.
* Without a wall, the surface is open where the grid ends.

### Particles (`ferron-particles`)

* **Particle life:** attraction and repulsion between coloured species. A step moves the particles for half its time, applies the forces once, and moves them for the other half. Friction is exact in both halves, so the time step doesn't change how fast particles slow down. Halving the time step cuts the error to a quarter.
* **Particle Lenia** [3]: each particle feels how many others are on a ring or shell around it, and moves to where that number suits it better. There is no momentum and no species. The steps and the default settings are those of the article, so halving the time step halves the error. We cut the ring off four widths from its middle, where a neighbour counts less than a millionth of what it does on the ring. Tests: a pair that drifts apart as a formula says, and an energy that falls. A project from 2026 adds species and a memory to each particle, and shows millions of them [25]. *Candidate.*
* **Boids:** Reynolds' rules [4]: keep apart, go the same way, stay together. Each species is a flock of its own, and all keep apart from each other. The forces depend on the velocity, so this takes simple steps, and halving the time step halves the error. It is made to look right.
* **The Vicsek model** [5]: particles take the mean direction of their neighbours, with noise. It is the standard model for how flocks form, and changes from disorder to order at a certain noise. We follow Chaté et al. [22], with both of their kinds of noise, and compare the order: the length of the mean direction, from 0 to 1. `make test` measures it over 3,000 steps on lavapipe. The published values are read off their figures 1, 2 and 4:

  | Noise |  | Measured | Published |
  | --- | --- | --- | --- |
  | Angular, 0.40 | 2D | 0.540 | 0.55 |
  | Angular, 0.55 | 2D | 0.049 | 0.045 |
  | Vectorial, 0.40 | 2D | 0.912 | 0.91 |
  | Vectorial, 0.40 | 3D | 0.846 | 0.85 |
  | Vectorial, 0.65 | 3D | 0.066 | 0.065 |

  Two more tests have exact answers: a crowd in which everybody sees everybody, and noise so strong that nobody follows.
* **A fixed number of neighbours:** starlings seem to follow their six or seven nearest neighbours, however far those are [23]. The usual model for that takes the neighbours from a Voronoi diagram, and needed a million particles to show its bands [24]. *Candidate*, because the grid can't find such neighbours yet.
* **Springs** tie particles together into jelly, cloth and ropes. Bonds break when they are stretched too far, and particles that aren't tied push each other away. A step moves the particles for half its time, applies the forces once, and moves them for the other half. Small steps like that, instead of a few large ones that each take many rounds of solving, are also what research on cloth and soft bodies recommends [26].
  * **How long a step may be** follows from the stiffness, the masses, and how many bonds the busiest particle has. Gershgorin's circle theorem turns those into a bound that is always safe, `Springs::longest_time_step`. A test runs a crowd at exactly that step.
  * **What it stands for:** particles packed as tightly as possible, with equal springs to all that they touch. In 2D that is a real elastic sheet with a Young's modulus of `2k / sqrt(3)` and a Poisson's ratio of 1/3, and springs can't have another ratio [27]. Materials that need one wait for stage 6.
  * **Hinges** keep rows of particles straight, for stiff cloth and wires. How much belongs to which stiffness is in [Coupling](#coupling-ferron-coupling).
  * **Tests with exact answers:** the period of two masses on a spring, including the small error that the steps cause, sound waves of both kinds through a crystal, and a hanging chain. Energy changes by less than 0.1% over 10,000 steps without damping, and momentum stays.
  * The comparison with the CPU version refuses a start in which a bond comes within 0.001% of breaking. There, rounding decides on which step it breaks, and the two would go separate ways without either being wrong.
  * Very stiff things need very short steps. Vertex Block Descent [28] and its augmented version [6] are stable at any step. *Candidates*, to be compared at equal error.

### Bodies (`ferron-bodies`)

[Rapier](https://rapier.rs) is the default. It covers 2D and 3D, `f32` and `f64`, joints, and since 0.36 ropes, cloth and soft volumes. It can give identical results across machines. Writing our own would take years to match it.

[Nexus](https://github.com/dimforge/nexus), from the same authors, runs rigid bodies on the GPU, starts from a Rapier scene and accepts an existing `wgpu` device. It is the backend for very large counts, and part of the normal studio build. We use its two packages for rigid bodies, `nexus_rbd2d` and `nexus_rbd3d` 0.7.0. It differs from our other GPU code in three ways:

* **It submits its own work.** Its encoder can't wrap the caller's, so `GpuBodies` has a `step` method that submits to the shared queue.
* **Contacts can get lost without a word** in its repeatable mode, which has fixed capacities. We turn that mode on and make sure that nothing is lost:
  * **Pairs of colliders.** A pass of our own keeps the highest number there ever was, and reading the bodies back returns an error if that was more than there is room for. The studio then goes on from the last good state with more room.
  * **Triangles of meshes and segments of polylines.** Nexus keeps that count to itself, so scenes with these are refused.
  * **Groups of contacts** that are solved at the same time. A contact needs a group that none of the others on its two bodies has. With 16 groups up to 192 contacts of a pile were left out in a step. Nexus splits bodies with more than 32 contacts into parts, so 63 groups are always enough, and that is what we use. In a pile of 50,000 a step takes 15% longer than with 32.
* **It needs special tools to build.** Its shaders are compiled with `cargo-gpu` and a pinned nightly Rust, which in turn builds a C++ library. `make tools` installs them, and CI does the same. It also switches on `wgpu`'s default features in every build that includes it.

Both engines ship 2D and 3D as separate packages, so `ferron-bodies` has the cargo features `dim2`, `dim3`, `dim2-gpu` and `dim3-gpu`. They can be combined freely. `dim2` and `dim3` are on by default. The other two are off, so other programs never need Nexus's build tools, and the studio turns them on.

Rapier's types are used directly instead of being wrapped. `ferron-bodies` adds what neither has: free spin that keeps its energy, the energy and momentum of a whole world, moving a scene between the two, and buffers with a documented layout. [Coupling](#coupling-ferron-coupling) carries what liquids, air and matter do to a world, one body at a time.

Rapier 0.36.1 was still the best choice when the stage began, in December 2026. No newer solver came with an independent comparison of accuracy.

**Free spin.** A body that isn't round changes its axis while it spins, even if nothing touches it. Rapier takes one simple step for that, and a tumbling rod lost 37% of its energy in ten seconds. `ferron_bodies::dim3::step` works out the free part of the motion itself, in `f64` and in small steps, and leaves what contacts, joints and forces add to Rapier. Bodies in a multibody are left to Rapier entirely.

**How accurate it is.** `cargo test -p ferron-bodies -- --nocapture` prints these, with steps of 1/60 s, each of them four small steps for Rapier:

| What happens | Compared with | Off by |
| --- | --- | --- |
| Something falls for a second | the formula for steps of this length | 0.008 mm |
| A box slides down a slope | `g (sin a - f cos a)` | 0.002% |
| A ball rolls down a slope | the formula with its inertia | 0.3% |
| Two balls collide head on | the formula for their masses and bounciness | below 1e-5 |
| A ball bounces | its speed times its bounciness | below 1e-5 |
| A pendulum in a multibody swings, from 0.1 to 2.8 rad | the exact period, an elliptic integral | 0.002% |
| A long top wobbles freely | `L / I` | 0.0005% |
| A flat box turns over again and again (the tennis racket effect) | the exact period, an elliptic integral | 0.04% |
| A spinning top goes around on its tip | the exact rate for a steady top | 1.8%, or 0.5% with steps a quarter as long |
| 100 bodies crash into each other | the momentum before | below 1e-6 m/s |
| The same | the angular momentum before | 2% |

**What to know about Rapier:**

* **Joints.** An ordinary joint is a constraint that gets corrected in every small step, which costs energy. A pendulum that starts at 1.5 rad keeps 56% of its energy for half a minute, 84% with steps a quarter as long, and 95% with a sixteenth. In a multibody the joint can't come apart, and it keeps its energy within 2%. Rapier slows multibodies down unless their damping is set to zero.
* **Multibodies grow expensive.** Everything that hangs from one body by such joints is one multibody, even if that body can't move, and its cost grows with the cube of its size. 60 pendulums need a hook each.
* **Bounces happen once in a whole step,** however many small ones it has. For a ball that must not sink into the floor, shorten `dt` and not the small steps.
* **Several hits at once** are solved together, which isn't how a Newton's cradle works. There the balls hang a few millimetres apart, and steps are so short that each has one hit.
* **Stacks give a little.** The top of 20 boxes of 1 m ends up about 0.1 m too low. They come to rest.
* **Some of it depends on the C library.** Rapier 0.36.1 calls the platform's maths functions in a few places, even with `enhanced-determinism`, so two machines with different C libraries can disagree there in the last bit. In a pile that grows into a visible difference within a second. The number of threads never matters. We found the places by making every maths function of the C library return a neighbouring number:
  * the inertia of polyhedra and of bodies made of several shapes, in 3D, when they are built (`acos`, `cos`)
  * joints with a motor or limits on an angle, in every step (`sin`, `cos`). Limits that are equal on both sides are safe.
  * soft bodies in 2D, in every step (`atan2`)
  * soft bodies in 3D that resist bending, such as balloons, when they are built and in every step (`acos`). The balloons in the studio leave that out.
* **Soft bodies** count in the energy of a world with their motion and height, but not with what is stored in their bent and stretched parts.

**What to know about the GPU:**

* **When it pays.** From about 10,000 bodies in a 3D pile, or 30,000 in 2D, on the machine of our [benchmarks](benchmarks.md#bodies). With fewer, Rapier is faster.
* **It can't take every scene.** Copying a world to the GPU first checks for everything that Nexus would leave out or change, and returns an error that names it: soft bodies, multibodies, kinematic bodies, sensors, damping, locked axes, continuous collision detection, joints between bodies that don't touch each other, meshes, height fields, and more. Compounds are split into their parts.
* **Nothing bounces.** Nexus lets a contact begin a little before two bodies touch, and that contact takes the speed out again that bouncing gave. Free bodies with a bounciness of 0.5, 0.8 and 1 all stayed on the floor. Such colliders are refused.
* **Free spin is ours.** Nexus leaves out that a free body's axis can change. Two passes of our own, before and after each step, do the same as on the CPU with `f32`. In two seconds the energy of a tumbling box was off by 0.005%, its angular momentum by 0.003%, and its direction by 0.0012 rad from the CPU's.
* **How accurate it is.** `cargo test -p ferron-bodies --features dim2-gpu,dim3-gpu -- --nocapture` prints these on lavapipe. Falling for a second ends 0.02 mm off, sliding is within 0.03% of the formula, and rolling balls within 0.05% of it. A crash keeps momentum to 3e-7 m/s. A pile is as high as with Rapier within 1% after a second, when chance hasn't taken over yet. Pendulums on ordinary joints lose as much energy as with Rapier.
* **Heavy loads sink in.** On a plate that carries 90 boxes, more contacts than groups, things end up 1.4 cm off in 3D and 3.3 cm in 2D. With Rapier it is less than 1 mm.
* **Bodies never sleep,** so a pile at rest costs as much as one that moves.
* **Joints without loss.** Nexus has multibodies too, whose contacts have a capacity of their own. *Candidate*, once that count can be read.

Augmented Vertex Block Descent simulated 110,000 blocks in 9.8 ms per frame on an RTX 4090, 3.5 ms of it in the solver [6]. It loses energy over time, and forces need many iterations to travel through long chains. *Candidate* only if a scene is too much for both.

### Gravity (`ferron-gravity`)

**Few bodies**, with `Orbits` on the CPU in `f64`:

* **Method.** IAS15 [7] with the step size rule of 2024 [8]. Each step is a polynomial of degree 15 in time, found by going over it until it stops changing. Steps get shorter by themselves when bodies come close. `Orbits` can stop at any time without changing where the bodies go after that, run backwards, and look back at any moment within the last step.
* **What we changed.** Both were measured here:
  * **Steps where a force vanishes.** The rule of 2024 asks for a step of length 0 when the force on a body passes through 0, as it does in the figure eight. We take the longer of that rule and half of an older one by Aarseth [29]. For two bodies the first is always the longer one, whatever the eccentricity, so their steps stay the same.
  * **Distances without rounding.** The distance between two bodies far from the origin loses digits. We keep each place as where the step began, plus how far the body moved since, plus what the last sum rounded away. It takes as many steps as before. The energy error of the Pythagorean problem went from 7.6e-11 to 1.0e-13, and the place of a moon that is as far from the origin as Earth from the Sun was off by 0.22 m after a century instead of 77 m.
* **Relativity.** The first correction to Newton between all bodies, by Einstein, Infeld and Hoffmann, as NASA uses it for its planets [30]. It is optional. It holds when bodies are much slower than light and far from black holes: the error of the energy shrinks with the fourth power of the speed of light, and a test checks that.
* **Collisions.** Bodies are points. Two of them that meet end the run with an error that says when.
* **What to start from.** Orbits by their shape, the solar system on 1 January 2000 from JPL Horizons [31], and eight orbits of three bodies that repeat [32, 33]. We sharpened the published start values until the orbits close within 4e-14.
* **The studio** moves the bodies only as far as each picture needs. If that takes too long, time slows down.

Results, with the [comparison with NASA](benchmarks.md#against-nasa) and the times in the benchmarks:

| Test | Result |
| --- | --- |
| Ellipses against Kepler's formula | off by 7.6e-13 for a circle after 100 turns, and by 8.8e-11 for an eccentricity of 0.99999 after 3 |
| The figure eight after 100 rounds | energy off by 2e-15 |
| 100,000 turns of Jupiter with the Sun and Saturn | energy off by 8.2e-14 |
| How far Mercury's orbit turns in a century because of relativity | 42.98 arcseconds, as in the formula |
| Mercury after a century, against NASA | 9.8 km off, and 7,375 km without relativity |

TRACE [9] was 15 times faster at similar accuracy in the authors' scattering tests. *Candidate* for long runs.

**Many bodies**, with `ManyBodies` on the GPU in `f32`:

* **Method.** The fast multipole method, in the form that JZ-FMM [35] gave it for GPUs. Bodies are sorted along a curve that fills space, and boxes on that curve become a few planes of nodes, each up to four times as large as the ones below. Two nodes that are far apart for their size attract each other as a whole, and the rest is passed on to the plane below, down to pairs of bodies. The result goes back down as a series in all products of x, y and z, up to order 6. Its coefficients come from a short recurrence [36].
* **Why this one.** Each pair of nodes is worked out once for both, so what one pulls on another, the other pulls back, and momentum stays the same to the last digits. A tree code, where each body looks at nodes on its own, as in NORI [37] from the same autumn, doesn't have that. Summing over each pair [38] is built too. It is the reference for the tests, and it is faster below about 20,000 bodies.
* **Order 5 and an opening of 0.8** are the defaults. In our [benchmark](benchmarks.md#many-bodies) order 6 at 0.8 is twice as exact for a fifth more time, and a higher order at a wide opening always beat a lower one at a narrow opening for the same error.
* **What we changed:**
  * **Lengths without units.** Moments are divided by the size of their node, and the series by the distance between nodes. Otherwise order 6 runs out of the range of `f32` where stars crowd together.
  * **Teams.** A group of 32 or 64 threads works on each node together and adds up in its own memory, and nodes with long lists get more groups. Each thread needs memory for a whole series otherwise, and one node in a dense cluster keeps all others waiting. On the CPU, one thread for each node is faster, so lavapipe gets that.
  * **Room.** WebGPU can't make a buffer larger while the GPU works. If bodies crowd together so much that a list is full, that step and the ones after it do nothing, and `make_room` goes on from there with larger lists. The result is the same as if there had been enough room at once.
* **Time.** Leapfrog with one step for all bodies, which keeps the energy from drifting. *Candidate:* shorter steps only for bodies that need them.
* **Softening.** Bodies attract each other as balls with the density of Plummer. One body in a galaxy stands for many thousand stars, and shouldn't throw others around as if it were one.
* **What to start from.** Everything is sampled so that it stays as it is until something disturbs it:
  * Star clusters after Plummer, with speeds after Aarseth, Hénon and Wielen [39].
  * Galaxies with a halo and bulge after Hernquist [40]. Their speeds come from Eddington's formula [41] in the potential of all parts together, which other programs for this do too [42, 43]. The disc turns as Freeman worked out [44], with as much random motion as Toomre's number asks for [45].
  * A ball cut out of the universe, with the power spectrum of cold dark matter [46], moved to where the bodies are a while later as in Zel'dovich [47]. It has no dark energy.
* **The studio** has a galaxy, two that collide and grow tails [48], one that makes a ring like the Cartwheel [49], the cosmic web, a star cluster, and a disc in 2D.

| Test | Result |
| --- | --- |
| Forces against a sum in `f64`, order 5, in 3D | half of them off by less than 7.1e-4, 90% by less than 4.8e-3 |
| Forces when each pair is added up | none off by more than 1e-5 |
| Total momentum after a push between all bodies | off by 5e-9 of what all pushes add up to |
| Two bodies in orbit, with half the step | a quarter of the error |
| A ball at rest that falls together, when it should be 0.25 of its size | 0.253 |
| A star cluster in balance after 200 steps | energy off by 7.8e-6 |

JZ-FMM is a program for Python and CUDA, so we didn't run it here. Stochastic Barnes-Hut [10] took up to 9.4 times less time than a common tree code at equal median error, but its worst errors were about 10 times larger, and its forces change at random from one step to the next. *Candidate* for pictures, not measurements.

### Fluids (`ferron-fluids`)

**Liquids** are made of particles, with `Liquid` on the GPU:

* **Method.** Every particle stands for the same volume, whatever liquid it is. Divergence-free SPH [11] finds the pressures that keep them from crowding together. Each step does that twice: first so that the velocities don't make the liquid denser, and then for small shifts of the particles that make up for what is still wrong. The shifts don't change the velocities [101], so they don't stir up the liquid.
* **What we changed:**
  * **No suction.** Pressure is never below 0, since a liquid would rather tear than be pulled. So this isn't a system of equations but a set of conditions. Each round goes on from where the last two lead to [102], and starts over when that is the wrong way [103]. The first one starts with the pressures of the last step.
  * **How much denser a step makes the liquid** is worked out exactly for a flow that changes evenly from place to place. That takes a correction for uneven particles [104], and the volume that a piece of the liquid has at the end of the step instead of the rate at its beginning. Without either, eddies die down much too fast.
  * **Deep water.** The shifts alone can't hold a deep tank up. Where the liquid is too dense, the velocities have to undo some of that, a few times as fast as gravity could cause it.
* **Viscosity**, from water to honey, acts along the line between two particles [105], so that they don't start to turn around each other. Strong viscosity is solved for with conjugate gradients [106], so it doesn't shorten the steps. Water is too thin for its particles to ever come to rest, so there is a little more viscosity that isn't physical, `settling`. It only acts on differences between neighbours that don't change evenly from place to place.
* **Surface tension** is mostly a stress along the surface [107]. The other 30% is an energy for the neighbours that a particle misses, which keeps drops from losing particles. Between two liquids it is the difference of theirs, which is Antonow's rule. Solids have a contact angle, by Young's equation.
* **Solids** are samples on their surface [108] that stand still, move or turn. `Liquid::loads` has the force and the torque on each of them, and with `Liquid::set_free` the liquid moves them itself, which is what [boats](#coupling-ferron-coupling) need. Particles near a wall are also stopped one by one, so that a fast drop can't get through it.
* **Taps, drains and a hand** let liquid in and out and push it around.
* **How long a step may be.** `LiquidSettings::good_time_step` allows 0.4 of the distance between particles at the highest speed, or half of what the fastest ripple allows [109] if that is shorter. One and a half times the first is as good for waves and splashes, and the studio uses it. Twice as much makes deep closed tanks boil.
* **Memory.** Particles are sorted by grid cell in every step, and all passes read the same lists of neighbours, laid out in blocks of 32 particles. Positions in 16 bits relative to the cell [1] haven't been tried. *Candidate.*
* **The picture.** In 3D, light is [really followed](#ray-reconstruction-ferron-denoise) through the liquids. The quick way is that of `ferron-view`, which draws the particles as one surface: it smooths their depth on the screen [110], and bends and colours the light from behind.

**Against position-based fluids.** Implicit Position-Based Fluids [12] move each particle to where the density is right, over and over, and the velocity follows from where it ends up. We built them too, as `Pressure::PositionBased`. This is a column of water, 16 particles wide, that falls apart as in an experiment from 1952 [16, 111], and a tank of 18,000 particles in 3D after a second at rest:

| Pressure | Front of the dam is off by (widths) | Its height is off by (heights) | Energy | Tank sinks by (particles) | Its particles move at (m/s) |
| --- | --- | --- | --- | --- | --- |
| Divergence-free, up to 30 rounds | 0.208 | 0.008 | -7.9% | 0.33 | 0.03 |
| Position-based, 3 rounds | 0.599 | 0.030 | +4.3% | 0.95 | 0.28 |
| Position-based, 10 rounds | 0.851 | 0.062 | +24.4% | -1.35 | 0.62 |
| Position-based, 30 rounds | 0.899 | 0.081 | +22.0% | -7.24 | 1.67 |
| Divergence-free, steps twice as long | 0.242 | 0.010 | -7.1% | | |
| Position-based, 3 rounds, steps twice as long | 0.186 | 0.103 | -1.9% | | |

No setting of the position-based version came close in both columns of the dam, and more rounds made it worse, because the corrections turn into motion. With 3 rounds its steps are [cheaper](benchmarks.md#liquids), and it has no pressures, so it can't say how hard it pushes on a solid. Divergence-free SPH is the default. The other one is for when it only has to look like a liquid.

**How accurate it is.** `cargo test -p ferron-fluids --test liquid -- --ignored --nocapture` prints the tables behind these, and the same without `--ignored` runs the checks. Steps are as long as `good_time_step` says:

| Test | Result |
| --- | --- |
| The GPU against a plain version in `f64` on the CPU, after 3 steps | places within 6e-5 of the distance between particles |
| Pressure at three depths of still water | off by the weight of 2 to 3 mm of water, with particles of 2 cm |
| Weight that the floor carries | within 0.02% |
| A dam breaks, against the experiment [16, 111], 8, 16 and 32 particles wide | height off by 0.9% of the column. The front is 0.14, 0.21 and 0.25 widths ahead, because no gate has to open first |
| Water 0.5 m deep sloshes in a tank 1 m wide, against the formula for small waves | too fast by 0.5% with particles of 5 cm, 2.6% with 2.5 cm, and 2.8% with 1.25 cm |
| Flow between two plates, 10, 20 and 40 particles apart | off by 2.2%, 1.1% and 2.1%, and in 3D by 4.9% and 2.0% for the first two |
| Eddies that die down [93], 24, 48 and 96 particles wide | off by 40%, 23% and 19% when they should be half as fast, and by 31%, 20% and 12% with steps half as long |
| Drops that wobble [112, 113], 10 and 16 particles in a radius | as fast as with 1.20 and 1.08 times the tension in 2D, and 0.96 and 0.99 times in 3D |
| Contact angles from 45 to 135 degrees | off by 3 to 14 degrees. Flatter and steeper ones are worse: 30 becomes 58, and 150 becomes 131 |
| Two drops collide in 3D | momentum changes by 1e-8 of what each has, turning by 0.3% |
| A block under water, against Archimedes | lifted with 92% of the weight in 2D and 93% in 3D |
| Forces on solids against what the liquid loses | the same within 1e-7 |
| Two runs | the same bytes, however the steps are divided into submissions. More on that under [Repeatability](#repeatability) |

**What to know about liquids:**

* **Water under pressure is a very soft solid.** Its particles sit in a pattern that holds until something pulls harder than 0.2% to 0.4% of the pressure. That is far less than friction in sand, but it adds up:
  * **Gentle slopes.** On a slope of 4.6 degrees a layer runs within 3% to 5% of the formula. On 1.1 degrees it is 8% to 20% off, and on 0.3 degrees 22% to 56%, more with smaller particles. On flatter ones it can stop.
  * **Sloshing** settles at a pace that isn't quite right, whatever the size of the particles. In a tank 1 m wide it is 3.7% too fast when the water is 0.7 m deep, and 1.4% too slow when it is 0.2 m deep. High waves are less affected.
  * **Oil on water** can stop before it is quite flat.
  * A wider reach of the particles, 2.4 instead of 2 times their distance, brought deep tanks to 0.4%, but the shallow one to 3.5%, and water sank further at rest. So it stays at 2.
* **Eddies need many particles** across, and shorter steps than splashes. Ones that are smaller than the particles are lost. A method that brings them back [114] is a *candidate*.
* **Hundreds of thousands in real time** only work in large tanks. Smaller particles need shorter steps, and a tank twice as high only allows steps that are 1.4 times as long for the same number. In a tank of 1 m, about 100,000 keep up on an RTX 4080. The studio shows more of them in slow motion.
* **Deep tanks need more rounds.** Pressure travels from neighbour to neighbour, so 40 particles of depth take about 45 rounds when the water is let go. With 30 it is a little softer at first. A solver that works on several scales at once is a *candidate*.
* **There is no air.** A bubble is empty and closes at once.
* **Liquids of very different density** push on each other through the same solver. Oil and water that were stirred up separate, but we haven't checked ratios like that of water and air. There is a newer solver for them [115]. *Candidate.*
* **Nothing goes further than 1.2 times the distance between particles in a step.** What is faster gets slowed down, or it could jump through a wall.

**Airflow**, with `Air`:

* **Method.** Lattice Boltzmann, with 9 directions in 2D and 27 in 3D. Air moves within one buffer (Esoteric Pull [13]), so a cell takes 36 bytes in 2D and 108 in 3D, or half of that with 16-bit numbers [14]. Collisions are made of cumulants [74], and in 3D have the rates that let waves fade right to the fourth order [75] (`Sharp`, the default).
* **Why.** We built six kinds of collisions and [compared them](benchmarks.md#airflow). Nearly all of them take the same time, because memory is the limit. For eddies in 3D that break up, `Sharp` was the closest, with half of the error of plain cumulants or less. For eddies in 3D that fade, its error is 5 to 16 times smaller than that of cumulants. That is lost when a fast wind carries them along, where it is up to 3 times larger with 64 cells. One rate for everything, the simplest kind, comes close to `Sharp` in some rows of the tables, but its error is 50 to 170 times that of cumulants in others. Two rates blew up in thin air.
* **Walls and bodies.** Walls are where they are, not at the edge of a cell [77], for balls, blocks, capsules and anything that gives a distance. The force on each body is a sum in whole numbers, so it doesn't depend on the order. Bodies can move, and the caller can put them somewhere else in every step without going through the CPU.
* **What we changed.**
  * **Curved walls in place.** The usual formula for a wall that isn't half-way between two cells needs numbers from the cell behind, which are gone when air moves within one buffer. We work out what comes back one step earlier, while they are still there.
  * **Rounding that is right on average.** With 16 bits, slow air changes by less than the closest two numbers are apart, and then not at all. We round up as often as the rest is large, decided by the bits of the number itself, so runs stay repeatable. For eddies in 3D that fade in still air, the error is then the same as with 32 bits. Where the air is thinner or a wind carries them along, up to 0.6% come on top.
  * **Free bodies.** With `Air::set_free`, the air finds the speed of a body together with its own, for [coupling](#coupling-ferron-coupling).
  * **Bodies keep the momentum.** Forces count relative to the moving wall [78], and air that a body covers or uncovers hands its momentum over [79]. In our tests 0.03% of the momentum of the air got lost in 2D, 0.06% with 16 bits, and 0.01% in 3D.
* **Open sides.** Sound has to leave, or it goes back and forth forever. What comes in at an open side is made up from what goes out, as if there was more air of the same kind (a characteristic condition, as in [80]). It has a memory, so that the mean pressure or wind still settles at what was asked for. 2.5% of a sound comes back, instead of 65% from a side with a fixed pressure. Eddies that leave are harder: the flow is off by up to 20% of their speed while one is half out, and by 1% once it is gone.

**Smoke and fire**, with `Smoke`:

* **Method.** A grid with the speed of the air on the faces of its cells. The pressure comes from conjugate gradients, with a cycle through coarser grids to choose the direction, and starts from the pressure of the last step. Smoke, heat, fuel and burnt air move between cells in amounts, so none of it appears or gets lost, and it never goes beyond the values around it. Faces can be partly closed, for smooth walls and moving bodies of any shape.
* **Moving smoke.** It moves along one axis after the other. What goes through a face is right to the third order in space and time, within limits that let no new highs or lows appear [90]. The amount of air in a cell is only right again after all axes, so each pass also counts the air [91]. The order of the axes turns around every time, so that most of what the order does to the result cancels [191]. Air can go a whole cell along each axis in a round. Our first way moved smoke along all axes at once and in two stages, and needed 12 passes for each cell of the way in 3D. This one needs 3 and comes closer ([comparison](benchmarks.md#smoke-and-fire)).
* **Long steps.** In 3D in the studio, the fastest air goes about two cells in a step, and most of it less than one. In our rough flow, a step of a cell at the typical speed was as exact as half of one, and a step of two cells was not. Viscosity and spreading set a limit, too, and `longest_time_step` gives it.
* **Hot air.** With `thin`, hot air is as thin as it is at a constant pressure, and takes up more room while it gets hotter. Fires need that: air at 1200 °C takes up five times the room. Without it, heat only makes air rise, which is right for small differences.
* **Fire.** Fuel is a gas that burns where it is hot enough and has air. It turns into heat, smoke and burnt air. With `smoke_burns`, the smoke burns as well where it is hot and there is air left. That is what ends a flame: without it, a camp fire bright enough to be real has smoke as black as that of a tyre. Hot smoke glows its heat away with the fourth power of the temperature. How fast depends on the smoke in it with `smoke_glow`, for [light in 3D](#coupling-ferron-coupling). The heat that is left after a step is exact, so long steps don't cool it below its surroundings.
* **What we changed.**
  * **Moving swirls (`Halves`).** The usual way to move the speed of the air is to look where it came from [85], and to go there and back to find and remove the error [86]. The pressure that comes after that takes energy out of all swirls. We let the pushes and the pressure do half of their work before the air moves and half after it, with the pressure of the last step for the first half. It takes as long as [86], and its error with 256 cells in 2D was 0.003 instead of 0.10. In 3D, with 80 cells, it was 0.18 instead of 0.33. A reflection in the middle of the step [87] was worse and took twice the time. Moving lines instead of speeds [88] was as good in 2D, but in 3D it made energy with long steps and blew up in long runs ([comparison](benchmarks.md#smoke-and-fire)). Swirls lose 0.4% of their energy while they go once around a box with 64 cells, and 44% the usual way.
  * **Open sides cost something.** Air outside is at rest, so its pressure falls by half the square of its speed on the way in (Bernoulli). With a pressure of 0 instead, as is common, wind through a box is free, and a fire feeds a storm that never ends. Fire Dynamics Simulator also treats incoming air this way [92].
  * **Heat in air that grows.** Air that gets hotter leaves its cell with its share of the heat, and what stays is as hot as before. Moving heat in amounts there, as in air that keeps its size, made cells at the edge of a fire hotter than any flame.
* **Not real:** fire in the studio has its fuel, heat and soot chosen by eye. Real flames are thinner than our cells, so where and how fast fuel burns here follows from the grid. The temperatures and speeds that come out, 1300 to 1400 °C and 7 to 10 m/s, are what we aimed for, not a result.
* **Drag.** In 2D large eddies never break up, and they would fill the box. `drag` slows all of the air, which is also what two panes of glass do to the air between them. The flat fire uses it.

Flow maps, which follow the air over many steps, keep swirls longer still, by their authors' tests [89]. They need more grids to remember where the air came from, and we haven't measured them. *Candidate* for pictures.

`Totals` adds up speed, energy, smoke and heat on the GPU, and `Dust` moves grains with the air to show where it goes. Both read any buffer with a flow in it, from either kind of air.

**Pictures.** Smoke takes light away, scatters it and gives it off, in steps of half a cell along each ray that count exactly for what is even in them [98]. Light that is scattered many times is guessed by a cheap series [97]. Flames have the colour and brightness of soot at their temperature. In flat flows, streaks smeared along the flow show where it goes [99], and in 3D the places that turn more than they shear show the eddies [100].

That is the quick way. `smoke-3d` and `campfire` start with light that is really followed, by `ferron-photons` through `ferron_coupling::Soot`, and made clear by `ferron-denoise`. White smoke scatters light many times before it leaves, in the light of a low sun and the sky, and it shows up in the ball of polished copper. The flames of the campfire are the only lamp in its clearing but for a bit of sky. The camera is set for what they light up, so the flames are far too bright in the picture, as in a photograph at night. Only the picture differs between the two ways, and the air moves the same. The quick way stays for swirls and for slow graphics cards. The vortex rings and the warm air in 3D have only that: with followed light, the two dyes of the rings became one white shape, and the warm air a white box that hid its plumes.

Results. `cargo test -p ferron-fluids -- --nocapture` and `make air-bench` print them, and the [benchmarks](benchmarks.md#airflow) have full tables:

| Test | Compared with | Off by |
| --- | --- | --- |
| Eddies that fade in 2D and 3D, 64 cells | the exact solution [93] | 0.001% and 0.003% |
| Speed in a box with a moving lid, Reynolds number 1000 | published values [15] | 0.6% of the speed of the lid with 256 cells |
| A cylinder in a channel, Reynolds number 20 | drag 5.580 [81] | 1.1% with 40 cells across |
| The same at 100, where eddies leave it in turn | drag 3.188, lift 1.003, frequency 0.3019 [81] | 0.8%, 0.3% and 0.01% |
| A cylinder in open wind at 100 | frequency 0.164 [82] | 2% with 20 cells across |
| A ball in open wind at 100 | drag 1.092, a formula fitted to experiments [83] | 3% with 16 cells across |
| Eddies that break up, Reynolds number 1600 | a run with 256 cells, which loses energy fastest at a time of 8.75. It is close to 9 in [84] | 0.3% of the energy with 128 cells |
| A cylinder that turns inside another | speed and torque, exact | 1.4% and 0.2% |
| The same body in the wind, and moving through still air | each other | drag within 0.4% |
| **Smoke:** eddies carried around the box, 64 and 128 cells | the exact solution | 1.4% and 0.4% |
| A vortex ring | the formula for its speed [96] | 2.3% |
| Air between a warm and a cold wall, Rayleigh numbers 10,000 and 100,000 | heat carried, 2.243 and 4.519 [94] | 1.1% and 2.6% |
| Waves between two winds (in the studio) | how fast they grow [95] | 4% |
| A ball and a disc that float, and that start to move | the weight of the air they replace, and half or all of it as extra mass | 0.8% and 5% |
| Fuel that burns in a pipe | the heat it has, and the room it takes up | 0.2% and 0.8% with 128 cells |
| Wind through a pipe that dies down | the exact solution | 0.1% |
| Smoke in a rough flow | how much there was | nothing |

**What to know about air:**

* **Sound isn't real.** It is only `cell_size / time_step / sqrt(3)` fast. The air must stay much slower than that: 0.05 to 0.1 cells in a step is a good choice, and the error falls with the square of it.
* **Waves lag behind the wind** when they run diagonally to the grid: by 0.08% of its speed with 64 cells for a wave, 0.3% with 32 and 1.2% with 16. That adds up over long ways. It comes from the grid and not from the collisions, and shorter steps don't help [76]. A calculation of our own for small waves gives the same numbers. The authors of [76] remove it with three more differences between neighbouring cells. *Candidate*.
* **Thin air in a coarse grid** stays stable, but what is smaller than a cell isn't there. A car at a Reynolds number of 20,000 in the studio is a good picture and not a measurement. `small_eddies` adds the usual model for them, and made our own test worse.
* **2D is not a slice of 3D.** Flat eddies merge and grow instead of breaking up, so a square or a car in 2D feels other forces than one in a real wind tunnel.
* **Bodies need cells.** With 10 cells across, a cylinder has 4% to 9% too much drag.

**What to know about smoke:**

* **Forces are only from pressure.** `Smoke` doesn't count friction on bodies, and it moves speeds instead of momentum. In our tests air and body together were off by up to 9% of what they exchanged in 2D and 15% in 3D. Use `Air` when forces matter.
* **The pressure takes the longest.** 128 x 128 x 128 cells take 7 ms for a step on an RTX 4080, and about a third of that is for the pressure. Numbers of 16 bits there are the first thing to try next.
* **The pressure is never quite right.** After a sudden push, 4 rounds left up to 3% too much or too little air in the worst cell in 3D and 0.2% in 2D, and 8 rounds 0.03% and less. Steps that follow each other do better, because each starts from the pressure of the last.

### Materials (`ferron-materials`)

Matter is made of grains that carry their mass, velocity and strain, and a grid on which they push each other. In each step the grains add what they have to the grid, the grid works out the new velocities, and the grains read them back. This is the moving least squares material point method [17] with affine velocities [116] and quadratic weights.

* **Our own instead of Nexus.** Nexus has this method too, for elastic solids, sand, snow and a simple fluid. We measured it before writing ours, with as many grains in each cell: a step with a million grains of sand in 3D took it 3.3 to 3.7 ms, and 4.5 to 4.9 ms in its repeatable mode, against 1.2 ms for ours, which always repeats ([benchmarks](benchmarks.md#materials)). It also submits its own work, needs `cargo-gpu`, and has no mud.
* **A grid only where there is matter.** The box is split into blocks of 64 nodes, and only blocks near grains are computed. Grains are sorted by cell in every step.
* **Adding without atomics.** Within a block, the first grain of every cell is added at the same time, then the second, and so on. That is the fastest way we found that repeats: 0.32 ms for a million grains in 3D, against 2.1 ms with atomics on the grid. Going through a list of the grains in each cell [18] was 1.7 times as fast as those atomics with 8 grains in a cell, and hardly faster with 32. A cell that is much fuller than the others slows its block down.
* **What a grain remembers** is its elastic strain, and one number whose meaning depends on the material. In 2D matter can't leave the plane, but it is still pressed along the third axis.

**Materials.** One scene can have up to 16, each with one of these laws:

| Law | What it does |
| --- | --- |
| Elastic | A neo-Hookean solid. It can break when it is stretched too far, and then it is rubble with an angle of friction of 30° |
| Sand | Slides when the shear stress reaches the friction times the pressure, as Mohr and Coulomb say, and doesn't resist being pulled apart unless it has cohesion. It remembers how far its grains came apart, so it doesn't gain volume [117, 118] |
| Snow | Packs and gets harder when it is pressed, and crumbles when it is pulled [119]. We limit how hard it can get, because that also limits the time step |
| Mud | Stays put up to a yield stress, and flows above it as Herschel and Bulkley describe, thinner or thicker the faster it goes [120] |
| Liquid | Resists being pressed, and has a viscosity |

**Liquids** needed three more things. Without them a bucket of water lost a quarter of its volume in 4 s, and up to 811 grains piled up in one cell:

* **Volume.** Each grain adds up how its volume changes, and the errors add up as well. A grain that claims more room than there is on the grid now gives it back slowly. The [code](https://github.com/electronicarts/pbmpm) for PB-MPM [121] corrects its liquids from the grid for the same reason. What is solid counts as full.
* **Sound** that the grid makes is damped, but only in water that is under pressure. Real sound in such a liquid is damped just as much.
* **Walls and things** stop a liquid almost a cell before it touches them. Otherwise grains get pushed out again in every step, which stirs the water.

**Solid things** are balls, blocks, capsules, cups, an hourglass and the ground. They stick to matter or slide on it with friction, and move as the program says. `read_pushes` returns the force and torque on each of them. With `Matter::set_bodies`, matter moves what they are parts of itself, for [coupling](#coupling-ferron-coupling). The sums use 64-bit integers, so they repeat.

**What we compared.** `make materials-accuracy` tries other weights and transfers in `f64`:

| | Wave, 16 cells long | Bar, 2 cells thick | Square that turns once |
| --- | --- | --- | --- |
| Quadratic weights (what we use) | period +1.5%, 77% of the energy left | sags 4.1% too far | 99.98% of the energy left |
| ASFLIP [122] | +1.6%, 92% | 3.5% | 99.94% |
| Compact kernels [123] | +0.5%, 91% | 23.6% | 99.98% |
| Values at cell centres instead of grains | +2.1%, 38% | unstable | 73% |

The wave had swung ten times. Compact kernels are better for waves and worse for anything thin, so we stayed with the simple method. ASFLIP is a *candidate* for jelly, because it loses less energy.

**Results.** `cargo test -p ferron-materials -- --nocapture` prints most of these on lavapipe, and `make materials-answers` measures more sizes ([tables](benchmarks.md#materials-against-what-is-known)):

| What happens | Compared with | Result |
| --- | --- | --- |
| Pressure waves in jelly and mud | the formula | 1.4% too slow with 16 cells in a wave, 0.4% with 32, 0.1% with 64 |
| The same, with half the time step | itself | the part of the error that the steps cause falls to 1/4.2 |
| A bar held at one end, 4 cells thick | a beam that can also shear | swings 1.6% too slowly in 2D and 1.3% in 3D, and sags within 0.5% |
| A block that slides down | Coulomb's friction | 0.1511 g instead of 0.1507 g |
| Mud between two walls, 32 cells apart | the formula of its law | 4% to 5% too fast in the middle. Below its yield stress it rests |
| Sand on a slope, 2° too steep for it | the friction of its law | 0.17 to 0.22 m/s after half a second, instead of 0.18 to 0.20 |
| A wide column of sand, as high as half its width, that collapses | experiments [19, 124] | runs out 1.45 times its half width in a channel instead of 1.2, and 0.94 to 1.16 times its radius when round instead of 1.24 |
| Something held under water | Archimedes | 91% to 96% of the weight of the water |
| Matter that nothing touches | its momentum before | off by 5e-7 in 2D and 1.1e-6 in 3D |
| Jelly that spins | its energy before | 99.96% left |
| A table that carries a block of jelly | the weight of the block | 58.79 N instead of 58.86 N |
| A run on the GPU | the plain version in `f64` | after 60 steps, 99% of the grains within 0.0007 cells |
| Two runs | each other | the same bytes |

How far a column runs isn't a sharp test. It depends on the kind of sand [129] and on how large the column is next to its grains [130], and a simulation of single grains ran out twice as far as the experiments [128]. Ours runs further with less friction, and round columns that start out low need more than 16 cells to their radius.

**Sand creeps near its limit.** Sand that rests stays at rest, but sand that moves comes to rest only on slopes a few degrees flatter than its friction allows: 1° to 2° for a friction of 20°, 2° to 5° for 33°, and 2° to more than 7° for 40°. More cells make it worse, and so nothing here converges to the right answer. It isn't a mistake in the code: `f64`, half the steps and compact kernels all give the same. A friction that doesn't depend on the speed leads to equations without a good solution [125], and there the finest details win. Friction that grows with the speed, for sand that can be compressed, cures that [126]. *Candidate*, and the first thing to do if sand has to be right.

**What to know:**

* **Grains are softer than real ones.** The time step has to be shorter than sound takes for a cell, so matter is as stiff as it needs to be to look and move right, and a metre of sand squashes itself by a percent or two. Numbers that depend on the stiffness, such as the speed of sound in sand or water, aren't those of the real thing.
* **Everything sticks together.** The grid has one velocity in each place, so two lumps that touch in the air can't slide on each other, and wet sand is sand and water that move as one. Water doesn't seep into sand.
* **Two cells is the least.** The grid doesn't notice smaller things. Sand leaves an opening that is only a few cells wide too slowly.
* **Matter meets solid things early.** Solids and grains stop 0.35 to 0.7 cells before they touch, and liquids up to a whole cell.
* **Liquids** keep their volume to about 5% over 8 s, and have no surface tension.
* **Broken jelly** remembers up to 20 times its volume while it flies apart. Broken further, it forgets the rest and takes up a little more room afterwards. The same goes for sand and spray.
* **The angle of a heap.** The friction is that of the law in three dimensions. A slope of such sand holds up to the angle whose tangent is the sine of the friction: 28.6° for 33°.
* **Shorter steps help little.** Most of the error comes from the size of the cells, and each step takes a little out of small waves on its way through the grid.

**How the studio draws it.** In 3D, light is [really followed](#ray-reconstruction-ferron-denoise) through what the grains make up: sand, snow and mud are painted, jelly is stained glass, and water is water. The quick way draws grains as balls into a picture of depths, which is smoothed and then lit like one surface [127, 110]. We wrote our own smoothing. Water gets its colour from how much of it is behind a pixel. In 2D every grain is a soft dot, and what is dense enough gets an outline.

### Fields (`ferron-fields`)

Heat, sound and electromagnetism live on a grid of square or cubic cells. A `Map` says what each cell is filled with: one material, or two and how much there is of the second, so that round things don't become stairs. The two kinds of water are a height for each place on a flat grid. Their 3D version is the sea from above, and their 2D version is a canal seen from the side.

**Sound and light** share one staggered grid, after Yee [20], with walls, open edges, sources, and what measures them:

* **How slopes are taken.** Yee's scheme uses one value on each side. Its waves are too slow, by an amount that depends on their length and direction. `Stencil::Wide`, the default, uses four on each side. Liu [50] showed how to choose their weights by least squares, so that the errors of space and time cancel. We fit them in all directions at once and for all materials on the map, for the smallest worst error [51], when a simulation is created. In the [benchmark](benchmarks.md#fields) three cells for each wave are then as good as 16 with Yee's scheme in 2D, and about 40 times as fast. In 3D they have less than half the error of 12, which take 130 times as long. `Stencil::Simple` is still there as the reference.
* **Open edges** are a convolutional perfectly matched layer [52], 10 cells deep.
* **Surfaces between materials.** Permittivity is averaged along a surface, and its inverse through it [54, 55]. We leave out how the parts of the field mix on a slanted surface. That costs accuracy when the electric field lies in the plane: the light around a glass cylinder then converges with order 0.9 instead of 1.5. *Candidate.* For sound, densities and compliances are averaged [53]. A surface limits any scheme to second order, however wide it is [56], so near glass it takes about 20 cells for each wave to get the light that comes back right to a tenth.
* **Materials for light** have a permittivity, a conductivity, and any number of poles: Drude's for metals, and Lorentz's for glass and other things with a colour. Perfect conductors are walls.
* **Walls for sound** take in a part of what falls on them, from none to all.
* **Sources:** speakers, short antennas, and beams that go one way, straight, focused or slanted. **Gauges:** microphones, antennas, and gates that measure the power that goes through, which for light is Poynting's vector. All of them are written on the GPU after every step, so nothing waits.

* **What limits the speed** of large grids is how fast the GPU reads and writes memory: in 3D, a step takes the same time with one value on each side as with four. Doing several steps in one pass over the memory gets around that [57]. *Candidate.*

**Heat** flows between neighbouring cells, as much as one loses and the other gets. Edges and surfaces can insulate, stay at a temperature, or be cooled by moving air.

* **Steps.** A simple step can't be longer than the time heat takes to cross a cell. Methods of many stages get further: with Legendre's polynomials (RKL2 [58]) or Gegenbauer's (RKG2 [59]), the stages grow with the square root of the simple steps that they replace. At equal error both are about ten times as fast as simple steps in our [benchmark](benchmarks.md#fields), and close to each other, as others also found [60]. RKG2 is the default because it is more exact with long steps, and because it was made for surfaces that stay at a temperature. Any step is stable.

**Shallow water** is for waves that are much longer than the water is deep: tides, tsunamis, floods, and the last part of the way to a beach. It is a finite volume scheme with sloped values in each cell, the flux of Harten, Lax and van Leer, and two stages for each step.

* **The ground.** Both sides of a face see the higher of the two floors [61], and slopes are taken of the surface instead of the depth. A lake at rest over rough ground stays the same to the last bit. A cell never gives away more water than it has, so water stays at or above the ground, and no water is lost.
* **`Flow::Simple`**, with flat cells and simple steps, is the reference. In a bowl in which water sways, 64 × 64 cells with slopes are more exact than 512 × 512 without, and 17 times as fast.
* The best treatment of cells that are only partly wet [62] is a *candidate*. We didn't need it for the tests.

**Deep water** is for waves of any length, as long as they are low. Fourier's transform, with a version of our own on the GPU, splits the surface into waves. Each of them goes at its own speed, with gravity, depth and the tension of the surface, and the step is exact however long it is. Ships push the water down where they are. A current can carry the water past them, so the ship stays in the middle of the grid. Waves that reach an open edge fade away in a strip.

* The depth is the same everywhere, waves don't break, and nothing reflects them. Jeschke and Wojtan [67] join waves like these to shallow water with a floor. That takes many more transforms and passes for each step. *Candidate*, for a wake that runs up a beach.

What we measured, all in `make test` on lavapipe. `cargo test -p ferron-fields --test fields -- --nocapture` prints it:

| Test | Result |
| --- | --- |
| **All** | |
| GPU against a plain version on the CPU | off by at most 5e-6 of the largest value |
| **Sound and light** | |
| Speed of waves against the scheme's own formula, for four lengths and directions in 2D and 3D | off by at most 1.1e-7 |
| Pitch of closed boxes, for sound | off by at most 2.3% with one value on each side, and 0.09% with four |
| Pitch of metal boxes, for light | off by at most 0.9%, and 0.05% |
| Half the spacing and half the step | a quarter of the error (order 2.00) |
| Energy in a closed box | off by 1.1e-7 after 11,111 steps for sound, and by 2.7e-7 after 1,000 for light |
| What comes back from open edges, for sound | −72 dB for waves of 6 cells, and −91 dB for 20 |
| The same for light | −63 dB, and −96 dB |
| Sound of a speaker | within 1.4% of the formula |
| Light of a short antenna, in five directions | within 1% of Hertz's formula, and its power within 0.7% |
| Reflection from glass, straight on | 3.74% instead of 4% with 24 cells for each wave, and 2.96% with 12: a quarter of the error (Fresnel) |
| The way of light in glass | sine off by at most 0.22% (Snell) |
| Metals and coloured glass, through and back | within 0.016 of the strength of the light that comes in |
| Walls that take in 30%, 90% and all of the sound | 28%, 87% and 98% |
| Light around a glass cylinder, for both polarisations | off by 0.003 and 0.005 with 32 cells for each wave (Mie) |
| Two slits | off by at most 0.059 of the brightest within 15°, with all stripes within half a degree of their place |
| **Heat** | |
| A pulse that spreads | order 2.09 |
| A wall of three layers | off by at most 0.0011 degrees |
| A cooled plate with a heater | hottest part off by 0.04% |
| Round things that cool | 3.6% to 4.8% too fast, because their surface is made of stairs |
| Heat in closed boxes | the same within 1.1e-6 |
| **Shallow water** | |
| A dam that breaks on dry ground (Ritter) and on water (Stoker) [63], 400 cells | mean error 0.10% of the depth, half as much with 800 |
| Low waves | order 2.03 |
| Water that sways in a bowl (Thacker [64]) | off by 2.2% after two turns |
| Water that runs down a slope (Manning) | 0.8% too slow |
| Waves of 0.02 and 0.1 depths that run up a beach (Synolakis [65]) | 2.5% and 7.3% higher |
| **Deep water** | |
| Speed of swells, ripples and tides | off by at most 0.02% |
| From crest to crest behind a ship | off by 0.11% |
| A ship's wake | highest at 17.5°, inside of Kelvin's 19.5° |
| Energy after 5,000 steps | off by 1.8e-4 |

The studio shows the numbers of its scenes next to formulas, where there are any. Some of them after `ferron fields view --scene <scene> --ahead <seconds>` on an RTX 4080, with the default settings:

| Scene | Ahead | What | Measured | Formula |
| --- | --- | --- | --- | --- |
| `slits-2d` | 20 | Distance between stripes | 3.61 µm | 3.59 µm |
| `slits-2d`, one slit | 230 fs after the click | Width of the stripe | 13.96 µm | 13.95 µm |
| `lens-2d` | 20 | Width of the bright spot | 0.92 µm | 0.91 µm |
| `film-2d` | 20 | Light that comes back | 98.2% | 98.2% |
| `antenna-3d` | 8 | Strength in the best direction, by the mean | 1.63 | 1.64 |
| `horn-3d` | 12 | Length of a wave in the pipe | 4.03 cm | 4.02 cm |
| `radar-2d` | 8 | Distance of the airliner | 40.4 m | 40.0 m |
| `dishes-2d` | 12 | When sound arrives by both dishes | 44.7 ms | 44.9 ms |
| `cooler-2d` | 80 | Hottest part, by the formulas for fins [71] | 66.7 °C | 67.1 °C |
| `cooler-3d` | 40 | Hottest part, and with a small chip [72] | 55.7 °C | 56.2 °C |
| `flood-2d` | 5 | How far the water got | 226.0 m | 226.0 m |
| `group-2d` | 30 | Speed of the group | 1.98 m/s | 1.98 m/s |
| `tsunami-3d` | 8 | Speed of the wave | 217 km/h | 215 km/h |
| `boat-3d` | 40 | From crest to crest | 16.1 m | 16.0 m |

A slit about as wide as the wave isn't lit evenly, because the metal holds the electric field at 0 on both sides of it. An even opening would make a stripe 11.2 µm wide. The studio's formula adds up the waves that fit between the two sides instead, with the strengths that make field and slope match at both ends of the slit. In a narrow crack it gives Rayleigh's field [73]. Each slit counts by itself.

Where a ship's wake ends on water that isn't deep follows Havelock [68], and which waves fit into a disc Lam, Leung and Young [69]. That a crystal can lead light around a sharp corner was shown by Mekis et al. [70].

The formula for the beach is for low waves. Higher ones run up further, by about as much as they are high compared with the depth, which is what Li and Raichlen [66] found.

Matter that gives light energy, that changes, or that has a direction is in [the next part](#strong-and-fast-light-ferron-fields).

What it can't do: sound in solids, wind that carries sound, air that dampens it, heat that shines or flows with air, metal that melts, and waves that break on deep water. Two of the numbers in the studio are only estimates by nature: how long a room sounds (Eyring's formula), and how fast sound comes around corners.

`ferron-photons` traces rays without wave phase, so the two are only comparable where waves don't matter, such as the angle at which light bends at a glass surface.

### Strong and fast light (`ferron-fields`)

Light on the grid of `Maxwell` can also meet matter that does more than slow it down: `Matter::Rich`. Each thing it can do is a field of `Rich`, and they can be combined. The shader gets the code only for what the materials on the map use, so everything else keeps its results to the bit and its speed. For beams there is a second way, `Paraxial`, which follows a beam along its way instead of in time.

**The electric field from the displacement.** In rich matter, the step first moves everything that has a history (atoms, poles, what follows light late) and then finds the electric field for which it and all that it polarises add up to the displacement. If the matter bends light, that is Newton's method, four rounds in each cell from the last field, which is as exact as `f32` can be. Neither the displacement nor the magnetic field jumps when the matter changes, as Maxwell's equations want.

**Atoms that give light energy** have four levels and a dipole that swings with the field, which is the way of Nagra and York [610]. A pump lifts them, and light makes them fall in step with it. The energy that an atom gets or gives is exactly the work of the field on its dipole, so what light wins, the atoms lose. Two levels make an absorber that lets strong light pass.

* **Glow.** A laser has to start from something. Atoms in the upper level push the field at random, after Andreasen and Cao [611, 612]. The strength follows from a balance: warm atoms in a closed box have to give every way in which light can swing there the energy that their temperature says. That is also the test.
* The rate equations for a laser [613] are the known answer, together with the formula for the first spikes.

**An index that grows with the light in it** (Kerr) is made of the square of the whole field at that moment, so light of other colours comes by itself: the third harmonic and the mixing of waves. A part of it can come late, as atoms do that have to move (Raman). Matter without a middle also answers to the square of the field, which makes light of twice the frequency, and layers of it that point opposite ways keep the two colours in step. Bokil et al. [614] have schemes whose energy never grows, however long a step is, but they solve for all of space at once. With ours, the energy of strong light in a closed box is off by at most 0.25%, and by 0.10% with half the step.

**Matter that changes in time.** The permittivity can jump, swing, or do that as a wave that runs through the matter. A jump turns a part of the light around in time (Morgenthaler 1958 [616]). Its waves keep their length and get another frequency, and the change itself gives or takes energy. This was first seen with light in 2026, in the infrared [617], two slits in time in 2023 [618], and crystals in time that make light stronger are a proposal [619].

**Matter with a direction.** Permittivity and permeability can differ along three axes that point any way, also around a line or away from a point.

* Such matter moves in the middles of the cells. The field gets there as a mean of the edges around it, and the current goes back by the same weights. So whatever the direction, no energy is made, and it stays stable. Werner, Bauer and Cary [639] and Nehls et al. [640] do the same for matter without poles. Here every direction is a set of poles, because a permittivity below 1 is only possible for some frequencies.
* The magnetic field through a surface is the same on both sides. Half of the matter doesn't have half of the effect there: with a permeability of 1 and −1 on both sides, a simple mean is 0. The field on a face counts for how much the face lies along the surface. Without that, only 14% to 48% of slanted light got through a slab with an index of −1 in three of four tests. Now it is all of it within 0.2%.
* `Cloak` makes the shell that leads light around a thing, after Pendry, Schurig and Smith [634]. A perfect one needs matter that is infinitely strong at its inner side. So ours makes the thing look smaller instead of invisible, as Kohn et al. propose [635], and says how small.

**Forces.** `Cage` adds up Maxwell's stress on the sides of a box, on the GPU after every step. Only the mean over whole turns is a force on what is in the box.

**Beams, and fluids of light.** Behind a lens or in a laser, light goes nearly straight ahead. Then only its slow changes from place to place count, which takes hundreds of times fewer steps than following every wave, on cells that are wider than a wave. If bright light makes the index smaller, these obey the equation of a superfluid, with the way along the beam in the place of time [622]. The brightness is the density, the slope of the phase is the flow, and sound, vortices and flow without drag are all there.

* **Steps.** Half of the bending of the matter, all of the spreading with Fourier's transform, and the other half (Strang [191]). Each of the two is exact by itself. A step is at most as long as the shortest waves on the grid allow, because otherwise some grow that shouldn't [623].
* **Tried and removed:** the fourth-order splitting of Blanes and Moan [624]. With 128 × 128 cells both end where `f32` ends, at 2.4e-4, but Strang's gets there with half the transforms. With 256 × 256 the fourth order got from 1.9e-4 to 1.2e-4 for 1.5 times the work. That isn't worth a second method.
* **The whole beam in 3D** is the stack of its slices. The studio keeps them and draws them as a cloud.

What we measured, all in `make test` on lavapipe. `cargo test -p ferron-fields --test fields -- --nocapture` prints it:

| Test | Result |
| --- | --- |
| **All** | |
| GPU against a plain version on the CPU, with every kind of matter in 2D and 3D | off by at most 9e-7 of the largest value |
| The same for beams | 2e-5 |
| **Atoms** | |
| Pump at which a laser starts | 2.0% lower than the rate equations say |
| Its steady light at 3 and 4.5 times that pump | off by 0.3% and 0.06% |
| Its first spikes | 3.8% and 4.7% higher, and at most 2.3% early |
| Weak light that goes through pumped atoms, over their whole line | off by at most 0.02 of the strength |
| Strong light in an absorber | what gets through is off by at most 0.012 |
| Glow of warm atoms in a closed box, in 2D and 3D | off by 2.7% and 0.4% |
| Energy of light and atoms together | the same within 1.3e-7 |
| **Matter that light changes** | |
| How much strong light slows itself down, straight, turning and late | off by 0.40%, 0.30% and 0.42% |
| Growth of light of a lower frequency (Raman) | off by 0.33% |
| A sheet of light that holds itself together, after 49 waves | 1.003 times as wide, amplitude off by 0.3%, and the phase that its own strength adds by 0.023 of 0.9 radians |
| The same sheet a tenth as strong | 1.66 times as wide |
| Twice the frequency, with layers that are flipped | 3.9% more than the formula, which leaves out the light that comes back |
| Three times the frequency | off by at most 2.9% |
| Two colours that make a third | off by 0.45% |
| Energy in a closed box with strong light | within 2.5e-3, and 1.0e-3 with half the step |
| **Matter that changes in time** | |
| Light that a jump sends back and on, and its energy | off by at most 0.02% |
| Its momentum | the same within 1e-5 |
| Growth in a crystal in time against Floquet's theory | off by 0.33% |
| Light that a moving grating sends back, with its new colour [620] | off by 0.48% |
| **Matter with a direction** | |
| Speed of light in a crystal, for three directions of its axes | off by at most 1.2% with 16 cells for each wave, and 0.29% with 32 |
| How far a crystal leads a beam aside | 4.1% less |
| Energy with slanted poles | the same within 1.4e-7 |
| A slab with an index of −1, straight on | 98.7% and 100.7% goes through |
| The same at 30° and 46° | within 0.2% of all of it, crests off by 0.02 radians |
| A cloak around a metal rod, 24 and 36 cells for each wave | throws 2.7 and 3.9 times less light aside than bare metal, and could reach 6 times |
| **Forces** | |
| Push on glass rods, for both polarisations [643] | off by −2.3% to +3.0% |
| Push on a ball in 3D [644] | 5.4% too low, with stairs on its surface |
| Pull of a beam on a small rod (Rayleigh) | 2.8% too low |
| Push of a narrow beam on a rod, in three places | off by at most 0.4% of all light |
| An empty box | at most 2% of what falls on it |
| **Beams** | |
| Width of a beam at 0.1%, 50% and 90% of the critical power [631] | off by at most 0.01% |
| The critical power [632] | 0.97 of it spreads, and 1.04 collapses |
| Sound in the fluid, for four lengths [625] | off by at most 0.06% |
| Dark lines at 0, 0.5 and 0.8 of the speed of sound [626] | keep their shape within 2.2e-4 |
| How fast dark lines bend [627] | off by 0.35% and 0.01% |
| Drag on a small dent [629] | 0.2% and 0.9% at 0.5 and 0.8 of the speed of sound, where it should be 0, and off by at most 1.7% above |
| Two vortices side by side | off by 0.04 healing lengths after 5.2 |
| Sound at the edge of a waterfall [630] | 2e-6 of it gets out |
| Half the step | a quarter of the error (order 1.95) |
| Power, energy and momentum | the same within 2.2e-5, 6.0e-5 and 2.1e-5 of what they should be |

The studio's scenes show their numbers next to formulas. After `ferron fields view --scene <scene> --ahead <seconds>` on an RTX 4080, with the default settings:

| Scene | Ahead | What | Measured | Formula |
| --- | --- | --- | --- | --- |
| `laser-2d` | 30 | Light that comes out | 0.117 | 0.140 |
| | | First spike after | 5355 fs | 4808 fs |
| `pulses-2d` | 8 | From tick to tick | 172 fs | 173 fs |
| `microdisc-2d` | 8 | Waves around the disc | 26 | 26 |
| `doubler-2d` | 18 | Red light that turned blue | 66.8% | 71.4% |
| `mixing-2d` | 20 | Where red and blue go | −45.0°, 24.0° | −46.5°, 24.4° |
| `soliton-2d` | 9 | Width of the pulse that holds itself | 3.60 µm | 3.39 µm |
| | | Width of the one that doesn't | 6.04 µm | 6.02 µm |
| `timemirror-2d` | 3 | Light that comes back | 95.1% | 97.0% |
| | | Energy, compared with before | 2.47 | 2.47 |
| `timeslits-2d` | 14 | Between two stripes in the colours | 45.6 THz | 46.4 THz |
| `timecrystal-2d` | 10 | Growth in each µm that light goes | 12.4% | at most 13.9% |
| `grating-2d` | 14 | Where blue and red go | 25.1°, −36.9° | 25.2°, −37.3° |
| `stir-2d`, *Faster and faster* | 0, then 500 frames | First vortex at this part of the speed of sound | 0.38 | 0.37 |
| `leapfrog-2d` | 5 | Vortices pass each other after | 13.7 cm | 12.7 cm |
| `snake-2d` | 11 | Growth of bends | 0.091 /mm | 0.094 /mm |
| `horizon-2d` | 8 | Flow and sound behind the edge | 1.66, 0.57 | 1.67, 0.60 |
| `braid-3d` | 3 | Turns of three vortices | 2.11 | 2.14 |
| `cloak-2d` | 14 | How wide the hidden rod looks to radar | 1.4 cm | 0.9 cm |
| | | Without the cloak | 9.9 cm | 9.3 cm |
| `backwards-2d` | 6 | Picture behind the slab | 2.0 cm | 2.0 cm |
| `split-3d` | 26 | Angle between the beams | 14.5° | 16.4° |
| `tweezers-2d` | 3 | Push up on the bead | −0.18 pN | −0.16 pN |

The formulas are those of Kogelnik [620] for the moving grating, Love [633] for the vortices that leapfrog, Pendry, Schurig and Smith [634] for the rod that looks smaller, Veselago [637] and Pendry [638] for the flat lens, and sums of flat waves around a rod after Mie [643] and Debye [644] for the bead, which is held as Ashkin et al. [641] first did it. The crystal is calomel, which splits light more than almost anything else [645]. Vortices should come off a large disc at 0.3697 of the speed of sound [621, 628] if its edge is sharp and it is much larger than a vortex.

Where the numbers are further off, we know why. The formula for the laser has light that is the same everywhere across the beam. The one for the vortices takes them as points, while theirs is a hole a few healing lengths wide. The pulse is only a few waves long, and the formula is for long ones. The cloak and the crystal get closer with more cells: the cloak shows 1.2 cm with 1440 cells instead of 960, and the crystal gave 13.1° and 14.5° with 224 and 320 cells.

What isn't as in nature in the scenes:

* The atoms of the lasers stay in their upper level for at most 3 picoseconds. In real ones it is nanoseconds to milliseconds, and a laser takes as much longer to start. What decides how it behaves is the pump against the threshold, and the time in that level against the time that light stays between the mirrors.
* The mirror in time lets the index of everything fall from 2 to 1 at once. In the first experiment with light [617] it changed by about 1 in 8 femtoseconds, in a layer that was 3 µm thick.
* In the scenes with solitons and mixing, light changes the index by 0.0015 and 0.011. Quartz glass [615] needs 6 and 40 times 10¹⁶ watts on each square metre for that. Only very short pulses are that strong, and the beams for mixing shine all the time.
* The lanes of the soliton make short waves faster than long ones as a narrow pipe does, and much more than a glass fibre. In a fibre the same takes metres.
* In the fluids of light, light changes the index by 6 parts in 100,000, and the way ahead goes up to 90 cm. The labs in the review [622] have 1 part in 100,000 in hot rubidium gas, and cells of 1 to 20 cm.
* A real bead needs milliseconds to move, in which light swings a hundred billion times. Here the bead has its own clock. When the beam is dragged, both move at up to 2% of the speed of light, and the push is off by about that part of what all of the light could push.
* The cloak and the slab work for one frequency. The first cloak [636] did that for microwaves of 8.5 GHz, which is what the scene has.

What it can't do:

* Keep slanted matter out of open edges. Some waves in it carry their energy against the way of their crests, and those grow in absorbing layers [642]. The crystal in the studio ends before the edges.
* Use `Stencil::Simple` where the permeability changes its sign. A wide stencil reaches across the surface, and 1.6 times as much light came out of the slab as went in.
* Electric matter with a direction has no such care for surfaces as the magnetic one. That costs accuracy when the electric field crosses them, as for [usual matter](#fields-ferron-fields).
* Atoms swing along each axis by themselves, with a share of the atoms each. Matter doesn't tear apart in strong light, doesn't get warm, and light has no quanta: the glow is noise with the right strength.
* A beam in `Paraxial` has one colour and one polarisation, and none of it turns around. Light that leans by an angle is off by an eighth of its fourth power, in turns for each wave of way: after 1000 waves at 5°, by 0.007 turns.
* Forces are measured, but `ferron-bodies` doesn't get them. *Candidate* for `ferron-coupling`.
* Free electrons that move as particles, for a laser pulse that drives a wake in plasma. *Candidate*, and rather a crate of its own.

### Light, relativity and space

`ferron-photons` follows light forward in a plane, `ferron-space` puts the solar system in that plane, and `ferron-blackhole` traces a rotating black hole backwards in 3D. They keep their methods and tests. Light in 3D, the solar system in 3D, and black holes with gas and in pairs are new code next to them.

At its real scale the flat solar system moves by `ferron-gravity`, with relativity. The bodies start on the ellipses that NASA lists for them, and the Moon where a theory of its motion [34] puts it, because the Sun pulls it too far off any ellipse. Its month then takes 27.3 days, and its distance changes between 356,500 and 406,500 km, as it does in the sky. The exaggerated Orrery stays on fixed ellipses, since gravity makes no sense at its sizes. The companion star and the black hole that a user can add bend light, but don't pull on the planets.

### Light in 3D (`ferron-photons`)

`volume::Tracer` follows light through a scene and gathers it on the film of a camera, pass by pass. The longer it runs, the closer the film comes to the right picture. Lamps, a sun and a sky send the light. It meets glass, water and gems, mirrors, polished and dull metals, matte surfaces, haze, drops of water, smoke and glowing gas on a grid, and surfaces on a grid, and a mass can bend the space in between.

**The plain method** is path tracing: follow light backwards from the eye, and aim at a lamp from each place where it stops. It is right on average, whatever the scene, so it is the reference for the other one. It is bad at what this crate is about, bright patterns behind glass, because nobody can aim at a lamp through a lens.

**The method** is vertex connection and merging [131]. One half of the paths start at the lamps, the other half at the eye. They are joined in three ways: a path from a lamp aims at the eye wherever it stops, two places are joined by a line, and two paths are joined where both stop at about the same place. Each way counts by how likely it was to find that path, so none of them has to be good at everything. We chose it for these reasons:

* The second way to join finds a bright pattern on a table, and the third finds the same pattern seen through glass or in a mirror, which no way of aiming can.
* It becomes exact. The distance at which two paths count as meeting shrinks from pass to pass by the rule of Knaus and Zwicker [132], so that both the blur and the noise go away.
* It needs no history from picture to picture, no triangles and no ray tracing hardware, and runs on lavapipe.

What else we considered, all *candidates*:

* **ReSTIR** keeps good paths from neighbouring pixels and earlier pictures. ReSTIR BDPT [133] does that for paths from both ends with a memory for caustics, Guided ReSTIR FG+ [134] for photons, and ReSTIR PT Enhanced [135] makes it faster and more robust. They make better pictures while things move, but need a history from picture to picture, and their published times are with ray tracing hardware. They could go on top of our paths.
* **Manifold methods** solve for the points on glass that join two places: specular manifold sampling [136], its version with ReSTIR [137], specular polynomials [138], and manifold path guiding [139]. They make sharp caustics from small lamps with very few samples. The cost grows with each surface in between, and a diamond has dozens.
* **Photon beams** join whole pieces of paths in haze instead of points [140]. We use points in haze too, and it is where our pictures take longest to settle.

What we do differently from the papers:

* **Colours.** All paths of a pass carry the same four wavelengths [141], and passes go through the spectrum evenly. Where glass spreads colours, a path goes on with one of the four. We don't leave that to chance: neighbouring pixels and passes take turns. That cut the noise at the glass balls by 23% and in the pool by 13% at the same number of passes.
* **Fewer specks.** When a path from the eye comes to a bright spot by chance, it meets thousands of paths there at once, which the usual weights take for as many independent finds. Grittmann et al. [142] compute how much less they should count. We multiply their weight by one small number wherever the path from the eye has turned before. That is allowed, because the weights of all ways still add up to one.
* **Shapes** are formulas, not triangles: balls, blocks and gems cut by planes, outlines turned around an axis, sheets, discs, a ball of tiles, and water with waves. A ray jumps along the waves by their slope and curvature.
* **Surfaces on a grid.** `Shape::Level` is a surface that a caller describes with numbers on the nodes of a grid, such as those of [`ferron-grid`](#surfaces-from-particles-ferron-grid). Rays skip blocks of 8 cells along each side that the surface doesn't touch [186]. In a cell, the numbers along a ray follow a cubic curve, whose first zero is found exactly but for rounding [187]. Surfaces that go right through nodes aren't lost. The colours can be on the same grid, for something matte (`Matter::Painted`) or for something clear that colours the light on its way (`Matter::Stained`).
* **Normals on a grid** come from differences over two cells [188]. They are smoother than the surface itself, which has a bend at each side of a cell. Rarely, light that turns by such a normal goes to the wrong side of the surface and never gets away from there. Other renderers bend the normal by as much as it takes [189]. Ours takes the normal of the surface itself in that place. Bumpy drops of water lost up to 1% of the light before.
* **Only what a scene needs.** Shaders are compiled for what a scene has on grids: nothing, surfaces, or stained matter as well. A graphics card takes longer with code that it never runs: colours inside of glass made light in a pool without any take 1.5 times as long, before short loops were [written out](#speed).
* **Glowing gas.** Paths aim at flames, too, by how bright each part of them is. The method and its limits are in [Coupling](#coupling-ferron-coupling).
* **For denoisers.** `volume::Guides` draws what a denoiser or an upscaler wants to know besides the light of a single pass: the colours, normal, roughness and depth of the first surface that isn't smooth, seen through glass and in mirrors, and how it moved on the picture since the frame before. It is a pass of its own, so it costs nothing until a program calls it. `volume::LiveFilm` makes the light that goes with them, for [ray reconstruction](#ray-reconstruction-ferron-denoise).
* **Light in slow motion.** `volume::SlowFilm` cuts time into slices, and each path puts its light into the slice of the moment when it arrives, as in transient rendering [192]. One film then shows a flash at every moment, forwards, backwards or as a flash of another length, without following any light again. Light in glass moves by its group index, `n - λ dn/dλ`, near a mass by the delay of Shapiro [193], and from the sky and the Sun as flat waves. There are two ways to count time. By when light reaches the eye, near things light up first, as for a real camera. By when it was at the place that is seen, a flash looks as it does in space. That is the "time unwarping" of the first films of light on its way [194], whose bottle is one of our scenes. `LiveFilm::of_moments` makes noisy pictures of a single moment for ray reconstruction while the camera moves.
* **A flash and a denoiser.** One that keeps its last picture smears a flash along its way. So the studio only does that while the camera moves. At rest it takes the moment from the film, and ferron's network cleans it without knowing any other picture. More and more of the film itself is mixed in, and after 4,096 passes it is alone.
* **Short pieces.** The first version blocked the graphics card for seconds and made its driver stop the program. A path could bounce back and forth forever at the joint of two pieces of the wine glass. Now every loop in a shader has a hard limit, and `volume::Pacer` cuts a pass into pieces, measures them, and keeps each one near a set time. A pass gives the same bytes however it is cut.

The physics:

* **Glass** has its measured index for each wavelength, from published formulas [143], and reflects by Fresnel's equations. Metals have their measured complex index. Polished surfaces are exactly smooth. Rough ones follow the GGX model, sampled as in [144], and give back the light that bounces between their bumps [145], so that a white one loses nothing.
* **Haze** scatters light by the formula of Henyey and Greenstein. Places in it are chosen by how close they are to the lamp [146]. A cloud of drops scatters by geometric optics through a ball of water, which gives both rainbows and the dark band between them.
* **Gas on a grid** (`Matter::Gas`) is a block whose cells the caller owns: a buffer with one `vec4<f32>` for each cell, with the smoke in `x` and the heat in `y`, as a multiple of 293 K above that of the air. `ferron-photons` knows nothing of the crate that fills it. Smoke absorbs, scatters and glows by Planck's law. Rays go from cell to cell exactly, without steps, so it needs no estimate that could be biased, and it works with paths from both ends.
* **A mass** bends light as in the metric of Schwarzschild, written as a medium whose index rises towards the mass, with steps that adapt. Nothing is straight then, so only the plain method without aiming is used, and lamps have to be large.
* **Colours of surfaces** become spectra by the method of Jakob and Hanika [147]. Colours on a grid are mixed between nodes, and that method doesn't mix, so theirs are sums of three spectra [190].

Results. `make test` checks all of them on lavapipe:

| Test | Result |
| --- | --- |
| White things that absorb nothing under an even sky, for each kind of surface and haze | as bright as the sky within 0.17% |
| A closed box that glows, with glass, haze, a mirror, and matte and rough white balls in it | 0.03% ± 0.03% too bright over 14 runs |
| A matte table under a lamp | as Lambert's law says, within 0.05% under a lamp and 0.21% under a sun |
| Where a beam lands behind water, for three angles | 0.4054, 0.7780 and 1.0531 m, and by Snell's law 0.4024, 0.7777 and 1.0543 m |
| How much glass reflects at each angle | within 0.002 of Fresnel's equations, and from inside, nothing gets out beyond the critical angle |
| Where a rainbow is brightest, at 450 and 650 nm | 41.3° and 42.5° from the point opposite the sun, and by Descartes' formula 41.18° and 42.33° |
| Light left after haze and after coloured glass | 0.3004 and 0.2302, and by the law of Beer and Lambert 0.3012 and 0.2304 |
| Einstein's ring for three masses | 7.697, 15.434 and 31.142 mrad, and by the formula with its second term [148] 7.674, 15.420 and 31.123 |
| All ways to join paths against the plain one, in a room with everything in it | total light within 0.1%, and no part of the picture further off than chance explains |
| How the error falls with the number of passes | to the power -0.509 for the plain method and -0.491 for ours. Chance alone gives -0.5 |
| Motion and depth for denoisers, of things that move and turn under a moving camera, and in a flat mirror | within 0.00002 pixels and 0.000002 m of exact rays |
| Where 37,689 rays meet a rough surface on a grid, against a slow version in `f64` | all meet it, within 0.000003 m, with normals within 0.0008 |
| A ball on a grid against one from its formula, of glass, matte, and as a rough mirror | as bright within 0.4%, and no further apart in its parts than two films with other random numbers |
| Motion for denoisers of matter that flows on a grid, in 10,506 pixels | within 0.0013 pixels |
| Bumpy things on a grid that absorb nothing, under an even sky | clear drops give back 99.8% of the light, a large clear one 99.5% to 100.1%, and a painted one all of it |
| A surface that goes right through the nodes of its grid | the same light as beside them within 0.1% |
| Paint on a grid, for five colours | within 0.003 of what white light shows on such a colour |
| Stained glass on a grid | within 0.02 of tinted glass as deep as its colours are meant for, and within 0.03 at three times that |
| Light through gas on a grid, for three amounts | 0.86936, 0.49658 and 0.12246, and by the law of Beer and Lambert 0.86936, 0.49659 and 0.12246 |

| A flash in a room, over all its slices, against the picture that the lamp gives when it stays on | the same light within 0.004% |
| When a flash has gone over a lamp, a wall and back, by its way over the speed of light | within 9 mm of way at the place that is seen, and 16 mm at the eye, with slices of 10 mm |
| A flash through 2 m of air and 4 m of flint glass at 450 and 640 nm, or water at 550 nm | takes as long as 10.013, 9.409 and 7.419 m in a vacuum, and by the measured group index 10.006, 9.405 and 7.419 m |
| Light that passes a mass, by the formula of Shapiro | 24.5 mm late, and by the formula 24.0 mm |
| Sunlight on a floor | arrives as a flat wave, with a slope of -0.602 for -0.6 |

In the [benchmark](benchmarks.md#light-in-3d), ours beats the plain method at equal time where light goes through glass or from mirrors to walls, except in the diamond. There, and where a simple lamp shines on simple things, it loses a little. Joining by lines is the part that gains least: without it, the pictures are about as good.

What it can't do or gets wrong:

* Light is rays, unless a scene asks for [more](#light-as-a-wave-ferron-photons): glass reflects the mean of both kinds of polarisation, and films, grooves and crystals have to be named as such.
* Bright patterns are a little blurred in the first passes, by as much as the distance at which paths meet.
* A scene has at most 48 things, 32 of them clear, and 16 lamps. All rays try all things, which is fast for these numbers and slow for thousands. That is the place for a tree of boxes, or for ray tracing hardware.
* Space near a mass must be clear, without haze.
* Gas that glows can't flash, so the studio shows no fire in slow motion.
* Sapphire as a glass has no double refraction. As a [crystal](#light-as-a-wave-ferron-photons) it has. The stars in the background are made up.
* Stained glass is worked out in red, green and blue, not wavelength by wavelength, because nobody knows the spectrum of three numbers in a deep layer.

### Light as a wave (`ferron-photons`)

Paths of light in 3D are rays, but what each thing does to them can come from waves. `volume::optics` does that for polarised light, thin films, plastic under stress, crystals, grooves, small drops and ice, and at the camera for its opening and for the light of a laser. It works with all ways to join paths, with live pictures and with ray reconstruction.

**Why not trace waves.** Steinberg and Pharr [250] follow waves through a whole scene, which takes from 24 minutes to 13 hours for a picture by their own numbers. They also show what a sum over single paths can have without that: dispersion, any polarisation, Fresnel's equations, thin layers, even gratings, rough surfaces and drops, as long as the sensor adds up light over time and things are far apart next to a wave. That is what we do. Each thing gets the exact answer of Maxwell's equations for itself, and paths join the things. What it leaves out stands below.

**Polarisation.** Each path carries a Stokes vector for its four wavelengths. A path from the eye carries the polarisation of light that would leave the eye the same way backwards. All matter here does the same to light in both directions, so both kinds of paths go through the same functions, and where they meet, one product says how much of the light arrives. Others join polarised paths from both ends with a whole matrix for the paths from the eye [251, 252]. A vector is a quarter of the size, and says the same for a camera with one filter. The weights of the ways to join stay as they were. Fresnel's equations keep their phases, for glass and metals. There are polarising sheets, wave plates with the measured indices of their crystal, a filter for the camera that can be turned, and a sky with the polarisation of Rayleigh's law. Matte things and haze take the polarisation away. Rough metal keeps that of its little mirrors, and small drops change it by Mie's theory.

**Thin films.** A film has up to four layers, which can follow each other 64 times, on glass, metal or water, or between air and air. All reflections between all layers count, by the recursion of Airy and Rouard [253]. Belcour and Barla [254] and Kneiphof et al. [255] average that sum over wavelengths beforehand, because a renderer in red, green and blue gets wrong colours from it. Ours has wavelengths, so the exact sum is right as it is. A map can say how thick a film is at each place. A rough metal with a film is asked for its reflection hundreds of times for each path, so a small shader writes a table of it for each pass.

**A soap film that flows.** `optics::Bubble` moves the film of a bubble on its ball, and the studio lets you stir it with the mouse. The film is so thin that it moves as a sheet that keeps its area, in which thick places sink and thin ones rise [256, 257]. We solve that for the spin of the flow, with a Fourier transform around the ball and a direct solution from top to bottom. Water runs down inside the film, evaporates, and is lost at the drop at the bottom, where thin patches rise into the film [258]. No simple law is known for that last part, so the size and rate of the patches are set by hand. Huang et al. [259] also follow the soap in the film, which we leave out.

**Plastic under stress.** Stress splits light into two parts along its two main directions [260]. A ray through a plate goes through its stress in steps and turns the polarisation at each. The stress comes from a formula, for a disc that is pressed from two sides [261] and a bent beam, or from a map. The ruler has such a map: stress that stays when plastic cools unevenly, made by us so that all forces in it balance.

**Crystals.** In a crystal with one axis, light goes on as two waves, and one of them goes another way than its wave fronts. At each face we solve Maxwell's equations for the waves on both sides, which is two equations with two unknowns, and holds for total reflection too. The published formulas [262, 263] are longer and say the same. A path follows one of the waves, by chance and by its strength. The indices of calcite, quartz, magnesium fluoride and sapphire are measured ones [264-266]. A crystal can also swallow one of the waves more than the other, as tourmaline does.

**Grooves.** Where the light goes follows from the spacing of the tracks. How much goes into each order comes from Maxwell's equations for rectangular grooves in a perfect conductor, as a sum of the waves that fit into a groove [267, 268]. It is exact for grooves as narrow as a wave, where the usual formula for a phase grating is wrong. The aluminium's own reflection is a factor. Below a clear cover, light that the cover throws back meets the grooves again. The tracks of a CD are 1.6 micrometres apart, those of a DVD 0.74 [269].

**Small drops.** Mie's theory [270, 271] gives the light around one drop, by Wiscombe's rule for how many terms it needs [272]. Clouds have drops of many sizes, spread as Hansen and Travis have them [273]. A table over angle and wavelength is worked out on the processor when the drops change, and paths draw their direction from it. Large drops by rays, as before, are the check for it.

**Ice.** Crystals of ice are much larger than a wave, so rays make halos [274-276]. Where the light goes depends on how high the Sun is and how the crystals fall. A shader follows rays through many random crystals, and each pass adds more of them to the table, so its noise goes away together with that of the picture. Crystals tumble, fall flat as plates, lie as columns, or lie with two sides level too. The index of ice is measured [277].

**The opening of the camera.** Light spreads at a small opening. Straight blades make spikes, a round one makes rings. The simple way bends each path from the eye by a random angle, and nearly none of those hits the lamp. Ours lets a second shader look at the light of a whole pass: each pixel picks others by how bright they are and by how much of their light comes over, and weighs both ways together [278]. It adds only the difference to its own light, so an even sky stays exactly as it is. The pattern is the exact Fourier transform of the polygon [279].

**A laser's grains.** All light of a scene can be that of one laser. What is rough then shows grains, because light from places close together adds up as a wave [650]. Their size depends only on the wavelength and the opening. Others work out the statistics of that field from what light meets [651, 652]. For one camera and a rough scene the opening alone decides them, so we add up 128 waves from random places of the opening. The pattern is a factor with a mean of one. It goes on when a picture is shown, after the denoiser, which would take it for noise.

**Only what a scene needs.** Each effect is a shader file with an empty twin, and a scene gets only those that it uses. Scenes without any give the same bytes as before and [take the same time](benchmarks.md#light-in-3d).

Results. `make test` checks all of them on lavapipe:

| Test | Result |
| --- | --- |
| Two sheets at an angle, by Malus's law | within 0.00001 |
| Three sheets, each turned by 45 degrees | 0.12500, and by the law 0.125 |
| What glass reflects at Brewster's angle, across and within the plane | 0.07416 and 0, and by Fresnel's equations 0.07397 and 0 |
| A Fresnel rhomb, and plates of a half and a quarter wave | 0.9155 of the light turns round behind the rhomb, exactly 0.9170; plates within 0.00035 |
| A scene that needs no polarisation, with and without it | the same light |
| Colours of a film in air over its thickness (Newton's scale) at 0, 45 and 75 degrees | within 0.0040, 0.0046 and 0.0075 of the exact sum |
| The film in the shader against the sum in `f64`, and that against a second exact method | within 0.000031, and 4e-15 |
| A pane with and without a quarter wave of magnesium fluoride, light that goes through | 0.9739 and 0.9179, exactly 0.9740 and 0.9187 |
| A soap film that turns, one that swings, and one that thins | within 0.05%, 0.15% and 0.01% of their formulas |
| How bright a pressed disc is between polarisers, in three cases | 0.4539, 0.0250 and 0.3441, and by the formula 0.4550, 0.0250 and 0.3449 |
| Double pictures under calcite, how far apart | 0.05509, and by Snell's law for both waves 0.05510 |
| Crystals between polarisers, five slabs | within 0.0008 of the exact numbers |
| Light at the face of a crystal, over all directions | none lost or gained but for rounding (1e-13) |
| Energy in all orders of a grating | 1 within 1e-12 |
| Wide grooves against the usual formula for them | within 0.0015 |
| Mie's efficiencies, and light around a drop, against published tables [271, 272, 653] | the same in all printed digits, for sizes up to 10,000 |
| Bows inside the rainbow, against Airy's theory of them [654] | within 0.07 degrees |
| Large drops against rays | within 2% where most of the light goes, and 6% from 70 to 125 degrees |
| The halo's inner edge in blue and red, at 22 and at 46 degrees | 22.25 and 21.50, 47.00 and 45.25; by formula 22.37 and 21.63, 47.26 and 45.16 degrees |
| Distance of sundogs from the Sun at a height of 10, 25 and 40 degrees | 22.62, 26.38 and 36.38, by formula 22.48, 26.33 and 36.32 degrees |
| Height of the arcs that plates and columns make, for three heights of the Sun | within 0.2 degrees of their formulas |
| Light within the first three dark rings of a round opening | 0.8378, 0.9100 and 0.9377, by Airy [655] 0.838, 0.910 and 0.938 |
| A star in a picture against the exact pattern | 97.6% to 99.9% of its light in rings, and all of it in the picture within 0.12% |
| Contrast of a laser's grains, one pattern and two | 0.994 and 0.70, by theory 1 and 0.707 |
| Contrast when a pixel is larger than the grains | within 0.02 of the integral over the pattern |
| White furnace with polarisation: glass, films, crystals, clouds and ice that absorb nothing | as bright as the sky within 0.2% |
| All ways to join paths against the plain one, for each effect | total light within 0.55%, where chance explains 0.2% to 0.8% |

What it can't do or gets wrong:

* **Paths don't meet each other as waves.** So there are no double slits and no interferometers in a scene, no light that is split in one place and joined in another, no bending of light at edges and holes in the scene, no scratches that shine in colours, and no fields closer than a few waves. Steinberg and Pharr's method has most of these, and light at edges alone can also be had by drawing directions near them [656]. The opening of the camera and the grains of a laser only work because they come last, after all paths. In 2D and 3D, [`ferron-fields`](#fields-ferron-fields) solves the waves themselves for small things.
* **Metal inside of glass or water** counts its surroundings only in scenes with polarisation. Tables of rough metal with a film take air for what is around it.
* **Stress:** the coefficient is the same for all colours, and light goes straight through.
* **Crystals** can't touch each other or have things inside of them. The colours of tourmaline in the studio are made up. Quartz doesn't turn light along its axis.
* **Grooves** go on forever. Real discs have pits, which send a little light everywhere. The depth and width of the pits of a DVD are typical values.
* **Drops** scatter all colours equally much, only not in the same directions. Really, red is scattered 3% more than blue by drops of 4 micrometres, and 22% more by drops of 1. When the drops change, a picture waits up to some seconds for the table.
* **Ice** makes halos only for the light of a sun. It isn't polarised, and has no spot of light right at the Sun, because that is diffraction.
* **The opening** spreads only light that is in the picture. Stars are as sharp as a pixel and no sharper, and a little rough while the camera moves. There is no depth of field, no dust and no lashes. Paths from the lamps that aim at the eye aren't spread, so they are off when the spread is wider than a pixel.
* **A laser** is all the light or none. Its grains also lie on mirrors and the sky, where there would be none, and don't boil when the eye moves a little.
* **Denoisers** get the colours of films, but don't know the stripes between crossed polarisers or the second picture in a crystal. They keep these from the light alone, so fine stripes take longer to settle.

### Ray reconstruction (`ferron-denoise`)

A film needs seconds to lose its noise, and a picture of something that moves has milliseconds. `Denoiser` makes a clear picture from one path of light for each pixel. For that it also gets the colours, normals, depth and motion that `volume::Guides` draws, and it remembers its last picture. It can make the picture up to three times as large on each side. It knows nothing of where the light comes from, so other programs can use it with their own.

**The method** is a small neural network that predicts filters. For each pixel it says how much the pixels around it count, on five levels from fine to coarse, and how much the last picture counts, moved to where things are now. It never makes up light, it only spreads it. The network, with its weights, is the one that Intel trained for the real-time filter of Open Image Denoise 3 [176], which came out as an alpha on the day we chose it. Thomas et al. [177] describe one of that kind. We chose it for these reasons:

* It is open. Its code and weights are under the Apache License 2.0.
* It cleans, smooths edges and enlarges in one step, and it was made for one path for each pixel.
* Intel's own version of it only runs on Intel's cards so far. Our shaders do the same with `wgpu`, so it runs on all cards that ferron runs on, and on lavapipe.

What else we considered:

* **[FSR Ray Regeneration](https://gpuopen.com/manuals/fsr_sdk/)** by AMD needs DirectX 12 and a Radeon RX 9000. ferron runs on Linux with Vulkan.
* **SVGF** [178] is the best known filter without a network. We wrote it as well, to have something to beat, and it lives in the comparison. The network comes closer to the right picture in every scene ([benchmark](benchmarks.md#ray-reconstruction)). SVGF takes 2 ms at 1280x720 and the network 5.

**Speed.** The network counts in whole numbers of 8 bits, four of which the graphics card multiplies and adds at once. Our first version took 94 ms at 1920x1080, and this one takes 11. Most of that came from one thing: `wgpu` adds a counter to each loop in a shader, so that no loop can run forever, and with it the driver can't write out short loops as separate steps. `ferron-denoise` does that itself before it hands over its shaders. Making all 45 of them takes a driver 2.7 s one after the other, and 0.7 s on several threads.

**DLSS on RTX cards.** NVIDIA's DLSS Ray Reconstruction is the best known network of this kind, and `ferron_denoise::dlss` offers it with the same inputs as `Denoiser`. It is a choice, not the default of the crate, because it only runs on NVIDIA's cards and is a closed library whose license doesn't let us put it into this repository. So it is behind the feature `dlss`, and `make dlss-sdk` gets it from NVIDIA. Without the feature the same types are there, but never find DLSS, so that programs need no conditions of their own. The crate [`dlss_wgpu`](https://crates.io/crates/dlss_wgpu) talks to the library, so our own code stays without `unsafe`.

In our scenes it is 9 times as fast as our network, and about as close to the right picture ([benchmark](benchmarks.md#ray-reconstruction)). Water, sand and glass look sharper with it. What we found out on the way:

* **Colours.** It expects red, green and blue, and light here is X, Y and Z. With those taken as they are, fire turned yellow and water got coloured edges. Rec. 709 can't hold the purest colours, and in the scene with the disco ball the error went from 4.5 to 8.6. So light and the colours of surfaces go through the wider ACEScg.
* **Sizes.** It only takes a third, half, 0.58, two thirds or all of the pixels along each side, and to change that takes it up to 60 ms. So the studio only does that when a size has been too slow for 12 pictures or fast enough for 60. While things move it takes half, more if there is time to spare, and a third only if light would take too long, because then the error grows by up to a half.
* **A few bright pixels are a dot.** A ray that finds something far brighter than all others do is one pixel too bright. DLSS mostly ignores a single one. But fog blurs what is behind it, so up to five others get the light of that ray, too, and DLSS makes a dot out of them that is gone in the next picture. So before DLSS gets the light, no colour of a pixel may be more than 4 times as bright as DLSS last made it around there, unless 8 of the 24 pixels around it are about as bright. If one is, all three get darker by the same factor. Up to version 0.44.1 only that one did. So a white curtain that lacked blue by chance lost more blue than red in the next picture, and stayed yellow for a second. What the limit takes away isn't lost. Each tile of 16x16 pixels adds it up and gives it back over 8 pictures, most of it to what was bright and to where most of these pixels are, but only as much as is usual there. Otherwise a few pixels got all of a strong spark, and were a spot themselves, or a single blue ray put a blue spot on a yellow wall (`sparks_keep_their_colour`). A tile learns what is usual from picture to picture, and what a single one brings counts up to 16 times what was, as long as one hardly sees that. In a new place, what two pictures in a row bring is usual, too. So a single spark never is, but where light always comes by few pixels, it is there after a few pictures. Without that, a place that gets all of its light by 2% of the pixels stayed dark, with half a percent of it, and now has 94 to 97%. Over 32 pictures, it went astray while the eye moves, and a dark road was up to 30% too bright. The light knows which part of a pixel is a lamp that every look finds, directly, through glass or in a window pane, and says so in its alpha (`Frame::knows_noise`). That part has no limit. Without it, the image of a neon tube, which is only a pixel wide, lit up the wall around it: 3.6 times as bright as it should be in our test. Version 0.44.0 took all light through thick glass for noise, because such glass parts colours. So candles in cups of glass had no flames in fog, only a glow (`cargo test -p ferron-light --test live a_lamp_behind`). Where more than 3 to 6% of the pixels are like that in every picture, DLSS makes something clear out of them, and there is no such limit. Otherwise a window that rays seldom find was dark and had a glow around it (`make dlss-test`).
* **Few limits hold at once in a new place.** Up to version 0.44.2, the step above still let some sparks through in the street at night. An orange glow stood on the black wall of an alley for six pictures, and a yellow dot on the front of a shop. There were four reasons:
  * Pixels get their light from the four tiles around them, but how much of that is usual was only known at the pixel. So a tile without sparks gave away all that came over from a tile with one. Now each tile counts with what is usual in it.
  * Half of the limit took away half of the light. A spark that is a hundred times over the limit was still fifty times over it, and now is ten times over it.
  * Where sparks aren't rare, or a place has just come into view, there was no limit at all. So many weak sparks let the one through that is a hundred times brighter. Now one may be up to 8 times as bright as sparks are there on average, and in a new place, as the others in its tile are. That doesn't hold if at least six of the 25 tiles around have something about as bright. On a wet road before a neon sign, one pixel in 800 may have half of the light. Each looks like the stray ray in the alley, but on the road every third tile has one. Version 0.44.3 only looked at the tile itself. After a start, the red shine of a neon sign on the road had a fifth of its light, and all of it only after some seconds (`light_of_few_strong_rays_is_there_after_a_cut`).
  * A place that comes into view begins with the guess that many of its pixels are sparks, so it has no limit at first. Shares count sparks, so they shrank while that guess faded, and the light that a tile had kept shrank with them: a fifth was missing for half a second. What fades with the guess is known, and no longer changes that light.

  The light that a tile takes is one share of all colours of a ray. Glass sends each colour another way, so a ray through it has only one, and in ACEScg the purest colours have less than nothing of others: a blue ray is about 8, -12 and 124. Version 0.44.3 took the difference between what the ray had and what was left of it for each colour. Where the tile took less than that, minus 12 became plus 8 of green light that never was. Around neon signs behind the thick glass of a bus stop, there were bright green spots. In our test, the green light grew to 40,000 times white (`a_blue_ray_makes_no_green_light`).

  A new place also gets nothing back in its first picture, or the edge of the picture glows while one turns. It is easy to get this wrong without noticing. One version left no glows in the street, but what light from 2% of the pixels lit up was nearly black two pictures after a cut and then up to three times too bright (`rare_light_is_there_right_after_a_cut`, `a_spark_on_a_dark_wall_leaves_no_glow`).
* **Rare light goes on and off while nothing moves.** Some light is found by one ray in tens of thousands, such as the image of a lamp in a window pane that one sees through another one, or the light of a small lamp that comes by way of a polished floor. A tile that gives its light back over 8 pictures shows a glow there for 8 pictures, and then nothing until the next ray. Up to version 0.45.0, that was most of what still flickered for an eye that stands still, and the picture had too little of this light on average. So where nothing moves, a tile now remembers more from picture to picture, up to 64 of them:
  * All of its light is usual once it remembers 3 to 10 sparks, because then it knows how much light they bring. Otherwise it gave away only what is usual in a single picture, which is nothing for most of them.
  * It takes more of each spark, up to 8 times as much as it remembers more pictures, or a tenth of the light that it has already. That can't flash, because each spark is spread over as many pictures.
  * A lamp that goes out mustn't fade for a second. So each tile adds up how much light is missing or too much, in the spirit of Page's test for a process that changes [659]. If 4.5 sparks are missing or 10 too many came, it forgets what was before. With lower limits it forgot things by chance, and the street flickered more than without all of this.

  In our test, the image of a lamp went from 0.06 to 1.78 of its light and back. Now it stays between 0.5 and 1.6, and is gone 48 pictures after the lamp went out (`a_rare_image_of_a_lamp_stays_until_it_goes_out`). When the eye moves, all this is as it was, because light that is kept for long would be left behind. So a few dim images come up within a second after one stops.
* **It follows noise** while the eye moves, and patches of even walls flicker. A mask tells it for each pixel how fast to follow. If it is slow everywhere, what moves gets a tail, and so does a lamp that one walks past. So a place that comes into view, or that something has just moved away from, begins as DLSS likes it, and gets slower over the next 16 pictures. The sky stays as it is, because nothing tells how its clouds move. This makes a picture 1 to 2% darker, because DLSS then trusts rare light a bit less.
* **Fire** is better with our own network. A flame has no surface, so nothing tells DLSS how it moves or where it ends, and its edge stays grainy.
* **Small drops** that fly fast get lost with both, as in the fountain. Both only know how the first thing moves that isn't clear, which is the one behind the drops.

**What the light has to be like.** The network was trained on pictures in red, green and blue, whose noise is different in each pixel. The pictures of `volume::Tracer` aren't like that, so `volume::LiveFilm` makes others:

* **Colours that are right in each picture.** All paths of a pass share four wavelengths, and a single pass is off by about 15%, in another direction each time. The network takes that for light that changes. In a live picture, X, Y and Z are first scaled so that white comes out white. Then each thing gives back a little more or less at the four wavelengths, by as little as possible, so that its colour in white light is exact. In light from lamps of 2,100 to 12,000 K that leaves an error of 0.1% to 0.3% on average, and about 2% after a second bounce, where colours multiply. A laser moves one of the four wavelengths to its own.
* **Colours spread only at flat glass.** A path that glass spreads goes on with one wavelength, and then meets only the paths from lamps that have the same one, a quarter of them. In prisms and gems, that is the point. In water, balls and lenses it cost the pattern on the floor of a pool, so there all colours bend like yellow-green light, at 555 nm. The film still has the colours.
* **Spots as large as a pixel.** Where a path from the eye and paths from the lamps meet within a radius, one path from a lamp lights a whole disc of pixels. Noise in such discs looks like a thing to the network, and it kept them. In a live picture, paths meet in a spot as large as a pixel, somewhere else within the radius for each pixel. On average that is the same light, but it brought the error at the glass balls from 4.6 to 2.6 of 255, and light through the diamond took a third less time.

* **Flames that don't flicker.** The four wavelengths of a picture also have to give flames their colour. We used to fit them for one temperature, and all others went back and forth between red and yellow, with a brightness that was off by up to 31% at 1,100 K. Now they are fitted for 1,400 and 2,400 K at once, and from 1,100 to 2,400 K it is off by at most 6%.
* **Smoke has a colour, too.** What is behind smoke is nothing to go by where the smoke hides it: the horizon and the edge of a ball showed through thick smoke as thin lines. So smoke counts as a matte surface as much as it covers what is behind it, and where it stops more than half of the light, the place is in it. That also made moving smoke flicker a fifth less. For even haze and clouds of drops it is the other way around: the picture of the rainbow was 2.2 off instead of 1.9, so they don't count. We tried to tell the network how the smoke moves as well. Its pictures looked a little sharper, but were no closer to the right ones and flickered as much, so we left it out.

**In the studio**, light takes about 8 ms of a frame and the network 12, on any card: both sizes follow from how long the last pictures took. While things move, light is followed for a part of the pixels, and the network makes up for the rest. At rest, after 16 pictures at full size nothing more is gained. From then on, the film goes on under the clear picture and slowly takes over, at half after 512 passes, because it is the one that ends up exactly right. The network gets ready on a thread of its own while the film shows something. With DLSS, 64 pictures at rest count, after which half of the size is nearly as good as all of it.

Tabs with a simulation share one helper for this, `studio/follow.rs`. A tab hands it a scene, the buffers that light goes through, where the camera is, and whether something has moved. There, light gets 3.5 ms and the network 5.5 while things move, so that about half of a frame is left for the simulation at 60 pictures per second. Smoke and flames are soft, so the smaller pictures hardly show.

Liquids and materials in 3D share a second one, `studio/lit.rs`, which turns their particles into [surfaces](#surfaces-from-particles-ferron-grid) and puts them on a floor in the Sun. Clear matter has the Sun behind it, so that it shines, and all other matter has it in front. The surfaces take about 1 ms of a frame, with two nodes for each distance between particles. Particles know how fast they move, so the network gets exact motion for all matter. At 1920x1080 on an RTX 4080 most of these scenes take 20 to 30 ms for a picture, about half of it for the simulation ([benchmarks](benchmarks.md#ray-reconstruction)). Each of them can still be drawn the quick way, which is also the only way to see single particles and colours for the speed. Pictures in 2D are diagrams that show what is inside, so they don't have any light to follow.

Results. `make test` checks all but the last two on lavapipe:

| Test | Result |
| --- | --- |
| Four pictures of a moving ball against Intel's own model in PyTorch | 0.6% off on average and 6% to 9% at most. When its input changes by a millionth, that model is off from itself by 0.5% and 6% to 10%, because its whole numbers round the other way |
| A wall with light in one pixel of ten | off by 7% in the first picture and 3% after twelve, and the same when the size of the input changes |
| The mean of 60 live pictures against the film, in four scenes | blocks of 16 x 16 pixels are 0.2% darker to 0.9% brighter at the median |
| Two pictures in one submission, and a device with only the published limits | the same bytes |
| How close pictures of moving things are to the right ones | see the [benchmark](benchmarks.md#ray-reconstruction) |
| A wall with light in one pixel of ten, with DLSS on an RTX 4080 (`make dlss-test`) | off by 2% to 3% in the first picture and 1% to 2% after 24, for all five sizes |

What it can't do or gets wrong:

* What is finer than the noise is lost: the thin lines on the floor of a pool become soft, and small bright spots of a gem appear and fade. They come back at rest.
* Curved mirrors, lenses and waves don't tell it how the picture in them moves, only roughly. There it relies on what the last picture and this one have in common.
* A mass bends light so much that this gets worse than the noise, and the noise there is small. The studio shows those scenes without it.
* Inside gems, colours are blotchier than they should be while things move.
* Deep red looks orange while things move. Four wavelengths can't show it. A red of 0.78, 0.03 and 0.02 comes out with 0.03 less red and 0.02 more green. Red jelly is therefore paler than it could be. At rest, the film has the right colour.
* Light in fog keeps its discs, because looking elsewhere in fog doubled the time and gained nothing.

### The solar system in 3D (`ferron-space`)

`volume::Almanac` knows where the Sun, the planets, the Moon, Io and Europa are at any time from 1900 to 2100. `volume::eclipses` finds eclipses and what one sees of them, and `volume::Picture` takes pictures. All places are in km as `f64`, seen from the middle of all masses. The picture gets them relative to the camera, so nothing shakes, from the whole system down to a metre above the ground.

**Where things are.**

* `ferron-gravity` moves the Sun and the planets with relativity. They start from the closest of the places that NASA has for them every four years [31], so a date is never more than two years away.
* The Moon, Io and Europa need more than gravity between points: the Earth and Jupiter are flat at their poles, and there are tides. They come from sums of waves with the angles of lunar theory [149]. We fitted the sizes of the waves to NASA's places.
* The bodies turn by the numbers of the International Astronomical Union [150]. The Earth also has its precession, the largest terms of its nutation, and the measured difference between Universal Time and the time of the planets.
* Light takes its time: everything is seen where it was when the light left, and a shadow falls where the Moon was 1.3 seconds before.

**Pictures.** Bodies are balls that are flat at the poles, met exactly by one ray for each pixel and sample. There are no paths: the light of the Sun, of one neighbour that lights up the night side, and of the sky are sums that can be computed.

* **The Sun is a disc**, darker towards its edge as measured [151], and cut into 16 rings, each of which a body can cover in part. That gives phases, umbra and penumbra, the ring of an annular eclipse, and shadows of moons on their planets.
* **Rings.** How much light gets through Saturn's rings was measured by Cassini when a star went behind them. The same numbers give their shadow, the light that they scatter back and let through, and the planet's shadow on them. Light scatters once, with a phase function from Voyager [152].
* **The Earth's air** scatters light as in the models of Bruneton and Hillaire [153, 154]. The shadow of the Moon is taken at each step through the air, so an eclipse darkens the sky too. The sea glints by the slopes that Cox and Munk measured [155].
* **The red Moon** gets the light that the Earth's air bends into the shadow. The table follows Link's theory [156], with ozone as measured [157]. Seen from the Moon, the same light is a red ring around the Earth.
* **The ground of the Moon and Mercury** isn't matte: it follows a law made for such ground [158], scaled so that the whole ball is as bright at each phase as measured [159].
* **Small things.** Stars and bodies smaller than a pixel are drawn as dots with the right amount of light. The 3,249 brightest stars come from the Bright Star Catalogue.

Results, printed by `cargo test -p ferron-space volume -- --nocapture`:

| Test | Result |
| --- | --- |
| Places of the Sun, the Earth and the planets against NASA, 1901 to 2099 | within 1 km, and within 190 km for Jupiter, because two of its large moons are missing |
| The Moon against NASA | 1.7 km off on average (root mean square), 3.2 km at most |
| Io and Europa against NASA | 26 and 276 km off on average, 63 and 503 km at most |
| 22 eclipses of the Sun from 2021 to 2030 against NASA's predictions [160] | time of the greatest eclipse within 5.5 s, magnitude within 0.0013, and how long it lasts within 8 s |
| 22 eclipses of the Moon in the same years | within 7.3 s, 0.0008 and 40 s |
| The middle of the shadow on the ground, all along the paths of 1999, 2017, 2024 and 2026 | 4.0 km off on average and 6.4 km at most with the Sun higher than 40°, and up to 12 km near sunrise and sunset, where the shadow is long |
| The greatest eclipse of 12 August 2026 | 17:45:54 at 65.217° N 25.252° W. NASA says 17:45:53.8 at 65.225° N 25.228° W |
| The shadow of 11 August 1999 at 11:03 in Romania | 45.102° N 24.267° E. NASA says 45.090° N 24.257° E |
| The darkest spot in a picture, for 1999, 2024 and 2026 | within 2.7 km of the axis of the shadow |
| Size of the Sun's disc in a picture, from the Earth and from Neptune | 975.501″ and 32.097″, and exactly 975.515″ and 32.098″ |
| Lit part of a picture of Venus and the Moon, and their light | within 0.0035, and within 0.3% of the formula |
| Brightness of planets and the Moon in the sky against NASA | within 0.4 magnitudes, and 0.6 for Saturn when its rings are open, because this number leaves them out. The picture has them |
| How much larger than without air the Earth's shadow looks | 91 km. Craters show 87 km [161] |

NASA's durations use a slightly smaller Moon, so that valleys on its edge count. With its radii, the eclipse of 2026 lasts 138.1 s here and 138.2 s there. With the mean radius it lasts 141.3 s.

What it can't do or gets wrong:

* **Made up or guessed:** the streams of the Sun's corona (its brightness is as measured), clouds in the way of the light that makes the Moon red (9 of 10 rays stop below 4 km), over how many kilometres the light of the sky evens out in an eclipse (60), and how bright the bodies in Saturn's rings are.
* The observer stands still, so there is no aberration: the stars are up to 20″ from where one sees them.
* The Moon is a smooth ball, without mountains, so there are no Baily's beads. From the ground, the air doesn't lift the Sun near the horizon.
* The pictures of the planets are 2,048 pixels around, 20 km for each pixel on the Earth, so the ground looks blurred from close up. The weather never changes.
* Ganymede, Callisto, Titan and all other moons are missing.

### Black holes (`ferron-blackhole`)

All pictures are made backwards: a ray leaves the eye, and gathers light until it gets to the stars or the hole. The first renderer, `gpu_tracer`, stays as it was, with a flat smooth disk by Page and Thorne [243]. Next to it are three new ones. `gas_tracer` draws glowing gas in radio waves with their polarisation, `visible_tracer` what an eye would see from anywhere, and `pair_tracer` two holes that become one. Every part also exists in `f64` on the processor (`rays`, `reference`, `pair`), written for clarity, and the tests compare both. Lengths and times are in units of the mass `M`. For Sgr A* [233], one is 6.3 million km or 21 seconds.

**Paths of light.** In Mino time, the radius and the direction of a ray move on their own [227]. With `1/r` and a point on a ball in place of the angles, both follow from short polynomials that are finite everywhere: at the horizon, on the axis and at infinity. So a Runge-Kutta-Nyström method takes few steps, `f32` is enough, and the direction where a ray ends is exact. Coordinates are those of Kerr and Schild that fall in with light, so an eye can also be inside. The old renderer keeps its own method and checks this one.

**Gas with depth.** Light is gathered as `I/ν³`, which gravity and motion don't change, with the frequency that the moving gas sees. That gives beaming and redshift without further formulas.

* **Radio waves** come from hot electrons in a magnetic field, by the fits of Dexter [223] and of Marszewski et al. [224] for how they shine, absorb and turn polarisation. We compared the fits with the integrals behind them.
* **Visible light** is that of a black body at the temperature that Page and Thorne give, moved, shifted and absorbed as it has to be.
* **Gas by formula** is a hot thick flow [225], a thin disk with a soft surface, the wall of a jet, and up to four blobs that circle and get torn. These are shapes, not solutions for a gas. How they move is right: on orbits, in free fall, or between the two.
* **Gas in cells** is for a simulation. `cells` describes a buffer that another crate owns and fills, with density, heat, speed and magnetic field, on a grid that is even in the logarithm of the radius and starts inside of the horizon. It can hold up to 64 snapshots with a time each. The renderer mixes the two around the time at which light passes. [`ferron-plasma`](#magnetised-gas-ferron-plasma) writes it, and neither crate has to know the other.

**Polarised light.** Four numbers (Stokes I, Q, U and V) go along the ray. The constant of Walker and Penrose turns their axes, so nothing has to be carried step by step. Each step through the gas is split: half of the turning, then glow and absorption, then the other half [191]. Both parts are exact for even gas, as in KPolaris [220]. So long steps through gas that turns the polarisation many times lose accuracy, but never blow up. The studio draws the polarisation as streaks, blurs the picture to the 20 millionths of a second of arc of the Event Horizon Telescope, and shows its numbers next to the measured ones.

**Thin rings.** Light that goes around the hole once more makes a further image, 10 to 23 times thinner than the last. One ray for each pixel hits or misses it by chance, which is what broke the ring of the old renderer. Now pixels that differ from those beside them are followed again with 16 rays, and those at the edge of the shadow with 64, spread so that no two share a row or a column [244]. The old renderer does the same.

**Time.** The gas is that of the moment when light passes it, not of one moment for the whole picture. A switch shows the difference. A flare is a hot spot in orbit, with its light curve and its loop of polarisation next to what GRAVITY and ALMA saw at Sgr A* [232, 234, 235].

**Two holes.** Space around them is the metric of Combi and Ressler [236]: flat space, plus what each hole adds to it by itself in coordinates of Kerr and Schild, boosted to its speed. Rays go through it while it changes. The inverse of such a sum is short, so a step costs little.

* The holes follow Kidder's equations of motion [237]: two orders of corrections to Newton, both spins, and the loss of energy to waves. Combi and Ressler go two orders further. That matters for when holes merge, and not for how it looks.
* At a distance of 3 `M` the formulas end. The hole that is left gets its mass and spin from fits to simulations [239]. The two turn into it within 4 `M` before and after the contact.
* The wave is that of the changing quadrupole, joined to the ringing of the hole that is left [240].
* Each hole can have a flat disk that ends at three quarters of the room that the other one leaves it [245].

**Falling in.** An observer has a place, a speed and three directions, all at right angles by the metric there. They can be at rest, dragged along, in orbit, or falling freely from far away, with their own clock. The way ends above the inner horizon. There the metric is still a solution, but no longer what is there: light that falls in late piles up without limit [242].

**Stars** are smaller than any pixel, so rays would miss them. Instead, four neighbouring rays mark a patch of the sky, and a star in it is as bright as the patch is large on the picture against its size on the sky. So a star stays a point, gets brighter as gravity makes it, and shows up in each of its images. The program hands over the stars: 3,249 from the Bright Star Catalogue by way of `ferron-space`, and fainter made-up ones. The Milky Way is a formula, about as bright as the real one, with made-up clouds.

**What we left out.**

* **Ray reconstruction.** We didn't try it. It clears up light that is sampled by chance, and nothing here is: gas glows and absorbs, but doesn't scatter, and each ray gives the same light every time. It takes [11 ms](benchmarks.md#ray-reconstruction) for a picture of 1920x1080, and our scenes [need 0.6 to 10.7 ms](benchmarks.md#black-holes) for all of their light. With light that scatters in the gas, it would be worth a try.
* **Formulas for whole paths** [227]. All rays of a picture without gas take 0.4 ms, so there is little to win, and gas needs the points in between.
* **Fewer rays where the picture is smooth, and using them again while only the gas moves.** Both save paths. Around one hole these are the cheap part, and the time goes into the gas. Around two, the paths are most of the cost, and fewer of them could help. All scenes are fast enough for 60 pictures a second without it, so we didn't try.

Results, printed by `cargo test -p ferron-blackhole -- --nocapture`. Light is in Jy, and `µas` are millionths of a second of arc:

| Test | Result |
| --- | --- |
| Five problems for codes of the Event Horizon Telescope [222] | 1.6466, 1.4360, 0.4419, 0.2710 and 0.0255 Jy, and exactly 1.6465, 1.4360, 0.4418, 0.2710 and 0.0255 |
| A thin polarised disk [221] | 6.84 million Jy, 2.326% polarised in all and 2.372% on average, at 88.02°. Other codes have 6.69 to 6.87, 2.322 to 2.353, 2.371 to 2.397, and 87.97 to 88.15 |
| Edge of the shadow against its formula, for several spins and angles | within 5.3e-8 of its size |
| The same for eyes near the hole and inside of it, at rest, in orbit and falling | within 4.1e-8 rad |
| Energy, spin around the axis and Carter's constant along a ray | drift by 1.5e-8 without spin and 1.3e-6 at a spin of 0.998, and 16 times less with half the step |
| Paths against the metric alone, with the polarisation that they carry | within 1.7e-11 |
| How much thinner each further ring is [226] | 23.14, 20.89 and 11.35 times for spins of 0, 0.5 and 0.94. The fourth pair of rings has 23.14, 20.89 and 11.36 |
| Size of the ring of light around M87*, for spins of 0, 0.5, 0.94 and 0.998 | 39.7, 39.1, 37.4 and 36.9 µas. The bright ring that was measured is 42 ± 3 [228] |
| Fits for electrons against their integrals | within 0.4% for light, 0.9% for its polarisation and 0.3% for circles |
| Light curve of a small spot in orbit against a formula for a point | 0.37% and 0.34% off for spins of 0 and 0.9, and 0.09% and 0.06% with a smaller spot |
| Turns of polarisation in one orbit of a spot, seen from 175°, 152° and 120°, with a field along the axis | 2, 1 and 0. GRAVITY saw one, from about 155° [234] |
| An orbit at 8.9 `M` around Sgr A* | 58.8 minutes. GRAVITY has 60 ± 3 [234] |
| Time on the clock of someone who falls in, to the inner horizon | 10.96 to 10.06 `M`, off by 2.5e-7 at most |
| How bright stars are at 0.5, 1, 1.24, 2 and 3.6 radii of Einstein's ring | 2.193, 1.335, 1.224, 1.058 and 1.010 times. The formula has 2.183, 1.342, 1.214, 1.060 and 1.009 |
| The card in `f32` against `f64`: gas by formula | 0.02% to 0.14% off on average, 1.3% in the worst pixel, at the wall of the jet |
| The same for gas in cells, and those against the formula they were filled from | 0.06%, and 0.56% off with 32x24x8 cells and 0.16% with 64x48x8 |
| The same for where rays end on the sky | half within 1.4e-6 rad, and 99 in 100 within 2.9e-5. Deep inside a hole without spin, at a radius of 0.3, it is 3.9e-3 |
| The old renderer's ring against a picture with 64 times the pixels | edge pixels are 0.01% (spin 0.9) and 0.09% (no spin) of the brightest light off. With one ray it was 0.2% and 1.3%, and 25% in the worst |

For M87* and Sgr A* we looked for gas by formula that gives what was measured, and found it by trying some thousand sets of numbers. Others fit as well, so the pictures say nothing about how the holes spin:

| | M87* | Measured [228, 229] | Sgr A* | Measured [230, 231] |
| --- | --- | --- | --- | --- |
| Light at 230 GHz (Jy) | 0.59 | 0.6 | 2.39 | 2.4 |
| Ring (µas) | 39.9 | 42 ± 3 | 53.4 | 51.8 ± 2.3 |
| Polarised in all | 0.3% | 1.0% to 3.7% | 4.2% | |
| Polarised on average, blurred | 10.2% | 5.7% to 10.7% | 28.3% | 24% to 28% |
| Swirl `β2` | 0.065 at -158° | 0.04 to 0.07 at -163° to -129° | 0.174 at -83° | |

**How wrong the metric of two holes is.** One hole that flies evenly solves Einstein's equations, two in a sum don't. We measured by how much, for two holes of the same mass without spin. The table has the Hamiltonian constraint in units of `1/M²`, which is zero for a solution. For a sense of scale: the curvature at the first place (the root of Kretschmann's number) is 1.8.

| Distance of the holes (`M`) | 1.25 `M` from the middle of one, whose horizon is at 1 | In the middle | 15 `M` away | 45 `M` away |
| --- | --- | --- | --- | --- |
| 20 | 0.052 | 1.8e-5 | 6.9e-6 | 1.1e-7 |
| 12 | 0.084 | 2.6e-4 | 1.5e-5 | 1.2e-7 |
| 8 | 0.12 | 2.5e-3 | 1.5e-5 | 1.7e-7 |
| 5 | 0.15 | 0.060 | 2.0e-5 | 4.9e-7 |

So it is nearly right away from the holes, and roughly right close to them. It is worst when they touch, just where the picture is the most spectacular. Combi and Ressler say that the mass and spin of the horizons are within about 10% of full simulations. More of what we checked:

| Test | Result |
| --- | --- |
| One hole that flies, in Einstein's equations | Ricci's tensor is 1.4e-9 at most, which is rounding |
| The metric 45 `M` away against that of one hole | 0.0023 to 0.0032 apart |
| Rays after the merger against those around one spinning hole | half within 1.0e-7 rad, all within 7.3e-6 |
| How much an orbit turns, against Einstein's formula with its second term | 1.006 to 1.007 times as much at a size of 484 `M`, and 1.0016 to 1.0017 at 1,924 |
| How fast an orbit shrinks, against Peters [238] | 1.003 and 1.004 times as fast at 100 `M`, and 1.0004 and 1.0007 at 400, for two pairs of masses |
| Mass and spin that are left of two alike holes without spin | 0.9517 and 0.6865. Simulations have 0.95162 and 0.68646 [241] |
| The card against `f64` | half of the rays within 4.0e-5 rad and 95 in 100 within 1.9e-4. At the merger 2.3e-4 and 4.5e-3 |

What it can't do or gets wrong:

* **The gas is made up.** Its shapes, clouds, temperatures and fields are chosen. Magnetised gas that follows its equations comes from [`ferron-plasma`](#magnetised-gas-ferron-plasma), with a guess for how hot the electrons are.
* **For looks:** how the visible disk is built, and how bright it is next to the stars. A real one would outshine them all. Colours are what an eye would see with the picture darkened as much.
* Light doesn't scatter in the gas, and a disk doesn't light itself, or anything else. Light that the hole bends back to the disk is missing.
* Electrons are thermal. Flares need a few very fast ones as well, so the heat of ours is chosen to be as bright as measured.
* As a whole, the light of our M87* is less polarised than was measured. We didn't find a set of numbers that gets everything right.
* The middle of the hot spot's light goes around in a loop of 40 µas in radius, at 9 `M` and with the right time for an orbit. GRAVITY measured 61 ± 9, and finds that a spot in orbit at about 9 `M` fits its flares [234]. We don't know yet why ours is smaller.
* Disks around two holes stay flat and whole until the merger. Real ones tear, trade gas and share a ring around both.
* The innermost rings can still look dotted where bright gas is seen around the hole twice: they are thinner than 64 rays in a pixel can catch.
* From within a glowing disk, one sees only fog.

### Magnetised gas (`ferron-plasma`)

Gas that conducts drags magnetic fields along, and the fields push back. `Plasma` follows both as one fluid (magnetohydrodynamics) on a grid on the GPU: slow gas, gas that is about as fast as light, and gas in the metric of a rotating hole. It is one type for 2D and 3D: an axis with one cell is one along which everything is the same. Speed and field always have three parts, because a field out of the plane matters in 2D too. `Plain` is the same on the CPU, in `f32` or `f64`, and is what the shaders are checked against.

**The grid.** Finite volumes: what leaves a cell through a face enters the next one, so mass, momentum and energy are kept by design. Around a hole, the cells are those that `ferron-blackhole` reads: even in `ln r`, closer together at the equator, in Kerr's metric with the coordinates that fall in with light. So there is nothing special at the horizon, and the grid ends behind it. Next to the axis, cells become thin wedges that would need tiny steps. There, neighbours around the axis are joined, two, four or eight at a time.

**The field** lives on the faces, and changes by the electric field along their edges (constrained transport). Each edge adds to one face what it takes from the next. With floating point numbers, rounding still lets field begin and end somewhere after a while. So we keep the flux through each face as a whole number of small units. Whole numbers add up exactly, and the sum over the faces of a cell stays exactly 0, for any number of steps, any method, and also where the gas is stirred by hand. The units are so small that a `f32` couldn't show them either.

**What goes through a face** comes from the fastest waves alone (HLL), or from five waves (HLLD), by Miyoshi and Kusano [341] for slow gas and by Mignone, Ugliano and Bodo [342] for fast gas. Around a hole, both work in the frame of somebody at rest at the face, as White, Stone and Gammie do [343]. HLLD has to find a pressure step by step for fast gas, and hands over to HLL where that fails, where the field has far more energy than the gas, and in very strong shocks.

**Within cells**, values go up evenly with van Leer's limit, or in curves (WENO-Z [346]). A step is half a step with flat cells and then a whole one [347], or one of the methods of Heun, and Shu and Osher, with two and three parts. The electric field at edges is the mean of the faces around it [345], or also looks at where the gas comes from [344]. The usual choice is in bold below.

`make plasma-bench ARGS=choices` measures these against each other, by how wrong the density in the vortices of Orszag and Tang is, and how long the graphics card takes:

| Slopes | Through faces | Edges | Steps | 64² cells | 128² | 256² |
| --- | --- | --- | --- | --- | --- | --- |
| Flat | HLL | mean | Heun | 16.6% in 3.7 ms | 13.7% in 9.1 ms | 10.4% in 36 ms |
| Linear | HLL | mean | half first | 6.5% in 3.8 ms | 3.6% in 9.2 ms | 1.8% in 36 ms |
| Linear | HLL | where gas comes from | half first | 7.3% in 4.5 ms | 4.0% in 10 ms | 1.9% in 42 ms |
| Linear | HLLD | mean | half first | 5.0% in 3.9 ms | 2.7% in 9.4 ms | 1.3% in 36 ms |
| **Linear** | **HLLD** | **where gas comes from** | **half first** | 5.1% in 4.6 ms | 2.7% in 11 ms | 1.4% in 42 ms |
| Linear | HLLD | where gas comes from | Heun | 5.3% in 7.9 ms | 2.8% in 19 ms | 1.4% in 74 ms |
| Curved | HLL | where gas comes from | Shu and Osher | 4.2% in 14 ms | 2.5% in 35 ms | 1.3% in 137 ms |
| Curved | HLLD | where gas comes from | Shu and Osher | 3.3% in 15 ms | 2.0% in 34 ms | 1.1% in 138 ms |

* HLLD costs next to nothing here and is about as good as HLL with 1.4 times the cells along each axis, which takes over twice as long.
* Curved slopes are better on the same grid, but not in the same time: 256² cells with linear ones are closer than 128² with curved ones, and hardly slower. So linear ones stay the usual choice, and curved ones are for when memory is short, or when waves have to go far.
* The mean at edges is a little closer and faster here. But in a loop of field that moves, it leaves 1.6 times as many ripples with linear slopes and 3.7 times as many with curved ones. So we take the other one.

**From what is kept to what is there.** Fast gas is kept as mass, momentum and energy, and density, pressure and speed have to be found from them with a root. We use the method of Kastaun, Kalinani and Ciolfi [340], in which that root always exists and is the only one, with bracketed steps by Illinois' rule. Where heat is less than a thousandth of the energy, it would be nothing but rounding, so there it comes from the entropy, which is followed as well.

**Limits.** Hot gas next to a hole has almost no density in the jets, and no code of this kind can follow that. As in the comparison of codes by Porth et al. [349], density never falls below `1e-5 r^-3/2` and pressure not below `1/3 1e-7 r^-5/2`, the field has at most 100 times the energy of the mass, and `γ` stays below 50. Gas that is added moves like that around it. We found that two usual ways to do this put energy into the gas out of nothing: adding mass at rest changes the momentum, and cutting the speed alone leaves too much energy. Ours do neither, and runs in 3D that used to heat up stay healthy.

**A piece of a disk** is slow gas as somebody sees it who turns with the disk [366]. Only a cut through it works, with one cell along the way.

**Edges** wrap around, are open, are walls, hold what was there at the start, or hold the roots of the field and move them. The last is the surface of the Sun. Around a hole, nothing comes in through the open outer edge.

**For looking and playing.** `Look` writes any of ten quantities as a flat picture or for a volume. `Poke` stirs, heats, adds gas, or adds a ring of field, which is a potential, so it doesn't break the field either. `CellWriter` writes snapshots for `ferron-blackhole`. `Totals` and `Fall` add up everything, and what goes through a ball around the hole, on the GPU. `ferron-view` draws gas with `magnetic`: a cut with streaks along the field or the motion [367], or fog with threads.

Results, printed by `cargo test -p ferron-plasma -- --nocapture`, on lavapipe. Two numbers are for a grid and one with twice the cells along each axis:

| Test | Result |
| --- | --- |
| **Against known answers** | |
| Low waves of all four kinds, 16, 32 and 64 cells for each wave | off by 10% to 13%, 3.6% to 5.1% and 1.0% to 1.8% with linear slopes. With curved ones 0.3% to 0.9% at 16 cells |
| High waves that turn around the field, slow and as fast as light | error falls 4.1 to 4.2 times with twice the cells, 4.0 times with curved slopes, and 3.6 times with Heun's steps |
| The same in 3D along no axis | 0.217 and 0.041 of the wave with linear slopes, 0.082 and 0.019 with curved ones |
| Tube with a shock in slow gas (Brio and Wu [351]) | density off by 0.0054 and 0.0029 in the mean. The shock and the contact are where they should be |
| Two tubes with fast gas (Martí and Müller [353]), one with 1,000 times the pressure on one side | density off by 3.4% and 2.0%, and by 0.90% and 0.44% |
| Fast and slow shock from Komissarov's tests [350] | go 0.500 of 0.500 and 0.980 of 1.000, with cells of 0.02. Density off by at most 2.7% behind them |
| A loop of field that moves across the grid once, 64 and 128 cells | 65% and 84% of its energy is left, 85% and 91% with curved slopes |
| How fast streams roll up (Michalke [354]) | 0.183 with curved and 0.178 with linear slopes, instead of 0.190. With a field along them 0.001, and it should be none |
| Resistance: how fast a field fades | 1.559 and 1.574 instead of 1.579 |
| How fast a disk falls apart in a weak field (Balbus and Hawley [355]) | 0.6815 instead of 0.6765 |
| Gas that falls into a hole evenly, with a field (Michel [356]) | off by 0.0078 and 0.0021 after a time of 40 `M`, and as much falls in as should within 0.1% |
| Power that a field takes from a spinning hole (Blandford and Znajek [358, 359]) | 1.014 and 0.989 times the formula for spins of 0.5 and 0.9 |
| **At rest** | |
| An atmosphere | moves by at most 0.55% and 0.15% of the speed of sound |
| An arch of field, rooted in the ground | moves by 0.52% and 0.23% of the speed of Alfvén's waves in the mean |
| A ring around a hole without field (Fishbone and Moncrief [357]) | density off by 6.0% and 1.1% after 50 `M` |
| **What is kept** | |
| Field that begins or ends anywhere, in all tests | exactly 0 |
| Mass and energy in the vortices of Orszag and Tang [352] and in a heavy disk that winds up a field [345], 256 × 256 cells | within 3.9e-6 and 1.7e-7 |
| Mass, energy and spin around a hole, with what falls in and leaves | within 7.6e-7, 5.6e-6 and 3.5e-7 |
| **GPU against `f64`** | |
| In flat space: 1D, 2D, 3D, all methods and edges | off by at most 4.3e-6 |
| Around a hole | off by at most 3.1e-5 |
| A wave of 0.0005 after one round | off by 0.34% of its height, 0.23% in `f64` |
| Two runs on lavapipe | the same bytes |

**In the studio** more numbers stand next to each other: the head of a jet goes at 0.72 of the speed of light, where simple reasoning says 0.70 [361]. Fields join at 0.007 of what goes by at the speed of Alfvén's waves, where islands are said to bring it to about 0.01 [362]. The arch gets its ends turned, and above about 1.75 turns [363] it should rise. The table of the hole has what a thin disk would do [365].

**Against other codes.** Porth et al. [349] ran the same ring with nine codes and compared what falls into the hole. `make plasma-accretion` is that run. The numbers are means over the time given, next to the ranges in their table:

| What goes into the hole, from 5,000 to 10,000 `M` | 64 × 64 × 64 cells | 96 × 96 × 96 cells | The paper, 96 cells between the poles | The paper, 128 cells |
| --- | --- | --- | --- | --- |
| Mass | 0.051 ± 0.028 | 0.056 ± 0.025 | 0.040 to 0.157 | 0.023 to 0.199 |
| Field, over the root of the mass | 2.38 ± 0.48 | 2.55 ± 0.53 | 0.239 to 4.164 | 0.245 to 2.995 |
| Spin for each mass | 1.75 ± 0.11 | 1.75 ± 0.18 | 1.211 to 2.207 | 1.743 to 2.093 |
| Energy that comes back out for each mass | 0.056 ± 0.012 | 0.064 ± 0.011 | 0.025 to 0.18 | 0.026 to 0.123 |

The number after ± is how much it goes up and down in that time. All of ours are in the ranges of the paper, but those are wide, and our mass is near their lower end. It changes a lot: with 96 cells it goes down to 0.03 at about 7,300 `M`, and up to 0.12 at the end. With 192 cells the codes agree better, on 0.134 to 0.238 for the mass. We haven't run that.

What it can't do or gets wrong:

* **One fluid.** Electrons and the rest have the same speed and heat. In thin gas like that at Sgr A\* they don't, so pictures need a guess for how hot the electrons are. We use that of Mościbrodzka et al. [364]. Pressure is the same in all directions, and heat doesn't flow.
* **Joining fields** need resistance. Slow gas can have an even one. Fast gas has none, so there it is the grid that joins fields, faster than real gas would.
* Nothing glows or cools, except in the pictures of `ferron-blackhole`. The gas has no gravity of its own, and the hole keeps its mass and spin.
* **In 2D** a field can't renew itself, so turbulence around a hole dies down after a while.
* Density in the jets is that of the limits, not of real gas. Their power is right, how fast they are isn't.
* **A field that holds the gas back** needs more cells than the studio has. There, with 56 cells along the radius, a strong ring brings 5.7 of the 15 that the paper gives as the most [349].
* Along the axis of the grid, joined cells smooth things out. A jet that turns away from the axis gets a different grid.
* **Repeatability.** Two runs on an NVIDIA card can differ in the last digits, and turbulence makes that grow. On lavapipe they are the same.
* *Candidates:* edges that know all five waves (UCT-HLLD [348]), which should lose less field, and grids that are finer where it matters, as in H-AMR [368].

### Single photons and matter waves (`ferron-quantum`)

Light and matter where it matters that they come in single pieces. Everything here is a wave of amplitudes, and what a detector finds is drawn from the exact chances with a seed. ferron never draws a path that a particle took, because there is none. Four parts work without each other. All of them run on the CPU in `f64` without `wgpu`, and the feature `gpu` adds the waves in space on the GPU.

**An optical table**, `Table`: lamps, mirrors, splitters, phase plates, polarisers, wave plates, absorbers, crystals and detectors in the holes of a plate.

* **Light.** Beams are followed from part to part, also around loops, which gives one matrix from what the sources send to what the detectors get. Sources send photons one by one, pairs and triples of entangled ones, a laser's light, or that of a hot lamp.
* **Clicks.** One kind of number is enough: the chance that none of the detectors in a set clicks. For photons it is a sum of permanents [281], whose matrices already have the losses in them, the efficiency of the detectors, and how alike the photons are [283]. All other chances follow by adding and subtracting. Dark counts multiply. A permanent takes Glynn's formula [280] with one addition for each column at each step, 14,000 times as fast as the sum over all orders for 10 photons ([benchmark](benchmarks.md#single-photons-and-matter-waves)).
* **Coins and news.** A part can change with a coin that is tossed while the light is on its way, or with clicks elsewhere. The table refuses news that would have to be faster than light.
* `Fock` writes the same states out in full, one amplitude for each way to share out the photons. It is slow and simple, and the reference in the tests.
* *Candidate:* SLOS [282] works out all patterns of many photons in one go. It would lift the limits of 10 photons and 14 detectors.

**A photon in space**, `Plate` and `Photon`: every wave is a sum of flat waves, and each of those goes on for ever. So the light behind a plate follows from the light in its openings in one step, however far away. This is the angular spectrum. Flat waves that would leave the grid at the sides are taken away as in Matsushima and Shimobaba [294], but softly, which leaves no ripples. A photon that isn't endless is a pulse, and the GPU has its wave at any time without any steps. A mark that tells the slit is a second amplitude for each cell: the two can't interfere by as much as the mark tells [295]. The lines after Kocsis and others [296] are drawn where the photon goes on average, and called that.

**Matter waves**, `PlainWave` and `Wave`: Schrödinger's equation for one particle on a line, in a plane or in space.

* **Steps.** Potential and motion take turns, and each is exact: the first turns the phase at each place, the second at each momentum. The total chance stays the same whatever the step. The order in which they follow each other is what has an error. We compared four: Strang's [191], and three of fourth order by Yoshida [297], Blanes and Moan [298], and Chin and Chen [299]. For smooth potentials the last one has the smallest error for the same work: a third of that of Blanes and Moan's, and less than a hundredth of the others. It needs the slope of the potential, so walls and nuclei get Strang's. Methods from 2026 for the GPU use the same splittings with other ways to turn the momenta [300].
* **Against simple differences.** One percent of error after 15 wavelengths takes 128 cells for each wave with differences between neighbours [301]. Split steps are exact to 13 digits with 4 cells, in less than a thousandth of the time.
* **On the GPU** one pass for each axis takes whole lines into the memory of a work group, turns them into waves, moves them, and turns them back. Fourier's transform for that is `Lines` in `ferron-gpu`.
* **Nuclei.** No grid can follow a potential that goes to minus infinity. Its value in the middle of each cell makes the lowest level of hydrogen 6% to 10% wrong for the sizes we use, and means over cells hardly help. The mean over what the grid can resolve [302] moves it further away in 3D. But the lowest state is known. So we ask which potential makes that state, as it is on the grid, stay as it is. The level is then right to within 0.02%, and the next ones are off by 0.1% to 0.2%.
* **Magnetic fields** turn the phase along each axis by the vector potential on the way. Along one axis that can be taken away before the motion and put back after it, so the chance stays exact, and there is no drift term as in other splittings [303]. A thin coil has a field inside and none outside.
* **Open edges** take the wave in with the potential of Manolopoulos [304], and count what they took, so the total still is 1.

**Two particles** on a line have one wave together, and that is a wave in a plane, with the place of one across and that of the other up. So `Wave` moves them too, and what they do to each other is a potential along the diagonal. `schmidt_number` counts how many states each one is in, from what the rows of the wave have in common: 1 is a particle with a wave of its own, and more is entanglement. `look_at_first` finds out where one of them is, and leaves of the wave what fits to that.

**Electrons on copper**, `Corral`: what the needle of a tunnelling microscope finds between atoms on a surface. Heller and others [308] add up all the waves that go back and forth between the atoms with one system of equations. We solve that for each energy.

**Light and an atom**, `Mixture` and `Run`: an atom with two levels and one mode of light between two mirrors [311], with lasers on both, loss, decay and heat. A mixture has the chances of everything at once, by the master equation of Lindblad. A run is one single experiment with a click for each photon that gets out [318].

* Every part of a step is something that nature could do on its own, and is solved exactly: the swing between atom and light, a laser's push, and the loss of any number of photons at once. Loss to a warm world is loss to a cold one and then amplification [315]. So chances can't become negative, whatever the step, and the order of the parts has an error of second order. Methods with the same promise and higher order are new [316, 317], and a *candidate*.
* The usual way, with Runge and Kutta's method for all numbers at once, doesn't promise that. It takes longer for errors above 3e-7 and less time below. We don't need more than that on a screen.
* `Light` has the state of one mode, and `Wigner` is its picture [321], in which a negative part says that no mix of ordinary waves could do this.

Results. `cargo test -p ferron-quantum --features gpu -- --nocapture` prints them:

| Test | Result |
| --- | --- |
| **On the table** | |
| All chances of nine tables against states that are written out | off by at most 5.6e-15 |
| Bell's test after Clauser, Horne, Shimony and Holt [285] | S = 2.828427124746. 200,000 pulses give 2.840 ± 0.007. Without entanglement 1.414 |
| Two photons that meet [284] | the dip is off by 2.8e-16 at any delay |
| Three entangled photons [290] | +1, −1, −1, −1 where the settings say so, which adds up to 4 with Mermin's signs [291] |
| A bomb found without touching it [286], and with more rounds [287] | 1/4, and 0.42, 0.53, 0.61, 0.66 with 3 to 6 rounds |
| Eraser [288] | stripes with visibility 0 for all clicks, 0 if the way is asked for, 1 if it is erased and sorted |
| Teleportation [292] | arrives with chance 1.0000 for all angles, and 0.76 at worst with photons that come late by 0.8 of their length |
| Sampler [293]: chances against those written out, and 161 kinds of clicks drawn from them | off by 3.3e-16, and χ² of 134 |
| Pairs of clicks at the same time by what chance gives: lamp, laser, single photons | 1.9990, 1.0000 and 0 |
| **A photon in space** | |
| Light behind a slit against the sum over round waves, 0.5 to 60 wavelengths away | off by at most 6.7e-4 |
| Far away against Fraunhofer's formula, for 1, 2 and 5 slits | 0.4%, 0.5% and 0.8% of the light is somewhere else |
| Amplitude on the axis behind a hole and a disc, against the formula | off by at most 0.019 |
| Stripes when marks overlap by 1, 0.8, 0.5 and 0 | visibility 0.998, 0.799, 0.500 and 0.001. Counted from dots 1.00, 0.80, 0.51 and 0.02 |
| GPU against CPU, in 2D and 3D | off by 1.7e-6 and 8.6e-7 of the light that comes |
| **Matter waves** | |
| How a free packet spreads, in 1D, 2D and 3D | right to 9 digits |
| Levels of a spring | right to 9 digits |
| Levels of a box with walls of cells | off by 0.2% |
| Lowest level of hydrogen, and the next one | −0.500001 and −0.12486 hartrees instead of −0.5 and −0.125 |
| Through a smooth hill (Eckart [305]) and a wall | off by at most 4e-6 and 1.5e-3 |
| Mean place and momentum in an uneven bowl (Ehrenfest) | off by 4.1e-6 |
| A circle in a magnetic field | off by 5.2e-5 |
| By how much a hidden coil moves the stripes [306] | within 1% of the formula, and the same within 0.4% for another vector potential |
| Half the step | order 2.00 for Strang, 3.99 for Yoshida, 3.93 for Blanes and Moan, 4.00 for Chin and Chen |
| What comes back from open edges | at most 1.3e-4 |
| Total chance and energy after 10,000 steps on the GPU, in `f32` | off by 6.6e-5 and 8.2e-5 |
| GPU against CPU | off by at most 9e-6 |
| **Two particles** | |
| States each is in, for a product, for one of two pairs, and for a bell curve [324] | right to 9 digits |
| A spring that appears between two in a bowl | off by 1.4e-10 at any time |
| Two that meet with four strengths of push: chance to pass, and states after that [324, 325] | off by at most 8e-4 and 9e-4, and 2.0009 states where both ways are as likely |
| The same in a bowl, where they meet again and both ways add up | after 1, 2 and 3 meetings 0.527, 0.811 and 0.460 have changed sides instead of 0.526, 0.812 and 0.466, and each is in 2.006, 1.508 and 2.471 states instead of 2.005, 1.504 and 2.461 |
| What the second one's owner sees before and after a look at the first | the same to 4e-16 |
| **Atoms and light** | |
| Swings in a laser's light against the formula, at any time | off by 3.6e-14 |
| When they collapse and come back [312], for 16 photons | 0.386 left at the time where the formula says 0.368, and back at 25.83 instead of 25.91 |
| Half the step with loss | order 2.00 |
| 4,000 single runs against the mixture | within 4 of their own standard errors |
| Light of an atom in a laser [320]: pairs of photons by the time between them | off by at most 1.7e-5, and 0 at no delay |
| Stripes of a cat after a loss of 10% | 0.449925, as in the formula |
| Wigner's function against the slow sum | off by 2.9e-8, and adds up to 1 within 2e-9 |

The studio shows the same next to formulas. After `ferron quantum view --scene <scene> --ahead <seconds>` with the default settings:

| Scene | Ahead | What | Measured | Formula |
| --- | --- | --- | --- | --- |
| `bell` | 60 | S | 2.818 ± 0.023 | 2.828 |
| `eraser` | 60 | A clicks, for all, and with C if it is erased | 0.494 ± 0.004 and 1.000 | 0.5 and 1 |
| `bomb` | 300 | It works, and was found | 0.255 ± 0.024 | 0.25 |
| `three-photons` | 60 | Mermin's sum | 4.000 | 4 |
| `photon-slits-3d` | 60 | V² + D² | 0.995 ± 0.011 | 1 |
| `photon-lens-2d` | 60 | Width of the bright spot | 1.34 λ | 1.35 λ |
| `photon-spot-3d` | 60 | Brightness in the middle of a disc's shadow | 0.668 | 0.677 |
| `tunnel-2d` | 12 | Gets through | 0.4858 | 0.4860 |
| `bowl-2d` | 8 | Mean place, and width | 57.84 nm and 13.767 nm | the same |
| `hydrogen-3d` | 20 | Energy, and time of a beat | −8.498 eV and 405.6 as | −8.504 eV and 405.3 as |
| `electrons-2d` | 200 | First stripe at the side | 1.793 nm | 1.766 nm |
| `bragg-2d` | 12 | Angles of what comes back | −40.4°, 0.1° and 40.5° | −40.8°, 0° and 40.8° |
| `coil-2d` | 60 | Stripes moved by | 0.500 | 0.500 |
| `corral-3d` | 0 | Levels below the needle | 0.012, 0.064, 0.155, 0.283 and 0.450 eV | 0.011, 0.060, 0.148, 0.274 and 0.440 eV |
| `revival` | 70 | The swings are back | 175.0 µs | 175.5 µs |
| `squeezed` | 30 | Least noise | −8.00 dB | −8.00 dB |
| `two-atoms` | 5 | Have changed sides, and states each is in | 0.4994 and 2.0009 | 0.4994 and 2.0008 |
| `fluorescence-3d` | 120 | Photons in a lifetime | 0.4732 ± 0.0026 | 0.4737 |

Many of the scenes are experiments that were made: the choice that is delayed until the light is on its way [289], the pattern from single electrons [309], the crystal that showed that electrons are waves [310], the atom that swings with the light between two mirrors [313], with that experiment's numbers, and the light of a sodium atom whose photons never come in pairs [319]. Atoms that meet again and again in a bowl are known as the quantum Newton's cradle, which had many of them [326]. Halfway to the revival, atom and light come apart again, and the light is left in two states at once [314]. How much of Wigner's function is below zero is half the measure of Kenfack and Życzkowski [322].

The formula for the corral is a round box with hard walls. A fence of 48 atoms lets some of the wave through, so its levels are wide, as in the experiment [307]. They also lie 2% to 10% higher.

**What the pictures show.** Brightness is how likely the particle is there, and colour is the phase, from a wheel of colours that all look equally bright [323]. Both can be worked out and neither can be seen: an experiment only finds dots and clicks. Every scene says in a line what it shows, and what it doesn't. In an eraser the past doesn't change, and nothing in Bell's test or a teleportation goes faster than light.

**What it can't do**, and what is simpler than in nature:

* On the table all ways from hole to hole are whole waves long, mirrors keep the polarisation, and photons are packets of one shape. Detectors only tell whether light came, not how much.
* In space light has no polarisation, and the inside of a wall is black. That is fine for openings of a few wavelengths, and not for narrower ones. `ferron-fields` has those.
* One particle at a time, or two on a line. Two in a plane would need a grid with four axes. There is no spin, and everything is slow compared to light.
* The two atoms push each other from half a micrometre away, and real ones only from much closer. That gives the same two ways, past each other and back.
* The waves of electrons are as large as the grid allows: the slits are half a nanometre wide, and the crystal is a flat one with soft atoms. The hydrogen atom doesn't lose its energy to light by itself, which takes a real one 1.6 ns from 2p, far longer than the scene runs.
* The atom between mirrors has two levels and one mode of light, which has to be much faster than anything that happens to it.
* Behind the slits for electrons one wave is drawn, and all dots come from it. In the experiment each electron had a wave of its own, one after the other.

### Radiation (`ferron-radiation`)

Particles that are faster than light in water, gamma rays, X-rays, neutrons, what they do in matter, and what detects them. Lengths are in metres, energies in MeV and times in ns. In 2D, every shape of the 3D version is cut at z = 0, and particles and light that are turned stay in that plane. Chances and energies are those of real matter in both.

It has two halves. `Flight` follows particles on the processor in `f64`, one after another on every thread, and works without a GPU. `Neutrons` does the same for neutrons. The feature `gpu` adds what needs very many rays: each photon of visible light, X-ray pictures, scans, PET, and the glow of a reactor.

**Matter** is a mix of the elements 1 to 92, with a density and the energy that it takes to excite it.

* **Photons** scatter off whole atoms or off one electron, free an electron, or become a pair. The chances and the shapes of atoms come from EPDL97 [371] and the tables of Elam, Ravel and Sieber [372], from 1 keV to 100 GeV. What a photon does at an electron is drawn from the formula of Klein and Nishina, the way that Butcher and Messel [379] did it.
* **Charged particles** lose energy by Bethe's formula. Dense matter weakens it as Sternheimer and Peierls [375] say, with measured numbers for common matter [370], and electrons deep in an atom take part less [376]. The light of electrons that are braked comes from the tables of EEDL [373]. Muons above 100 GeV lose more to their own light and to pairs of particles, by a table for water that is scaled for other matter: right to 2% for lead from 100 GeV on, and 20% too much at 10 GeV, where it is a small part.
* **Radiation lengths** follow Tsai [377].
* **The tables** were thinned out to 400 kB, so that lines between the points left stay within 0.8%. The numbers that NIST publishes may not be handed out with a program, so they are only in the tests, to compare with.

**Following particles.** What happens rarely and changes much happens one at a time: electrons that are hit hard, light with much energy, large turns. The rest is put together. The loss is steady, and all small turns of a step become one, at a random place in it. This is how PENELOPE does it [374]. Below a chosen energy, particles stop and leave what they have. Muons and pions decay, and nuclei catch negative pions. A `Ledger` adds up where the energy went, which is what the tests check.

**Light.** `Sparks` watches particles and collects where they shine: along each step by the formula of Frank and Tamm, or as a flash where a crystal gets energy. `Light` then follows every photon in compute shaders until something swallows it or a sensor sees it, and counts for each sensor how many came when. The sensors are like those of Super-Kamiokande [388] and IceCube [391].

* Water has a measured refractive index [382], swallows light as measured [383], and scatters it as in the tank of Super-Kamiokande [389]. Light arrives with the speed of its group, not of its waves [384]. Deep ice follows the measurements of IceCube [390]. Quartz and air have formulas of their own [385, 386].
* Surfaces bend and mirror light as Fresnel says, or throw it back like paper or metal.
* With sensors that see at most a fifth of what meets them, four of five photons needn't be followed. The rest is counted for more, which gives the same average and the same noise.
* A shower that has too much energy to follow shines like a track whose length grows with its energy [391].

**Finding what a photon meets.** `Rays` in `ferron-gpu` holds any number of things, as boxes around shapes with formulas of their own or as triangles [398], and copies of both. There are three ways to search them, which give the same answers: the ray tracing hardware through `wgpu`'s ray queries, a tree of boxes in a buffer [397], and trying everything, which is the reference. If two things are equally far away, the lower number counts in all of them, so the photons end in the same places. Only a ray through the edge of a triangle can go either way with the hardware: 1 of 4,096 did in one of six test scenes.

* **It pays off.** With 11,129 sensors, the tree is about 1,000 times as fast as trying everything on an RTX 4080, and the hardware 1.6 times as fast as the tree ([benchmarks](benchmarks.md#radiation)).
* **How the hardware is turned on.** `wgpu` counts ray queries as an experiment, and gives out the token for experiments only in `unsafe` code. One function in `ferron-gpu` asks for it, `experiments` in `context.rs`. Apart from [leaving out checks](#speed), this is the only `unsafe` code of ferron: every other crate forbids it. `GpuContext` turns the hardware on wherever a card has it, with and without a window. A host that makes its own device can turn ray queries on too, and `Way::best` then finds them. On lavapipe, only tests ask for it, so that the reference pictures go through the tree.
* **The order of the work.** `Order::AtOnce` follows each photon to its end. `Order::Rounds` follows all of them for some events, and then packs those that still go on together. Galgoczi [396] found that sorting helps when some photons live much longer than others. It is the same here: in ice, where a photon is turned dozens of times, rounds of 16 events are 1.6 times as fast with the tree and 2.3 times with the hardware. In clear water they are slower.

**X-rays.** `Tube` follows electrons into tungsten and gives the light that comes out: what they lose when they are braked, and the X-rays of the element. There is no fitted number in it. `Xrays` takes pictures: for each pixel the way through each matter, a spectrum that is weakened by it, what the panel makes of the photons left, and noise as if they came one by one. Light that was scattered to the panel comes from `scatter`, which follows single photons. `Scanner` makes slices and volumes from pictures all around a thing, by the method of Feldkamp, Davis and Kress [400] with three kernels [401, 402], while the pictures still come in. Thick things look too thin in the middle, because soft light is swallowed first. The scanner corrects that as if everything were water, as hospitals do. With two layers in the panel, a machine tells light elements from heavy ones, as at airports: two shadows give the thickness of a matter and the atomic number that it would have if it were one element.

**The glow of a reactor.** `Pool` is a core of 90 rods in water, with sizes from reactors in Pavia and Vienna [406, 407, 410]. Gamma rays of the fissions [405] hit electrons in the water, and those shine. The grid of where that light starts is finer between the rods than outside. A path tracer then shows it, with the colours that are left after its way through the water. `Pulse` is what happens after a rod is shot out of the core: the power rises 2,000 times above normal, the hot fuel stops it by itself, and half of it is over within 20 ms [408, 409].

**PET.** Some atoms send out a positron when they decay. It meets an electron within a few millimetres, and two photons of 511 keV fly off in almost opposite directions. A ring of crystals sees both at almost the same time, so the decay was somewhere on the line between them. `Ring::for_people` is like a scanner that hospitals have [413]: 60,800 crystals in a ring that is 82 cm wide inside and 26 cm long, which measure times to 214 ps, or 3 cm on the line.

* **Two ways to follow a decay.** `Ring::pairs` has the full physics of `Flight` and is the reference. `Pet` does it on the GPU, with what matters for the picture: where the positron gets to, drawn from ends that `Flight` made, the angle between the photons [415], where they are turned or swallowed, and how well a crystal knows energy and time. A sensor adds up the light of 5 by 5 crystals, so energy that went to a neighbour isn't lost.
* **Many bodies.** Photons take steps that fit the densest matter around, and at the end of each, chance says whether anything is there that stops them. So they never look for borders, but have to know what is at a point. `Nearby` is a grid with the few bodies that can be in each cell. It gives the same body as trying all of them.
* **The picture** starts with the same amount everywhere, and asks after each step which pairs it would explain. Cells that explain more than they should get less, and the other way round. Only a part of the pairs is used at a time [420]. Each pair counts with its own line and the place on it that the times say. Lines go from a random point in one crystal to one in the other, so the picture knows how large crystals are. How well each cell is seen comes from a scan of an imaginary thing that glows everywhere, and what is in the way from the exact lengths through each body, as from a CT scan.
* **The same picture each time.** All sums are of whole numbers, so a picture doesn't depend on the order in which the GPU does things, or on how many decays are followed at once.

**Neutrons** have no charge, so nothing happens to them until they hit a nucleus. `Neutrons` follows them through matter of hydrogen, boron, carbon and oxygen, from 10 MeV until something catches them. Chances and angles come from ENDF/B-VIII.0 [373].

* **Fast ones** hit nuclei at rest, bounce off, leave them excited or break them. Those from the fission of uranium have the spectrum of Cranberg and others [423].
* **Slow ones** are only as fast as the atoms, and get faster in some hits. Nuclei are then a gas as warm as the room. Below 4 eV that is wrong for the hydrogen of water, whose atoms hang on to each other. It has a table from a model of how water moves [422]: 56 energies before a hit, 48 parts of the energy after it, and 8 angles for each. A neutron takes one of the two rows next to its energy by chance, moved to its own energy. A `Crowd` that is left alone gets the warmth of the water, as it must.
* **One clock for all.** A `Crowd` steps many neutrons to the same time. Each has random numbers of its own, so all take the same ways however time is cut into pieces.

What we measured, all in `make test` on lavapipe. `cargo test -p ferron-radiation --features gpu -- --nocapture` prints it, and `cargo test -p ferron-app radiation:: -- --nocapture` the elements from two shadows:

| Test | Result |
| --- | --- |
| **Matter** | |
| What photons do in water, lead, sodium iodide and iron, 10 keV to 10 GeV, against NIST's XCOM [411] | within 1.4% |
| What electrons lose, and how far they get, against ESTAR | within 1.4%, and 0.6% |
| The same for protons against PSTAR | within 1.5%, and 1.8% |
| The same for muons against the Particle Data Group [370] | within 1.6%, and 1.0% |
| **Particles** | |
| Angles of scattered photons at 30 keV, 662 keV and 10 MeV | chi² of 17.6, 18.7 and 18.5 for 19 degrees of freedom (Klein and Nishina) |
| How far photons get before something happens | within 0.1% of the tables |
| How far electrons, muons, pions and protons get | off by at most 0.32% from the formula |
| Turns by five plates against Highland's formula, which is good to 11% [378] | 0.3% to 5.9% more |
| Gammas that leave all their energy in a crystal of 3 by 3 inches, at five energies, against measurements [381, 412] | within 2.9% |
| Where showers in iron, lead and water are strongest, against a formula [380] | within 0.6 radiation lengths |
| Share of a shower within Molière's radius | 84% to 88%. The rule says about 90% |
| Energy that is missing | at most 1.4e-14 of the whole |
| **Light** | |
| Photons on a centimetre in water, 300 to 700 nm | 213.5, as by hand (Frank and Tamm) |
| Angle and time of each photon of a track | within 3.6e-4 of the cosine, and 2.2e-5 ns |
| Photons that arrive, that are never turned, and that come back from surfaces | within 0.002 of the formulas, as shares |
| Ends of 65,001 photons with the hardware, the tree and by trying everything | the same |
| **Detectors** | |
| Walls of the large tank that are covered with sensors | 40.0%, as in Super-Kamiokande [387] |
| Photons of a ring that sensors see | 0.08% more than by hand, chi² of 611 for 608 sensors |
| Photons seen for each MeV of an electron | 6.7. Others estimate about 7 [393], and measured 6 sensors that were hit [394] |
| Light of a shower of 10 GeV | as from 5.29 m of track for each GeV. Published: 5.22 m [391] |
| **X-rays** | |
| Aluminium that halves 21 beams of a tube, against a laboratory [399] | within 4.1% from 60 kV on, and 4% to 7% too thin for three beams at 40 and 50 kV |
| Shadows of the GPU against ways worked out on the CPU | within 5.3e-5 of the open beam |
| Noise | 3.88e-4 instead of 3.86e-4 |
| Light that a thin sheet turns to the panel | 1.7% less than by hand |
| What a scan says about bone, fat, aluminium and water in 2D | within 0.2% |
| Water in the middle of a thick thing | looks 3.0% thinner than at its edge, and 0.0% after the correction |
| Element that two shadows give for carbon, aluminium and iron | 6.0, 13.0 and 26.0 |
| The same for water and quartz | 7.5 and 11.7. The usual rule [403] says 7.4 and 11.6 |
| **PET** | |
| Mean energy of the positrons of four atoms, against tables [414] | within 1.0% |
| How far they get in water | half of those of fluorine end within 0.29 mm of a line through the decay, and 1.7 mm for gallium. Another code says 0.40 and 2.7 mm [417]. On average, those of gallium end 2.5 mm away, where others have 2.2 mm [419]. Codes disagree by 20% and more, and there are few measurements [418] |
| Pairs that the GPU sees, against the full physics | 0.9% fewer in 3D, and the same within 0.2% in 2D |
| Pairs that the scanner sees each second for a kBq in a line of 70 cm, in the middle and 10 cm off | 16.3 and 16.1. Measured: 16.4 and 16.3 [413] |
| Pairs of which a photon was turned before | 35.2%. Measured: 38.7% [413]. A model of the same scanner in GATE says 36.2% [421] |
| How wide a point looks in a picture | 3.7 mm, if a picture makes it 1.25 times as wide as the lines [416]. Measured: 3.5 to 3.6 mm [413] |
| What a picture says about water with 5 kBq/ml, a ball with 20, and one with none, in 3D | 5.10, 18.3 and 0.26 |
| The same in 2D | 4.97, 19.8 and 0.37 |
| **Neutrons** | |
| Energy lost by a hit on hydrogen and on oxygen, as a logarithm | 0.9993 ± 0.0019, and 0.1206 ± 0.0005. By hand: 1 and 0.1210 |
| Energies in water, after a while | as Maxwell says within 0.4% up to 3.5 times the warmth, where about 9 of 10 neutrons are, and within 3.2% up to 6 times |
| Time until water catches one | 205.5 ± 0.5 µs, and 205.0 by the tables |
| The same with 0.1% of boron | 70.6 ± 0.2 µs, and 70.3 |
| How far slow ones get in water (diffusion length) | 2.755 ± 0.005 cm in 3D, and 2.747 ± 0.006 in 2D. Measured: 2.763 ± 0.015 [424] |
| How far fast ones from uranium get until they have 1.46 eV (age) | 25.7 ± 0.2 cm² in 3D, and 26.3 ± 0.2 in 2D. Measured: 27.3 ± 0.9 [425] |
| **Reactor** | |
| A pulse against steps through time | the same 540 MW and 20.1 ms |
| Light at a place, by the camera and by following photons from where they start | 2.100, and 2.102 ± 0.018 |

The studio shows more of these numbers next to their formulas, such as the angle of a ring, the edge and the peak of a crystal, and what a scan says about each kind of matter.

For comparison, others report: Opticks [395], which this doesn't share code with, follows 100 million photons in about 10 s in the whole detector JUNO, on an RTX card of the third generation. JUNO is far more complicated than the scenes here, so our [photons a second](benchmarks.md#radiation) can't be compared with that.

What it can't do or gets wrong:

* **Nuclei** break nothing here. Protons and pions only lose energy and turn, so there are no showers of hadrons, no neutrons come out, and beams of protons get to the end of their way more often than real ones.
* **Atoms** are at rest and hold their electrons only in the tables: the Compton edge isn't blurred. Only the innermost shell sends out X-rays, and none of the electrons that atoms can send out instead.
* **Soft X-rays:** the light of tubes at 40 and 50 kV gets stuck in up to 7% less aluminium than measured. We don't know why yet.
* **Light in crystals** has no polarisation. Very high energies lack the effect that makes showers longer in dense matter above some TeV (Landau, Pomeranchuk and Migdal).
* **Made up or guessed:** the curves of the sensors apart from their highest point, how white walls are, the sizes of the bones and the things in the suitcase, and what they are painted like. The shell of the nautilus grows as real ones do [404].
* **PET** has no pairs of photons from two decays, no dead time and no bed, and light doesn't spread between crystals. How many pairs were turned is known from the scan itself, which a real scanner has to work out. How far positrons get is that in water, everywhere. The head is made of balls and tubes.
* **Neutrons** know hydrogen, boron, carbon and oxygen, at room temperature. All hydrogen moves like that of water, and carbon like a gas instead of a crystal. A nucleus that was excited sends the neutron anywhere. Nobody follows the gamma rays that come when one is caught: the studio only draws them up to where they would be turned first.
* **The age** of neutrons from uranium is 1.0 to 1.6 cm² below the measured one, up to twice its error. A separate program with the full tables says 25.9, so it isn't our thinner tables. It could be the spectrum or the data.
* **Ice** is the same everywhere. The real one has layers of dust. Sensors there are drawn, and followed, five times as large as they are, and see less of what meets them for it, as others do too [392].
* **The reactor** shines only by the gamma rays that come at the moment of a fission. Those of the fuel's waste would add to that, and stay after it is shut down.
* The bubbles of the bubble chamber are drawn where a particle leaves energy. Their size isn't physics.

**Data.** XrayDB gives out its copies of the photon tables for any use (CC0). EEDL and the tables for neutrons are parts of ENDF/B-VIII.0, which is published for anyone, without a licence text of its own. `data/elements.py` makes our table for photons and electrons, and `data/neutrons.py` the one for neutrons, with 330 kB. Lines between its points stay within 0.5%.

### Light, taken further

This is the plan for stages 11 to 18. Everything in it is a *candidate* until its stage is done, and then its text moves to the part of its crate.

**What follows from slow motion.** [Light in slow motion](#light-in-3d-ferron-photons) is there. Two things build on it:

* An observer who moves at almost the speed of light sees places at the time when their light left, brighter and bluer ahead. A ball still has a round outline, and a cube looks turned (Terrell and Penrose, photographed in 2025).
* A camera that measures when light comes back from a wall can find what is around the corner. Migration in the frequency domain (Lindell, Wetzstein and O'Toole 2019) turns the echoes into a shape.

### Lighting for games (`ferron-light`)

A game hands over its world, and gets back the light that comes into an eye, in cd/m². There are no light maps, probes, shadow maps, ambient light or made-up fill lights, and nothing is worked out in advance. Photons leave the lamps, the Sun and the sky, and everything one sees comes from what they do: shadows, light that comes back from walls, colours that spread from one thing to the next, the bright patterns behind glass and the rainbow behind a prism. If a door opens, a lamp breaks or a shelf falls, light follows.

**A world** (`World`) has shapes made of triangles, pictures, materials, things that put a shape in a place, and a sky with a Sun. All of it is in units that one can look up: metres, lumens for lamps, cd/m² for screens, lux for the Sun, kelvins for the colour of light. `Stage` brings it to the graphics card, and after that only what changed. Things can move, bend, come and go, and lamps can be switched, dimmed and coloured in every frame. There is one copy of a shape however many things use it. The sky is a square map whose pixels all cover the same angle [200].

**Four bands.** Light has four bands of wavelengths from blue to red instead of red, green and blue, because four numbers cost a graphics card as much as three. They are made so that daylight, and what each colour of Rec. 709 looks like in daylight, come out exactly. Prisms and gems part light into 64 hues that belong to these bands.

**Materials** (`Matter`) are what glTF describes, but with real numbers for metals and glass. Microfacets reflect with the GGX distribution over a rough matte base that loses no light (EON [207]), sampled as an eye sees them [144, 206]. What microfacets keep among themselves is given back [208], and the matte base gets what they let through, the same way in both directions [209]. Glass can be rough, coloured and thin. Where a picture of bumps gets too small to see, the surface gets rougher instead [210], and rays know how much of a picture they cover [205].

**The steps of a picture.** All of them run on the graphics card, in this order:

1. **Plan.** Every lamp has 64 bins of directions, and the Sun has 16,384 bins of places: four grids around the eye with squares of 1/8, 1, 8 and 64 m. Each bin gets as many photons as the root of the mean square of what its photons were worth. That is the best share, and it is importance as in Jensen's work [198], but from the eye to the lamps.
2. **See.** One ray for each pixel finds what the eye sees, through glass and mirrors if there are any.
3. **Gather.** There, a shadow ray goes to one of up to six places on lamps, chosen by how much light it would bring [197], and one to the Sun. Where lamps are too dark to notice, as in a room by day, one place is enough. The places come from tables that take the same time for one lamp or thousands [199]. Another ray goes on to where the rest of the light comes from. If it meets something shiny, something very near, or a cell that hardly any photons have found, one more ray looks for a lamp or the Sun from there, also chosen by the light it would bring. Where it ends, it asks a **cell** how much light falls there.
4. **Photons.** 131,072 start in each picture, and each goes on until it is gone or leaves the world. Wherever one lands in a cell that somebody asked for, it leaves its lumens.
5. **Settle.** Cells take in what landed in this picture, and look for light from the sky with one more ray. To know how much surface it holds, a cell tries 16 places when it is new, and then one or two more in each picture, which fill it evenly [204].
6. **Shade.** Each pixel adds up what its rays and cells found.
7. **Learn.** Guides take in where light came from.

After that, a denoiser turns one noisy picture of 1280x720 into a clear one of 2560x1440: [DLSS or our own network](#ray-reconstruction-ferron-denoise). `Live` hands over what those need, with the motion of things behind mirrors and glass, and of what glass mirrors.

**Short steps.** The goal is a whole game at 2560x1440 with 60 pictures a second on an RTX 4080, with time left for all the rest of the game. In version 0.34.0, the light takes less than half as long as in 0.33.0, with the same noise and closer to the exact light ([benchmarks](benchmarks.md#lighting-for-games)). None of that came from doing less where one could see it. These are the reasons, each measured with a clock on the graphics card for each step:

* **Nobody waits for the slowest one.** A graphics card does the same for many pixels at a time, and all of them wait for the one with the longest way. So See, Gather, Photons and Settle are cut into short steps [506]. Each leaves a list of the pixels, photons or cells that need the next one. Where some go on for long, as in glass or fog, a thread takes the next one from the list as soon as its own has ended [507]. Photons that are still on their way after a few steps go on in the next picture.
* **A ray should have little to remember.** While hardware follows a ray, the card has to put away all that the program needs after it. So a step works out everything first, and its shadow rays come last. Just to move the ray to a fire from the middle of a step to its end made that step 0.3 ms shorter.
* **Memory is slower than rays.** On this card, one more ray for each pixel often costs less than one more look at a cell somewhere in hundreds of megabytes. What many look for is therefore close together: keys are apart from cells, what a cell shows to others is apart from what photons bring and from what only the cell itself has to know, and in the air, eight cells next to each other share a place in the table. A look at the keys as they were before the picture doesn't have to wait for the threads that make new cells.
* **Threads that count together are slow.** When all pixels add to a few numbers, they stand in line. The eye now counts how bright a picture is in groups of 16x16 pixels first.
* **Cells rest.** One picture more or less changes little of what a cell knows after 32. So it takes in light in every fourth picture then, and in every second one after 8, and until then the light waits where the photons left it. Cells whose light moves or flickers don't rest, if that is more than 2% of all their light.
* **The processor binds the world once for each step.** `wgpu` goes through all things of a world each time a step binds the tree of the hardware. That took 0.9 ms in a street with 5,438 things.

**Cells.** Surfaces are cut into small squares, 2% of their distance wide, that belong to a thing and move with it. They live in a table that finds a place by its hash, as in the work of Binder and others [216] and of GI-1.0 [217], and only exist while someone asks for them. So the cost follows from what is in view, not from the size of the world. A cell adds up photons for 64 pictures, and for up to 256 when nothing but lamps has changed for eight seconds (half of the time since then, so that light which came to rest replaces older one). It holds only matte light, because rays follow all shine, however rough. Each lookup takes a random step to the side, so that no edges show.

Four things about cells took the light in a furnished house from up to 16% off in places to within about 2% nearly everywhere, and that around the windows of a church from up to 61% off to within 8%:

* **Only surface that light can reach counts.** Where a table leg stands on a floor, or a book in a shelf, a cell also holds surface that is buried in something else. It would make the rest look darker. So each place that measures a cell looks a short way up, and doesn't count if it is inside of another thing.
* **A cell knows from where its light comes.** Rough wood and stone send more light back to where it came from. With a mean direction and how much the directions differ, a cell counts as part light from one side and part light from everywhere, and the matte base is worked out for both.
* **A wall parts a cell in two.** The sill of a window goes on outside of the pane, and a floor goes on in the next room, where the light has nothing to do with that on this side. To ask with a ray on which side each place is would be right, but it took 2 to 4 ms of a picture. Walls and panes are flat, though. So a new cell sends rays along its surface to 12 places. What they meet cuts the cell along a line, and up to two of these lines explain what can't be seen. Then a cell is two cells, and to know which one is meant takes a comparison instead of a ray. Legs of tables and leaves hide something, too, but no line explains what, so they part nothing. The bars of a window hide a few places as well, and each of them would give a line. So the lines are those that explain most places, and they count if they are wrong for a quarter of the hidden ones at most. A cell looks again about once a second, because doors close. Cells that look do it side by side, in a step of their own. In the step for all cells, the others had to wait for them, which took 0.3 ms more. Each of the 12 places has a thread of its own, too. One thread that went from place to place kept the whole card waiting for the slowest cell, and without hardware for ray tracing that alone took 9 ms. All of this takes 0.3 ms of a picture in a plain room, and 1 to 2 ms in a furnished house, a street, or a church full of pillars and benches.
* **Wet and dry are apart.** What is under water or inside of glass has cells of its own. Otherwise the bright bottom of a pool would leak over the waterline. Rays, photons and shadow rays all know what they are in, and lose light on the way through it, also after they have bounced.

**Sparks.** Now and then a ray finds something very bright that few others find, such as a wall next to a lamp that looks into its shade. Up to version 0.33.0, a ray could bring no more than eight times what looks white, so that no pixel flashes. That limit took up to 12% of all light from a picture at night, and up to 10% from a church in the evening. To spread the rest over the pixels around it kept the light, but made halos around lamps, up to 40% too bright, and more flicker. So now the light itself has no limit. Our own network takes care of most bright pixels. For DLSS, they are spread out first, by what it made of the picture before, which keeps the light and has no halos ([how](#ray-reconstruction-ferron-denoise)).

A pixel a thousand times as bright as white is too much for DLSS, though. It stays as a dot for about 15 pictures. In a street at night, where a bulb and the holder right next to it are up to 19,000 times as bright as white, every walk had some. In all of these cases, only one of several ways to find the light counted, and it was one that seldom finds it. So now they count together [278], and no light is lost:

* **Matte light and rough shine share their rays.** A painted wall sends one ray in twenty on by its shine, and that one counted twenty times. If it met the holder of a bulb, it was a white dot. Now a direction counts by the chance that any part of the surface chooses it. The guide of the matte part knows where the holder is, so those rays find it often, and the shine gets its share of what they find. This is also the main reason why the bounced light in a bar takes a quarter less time: fewer rays go on from there (`cargo test -p ferron-light --test live shine_shows`).
* **From its second place on, a ray finds lamps in both ways, too:** by a place on the lamp, and by meeting it. A place a few millimetres from a bulb was thousands of times too bright otherwise, if a shadow ray chose just the point next to it.
* **Photons say what is bright.** What is lit right next to its lamp sends most of its light on from a tiny spot, which rays seldom meet. But each photon that comes from there knows where that was. So it tells the guide of the place where it lands.
* **Glass always shows its lamps.** A window mirrors a few hundredths of the light, so one look in twelve went back from it, and showed a lamp there as bright as it is. The image of a lamp in a window was a cloud of blinking dots. Now a second look goes back from each pane if there is a lamp in that direction, and counts for as much as the pane mirrors. A ray that sees nothing but lamps finds that out first, so this only takes 0.02 to 0.06 ms of most pictures, and 0.3 ms in a bar behind windows full of bottles (`cargo test -p ferron-light --test live a_pane_shows`).
* **Dark windows send more looks back.** The rest of what a pane mirrors still comes from the looks that go back by chance. If it is dark behind the window, those few make up most of what one sees, and each is far too bright. So each block of 8x8 pixels adds up how much light came through panes and how much came off them. In the next pictures, up to half of the looks go back there, as many as their share of the light. The noise of a dim window is a third of what it was (`cargo test -p ferron-light --test live a_dark_window`).
* **What mirrors show has its own motion.** While one walks past a window, the image of a sign in it glides over what is behind the glass. DLSS only heard how the things behind it move, and made a white bar of the word PHARMACY until the letters were large enough, for up to three quarters of a second. It can take a second motion for what shines, and its guide asks for that. A look that goes back from a pane knows how far away the next thing is, and so where its image seems to be, also if the thing or the pane moves. Lamps have such a look in every pixel. The others only go back by chance, so the rest of a block of 8x8 pixels takes the mean of what they found, by how bright it is. A ray of its own for each pixel gave the same letters, but took up to 0.5 ms longer in a bar full of bottles. The looks only note the mirror and what it shows, and the step that shades the picture works out the motion from that. Done by the looks themselves, it took 0.2 ms longer there. What metal mirrors has the same motion, and there it is the only one.
* **Bent mirrors move images exactly.** In a round mirror, everything seems to be just behind the surface, however far away it is. So the chrome around the windows of a car was a row of grainy dots while one walks past it, because DLSS heard that its images are as far away as in a flat mirror. Now the place on the surface that showed the same thing a picture ago comes from the law of reflection: three steps of Newton's method on the surface, whose shape follows from the normals at the corners of its triangle. Zimmer and others follow longer paths in the same way [658]. On a ball of silver, the motion was off by 277% of the way that an image goes. With a single mean curvature it was 4.3%, because a mirror that one looks at from the side bends more in one direction, and now it is 0.1% (`cargo test -p ferron-light --test changes what_a_round`). For lamps in flat panes and for everything in silver it is exact, and for other things in panes it is off by more than 0.2 pixels in 1% of a picture (`what_is_mirrored`). In our test of DLSS, fine strokes in a pane keep all of their contrast, and without that motion 65% (`a_sign_in_a_pane_stays_readable`).
* **A look through glass chooses the fog that one sees.** A pixel gets the light of one place in the fog on its way, in front of the window or behind it. It chose by how much of each gets to the eye, as if both were equally bright. But behind the coloured windows of a dark church, fog in the Sun is a hundred times as bright, so one pixel in 20 had all of the light of the window, and its glass was a blur. Now it also chooses by how bright the cells in the air are there. In a dark hall, that takes the noise of such a window from 1.7 times its light to 0.5 (`cargo test -p ferron-light --test hazes fog_shines`). While the eye walks, cells of another size take over out there. In the first picture, nobody has asked for those yet. In version 0.44.0, such fog seemed to be dark then, hardly any pixel looked at it, and a part of the window went out for a picture. Now the cells before them tell how bright it is, and where none does, half of the looks go there. On a way of 15 m to that window, the noise of the worst picture went from 4.5 to 0.8 (`cargo test -p ferron-light --test hazes a_window_does_not`).
* **Blurred rays keep their colours.** Thick glass sends each colour another way, so a ray went on with only one of them, four times as bright. For what the eye sees through the glass that has to be. But a ray from a matte wall stands for light from everywhere around, and its colours come together again on the wall. Such rays made green and orange spots there. Now their colours only part if the glass parts them by more than the ray is blurred. On a floor before a thick pane, the worst pixel was off by 6.6 times its light, and now by 0.16 times (`cargo test -p ferron-light --test live a_floor_before`).

**Nothing blinks when the eye moves.** While one walks through a room, smaller cells take the place of larger ones all the time. Each began with nothing, so for some pictures a few photons and rays decided how bright it was. DLSS makes calm pictures out of noise that is new in each pixel, but not out of whole patches that come and go. Now there are five rules against that:

* **A new cell begins with what others know:** the larger one that was there before it, or else a smaller one, and in the air also those beside it. That counts as much as 32 pictures of its own from a larger one, and 8 from others. If someone jumps closer to a wall, parts of the first picture are off by 4% instead of 10% (`cargo test -p ferron-light --test live new_cells`).
* **One heavy photon isn't a fact.** Of a photon that brought most of what a cell knows, only so much counts that nobody would notice it, until about six like it have come [203]. Something that shines needs more than that. A wet road mirrors the light of a cell as a spot, and one photon has exactly one direction, so the cell seemed to be lit by a sharp beam. Up to version 0.43.0 that was a blob of light on the road for two pictures. Now a cell with few photons doesn't believe that its light is sharp. Up to version 0.44.1, a single photon still made coloured spots on walls and curtains that had just come into view, for up to a second, and there were five reasons for that:
  * On surfaces, it could be five times as bright as what looks white. From version 0.44.2 to 0.45.0, that was only so where the eye rests and a cell remembers more than 64 pictures, because dark corners get a part of their light that way. Now cells on surfaces share such photons, and one that is still left over may be no brighter than 0.3 times white. In the air, nobody shares them, so there it is as before. With 0.3 there, too, a hall in fog lost 4% of its light (`make card-test`).
  * Between the folds of a curtain, a photon lands on the same cell twice or more, and only the brightest of these times counted as heavy. A cell with 127,000 lux had them from one photon, but seemed to have them from two, and a yellow patch stayed on the curtain for 50 pictures. Now all that a photon brings to a cell counts as one, except for the first place where it lands, which another pass does (`a_photon_that_comes_back`).
  * Two or three heavy photons weren't believed, but only one of them was left out. Now a cell counts how many are about as heavy as the heaviest one.
  * Varnish and gloss show light from behind glass as a glint, which is far brighter than the same light on something matte. So there, a photon without others like it doesn't show at all.
  * A small cell that takes over from a larger one takes over its heaviest photon, too. That wasn't made smaller with the rest, so it seemed to bring four or eight times all that the small cell had, and the cell was dark until others came. In fog, the air was 5% too dark while one walked.
* **Cells share what is heavy.** Into the corner behind a pillar, a window sends one photon in a few seconds, and that one brings hundreds of times what the cell there usually gets. The cell glowed in the colour of the window for a second or more, while one stood still and looked at it. The light is real: as many such photons come to all the cells around, only at other times. So a photon or a ray that would make its cell more than a tenth brighter is cut into 24 shares, which go to places around it. They go as far as it takes for no cell to get much more than it shows, but no more than 3.6 times as far as the cell is wide, and not around corners: a short ray looks whether the one place sees the other. Each cell gives another one as much as it would get from that one for the same photon, as in the rule of Metropolis and others [660], so nothing gets darker or brighter by it on average. In a hall with few photons, the cells had 0.91 times as much light on average as with 16 times as many. Most were too dark, and some far too bright: where 80 of 100 cells are darker, it was 0.30 times as much, and where 99 are, 1.99 times. Now these numbers are 1.00, 1.10 and 1.49 (`cells_share_a_heavy_photon`).
* **A ray doesn't trust a cell that knows little.** If hardly any photons have found the place where it ends, it looks for lamps from there and takes one more step.
* **What is as good as matte is matte.** On its second bounce, light from very rough shine (0.5 or more) counts as part of the matte light. The few rays that went on from such shine each stood for many. And where photons have already brought the light of lamps by way of shine to something matte, rays no longer look for it a second time. On a polished floor they still do, on the first shiny thing that they meet, because one mean direction can't say what the floor shows of that. So a cell also counts how much of its light came by way of rough shine, and leaves that out where such a ray finds it.

The second rule has a price. Where most light of a place comes in few photons, a part of it stays hidden, which is always missing and never too much. In the choir of the church at dusk, whose light comes from a low Sun through coloured glass, the picture is 1.8% too dark instead of 0.7% ([measured](benchmarks.md#places-made-in-code)).

**No number may run over.** Photons add their light to cells as whole numbers, because only those give the same sum in any order. A 32-bit number has room for four billion steps. With steps of one size for all cells, a normal lamp in a small shade on a dark night, or the Sun on a field a few hundred metres away, was more than that, and the number began again at 0. So the step of each cell follows from its size, from what looks white, and from what it usually gets.

**Light that glass and mirrors bring together** can't be found by rays from the eye, because the way back to the lamp is too narrow. Only photons find it, and that is why lighting with photons looks different from lighting with rays. It lands in cells of its own that are 2.5 pixels wide, each inside one that is eight times as wide. The small one counts as much as it has photons, and the large one for the rest, so that no light is lost where few of them fall. One heavy photon doesn't make a bright spot by itself: a cell is believed from about six of them on, in the spirit of [203]. Each cell also knows from where this light came and how much the directions differ [202], so rough varnish shines in it.

**Guides** know from which of 256 directions light comes to a part of the world a few cells wide, and which of its lamps send photons straight there. Rays go there more often [195, 196], and most shadow rays go to those lamps. In a hall with 120 lamps, that is what keeps the noise low. They are eight cells wide, and the 32,768 of them go to the places that rays ask about. Guides of half that size had 1 to 2% less noise in some rooms, but took 0.1 ms more.

Directions alone miss small things. Each of them is about 13° wide, and the shade of a lamp or a patch of sunlight on the floor is in another direction from each place that a guide covers. The few rays that did meet it were very bright, and DLSS made a faint mesh of dots out of them on even walls. So a guide also knows up to 16 **spots**: blocks between a sixteenth and an eighth as wide as they are far away, from where the most light comes. A ray to a spot goes there from the place where it starts, in the spirit of Ruppert and others, whose guides know how far away their light is [508]. The more of the light a spot sends, the more rays it gets. Longer lists made more noise, because they take rays from the directions, and so did chances by the root of the mean square, as directions have them. A ray that meets a lamp shade, a curtain or a leaf looks for light on both sides of it, mostly on the one that is brighter as far as the cells know. All of this only changes where rays go, and each counts by its chance, so the light stays the same ([measured](benchmarks.md#lighting-for-games)).

**Changes.** What cells remember must not stay behind when a lamp goes out. So each photon of a lamp that changed carries what it brings now and what it would have brought before. The part by which that differs has little noise, and corrects the memory at once (after Schied and others, who do this for pictures [201]). But in one picture, all photons that a cell gets may come from the lamp that changed, while another one lights it most of the time. A piece of wall beside a small bulb got a single photon of the Sun as that came out of a cloud, and from then on, all its light was 110 times as bright. For two seconds, every ray that ended there made another wall orange. So if the photons of this picture brought less before than usual, up to four others that didn't change count with them, or one if there is less light now. Where one lamp of two gets a hundred times as bright, parts of the picture were up to 76% too bright, and now 5% (`cargo test -p ferron-light --test live a_lamp_does_not`). Lamps that flicker all the time have a short memory of their own, and so has all light that came off or through something that moves. When that thing stops, its light goes over into the long memory at once. Three pictures are too short where photons are rare: one of them that the ripples of a pool send to a far wall is a bright spot in the colour that the water has given it, and gone again soon. So a cell shows such light at once only where three photons or more come in that time, as heavy as the heaviest one. Four that land together because glass has parted their colours count as one. Below that, the light goes into the long memory, bit by bit, as the photons get fewer. Light follows what moves more slowly there ([measured](benchmarks.md#lighting-for-games)). Where such light is more than 2% of all, the rest gets a memory of eight pictures, too, to be ready for that. The ripples of a pool send a photon to nearly every place around a house now and then, so without this limit, all of the house had more noise than it needs. Where a door opens or a shadow falls, a cell notices that its last six pictures differ from the rest by more than the noise explains, and forgets.

**The sky glides.** A cloud that goes by changes all light out of doors in a second or two. A game can't make a new `Sky` for each picture, and with one every two seconds, the light jumped. After a jump, all cells in fog began anew at the same time, with a few rays for each, so blocks of fog were too bright or too dark by 11% on average, and single ones nearly three times as bright. Now one makes a sky for every few seconds, and `World::set_sky_between` goes over from one to the next in between. The clouds drift on in each picture, and the light goes over evenly, also that of the fog far away. If cells only waited for new light, they would be late: the light in a yard with fog was 10% too dark while the Sun came out. If they forgot, there would be blotches again. So each cell knows which part of its light comes from the Sun, once for what its rays found and once for its photons, and makes what it remembers brighter or darker by as much as the sky and the Sun have changed. Fog has cells that a picture only wants now and then, so they make up for the last 128 pictures. A cell forgets as much as its light comes from another part of the sky than before, or was too faint to tell. All that also goes for a Sun that comes out or goes away within a few pictures. Up to version 0.43.0, a change by more than a quarter was left to the few photons that a cell got in that picture. And a cell that nothing had wanted since the cloud came could rest in the next picture, as cells do when little changes. Then it forgot that it had missed something, and only got darker as new light came. So single spots flashed after a cloud, and the room was up to 11% too bright. When the Sun gets ten times as bright within two seconds, or as dark again, light in the yard and in a room with a hole in its roof is right within 1%, and within 1% in the room when that takes a single picture (`make card-test`).

**Rays** go through [`ferron-gpu`](#sharing-a-gpu-device), in one of two ways with the same results: by the hardware for ray tracing, or by a tree of our own [211] that works on every card. Leaves and fences are pictures with holes, and both ways see through them. The hardware knows where a triangle is to about a ten-millionth of its size, and a ray that starts on a very large one can meet it again. On an RTX 4080, that took 7% of the light from a floor of 2 km. So each ray starts as far off its triangle as numbers of 32 bits can be wrong there, after van Antwerpen [219], but with a simpler bound that we measured: with three quarters of it, none of 34 million rays met its own triangle. `make card-test` checks this on a card, because lavapipe is more exact.

**Every run is the same.** Threads on a graphics card do things in any order, so light is added up in whole numbers, cells know their place by their key and not by when they came, and all random numbers follow from the pixel, the photon and the picture. That also holds where something runs out, because most large places want more guides than there are, and more lamps for some of them than one can know. If the first thread to ask got the last place, each run would have other noise. So what is new only asks, with a number that doesn't depend on when: the key of a guide, or how bright a lamp is. The largest number gets the place, and has it from the next picture on. Tests check that two runs give the same bytes, in a plain room, in fog and under 100 lamps. Two things are left. A table of cells that is nearly full leaves out other ones in each run. And while an RTX 4080 gives the same whole pictures in most runs, for some seconds it can round the last digit of the light of about 10 in 230,000 rays in another way, from the same numbers. We don't know why. From there on, the noise is another one, but not the light.

**The eye** (`Sight`) makes a picture for a screen from light that spans a factor of a billion. It gets used to how bright it is, by the luminance of what light falls on. It gets used to the colour of the light by as much as people do [215], so that a room with warm lamps stays a little warm. Light spreads in it by the equation of the CIE for an eye of 30 years [212], so lamps at night have the glow that they have for us. Denoisers hold no more than 65,504 cd/m², and the wires in bulbs and the Sun are up to 20,000 times brighter. What is cut off there glows, too, because the glare also reads the light from before the denoiser. It does that only where the denoiser made something brighter than any surface in this light: 20 times as bright as white, but at least 3,300 cd/m² and at most 52,000. By day, a ray that finds the Sun by chance is thousands of times brighter than that, and the denoiser removes it. Up to version 0.43.0 the glare brought each of them back, as a white or coloured dot on walls, grass and glass. Curved chrome shows a lamp in a hundredth of a pixel, and only one look in a hundred meets it: all of its light in one picture, and none in the next ones. So the glare is that of the last tenth of a second, which is as long as an eye sums light in the dark [501], and it goes with the picture when the eye turns or walks. The wire of a bulb is thinner than a pixel, too, and its light is most of what is cut off: each picture finds it in none of them, or in up to three. A mean of a tenth of a second still goes up and down by a sixth of that. So where nothing moves, this part of the glare is the mean of a second, as long as the denoiser still shows a lamp there (`the_wire_of_a_bulb_glows_without_flicker`). What moves by itself has the glare of now, and so has what comes out from behind something nearer. Otherwise a lamp that flies past would leave a trail of light. The eye tells the last one by the depth, but the looks of some pictures pass beside a bulb, and then the depth is that of the wall behind it. Up to version 0.45.0, it forgot the glare each time that happened, so bulbs flickered all the time, most of all in mirrors and far away, and even while nobody moved. Now the depth only counts where the denoiser shows no lamp and the eye moves, which it does when things that rest move in the picture. That a place itself rests isn't enough: a wall far away does that while one walks, and a lamp in front of it left its glow behind (`lamps_that_move_leave_no_trail`). The image of a lamp in a window did leave one up to version 0.44.4, because it glides over the glass, and the eye only heard how the glass moves. Now it also knows how images move and which part of the light around a place is an image (`Look::mirrored_motion`), and the glare of images has a mean of its own. We first let it look at both places where a light could have been and take the one that was more like now. That collected the glare of the sky between the leaves of a tree, and after a turn the tree was behind a white veil. To tell what belongs to what, the eye looks two pixels around each place, because denoisers blur the edges of lamps. Below a few cd/m², colours fade and turn blue as rods take over [213, 214], but not those of a lamp that is bright by itself. AgX [218] brings the rest to what a screen can show.

**Pictures on surfaces.** Rays of the live light see them as sharp as a pixel does, however rough the surface is that they left. Wider rays had less noise, but they saw the mean colour of a whole window at once, and behind it, all light had the wrong brightness.

**The exact tracer** (`Reference`) lives in the same crate, with the same world, materials and lamps, and none of the shortcuts: it follows paths from the eye and takes light wherever they find it. Everything above is measured against it, in a room at a time, as a part of `make test` and in the [benchmark](benchmarks.md#lighting-for-games).

| Test | Result |
| --- | --- |
| A thing that reflects everything, under a sky that is the same everywhere, can't be seen (exact) | within 0.3% for ten kinds of surface, and 0.8% for solid glass |
| A ball of 10 cm that shines, at 0.1, 0.4 and 2 m (exact) | 0.9%, 0.3% and 0.04% off |
| The Sun and the sky on a floor (exact) | 0.01% off |
| Light that goes straight through coloured glass (exact) | 0.04% off |
| Light of the sky to the ground under 1 m of coloured water and back up, against a formula (exact and live) | 0.1% off |
| A paper ball with a lamp of a million lumens in it, 2 cm from a wall, against a formula (live) | 0.9% off with cells of a few millimetres, and 0.2% with ones as large as the ball |
| A closed box whose walls all shine and reflect 20%, 50% or 80%, against the sum of a series (live) | 0.01%, 0.02% and 0.08% off |
| The one with 50%, with its lower half full of something clear that doesn't bend light (live) | 0.06% off |
| A room with every kind of surface and lamp, against the exact tracer (live, on lavapipe) | 0.5% less light as a whole, squares of 8 pixels off by 2.4% on average and 14% at most |
| Two rooms on one floor, with a thin wall between them that goes through the cells, and a lamp in one (live) | 0.1% of its light is in the other room |
| A lamp that is turned down to a tenth (live) | there is 9% of the light in the next picture, and 11% on average in the eight after it |
| A box that is put around the lamp, without telling anyone that this changes the light (live) | less than 0.1% of the light is left after 30 pictures |
| The light under a glass ball that moves with 0.6 m/s (live) | 4% less than at rest, 5 cm around its bright spot. With one memory for all light it was 81% less |
| Two runs (live) | the same bytes |

What else we considered:

* **ReSTIR** and what came after it [133, 134, 135] keep good paths from picture to picture, instead of light on surfaces. They are the best known way for light that rays from the eye can find. Guided ReSTIR FG+ [134] also begins with photons. Its paths belong to pixels, so light that is out of view for a moment has to be found again, and what glass brings together needs a memory of its own there, too. We chose cells because they hold both, and because their mean is the right light, which can be checked. We haven't built it to compare.
* **Probes and cascades** as in many games are cheaper, and need fewer rays. They hold light for a point in the air, not for a surface, so it leaks through walls and misses small things. None of them has patterns behind glass.
* **A network that learns the light of a world while it runs** is a promising way to hold more than matte light. It takes a card much time to teach it, and it is never quite right, so it can't be checked as well as a sum.

What it can't do or gets wrong:

* Cells blur what is finer than they are: the edge of a bright spot on a wall that one sees in a mirror, or a thin shadow in light that already came back from something.
* The 12 rays of a new cell can miss a small corner that is cut off by a wall. A test with a lamp behind a wall that goes right through the cells finds 0.1% of its light on the dark side, and 0.9% without the lines.
* The sky counts for cells through one ray for each of them, so its light in dark corners takes some tenths of a second to come to rest.
* Four bands can't tell apart two lamps that look the same but have other spectra, such as sodium light and an orange LED.
* Light isn't polarised, and doesn't interfere. `ferron-photons` [has scenes for that](#light-as-a-wave-ferron-photons).
* Colours that glass bends less than about half a degree apart go on together. So the edge of a lens has no coloured seam.
* A guide knows 32 lamps and 16 spots. Where more of them light a place, it knows the ones that send most, and rays find the others by chance. We tried to let the rays of pixels tell it what each lamp brings, instead of photons, and the light of a street at night got 8% noisier.
* DLSS still makes a trace of the mesh where a place gets most of its light from things that few rays meet, as in the bar of the street. It is about half a step of 255 there.
* A lamp that two panes mirror back and forth is still found by chance, and so is one that a bottle mirrors. In a bar full of both, such an image flashes for some pictures once in a few hundred. In car windows, paint and shiny window frames, the image of a lamp can come some pictures later than it should, and its brightness wavers.
* What car paint and a wet road mirror goes by the motion of the surface. We gave each pixel of them a ray to find out what it mirrors, and the street had as many sparkles and looked the same.
* Shapes and pictures can't be taken out of a world again, only things.
* A cell knows one mean direction for the light that glass and mirrors bring to it. Where uneven windows light a polished floor from several sides, or at a grazing angle, its shine has the wrong shape. The wet road before the headlights of a car, which are behind glass, shines only about half as bright as it should. That also makes one of 124 views, the stalls in the choir of the church in the evening, 9.3% too dark as a whole. 1.5% of that is from cells with few photons, which don't believe that their light is sharp. To widen the shine across the light by what the angle needs brought back 0.5% of that, but made other views of the choir worse.
* Light that is caught between two things which are closer to each other than a cell is wide gets into the cells around them. So no lamp should shine at a wall right behind it. The flat lamps of the pool did that, 4 mm before the tiles, and from 8 m away the water was 29% too bright. Now they shine to one side only.
* In fog, the same happens to the light right beside a lamp, closer than the root of its area, because only cells know it there. A lamp of 10 cm, 2 m away and just outside of the picture, made the fog in it about 30% too bright, and one of 4 cm by 6 to 9%.
* Where the Sun gets ten times as bright or as dark from one picture to the next, fog is about 10% too dark for a second.
* A dark hall in fog is up to 7% too dark for an eye that rests, because DLSS trusts light less that few rays bring ([measured](benchmarks.md#lighting-for-games)).
* Lamps don't light fog outside of the ball around the whole world. One notices that only at its edge, or if there is nothing but a lamp in it.

### Haze in games (`ferron-light`)

`World::set_haze` fills the air with fog, dust or smoke. Beams from windows, lamps and torches become visible, and what is far away fades. Haze has no shape of its own: up to one height it is the same everywhere, and above, it gets thinner. It says how much light it sends elsewhere and swallows on a metre in each band, and how large its drops are. `Haze::fog` takes the distance at which one can just see something, by the rule of the World Meteorological Organization [494], and `Haze::of` has the colours of dust and smoke by the formulas of Mie, like [the sky](#the-sky-ferron-light).

**Where drops send light** follows from how large they are, by the formulas of Jendersie and d'Eon [495], which join two older ones [496, 497]. Drops of fog send most of it on within a few degrees. A photon that turns so little still goes where it was going, so haze counts in two ways:

* What an eye looks through is as thick as it really is. That is what one can see through fog, and it is exact.
* For light on its way to other things, the part that goes nearly straight on counts as if it had met nothing (delta-M [544]). For drops of 15 µm, photons then meet half as many of them, and light arrives in the same places. What this turns by a degree or two is put back where one can see it: as the glow around the Sun and around lamps, and as a blur on things behind fog. On a long way through fog, light turns a little several times, and the glow gets wider with each. Counting only the last turn made fog a few degrees beside a lamp a tenth too dark, 40 m away where one can see 60 m. So the lobe is wider the more fog the light has come through, by a number that is fitted to the sum over all turns.

**The steps of a picture** go on as before, and each knows haze:

* **Haze** comes after what one sees. On the way of each pixel's ray, one place gets a shadow ray to the Sun, and one gets a ray to a lamp. That one is the best of three, on lamps that this part of the picture knows (more below). More places took longer and made no picture less noisy. By day, nobody could see what a lamp sends through fog. So of the rays that would bring less than 0.5% of what looks white, only some are followed, and each of those brings 0.5%. Large drops turn a part of the light of the Sun by a few degrees, so a ray to the Sun gets such a direction by chance. If that was just the one of the eye, where drops send a thousand times more light than elsewhere, the pixel was a bright dot, and the sky over the terrace had dozens. So half of those directions are chosen by where the eye would see most, and both kinds count together [278]. All other light there comes from a cell in the air.
* **Photons** meet haze on their way, and turn or go on. On each piece of their way they leave light in cells of the air: lumens times metres, which over the volume of a cell is the light in it. This is the estimate by the length of paths [498], and it has far less noise than counting where they turn. A photon that leaves the world goes on through the fog out there, and some come back.
* **Cells in the air** are four times as wide as those on surfaces, but no wider than a tenth of the way between two drops that matter, because light from above and below would mix in them. Far away behind fog they can be wider. Large cells are made of whole small ones, and the middle of a cell says how large it is. When each place chose by its own distance, light got lost along every line where larger cells begin. A cell that a wall cuts belongs to the side from which it was asked for, so light doesn't leak through walls. How much of such a cell is free, two short rays find out in each picture, always to other places in it.
* **Light through glass and off mirrors** gets smaller cells of its own at the same places, as on surfaces, so that beams stay sharp. By day, nearly all fog around a house gets a little of it from some window, and it had a second cell everywhere that nobody could tell from the first. So a photon only asks for one by chance, and more often the larger its part of all light there is. All others count in the large cell. That took 1.8 ms less for the terrace of the house in fog of 60 m.

**Lamps in fog** are the hardest part of it. Drops send light on within a few degrees, and what falls on them gets stronger with the square of how close the lamp is. So nearly all of what a pixel sees of a bulb comes from the short piece of its way that passes right beside it. Each pixel used to ask the guide of a random place on that way for a lamp. Most of those places are closer to other lamps, so the bulb came once in ten thousand pictures, and then as a flash of up to 65,504 cd/m². Six things together end that:

* **Each part of the picture has a list of lamps**, 40x23 for all of it, each at least 16 pixels wide. In each picture, 32 rays of a part ask the guides at a place on their way which lamps shine there, and work out how bright each of those would make the haze between the eye and what is behind it. All other lamps of the world take turns, and count a tenth, because they may be behind something. The brightest 32 stay. By day, when nobody would see them, a list gets a turn only in every fourth picture.
* **What rays bring counts, not guesses.** How bright a lamp could make the haze is only a guess. When the eye passed a long neon tube behind a car, or one across the street, that guess was up to 300 times too high, because the tube could be anywhere on its length. So 99.6% of the rays of a part went there and brought hardly anything, and it was a dark square in the fog until the eye had gone on. Now one pixel in four counts what its ray brought, for the lamp that it asked. A list goes by that, and all guesses together get no more than a third of the rays. A tube behind a wall made the fog before it 3.9 times as noisy, and now 1.3 times (`cargo test -p ferron-light --test hazes a_tube_behind`).
* **The place on the way** follows from both reasons at once: how strong the light is there, and how much of it drops turn to the eye. The first turns a sum along the way into one over the angle around the lamp [146], and in that angle, both lobes of the drops have a formula that can be turned around, in the spirit of [657]. One place in five just follows the haze.
* **A ray the other way around.** Right in front of a neon tube, the lobe of large drops is much narrower than the tube, and few places on it are inside. So half of the pixels also send a ray from a place in the haze along that lobe, and see which lamp it meets. Both ways count by their chances together [278].
* **Right beside a lamp**, closer than the root of its area, no ray looks for its light at all. All photons start there, so the cells in the air know it better.
* **Rays that fog turns right beside a lamp** on their way to a surface don't count its light. Photons bring that to the surface, as they do with light that glass bends.

A bulb beside the view, among 16 brighter lamps, had a noise of 8.5 times its light with single pixels 3,300 times as bright as usual. Now that is 1.3 times and 71 (`cargo test -p ferron-light --test hazes a_lamp_beside`). In the street of the examples, all of this takes 0.2 ms.

**A cell knows from where its light comes.** Fog looks brighter towards the Sun than away from it, and a mean over all directions would lose that. A table of directions for each cell would cost too much, so it keeps 15 numbers for the light that its rays find: the means of all harmonics up to the third order. Haze sends these on by its own harmonics, which is exact. The third order matters, because it says how sharply the sky ends at the ground. All finer orders go on like a lobe does, as much smaller each as the third is than the second, and that lobe lies where these two are largest. That isn't the mean direction: in thick fog under a low Sun, more light comes from above than from the side, but the brightest part is still next to the Sun. For light that photons bring, a cell knows the main direction and the first three orders around it. Eight numbers were less right: the third order was a guess then, and fog just above the horizon was a tenth too dark.

**Rays go where they count.** Fog sends light nearly straight on, so what comes from behind a cell, as the eye sees it, can count 60 times as much as what comes from the side. When rays went there only by chance, each one that did was a white spot of half a metre that took a hundred pictures to fade. So half of the rays of a cell in the air go around that direction, and the others where the cell's guide knows light, or anywhere. Both kinds count together [278]. That halves the blotches in a church in fog of 15 m, and takes no time. It also makes the light more right, because what cells know about directions counts wrong when it comes from a few rays: on the other side of a low Sun, fog was 13% too bright, and now it is 2%.

**One ray must not make a lamp.** White and coloured glows of half a metre came and went in a church in fog, somewhere else in each run, and each took two seconds. Each was a cell in the air one of whose rays had found something very bright. Three things make them rare:

* **The Sun is blurred for rays from the shade.** Fog sends light nearly straight on. So a ray that had come out of the hall, and that fog had turned to look right past the Sun by chance, found 45 times as much as others. That was most of the noise. Such a ray now sees the Sun as if haze turned that light once more. It makes the church 1.3% darker. In open fog, every ray meets the Sun at each turn, and that is simply what it looks like around the Sun. Blurred there, too, it was 15% too dark, so only rays that haze first turns in the shade do that (`make card-test`). The mean over all ways to turn as often as the ray did has less noise still, but takes 3 to 5% of the light, because rays that turn towards the Sun also get to places with more of it.
* **A place takes the light of a cell up to a whole cell away**, and not only half of one.
* **A ray without others like it counts less**, as photons do: alone, it makes a metre of fog at most an eighth as bright as what looks white. That takes another 1.3%. Cells on surfaces have the same limit, but only for their first 16 to 48 rays, because one for good took 5% of the light. Where the eye has just jumped to another place, all cells are new, and a foggy room was a third darker for half a second. So for the first one or two seconds there, all rays count. Until version 0.44.1, there was no such limit, and while the eye came closer, a ray could count as much as 25 others: new cells begin with a small part of their surface, and the ray stood for all of it (`no_ray_counts_like_many_others`). Such rays put green and blue spots on white walls and curtains that had just come into view.

**The sky next to the Sun** counts as light of the Sun ([why and how](#the-sky-ferron-light)), so hardly any ray finds a place that is much brighter than the rest of the sky. But a Sun close to the horizon still has its glow in the sky, and so do pictures of a sky that a game brings. In fog, a ray that found such a place would light its cell for hundreds of pictures. So for these rays, each direction of the sky is the mean of a square of 3°, which is less than fog turns them by.

**Fog must not look at itself.** A ray that a cell in the air sends out could end at another cell that already knows its light, as on surfaces. But where fog turns light many times, whatever one cell got wrong comes back to it from its neighbours, and larger, because it counts most in just the direction from which it came. In fog of 15 m, pictures of the same place were 1% too dark in one run and 14% too bright in the next, with patches that stayed for hundreds of pictures. Leaving out such rays, or trusting them less, makes fog up to 50% too dark, for the same reason. So all rays go on until they find the sky or a surface. Eight runs are now within 0.5% of their mean. This hardly takes longer, because most rays are out of the fog after a few turns anyway.

**The fog of a whole valley** can't be filled with photons. Beyond the world of a game, haze is the same in each direction, so its light is known without them: by discrete ordinates [499], in the form with one small matrix for each order [500]. The processor solves that in a few milliseconds when the haze or the Sun changes, and writes a table of the light at 12 heights in 1,024 directions. Rays that leave the world end there.

**Fog lies on a ground.** With `Haze::down_to`, there is none below a height, and `World::lowest` is a good one. Beyond the things of a world, the ground then is as bright as the sky shows it under the horizon, but times how much less light gets to it through all of the haze. The table knows that ground, by a second small matrix for each order. Without one, there is haze below for ever. White fog doesn't swallow light, so it shone from there like snow, and brought 14% too much light of the sky into a church in fog of 60 m, whose lawn is only 120 m wide.

**The heights of the table** used to be spread evenly over the world. A house with hills around it is 10 km wide, so there was one height in the clear air above the fog, one deep below the ground, and the rays took a mean of both. Now the heights go by how much haze there is up to them, closer together near its top and near the ground. Between two of them, the light is right within 1% on average for fog, and 2% for smoke.

**Nobody pays for haze that isn't there.** Even asking whether there is any took up to 0.5 ms of a picture, so shaders know nothing of it until a world has some for the first time. Making them takes a driver up to 9 seconds on a device that has never seen them. With `Live::set_waits(false)`, a game goes on without haze until another thread has them ready. The same is true for velvet, thin films and other rare surfaces. An empty haze at the start prepares them.

| Test | Result |
| --- | --- |
| White haze that swallows nothing, over white ground under a sky that is the same everywhere, can't be seen | within 1% for drops of 0.03 to 30 µm (exact), and 2% (live) |
| How much of a lamp is left behind fog that gets thinner with the height, against a formula (exact) | within 0.3% |
| The glow around a small lamp, against a sum over the way (exact) | within 3% |
| Light in a layer of fog that goes on forever, over a ground or not, against millions of random walks | within 3% for each direction, and mostly 1% |
| How much darker the ground is under fog and smoke, against random walks | within 1% |
| Pictures in the open and in a room, in fog of 15 m, 60 m and 1 km and in smoke, against the exact tracer (live) | [within 1% in most cases, 3.7% at most](benchmarks.md#lighting-for-games) |
| Narrow views in fog of 60 m, against the exact tracer (live): the glow of a lamp 40 m away | 3% too dark |
| The same just above dark ground, under an even sky | 1% too bright |
| The same with a Sun 10° high: beside it, there behind glass, and on the other side of the sky | 3% and 3% too dark, and 2% too bright |
| A game that doesn't wait for shaders | the picture goes on without haze, and then has it |

What it can't do or gets wrong:

* In smoke so dark that it swallows a third of the light it meets, what comes from the side or below, where it is faintest, can be 10% to 25% too bright.
* In fog of 60 m, a church that only gets light of the sky is 7% too bright, and a street at night 6% too dark.
* Single cells in the air differ by up to 10% from the light that belongs there, and take hundreds of pictures to change. On the whole, that evens out.
* Where the light in thick fog comes from a small window, patches of it are a quarter too bright or too dark for the first 100 pictures, and a tenth after 300.
* Haze has no shape. [Smoke](#smoke-and-fire-in-games-ferron-light) does.
* Shadows of clouds with a depth fall on the ground, but not into the fog far away.
* The ground beyond a world is flat, and as bright as the sky shows it, whatever the land in the world is made of. A ray that has gone through so much fog that hardly any light would come straight back ends in the table, also within the world.
* The exact tracer stops paths after 4,096 turns. In haze that swallows nothing and never ends, that leaves out a little light.

### Smoke and fire in games (`ferron-light`)

`World::set_smoke` puts smoke with a shape into the world: a box, turned and stretched in any way, with a grid that says how much is where, and how hot it is. There can be fog everywhere at the same time, which is made of something else. A place in both sends each kind of light on in its own way. `Stage::pour_smoke` fills the grid from a buffer on the graphics card, such as that of `Smoke` in `ferron-fluids`, so a simulation never leaves the card. This crate knows nothing of the other one, only how a number of the buffer becomes an amount or a temperature.

**Light meets smoke** as it meets fog: beams show up in it, it throws shadows, and photons light it from all sides. Rays go through its grid in steps of two cells, and those of the eye in steps of one. What an eye looks through is exact, and light on its way elsewhere counts what goes nearly straight on as if it had met nothing, as in fog.

**Fire is smoke that is hot enough.** What takes light away gives off as much as a black body with its temperature, times the part that it takes [505]. So flames need no picture and no lamp: soot at 1,400 K is orange because black bodies are, it shines the more the thicker it is, and a flame without soot is nearly dark. `Haze::soot` has measured numbers: a gram in a cubic metre takes 8.7 per metre of red light [502], more of blue light in proportion to one over the wavelength, and a quarter of that goes on elsewhere [503].

**The light of a fire** gets to things in three ways, and none counts twice:

* **Photons** start all over the flames, more often where they are bright, and bring light to cells as those of lamps do. The smoke that they come from can take them back.
* **Places that one sees** choose a bright place in the flames, and then count all of the fire on the line through it. How likely this direction was follows from adding up the brightness along the line (Simon and others [168]), so it can be weighed against rays that found the fire by themselves. Nothing gets too bright close to the flames, which is where one place at a time fails.
* **Places in mirrors and corners** take one place in the fire as if it were a small lamp, which has to compete with real lamps for one ray. The way above took 1.6 ms more in a church, and nearly all of that was for having its code in the shader, not for running it.

A fire flickers, so its light has the short memory of lamps that flicker.

**The camp fire of the studio** burns wherever there is level ground and room for it (`G`). Its air is a box of 1.6 x 2.4 x 1.6 m with 166,000 cells, in which [fuel burns](#fluids-ferron-fluids) above five logs. Its flames were tuned to what was measured above burning piles of wood: they take 0.75 to 1.3 per metre of all their own heat, and are 870 to 1,300 K hot on average [504]. Soot takes about five times as much of light as of heat from flames, because the waves of light are that much shorter. So ours take 4 to 7 per metre of light where they are thickest. A test checks this. The hottest cells have 1,540 K. How much fuel five logs give off was chosen by eye.

| Test | Result |
| --- | --- |
| Hot smoke at 1,200, 1,900 and 3,500 K, against black bodies behind a formula for its depth (exact and live) | within 1% |
| The light of a fire on a sheet, against a sum over all its cells (exact and live) | 1% to 2% less, most of which the smoke takes back itself |
| A fire in a room with a mirror and coloured walls, against the exact tracer (live) | 3% less when one looks at the fire, and 1% more on the floor |
| Smoke in front of a lamp, against a sum over its cells (exact and live) | within 0.2% |
| White smoke that swallows nothing, under a sky that is the same everywhere, can't be seen | within 0.5% (exact), and 2.7% (live) |
| Smoke and fog at the same place, against the exact tracer (live) | 2.7% more |
| Smoke from a buffer on the graphics card, against the same from the processor | the same pictures |

How right it is in larger rooms, and what it costs, is in the [benchmarks](benchmarks.md#lighting-for-games).

What it can't do or gets wrong:

* A world has one box of smoke, and what is finer than its cells is even.
* Nothing says how smoke moves, so a denoiser can leave a trace of flames that move fast.
* Air above a fire bends light in reality, and things shimmer behind it. Here, it doesn't.
* The blue at the foot of a flame is light of molecules, not of heat, and isn't there. Neither are sparks.
* The glowing coals don't burn down, and nothing else catches fire.

### The sky (`ferron-light`)

`Air` follows sunlight through the air of a round Earth once, for every height of the Sun, and keeps tables. A game then gets the `Sky` with its `Sun` for any moment by mixing them, in 0.2 to 0.4 milliseconds, or 0.8 with clouds. Nothing is painted: the blue of noon, the red Sun, the blue hour and the dark of a night without the Moon follow from what the air is made of.

**What is in the air.** Molecules by the U.S. Standard Atmosphere [537], which scatter as in Bodhaine and others [538]. Ozone by its measured cross-section [539] and its measured height [540]. Haze as OPAC describes it [541]: mixtures of small balls of soot, dust, salt and droplets, for the country, the city, the sea and the desert. What each ball does with light follows from the formulas of Mie [542], so the glow around the Sun has the shape that real haze gives it. A thin veil of acid lies 20 km up. The ground sends light back, too.

**How light goes through it.** Rays bend, so the Sun is flat and still visible when it is half a degree below the horizon. What the air scatters once is computed exactly for each direction. After that, light is scattered up to five more times, one time after the other [543]. At each height, the light from all sides is kept as spherical harmonics up to the sixth order, because the air can't make anything sharper from it. The narrow peak of haze straight on counts as light that was never scattered [544].

**Colours.** All of this happens at 16 wavelengths, with sunlight as it was measured in space [545]. They become the four bands of ferron-light at the very end. That matters when the Sun is low: 1° above the horizon, four bands from the start give 283 lux instead of 124.

**Why this way.** These were the choices:

| Method | What speaks for it | What against it |
| --- | --- | --- |
| Tables for all orders, Bruneton and Neyret [153, 400] | tested against measurements, small error | four-dimensional tables, and haze and air share one direction |
| Hillaire [154] | tiny tables, quick to change | light that is scattered more than once comes evenly from all sides, and is 7 to 13% off here |
| Fitted to a simulation, Wilkie and others [531] | all orders and polarisation, right at dusk | 0.1 GB of data for an eye on the ground and 2.2 GB for all heights, with one kind of haze |
| **Orders of scattering with spherical harmonics** (ours) | within 1% of the slow way by day, 2.5% at dusk, any kind of air, no data | 0.3 s to 1 s when the air itself changes |

Newer work agrees with parts of it: haze by the formulas of Mie, computed in advance, is what Schneegans and others [532] now add to Bruneton's tables. A network can make skies with clouds that look like photographs [533], but it doesn't know how bright they are in lux.

**Time and place.** `Moment::at` gives the Sun and the Moon for a place on Earth and a time, by the short formulas of the Astronomical Almanac and Meeus [546]. The Moon is a lamp with the brightness of its phase [547], including how much brighter it gets close to full [548]. Far from it, there is the glow of the air itself, brighter near the horizon [549], light of the zodiac [550], and the Milky Way as two bands and a bulge whose brightness was measured by Gaia and Hipparcos [551].

**Clouds** are a flat layer at one height that covers a part of the sky, or [heaps with a depth](#clouds-with-a-depth-ferron-light). Its lumps have the sizes of real ones, down to a pixel. Each piece is a flat slab of drops, and how much light a slab lets through and sends back is worked out once for light that is scattered as often as it likes, by adding and doubling [552]. Light that was scattered once keeps the exact glow of the drops, so thin edges shine around the Sun. Clouds take light from the Sun, light the ground, and get light back from it.

**Light right around the Sun** is a part of the sky for the eye, but not for surfaces. Drops send most light on by one or two degrees only. So behind the thin edge of a cloud, less than a third of the light comes straight from the Sun, and the rest from up to 5° around it, where the sky is thousands of times as bright as elsewhere. That place is so small that hardly any ray found it by chance, and each one that did was a bright dot on a wall: 11 of them in a picture of 64x48 pixels. It does the same as a wide and soft Sun, so that is what it is now. What the sky is brighter within 5° than at 5° counts as light of the Sun, as 16 rings around it with the same amount of light each. Photons and rays to the Sun choose between the disc and these rings, and a ray that meets a ring by chance counts together with them [278]. No light is lost and none counts twice: the picture has 1.000 times the light of the exact tracer, with less than one dot in ten pictures (`tests/skies.rs`). Shadows get as soft behind a thin cloud as they are in reality. When the Sun is lower than 5°, the rings end at the horizon, and below 1.1° there are none.

**Two ways to look at it.** The map says how much light comes from where, without what counts as light of the Sun. The world is lit by it, and photons and rays that go anywhere choose their directions from it. A ray that sees less than a pixel of the map (from the eye, through glass, off a smooth mirror) works out the sky in the shader instead, from the tables that the map was made of: 42 heights by 24 directions with eight numbers each (32 KB) for each lamp, and the glow of haze and drops over the angle from the Sun. The exact tracer does so for all of its rays. A mean over the pixels of the map gives the same light as such rays, but for the light right around the Sun:

| Sky | The map against a mean of what one sees | A single pixel, on average |
| --- | ---: | ---: |
| Noon, low Sun, dusk, full Moon, from a mountain | -0.20% to -0.03% | 0.12% to 0.18% |
| A night with stars and no Moon | -0.31% | 2.2% |
| Clouds by day, as a grey sky, red ones, and at night | -0.76% to +1.2% | 2.5% to 3.2% |

What a ray sees is a mean over its own width, so nothing flickers when the camera moves:

* **Clouds** have nine sizes of lumps, from noise with slopes that turn as the clouds get older [451, 461]. Lumps that are smaller than the ray are left out. In their place, the ray gets the part of the bell curve that would be over the edge, and how deep the clouds are there. So a cover of 40% stays 40% at every distance.
* **The Sun** is darker and redder towards its rim, by a formula that was fitted to measurements of the real one [462]. The air makes it flat, cuts it off at the horizon, and reddens its lower side. Its mean stays the light of the lamp.
* **The Moon** shows its phase and its dark plains, with the north where it is at that time. It is lit by the law of Lommel and Seeliger [463], and its dark part by the light of the Earth. The plains are 16 circles with the places and sizes of the real ones [464], so it looks right without a glass, and has no craters.
* **Stars** are the 1,630 brightest [465] as points with the colours of their heat [466], and spread over little more than a pixel. All others stay in the glow, so together they are as bright as before. `Air::with_stars` takes another list, such as one from `ferron-space`.

| Test | Result |
| --- | --- |
| The same air by following single pieces of light backwards, with nothing on a grid | mean error 0.5% to 1.0% with the Sun from 60° to 0°, and 2.5% at -3°, of which 0.3 to 2.1 points are noise |
| The published model of Wilkie and others [531] with its kind of air | mean error 1.3% to 2.2% with the Sun at 10° and above, 6.3% at the horizon, 8.4% at -4° |
| The sky over Ithaca, New York, on 27 May 2013, measured in 81 directions [534] | 6.5% to 11.4% mean error with the haze of a city at half its usual amount |
| Light on the ground by the formula of the U.S. Naval Observatory [535] | 0.5% above it with the Sun at 90°, 5% at 45°, 12% at 20°, 21% at 10°, 30% at 5°, and up to 80% at dusk (this formula goes through measurements of many days, and ours is a clear one) |
| Brightness straight up at dusk, measured at Paranal [536] | within 0.3 magnitudes from -6° to -15° |
| Colour of daylight | 5,700 K to 5,800 K with the Sun above 30°, and 9,000 K to 9,800 K for the sky alone |
| The blue hour | without ozone, the sky straight up at -5° has less than 0.7 times as much blue over red, as Hulburt found [553] |
| How deep the air is straight up at 400, 550 and 700 nm | 0.3604, 0.0971, 0.0364, where Bodhaine and others have 0.3603, 0.0973, 0.0365 |
| How much more air there is lower on the sky [554] | within 0.6% down to the horizon |
| How far the air lifts the Sun | 33.0' at the horizon, and within 4% of the usual formula [555] above it |
| The haze of OPAC at 550 nm | within 0.004 for its share of scattered light and its direction |
| Places of the Sun and the Moon | 0.006° and 0.007° from the examples of Meeus, and within 0.004° of NREL's algorithm [556] |
| Clouds lose no light | what goes through and what comes back add up to all of it within 1%, and match van de Hulst's tables [552] in the third digit |
| Night without the Moon | 0.00098 lux |

**What it can't do.** Light isn't polarised. Water vapour and oxygen take no light, which is little of what one sees, because their bands lie in the red. Rays from the eye aren't bent, only those of the Sun. There is one lamp in the sky, the Sun or the Moon. The other one is there to see, but lights nothing. Stars don't twinkle, and the live picture smooths away the faintest ones. There are no eclipses. Light of the zodiac close to the Sun is a guess. The flat layer of clouds has a guess for its sides, one Sun for the whole world, and no shadows of single clouds on the ground. The eye has to be below the clouds. At medium angles from the Sun, random walks find up to 29% less light in thin clouds than its tables have.

**How good a map of the sky is.** `Sky` is a square map. Light on the ground is the same within 0.1% with 65, 129 or 257 pixels on a side, so 65 are enough to light a world. They aren't enough to look at. The mean errors against the tables themselves, with the Sun at 5° (a map always has an odd side, because its folds then go through the middles of pixels):

| Side | 0.5° over the horizon | 1° | 2° | 4° | 8° | 0.5° from the Sun |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65 | 22% | 18% | 13% | 8.0% | 2.0% | 4.0% |
| 129 | 21% | 12% | 4.1% | 1.3% | 0.2% | 2.8% |
| 257 | 14% | 3.3% | 0.3% | 0.3% | 0.1% | 4.4% |

The last column was 51%, 34% and 12% while the map also had the light that counts as light of the Sun now.

So the picture and smooth mirrors don't use it. What they do costs 0.04 ms to 0.27 ms for 1920x1080 pixels that all see the sky, on an RTX 4080 (see [the numbers](benchmarks.md#the-sky)).

**Air between things.** The same tables hold how much light the air scatters towards an eye. A mountain 20 km away needs that, too: light that the way takes, and light that it adds. The shader could get it from a grid of 32 by 32 by 32 in front of the camera, made in each frame as Hillaire does [154], but with our orders of scattering in it.

### Clouds with a depth (`ferron-light`)

With `Clouds::tall` above 0, clouds have a flat bottom and heaps on it, up to that many metres. They hide what is behind them, one lights the other, and their shadows go over the land with the wind. The same clouds from straight below have the same places and nearly the same depths as the flat layer.

**What they are made of.** Real heaps have more and larger drops the higher one gets over their bottom, so how much light they take in a metre grows with the height to the power of 2/3 [490], and how deep they are grows with their height to the power of 5/3. The shapes are made up from noise [451], as they are in games, with lumps in space on their sides. The drops, and what they do with light, are the same as those of the flat layer: Mie's theory for all sizes together.

**How it was done before.** Games take steps along each ray and guess the light that was scattered often. Unreal adds a few weaker copies of the light that was scattered once [486, 487]. Nubis Cubed, for clouds one can fly through, derives it from how deep a place is in its cloud, and takes steps for 2.2 to 4 ms in each frame [485]. A network [488] gets within 1.6% to 3.5% of white of an exact picture with 1024x1024 pixels, in 5 ms on an RTX 2080, after it was trained for it. A grid of spherical harmonics that are kept from frame to frame [489] is closest to what we do, and was made for fog and clouds.

**What we do.** Light that was scattered many times changes slowly from place to place, so grids can hold it. All of it is worked out on the graphics card, a little in each frame:

1. A **plan** from above holds where clouds are and how tall, and a **table of sunlight** how deep the clouds are from each place towards the Sun.
2. **Two grids** hold the light, a fine one around the middle of the world and a coarse one for the rest, each with 128 by 128 by 20 cells. With the usual size of clouds, their cells are 100 m and 400 m wide. Each cell gathers light from 48 directions (24 that are right for even smoother light than this [492], and the same ones turned). It keeps it as spherical harmonics up to the second order, with one part for the light of the Sun and one for even light from above, so colours can change without gathering again.
3. Drops send most light nearly straight on. The grids count two thirds of all scattered light as not scattered for that [544]. Light that was only bent a little is added when the clouds are looked at, from a table by the theory of Goudsmit and Saunderson [491]. This is what makes thin edges shine around the Sun. For light that bends once by a larger angle and otherwise a little, there is a curve that was **fitted**: with it, even layers that are 1, 4 and 16 deep are as bright as they are for random walks. Heaps were not used for the fit.
4. A **picture of half the sky** with 1536x1536 pixels is made from the grids. Two finished ones are shown, and one turns into the other while the next is made. Rays of the eye, of mirrors and through glass look the clouds up there, and a small map that is made from it lights the world. The picture knows how far away each cloud is, so clouds are at the right place for an eye that isn't in the middle of the world, and go on with the wind between two pictures.
5. **Shadows** come from a map of how much sunlight gets below the clouds. All light of the Sun asks it: rays to the Sun, photons, and the exact tracer.

After 20 times the size of the largest clouds, everything repeats, so the clouds have no end at the horizon.

**How right it is.** Random walks through the same clouds with null collisions [493, 557] take no shortcuts. For heaps they are an independent check. Sunlight and even light from above by themselves, for 48x48 directions over the sky:

| Clouds | Sun, on average | Sun, within 20° of it | Light from above |
| --- | ---: | ---: | ---: |
| Heaps, high Sun | -5.8% | +2.5% | +0.7% |
| Heaps, Sun at 14° | -13.6% | -6.7% | +0.7% |
| Heaps, Sun at 6° | -29.6% | -22.1% | +0.7% |
| Thin heaps, high Sun | -2.5% | -1.7% | +0.9% |
| Nearly all of the sky, high Sun | +0.8% | -0.5% | +1.1% |
| Heaps, Sun behind the eye | -7.9% | | +0.7% |
| Nearly all of the sky, Sun behind the eye | -2.5% | | +1.0% |

For a single direction, half of the errors of sunlight are below 6% to 21%, of which the noise of the walks alone makes 6% to 19%. With the Sun at 6° it is 35% to 41%, against 24% to 25%. For light from above, it is 2% to 4%. Even layers that are 1, 4 and 16 deep are within 9% of the walks from everywhere, but for two views of the thinnest one, which are 16% and 28% too bright. The exact tracer of the crate sees the same clouds as the live picture, from the same pictures of the sky. So those two agree within 0.1% on average by day, and within 0.7% with the land and its shadows from a height of 500 m, but that says nothing about the light in the clouds.

**What it can't do.**

* The eye has to be below the clouds, and there is one layer of them. There are no beams of light below them.
* A low Sun lights clouds too little, as the table says. For the clouds, it is never lower than 6°.
* Storm clouds let too much light through: 26% to 28% more for layers that are 64 deep with a high Sun, and 66% more with a low one.
* The pictures are made for an eye in the middle of the world. From 1 km away, clouds are at the right places, but one sees the same sides of them.
* New light needs time. At 60 pictures per second, heaps have 74% of theirs after 5 seconds and 99% after 40, and towers of 2 km have 90% by then. When clouds appear or jump, all of it is worked out at once, which takes about 0.4 s for the first picture.
* Photons and rays that go anywhere choose directions as if the clouds were flat. That adds noise, but no error.
* It needs about 180 MB on the graphics card. Without a card, everything has a quarter of the detail on each side.
* The shapes are made up. Clouds don't rise or rain.

What it costs is in [the numbers](benchmarks.md#the-sky).

### Surfaces (`ferron-light`)

`Matter` says what a surface does with light, and the exact tracer, the live picture and photons all use the same shader for it (`matter.wgsl`). A surface has up to four layers. From above, they are fibres, varnish, the main shine, and a matte base:

* **The base** is matte, from smooth paper to the Moon (EON [467]). It gets the light that all layers above let through, and what they let out again.
* **The main shine** comes from many small mirrors (GGX, with the light that several mirrors send on, by Turquin's rule [468]).
* **Brushed metal** (`Matter::brushed`) has a shine that is drawn out across the lines [469], in one direction or as a picture says. How much of its light comes back is in a table, and directions are chosen as for even metal [144].
* **Thin films** (`Matter::film`), such as soap, oil on water, or the skin of hot steel. Light goes back and forth in the film, and each time comes out later. Its waves add up or cancel, so the colour depends on how thick the film is and where one looks from. We add these waves for both directions of polarisation. Their means over each of the four bands come from a table, as in Belcour and Barla [470], so it costs no more than any other colour.
* **Varnish** (`Matter::varnish`) is a clear coat with a shine of its own, which bumps below don't disturb. What is under it loses some of its own shine, because both bend light alike, and looks rougher if the varnish is rough, as in OpenPBR [471].
* **Velvet, peaches and dust** (`Matter::fuzz`) have short fibres that stand up, and are brightest at their edges. The light in such a layer is a fit to a simulation by Zeltner and others [472]. Their fit differs by up to 70% between the way there and the way back. We take the mean of both, which is alike by itself.

**Layers without a loss.** A layer lets a part of the light in and a part of it out again. For the matte base, the product of both over their mean is exact. For the shine, light leaves close to where a mirror would send it, so the mean has to be one between that of all directions and that of the mirror. Our rule for it is a fit: 1.8% off on average over a white surface, and 6% at worst.

**Light under a surface** (`Matter::under`). In skin, wax, marble and milk, light goes in, is thrown about, and comes out somewhere else. `under` says for each band how far it goes on average before something throws it another way. `Matter::soft` has the numbers of skin, marble and milk from measurements [474]. Only the matte base does this. Light goes through the layers above it on the way in and again on the way out.

* **Exact.** The tracer follows light from one grain to the next until it comes out, as a random walk [475]. `Matter::colour` stays the colour of a flat surface: a formula turns it into how much light each grain takes [471]. The chance to go one way is the same as to come back.
* **Live.** A long walk is too much for a picture in real time: milk that fills it takes 49 steps for its brightest band. So after eight steps, the light leaps out. We draw a line in a random direction through the place where it is, up to the surface on both sides, and light comes out at one of the two ends. In a thick flat thing, the ends of such lines lie exactly where diffusion brings light. In a flat layer of any thickness, as much light as by diffusion comes out on each side. We have not found this described elsewhere; a way from 2025 also follows the first steps, but then uses a formula [478]. A usual way is a formula for how much light comes out at which distance [476], found with rays through the surface nearby [477]. We built that first. It costs a bit less, but only knows flat and thick things: just 0.37 of the light came through a sheet of skin.

**How good it is.** White surfaces have to give back all light, and light has to go both ways alike. `matter::tests` asks for this on lavapipe, with light from everywhere and an eye 6°, 24° and 64° over the surface:

| White surface | Light that comes back | The way there against the way back, on average |
| --- | ---: | ---: |
| Matte, paint, clay | 100.0% to 100.2% | below 0.1% |
| Mirrors and smooth metal | 99.8% to 100.0% | up to 3% |
| Rough metal | 100.0% | 5% to 15% |
| Brushed metal | 99.8% to 100.3% | up to 6% if it is little, 27% if it is much |
| Varnish on plaster or paint | 99.8% to 100.0% | below 0.1% |
| Varnish on a mirror or metal | 97.2% to 104.1% | up to 3% |
| Velvet | 100.0% to 100.2% | below 0.1% |
| Dust on paint or metal | 98.3% to 101.5% | up to 2% |
| Varnish and velvet on brushed metal | 101.2% to 103.4% | up to 2% |
| A film on paint | 99.0% to 100.7% | up to 2% |

That rough metal isn't quite alike both ways comes from Turquin's rule, which only knows of the eye. The exact tracer follows light from the eye with the same rule, so both agree, and only photons see it the other way.

**Films against the whole spectrum.** The test sums up the same waves at every nanometre. For soap, oil on water and a coat on glass, from 100 to 1,900 nm thick and at all angles, the four bands are off by 0.0015 or less on average, as a part of all light. The worst place is soap of 700 nm at a grazing angle, with 0.053.

**Light under a surface, exact and live.** `tests/under.rs` checks that a flat block has the colour of its material (off by 0.003 at most), that a white ball can't be seen before a white sky (within 0.3%), and that the live picture of a thin sheet has as much light as the exact one (within 0.8%). The room `soft` of `examples/compare` has a beam on marble, skin with a lamp behind it, and a ball of wax:

| Place | Live light against exact light | With the formula [476] instead |
| --- | ---: | ---: |
| The whole picture | 1.000 | 0.989 |
| Where the beam meets marble | 0.998 | 1.000 |
| Marble next to the beam, with 1/100 of the light and less | 0.92 | 0.72 |
| Skin, 4 mm thick, with the lamp behind | 1.01 | 0.37 |
| Wax, a ball of 32 mm | 1.06 | 0.83 |

**What it can't do.** Metals under a film count as if they bent light without taking any, which shifts the colours of films on metal a bit. Films don't get thicker by themselves where a liquid runs down. Varnish has no colour of its own, and no bumps. It isn't there on clear matter. Fibres have no direction, so one can't stroke velvet, and hair is something else. Light under a surface is right for closed things in their true size, made of one material all through. Real skin has layers with blood in one of them. In a thin sheet (`Matter::thin`) there is no such light. Photons, and the live picture where it looks at a thing by way of others, take it as matte, so the light that a glass gathers on marble stays sharp. glTF files can't ask for it yet.

**What a kind of surface costs.** The shader only has the parts that the world needs. When the first thing with velvet, varnish, a film or brushed metal comes into a world, its programs are compiled anew, and that stops the picture for half a second, or for much longer when the driver sees them for the first time. So a game puts one such thing into the world from the start. See [the numbers](benchmarks.md#surfaces).

**Round shapes** turn the normals within a triangle. That isn't a bump, but a mirror at the outline would send light into its triangle. It goes up from there instead.

**Bumps on metal.** A picture of bumps turns the normal of a surface that stays flat. A smooth metal then sends some rays into itself, and with their light lost, each bump has a dark rim. So a bump is a small step here [560]: one side has the turned normal, and a second one goes straight up from the surface like a mirror that takes nothing. A ray meets the first side, or one after the other. We add one thing to the paper: light that still goes down comes out as if from a level mirror, where reality has more bumps. White metal then gives back 99.9% to 100.1% of the light with bumps of 6° to 34°, seen from 6° to 64° over the surface (`bumps_have_no_dark_rims`). What it costs: light doesn't go both ways alike on steep bumps. Matte surfaces keep the simple way, which loses little.

**Things that are partly there**, such as a veil, a feather or a decal: each ray meets them by chance (`Matter::sheer`), and the same ray always finds the same. Rays to lamps don't roll dice but take the part that gets through, so shadows aren't noisier. Seven tenths of the light come through three tenths of a veil within 0.3%.

**Pictures** (`pack.wgsl`). The card itself turns the pixels of a picture into what shaders need, makes smaller ones for things that are far away, and packs them in blocks of 4x4 pixels, as the formats BC7, BC5 and BC4 say [479]. That happens when a picture is first used. A card or a program that can't read packed pictures gets them as they are.

| Picture | Kept as | Bytes for a pixel, instead of |
| --- | --- | ---: |
| Colours and light, in four bands | BC7 | 1, not 4 |
| How rough, and how much metal | BC5 | 1, not 2 |
| Only how rough, how solid, or how thick a film is | BC4 | 0.5, not 1 |
| Bumps: two parts of the normal, and the third follows from them | BC5 | 1, not 2 |
| How much rougher bumps make things from afar, half as large | BC4 | 0.125 |
| Which way something is brushed, as long as the brushing is strong | BC5 | 1, not 2 |

* **BC7** puts the pixels of a block on lines through the space of colours. The packer tries one line with 16 steps, two lines with 4 steps for the best of 64 ways to part the block, and a line for three bands next to one for the fourth. For each, it finds the direction in which the colours differ most, and fits the ends to the steps twice. The other five kinds of blocks have no fourth channel, or gain little.
* **Means** are made from light, from the square of the roughness, and from normals that get shorter where they point in many directions, not from the bytes in the file.
* **Memory.** `World::forget_pictures` drops the pixels in the program once the card has them, and `Stage::picture_bytes` says how much they take there. See [the numbers](benchmarks.md#pictures-on-surfaces).

A picture bigger than 4096 pixels along a side is made smaller, and one that isn't square, or whose sides aren't powers of two, goes on the next larger square.

**Corners** tint the material (`Mesh::colours`), in 8 bits for the root of each band.

### Worlds from files (`ferron-light`)

`Model::open` reads glTF 2.0 [558], as `.glb` or as `.gltf` with files beside it. `Model::put` puts it into a `World`, as often as one likes with the same shapes. A node is found by its name, so a game can open its door: `Pose` says where each node is, `Placed::set` moves everything there, and bends what has a skin or morph targets. `Model::pose` gives a pose at a time of a motion, and `Pose::mix` goes from one to another.

The reader is our own, with `serde_json` for the text. A file is untrusted: every number of a thing, offset and length is checked, sizes have limits, a `.gltf` only opens files in its own folder and below it, and an error says which part is wrong. A test changes each number of a file that uses everything, cuts it off everywhere, and damages it at random places. Nothing of it may crash or take long.

**What fits.** Triangles in all their forms, with normals and tangents worked out if they are missing. The tangents are made like those that tools bake bumps with [559]. Metal, roughness, bumps, light, varnish, velvet, brushed metal, thin films, cut-out leaves and both kinds of sides. Clear matter with its bend, colour by depth and dispersion. Lamps with their candela and lux. Cameras. Copies by `EXT_mesh_gpu_instancing`. Our surfaces read all their pictures at one place, so pictures that are moved, turned or mirrored against each other are drawn anew when the file is read.

**What becomes something else.** The reader says so in `Model::notes`:

| In the file | Here |
| --- | --- |
| Points of light and cones | a ball or a disc with a radius of 3 cm (`Reading::lamp`), or 1/500 of the size of a small model, and as many candela in its middle and lumens in total. Sharp cones become soft beams, and light has no range where it ends |
| Light of a surface. By the standard, a value of 1 is 1 cd/m², but hardly any file means that | 300 cd/m² (`Reading::glow`), like a bright screen |
| A surface that is half clear everywhere | a thin sheet that takes a part of the light |
| Clear in some places by a picture | each triangle is clear or not |
| Varnish and fibres with pictures of where they are and how rough | the same everywhere, with the mean of the picture. Over clear matter, varnish is left out, and so are its own bumps |
| A thin film that is only partly there | all of it from a half on, or nothing |
| How rough fibres are, by another formula [473] | the number with which ours send back as much, at nearly the same angles |
| How thick clear matter is | the real shape. The number in the file is for programs that can't follow light through it |
| Dark corners painted in advance (occlusion) | nothing, as the standard asks of programs that follow light |
| Faces with one side | the same from behind. A wall doesn't vanish when one walks around it, and lets no light through |

**What is packed** is unpacked by our own code, from the specifications:

* **Tables** packed by meshopt, in both forms of the extension, with all of its modes and filters [482].
* **Pictures** as KTX2 [481, 483], with the blocks that Basis Universal made: UASTC, also in Zstandard [480], and ETC1S in BasisLZ. A graphics card can't read those, so they become pixels, and the card packs those again like all other pictures. That costs a little quality, and is one way for everything. Copies for afar in the file aren't used, because ours are made from light and not from bytes. If a file has the same picture as PNG or JPEG too, that one is taken.

We compared the pixels with those that Basis Universal itself reads [484], for 36 files that we made with it. They have every kind of block, and are the same but for sRGB in UASTC: there, the specification rounds in another way, which changes some pixels by 1 of 255. For Zstandard, 544 files by the original program came out as they went in, from all its levels. What the specification of meshopt leaves open, the tables with which meshoptimizer tests itself showed.

**What is left out**, with a note: variants, and points and lines. Files packed with Draco, or with WebP or AVIF pictures, give an error if they can't do without.

`examples/look` writes pictures of a file, the exact way and live. We compared them with those of Khronos' own viewer for the test models that `make light-assets` downloads. For the 38 models that we put side by side, shapes, pictures, motions and materials agree but for what is in the table and the list above. Where the light differs, it is because it is followed here: things shade and tint each other, and glass bends and takes light on each side.

### Places made in code (`ferron-light`)

The feature `craft` makes whole places from a seed, with nothing to download: a `house` by day, at sunset and at night, a `street` at night after the rain, and a `hall`, the church of an abbey, by day, in the evening and by candlelight. Each gives back a `Place`: the `World`, where the eye begins, where a person of 1.7 m can walk, and by name everything that one can switch, open, turn or take. A game can also use only the surfaces, the shapes, the lamps or the plants, and build its own place from them.

**Why from code.** Light that is followed shows every mistake of a world: walls without thickness leak, holes in glass break it, and a lamp of "10" is neither dim nor bright. Here everything has its size in metres, its light in lumens and kelvins, and a share of light that it reflects, and tests can check all of it.

**Surfaces.** There are 67, such as parquet, plaster, brick, marble, leather, rust, wet asphalt, bark, book spines and leaded windows. Each comes from one function that says how high, how rough and which colour a point is. So a joint between two bricks is deeper, rougher and paler at the same place. Bumps are the slopes of these heights in metres. The patterns are waves of random slopes [451], cells around random points [452] and random numbers [453], which all begin again after a whole number of steps, so that a surface goes on without a seam. A picture knows how large it is in metres, and shapes lay it out in metres, too.

At the end, the colour is scaled until the whole surface reflects what it should. Only pictures, print, metals, brocade and windows are what their inks, threads and pieces add up to. That matters more than it seems, because light bounces around in a room: with walls that reflect 80% instead of 70%, the light that has bounced off them is up to 1.7 times as bright. Where we have values of others, these are:

| Surface | Reflects here | Elsewhere |
| --- | ---: | --- |
| White plaster | 80% | 70 to 85% [440] |
| Concrete | 32% | 30 to 50% [440], 18 to 35% on roads [441] |
| Granite | 22% | 10 to 30% [440] |
| Red bricks | 17% | 10 to 20% [440] |
| Dry asphalt | 11% | 5% fresh, about 12% old [441] |
| Wet asphalt | 5% | what is rough gets about half as bright when it is wet [442] |
| Limestone, two kinds | 45% and 54% | 45 to 58% of all sunlight, from a quarry in Indiana [443] |
| Leaves | 8%, and 6% go through | the same, for trees that lose their leaves [444] |

**Shapes.** What is solid is closed, with edges that are rounded by millimetres, since these catch the light. Legs, glasses and balusters are turned, mouldings and railings follow a path, and walls get openings with their reveals. What flows, such as cars, statues and an eagle, is a function of the distance to its surface. One corner in each cell that this surface goes through gives the triangles [454]. Everything that is there more than once, from a chair to a twig, is stored once: the house shows 45 million triangles, and has 2.1 million in memory.

**Lamps** are what they are in life: a filament in clear glass, a tube behind a shade, a flame. A candle gives 12 lm at 1,850 K. A measured flame that was a bit smaller than usual had 0.7 cd [445], which is 9 lm if it shines evenly, and a tea light 1,879 K [446]. Neon has 100 to 800 lm in each metre, and makers name 73 to 798 [447]. The prism in the study is of the glass SF10 [448].

**The places:**

| | House | Street | Church |
| --- | --- | --- | --- |
| What is there | living room, kitchen, hall with stairs, study, bathroom, a terrace with a pool, a garden, and hills all around | a cinema, a hotel, a bar, six shops, cars, a bus stop, an alley and a railway bridge | a nave 36 m long and 19 m high with ribs and vaults, aisles, choir, organ, and windows of coloured glass |
| Its light | the Sun 36° or 7° high under the [real sky](#the-sky-ferron-light), or the Moon and lamps | neon, shop windows and street lamps on wet asphalt | the Sun through the windows from the south or from the west, or candles and the Moon |
| To change by name | 107 parts: lamps, doors, windows, shutters and their slats, curtains, things to take | 134 parts | 51 parts |

The pool has waves of many lengths, each with the speed that its length has in deep water [449]. A smaller `room` with one of everything is ready in milliseconds, for tests.

**What tests check.**

* The same seed makes the same place to the last bit, and another seed another one.
* Every shape is closed and faces outwards, or is a thin sheet or a flat lamp on purpose. No two faces that look the same way are closer than 0.04 mm, because one would flicker through the other.
* Every surface reflects what it should within 6%. The step over its edges is at most 1.2 times as large as the largest step inside.
* A picture of a leaded window lets through as much light in all as the glass between the bars of stone does, within 3%. So a ray that is wider than a window gets the right mean colour, too.
* A walker of 1.7 m starts where the eye begins, with all doors open, and has to get into each room of the house, into the bar and the hotel, and to the choir and both aisles of the church. This found that nobody could enter the rooms upstairs in the house, which no picture had shown.
* Every part moves, and goes back to exactly where it was.

`make light-places` writes pictures of a place, and `make light-places-compare` says how close the light of a game comes to the exact one there. The results are in the [benchmarks](benchmarks.md#places-made-in-code).

**What is a guess.** We found no measured value for how much light woods, marbles, fields, bark and petals reflect, and for how bright light boxes, televisions and traffic lights are, so these are what looks right next to the things above. Coloured windows let through 5% of the light where they are blue or red, and 70% where they are white. Such windows were measured [450], but we couldn't read the values.

**What it can't do.** Making a place takes 5 to 10 seconds with 32 threads, and 4 to 6 more until it is on the card, so a game does it while it shows something else. Copies are as fine in the distance as nearby. Nobody lives there: the only people are of stone. Things that can be taken know their mass and size, but moving them is up to the program.

### Coupling (`ferron-coupling`)

Each kind of physics runs on its own. This crate carries what one does to another back and forth, and every pairing is a cargo feature:

| Feature | Type | What it joins |
| --- | --- | --- |
| `liquids` | `Floats` | Rapier's bodies and a liquid |
| `air` | `Flights` | Rapier's bodies and the air |
| `materials` | `Treads` | Rapier's bodies and sand, snow, mud and other matter |
| `cloth` | `Sails` | Cloth made of springs, and the air |
| `light` | `Soot` | Hot smoke, and light in 3D |

The first three come once for 2D and once for 3D, and `Sails` works in both.

**The problem** is always the same. Something light in something heavy, such as a balloon in air or a ball of foam in water, can't move without moving what is around it, which weighs more than the thing itself. If the two sides take turns, each reacts to where the other was, and the light one is thrown to and fro, harder with every step. Shorter steps don't help [162, 163]. So the speeds of both sides have to be found together. We do that inside the solver that knows the surroundings, with everything on the graphics card:

* **Liquids.** In every round of the pressure solver, the pressure pushes the solids like the particles, and how that changes their speed counts for the density of the liquid around them, as in Gissler et al. [164]. Our solver takes steps of its own size for each particle, so those at a solid have to go in smaller ones: Gershgorin's circle theorem says how small. Thick liquids also drag on solids. Those equations are linear, so the speed of the solids can be taken out of them exactly, and the conjugate gradients never see it.
* **Air.** What a wall sends back into the air is linear in the speed of the wall. So the push on a body is a known part, and a matrix times the speed that it is going to have. The step adds up both over the surface, and solves six equations for each body, or three in 2D.
* **Matter.** Grains can come off a body and slide on it, so nothing is linear. Newton's method finds the speed in two rounds, from the nodes of the grid inside of each body.
* **Cloth.** This is the immersed boundary method of Peskin [165], with the weights of Roma that reach over three cells [166]. The force isn't a spring between cloth and air. As with direct forcing [167], it is what makes both move the same way after the step. We solve for it with the mass of the cloth in it, so that cloth without any weight works too.

**The bodies come second.** Rapier then takes the same step with exactly the push that the other side felt, so nothing gets lost in between. It also knows about contacts, joints and other bodies, of which the solver on the graphics card knows nothing. What these do steadily, such as a load on a raft or the string of a balloon, is taken from the last step, but only the part that was there in the step before as well. Otherwise a single bump would echo.

**Cloth that resists bending.** Springs between neighbours don't care about folds. `Start::stiffened` puts hinges into a row of particles, with the energy `k/2 (a - 2b + c)^2` for three in a row. With `k` as the bending stiffness divided by the cube of the spacing, the row swings like a beam.

**Fire that lights a room.** `Soot` says what a unit of smoke does to light, and gives both sides the same numbers. A volume that takes away the part `a` of light in each metre sends out `4 a s T^4`, with the constant `s` of Stefan and Boltzmann, and the smoke loses as much heat. The heat leaves for good: smoke isn't warmed by the light of other smoke. That is fine for flames, which are thin, and too much for a thick black cloud.

Flames are bright, small and never where a lamp is, so paths of light used to find them by chance. Now they aim at gas that glows. A place in it is chosen by how bright the gas is there, by adding up its light along rows, slices and the whole, and this counts together with the light that a path meets by chance [168]. The sums are made again for each pass, because each has its own wavelengths. Each path also moves the cells by a part of a cell that chance chooses, so that all paths together see gas without edges. When all pixels of a picture shared that choice, a live flame had steps like stairs. The picture stays the same: with small and with large blocks of cells, a wall next to a flame was as bright as without aiming within 0.5%, which is what chance explains. With light that bounces twice, the noise on a wall next to the flame went down to 1/66, and with all bounces to between 1/2 and 1/17. The rest is light that scatters in the flame itself before it leaves, and ground right below it, neither of which this can aim for.

**Results.** `cargo test -p ferron-coupling -- --nocapture` prints most of these on lavapipe, and `make coupling-bench` measures the others:

| What happens | Compared with | Result |
| --- | --- | --- |
| Blocks from 1% to 90% as dense as the liquid | where Archimedes says they float | within 6% of their height, and most within 2% |
| A raft that carries four times its own weight | the same | 2.4% of its height too low in 2D and 1.8% in 3D, and the load stays in place |
| Block and water that hit each other, with nothing else around | their momentum before | off by 2e-9 in 2D and 8e-9 in 3D |
| The same with a ball that hits the block, of which the water knows nothing | the same | off by 3e-7 |
| A balloon 1% as dense as air that starts to rise | the formula, with the air that it has to move out of the way, but without viscosity | 0.60, 0.69 and 0.80 of it in 2D with 8, 16 and 32 cells to its middle, 0.55, 0.64 and 0.73 in 3D with 6, 12 and 24 |
| A balloon that presses against a ceiling | rest | moves with less than 3e-9 m/s |
| Bodies that bump into each other in air | their momentum before, with that of the air | off by 0.2% |
| A box from 0.1% to 10 times as dense as air, thrown into it | a speed that only ever falls | all changes add up to 1.00, 1.01 and 1.12 times what it loses for the light ones, 0.1%, 1% and 10% as dense as air, and to 1.7 times for the heavy ones, which the sound of the throw pushes to and fro |
| Cloth thrown into still air, from 1% to 30 times the mass of a layer of it | the momentum of both before | off by less than 1e-7 |
| Air in a duct with cloth across | no flow | 0.4% of what flows without the cloth |
| A sheet that starts to move along itself | the drag by Stokes' formula | as much as if the sheet was 1.2 to 1.5 cells thicker |
| A stiff row of particles that swings | the formula for a beam | 0.3% too fast |
| A ball that hits sand and bounces off other bodies | their momentum before | off by 8e-5 |
| Blocks 5% and 50% as dense as water in the water of `ferron-materials` | Archimedes | the water carries 99.8% to 100.1% of their weight, 0.3 to 7 mm too low |
| A table with a block of jelly on it | its weight and the friction | 397.5 N instead of 392.4 N |
| Heat that hot smoke loses | the light that it sends out | 0.3% to 1.4% less |

**Flags.** The ones that everyone computes, at a Reynolds number of 200, with nothing tuned:

| Flag | Cells along it | Its end swings by | Time for a swing |
| --- | --- | --- | --- |
| A line that hangs down along the wind, in 2D, 1.5 times as heavy as the air in a square on it | 20 | ±0.30 | 3.22 |
| A line that hangs down along the wind, in 2D, 1.5 times as heavy as the air in a square on it | 40 | ±0.36 | 3.19 |
| A line that hangs down along the wind, in 2D, 1.5 times as heavy as the air in a square on it | 80 | ±0.39 | 3.16 |
| The same, published [169, 170, 171] |  | ±0.38 | 3.1 to 3.2 |
| A square, in 3D, as heavy as the air in a cube on it | 16 | ±0.29 | 4.14 |
| A square, in 3D, as heavy as the air in a cube on it | 24 | ±0.34 | 4.00 |
| A square, in 3D, as heavy as the air in a cube on it | 32 | −0.36 to 0.35 | 3.90 |
| The same, published [172, 173] |  | ±0.39 | 3.8 |

Lengths are those of the flag, and the unit of time is what the wind needs for one.

**Craters.** Balls that fall into dry glass beads and sand, against the law that Durian and others found for their experiments [174, 175]. How far the lowest point of the ball gets below the surface, in millimetres, for three sizes of cells:

| Grains | Ball | Falls | 8 cells across it | 12 | 16 | 16, slope | The law |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Glass beads | 2.54 cm, 260 kg/m³ | 30 cm | 6.1 | 6.9 | 7.8 | 8.6 | 7.6 |
| Glass beads | 2.54 cm, 1,100 kg/m³ | 3 cm | 6.6 | 7.3 | 7.8 | 8.8 | 7.8 |
| Glass beads | 2.54 cm, 1,100 kg/m³ | 10 cm | 10.1 | 10.9 | 11.4 | 12.8 | 11.2 |
| Glass beads | 2.54 cm, 1,100 kg/m³ | 30 cm | 14.5 | 15.5 | 16.0 | 18.1 | 15.8 |
| Glass beads | 2.54 cm, 1,100 kg/m³ | 100 cm | 21.1 | 22.1 | 22.6 | 25.5 | 23.4 |
| Glass beads | 3.82 cm, 1,200 kg/m³ | 30 cm | 20.9 | 22.6 | 22.3 | 25.2 | 21.8 |
| Glass beads | 1.27 cm, 3,900 kg/m³ | 10 cm | 12.7 | 13.6 | 14.0 | 15.9 | 13.3 |
| Sand | 2.54 cm, 1,100 kg/m³ | 10 cm | 1.7 | 1.9 | 2.7 | 6.4 | 6.1 |
| Sand | 2.54 cm, 1,100 kg/m³ | 100 cm | 5.7 | 7.4 | 8.1 | 11.4 | 12.9 |

Our grains need an angle of friction, and the experiments measured the slope on which the grains rest. The first three columns use the friction that makes [a slope of ours](#materials-ferron-materials) rest at that angle, and "16, slope" takes the slope itself as the friction. Glass beads fit the first way, to about 5% with 16 cells. Sand is much rougher and doesn't: its craters are 0.4 and 0.6 times as deep as they should be, and the second way is closer, within 12%. So one number for the friction isn't enough to go from a slope to a crater. The depth still grows a little with finer cells, and the shallowest craters are only one or two cells deep.

**What to know:**

* **Each step waits for the graphics card.** Rapier runs on the processor and needs the pushes before it can go on. Finding the speed and waiting for it add 0.1 to 0.25 ms to a step of the air, however small the scene is ([benchmarks](benchmarks.md#coupling)). Cloth and air stay on the graphics card, so many of their steps go in one piece.
* **The solvers see shapes made of balls, boxes and capsules** in air and matter. A liquid takes any shape that has samples on its surface.
* **Thin things need cells.** Air goes through a body thinner than about two cells, and matter doesn't notice it. Cloth is a layer of its own that air can't pass, as long as its particles are less than a cell apart.
* **Air sticks to cloth and bodies** in a layer of about a cell, which makes balloons slower and flags thicker than they are. Finer cells help, as the tables show.
* **Balloons and gas.** The air is always the same temperature here. Hot air that lifts a cloth balloon isn't there yet.
* **One pairing for each body and step.** A body can be in a liquid and in matter at once if the program steps one after the other, but then the lighter one has the problem from above again.

## Order of work

Each stage is finished, tested, benchmarked and usable in the studio before the next one starts. The research for a stage is checked again when it begins.

1. **Foundation.** See below.
2. **Particles.** Particle life, flocking, Particle Lenia, springs.
3. **Bodies.** Rapier and Nexus.
4. **Gravity.** Accurate orbits, then galaxies.
5. **Fluids.** Liquids, smoke, fire, airflow.
6. **Materials.** Sand, snow, mud.
7. **Light.** Photons and the solar system in 3D.
8. **Fields.** Heat, sound, water waves, electromagnetism.
9. **Coupling.** A boat that floats, wind on cloth, hot gas that glows. Momentum and energy are checked across each join, as well as inside each side.
10. **Ray reconstruction.** Clean pictures from a few paths of light for each pixel. Done for light in 3D, smoke, fire, liquids and matter.

Stages 1 to 10 and 14 are done, light in slow motion from stage 11, and stage 12. The next ones take light further. What they build on is in [Light, taken further](#light-taken-further).

11. **Light in slow motion.** The time that light takes, in `ferron-photons`. Then an observer at almost the speed of light, and seeing around the corner.
12. **Black holes with gas.** Glowing gas with depth, polarised light, two black holes that merge, and an observer who falls in are done, in [`ferron-blackhole`](#black-holes-ferron-blackhole). The magnetised gas itself is in [`ferron-plasma`](#magnetised-gas-ferron-plasma).
13. **Waves in 3D light.** Polarised light, thin films, stress, crystals, gratings, small drops and ice, stars at the camera's opening and laser light, in [`ferron-photons`](#light-as-a-wave-ferron-photons). Done.
14. **Single photons.** Photons one by one on an optical table and in space, waves of matter, and atoms with light, in [`ferron-quantum`](#single-photons-and-matter-waves-ferron-quantum).
15. **Strong and fast light.** Lasers, light that changes what it goes through, matter that changes while light is in it, fluids of light, cloaks and tweezers, in [`ferron-fields`](#strong-and-fast-light-ferron-fields). Done.
16. **Radiation.** Cherenkov light, X-rays, PET, neutrons, and what detects them, in `ferron-radiation`. [Done](#radiation-ferron-radiation).
17. **Lighting for games.** Photons in real time instead of traditional lighting, in [`ferron-light`](#lighting-for-games-ferron-light). Done for rooms, houses and streets, and for fog, smoke and fire in them. Light in places as large as a landscape comes next.
18. **A world to walk through.** An environment in the studio that this lights, in first person, with a flashlight, doors, weather, the time of day, and things that obey the physics of the other crates.

### Foundation

1. **Reference images.** `make test` renders every existing scene on lavapipe and compares it with a stored image. At most 1% of pixels may differ by more than 24 of 255 in any channel, and the average difference must stay under 1, because CI has another Mesa version. A picture made of random paths of light may have other grain there, and matches when the averages of its blocks of 20 pixels do. `make golden` rewrites the images.
2. **Split the crates.**
   * The old `ferron-core` becomes `ferron-gpu` and `ferron-view`. Library crates get typed errors, `GpuContext::from_wgpu`, published limits, and settings recorded in the encoder.
   * The solar system and planet images move to `ferron-space`. Today `PhotonScene` and `SolarSystem` depend on each other, and the pipeline asks which scene it is drawing. Afterwards the pipeline takes a plain description of a frame, and every place that asked becomes a field: the kind of physics with its spin, strength and dispersion, the view, emitters, surfaces, black hole, brightness, step size and splat spacing. The photon budget follows from these.
   * Images are a set that the program uploads once, when it creates the pipeline. Surfaces refer to them by number. The sandbox gets its planet images the same way, from the program.
   * Rendered images must stay identical on the same machine. The tolerance in `make test` would hide a small slip, so the check is to run `make golden` before and after, and see no image change in Git.
3. **Open up the studio.** Black hole, space and sandbox become separate modules behind one small trait inside `ferron-app`, with input, stepping, drawing, controls and state dump. Adding a simulation means adding a module and one line to a list. Images can't catch broken input, so `make test` also plays scripts of keys, clicks, drags and scrolls into the headless studio. The state dumps from each script must match before and after.
4. **Grid.** `ferron-core` with the 2D and 3D types, then shader assembly, prefix sum and sort in `ferron-gpu`, then `ferron-grid` with its CPU reference and benchmarks.

## Sources

1. Mao et al. 2024, [arXiv:2401.08586](https://arxiv.org/abs/2401.08586). Mixed-precision SPH with cell-relative positions.
2. Smith, Levien and Owens, SPAA 2025, [Decoupled Fallback](https://escholarship.org/uc/item/0bk9z4bt).
3. Mordvintsev, Niklasson and Randazzo 2022, [Particle Lenia](https://google-research.github.io/self-organising-systems/particle-lenia/).
4. Reynolds 1987, Flocks, herds and schools, SIGGRAPH.
5. Vicsek et al. 1995, Physical Review Letters 75, 1226.
6. Giles, Diaz and Yuksel, SIGGRAPH 2025, [Augmented Vertex Block Descent](https://graphics.cs.utah.edu/research/projects/avbd/).
7. Rein and Spiegel 2015, [arXiv:1409.4779](https://arxiv.org/abs/1409.4779). IAS15.
8. Pham, Rein and Spiegel 2024, [arXiv:2401.02849](https://arxiv.org/abs/2401.02849).
9. Lu, Hernandez and Rein 2024, [arXiv:2405.03800](https://arxiv.org/abs/2405.03800). TRACE.
10. Stochastic Barnes-Hut, SIGGRAPH 2025, [arXiv:2506.02219](https://arxiv.org/abs/2506.02219).
11. Bender and Koschier 2017, Divergence-free SPH for incompressible and viscous fluids, IEEE TVCG 23(3).
12. [Implicit Position-Based Fluids](https://graphics.cs.utah.edu/research/projects/ipbf/), SIGGRAPH Asia 2025.
13. Lehmann 2022, Esoteric Pull and Esoteric Push, Computation 10(6), 92.
14. Lehmann et al. 2022, Physical Review E 106, 015308.
15. Ghia, Ghia and Shin 1982, Journal of Computational Physics 48, 387.
16. Martin and Moyce 1952, Philosophical Transactions of the Royal Society A 244, 312.
17. Hu et al. 2018, A moving least squares material point method, ACM TOG 37(4).
18. [salitre](https://github.com/edwin042331-hue/salitre). Benchmarks from a personal project, not peer reviewed.
19. Lube et al. 2004, Journal of Fluid Mechanics 508, 175.
20. Yee 1966, IEEE Transactions on Antennas and Propagation 14, 302.
21. Salmon et al. 2011, Parallel random numbers: as easy as 1, 2, 3, SC11. Threefry.
22. Chaté, Ginelli, Grégoire and Raynaud 2008, Collective motion of self-propelled particles interacting without cohesion, Physical Review E 77, 046113, [arXiv:0712.2062](https://arxiv.org/abs/0712.2062).
23. Ballerini et al. 2008, Interaction ruling animal collective behavior depends on topological rather than metric distance, PNAS 105, 1232.
24. Packard and Sussman 2024, Banded phases in topological flocks, [arXiv:2409.05198](https://arxiv.org/abs/2409.05198).
25. Pajouheshgar 2026, [Pandora: Scaling Particle Lenia to Millions of Particles](https://pajouheshgar.github.io/blog/posts/pandora-artificial-life). A blog post, not peer reviewed.
26. Macklin et al. 2019, Small steps in physics simulation, Symposium on Computer Animation.
27. Kot, Nagahashi and Szymczak 2015, Elastic moduli of simple mass spring models, The Visual Computer 31, 1339.
28. Chen et al. 2024, Vertex Block Descent, [arXiv:2403.06321](https://arxiv.org/abs/2403.06321).
29. Aarseth 1985, Direct methods for N-body simulations, in Multiple Time Scales, Academic Press.
30. Newhall, Standish and Williams 1983, DE 102: a numerically integrated ephemeris of the Moon and planets spanning forty-four centuries, Astronomy and Astrophysics 125, 150.
31. Park, Folkner, Williams and Boggs 2021, The JPL planetary and lunar ephemerides DE440 and DE441, The Astronomical Journal 161, 105. From [Horizons](https://ssd.jpl.nasa.gov/horizons/).
32. Chenciner and Montgomery 2000, A remarkable periodic solution of the three-body problem in the case of equal masses, Annals of Mathematics 152, 881.
33. Šuvakov and Dmitrašinović 2013, Three classes of Newtonian three-body planar periodic orbits, Physical Review Letters 110, 114301, [arXiv:1303.0181](https://arxiv.org/abs/1303.0181).
34. Meeus 1998, Astronomical Algorithms, chapter 47.
35. Stücker and Foldal 2026, JZ-FMM: GPU-native differentiable N-body simulations with the fast multipole method, [arXiv:2609.09307](https://arxiv.org/abs/2609.09307).
36. Tausch 2003, The fast multipole method for arbitrary Green's functions, Contemporary Mathematics 329, 307.
37. Zier et al. 2026, NORI: a GPU-accelerated code for simulating self-gravitating and self-interacting dark matter, [arXiv:2610.37768](https://arxiv.org/abs/2610.37768).
38. Nyland, Harris and Prins 2007, Fast N-body simulation with CUDA, in GPU Gems 3.
39. Aarseth, Hénon and Wielen 1974, A comparison of numerical methods for the study of star cluster dynamics, Astronomy and Astrophysics 37, 183.
40. Hernquist 1990, An analytical model for spherical galaxies and bulges, The Astrophysical Journal 356, 359.
41. Eddington 1916, The distribution of stars in globular clusters, Monthly Notices of the Royal Astronomical Society 76, 572.
42. Yurin and Springel 2014, GalIC: an iterative method for the construction of N-body galaxy models in collisionless equilibrium, [arXiv:1402.1623](https://arxiv.org/abs/1402.1623).
43. Miki and Umemura 2018, MAGI: many-component galaxy initializer, [arXiv:1712.08760](https://arxiv.org/abs/1712.08760).
44. Freeman 1970, On the disks of spiral and S0 galaxies, The Astrophysical Journal 160, 811.
45. Toomre 1964, On the gravitational stability of a disk of stars, The Astrophysical Journal 139, 1217.
46. Bardeen, Bond, Kaiser and Szalay 1986, The statistics of peaks of Gaussian random fields, The Astrophysical Journal 304, 15.
47. Zel'dovich 1970, Gravitational instability: an approximate theory for large density perturbations, Astronomy and Astrophysics 5, 84.
48. Toomre and Toomre 1972, Galactic bridges and tails, The Astrophysical Journal 178, 623.
49. Lynds and Toomre 1976, On the interpretation of ring galaxies: the binary ring system II Hz 4, The Astrophysical Journal 209, 382.
50. Liu 2014, Optimal staggered-grid finite-difference schemes based on least-squares for wave equation modelling, Geophysical Journal International 197, 1033.
51. Lawson 1961, Contributions to the theory of linear least maximum approximations, thesis, University of California, Los Angeles.
52. Roden and Gedney 2000, Convolution PML (CPML): an efficient FDTD implementation of the CFS-PML for arbitrary media, Microwave and Optical Technology Letters 27, 334.
53. Moczo et al. 2002, 3D heterogeneous staggered-grid finite-difference modeling of seismic motion with volume harmonic and arithmetic averaging of elastic moduli and densities, Bulletin of the Seismological Society of America 92, 3042.
54. Farjadpour et al. 2006, Improving accuracy by subpixel smoothing in the finite-difference time domain, Optics Letters 31, 2972.
55. Oskooi, Kottke and Johnson 2009, Accurate finite-difference time-domain simulation of anisotropic media by subpixel smoothing, Optics Letters 34, 2778.
56. Mittet 2017, On the internal interfaces in finite-difference schemes, Geophysics 82, T159.
57. A systolic update scheme to overcome memory bandwidth limitations in GPU-accelerated FDTD simulations, 2025, [arXiv:2502.20610](https://arxiv.org/abs/2502.20610).
58. Meyer, Balsara and Aslam 2014, A stabilized Runge-Kutta-Legendre method for explicit super-time-stepping of parabolic and mixed equations, Journal of Computational Physics 257, 594.
59. Skaras, Saxton, Meyer and Aslam 2021, Super-time-stepping schemes for parabolic equations with boundary conditions, Journal of Computational Physics 425, 109879.
60. Open-source Flux Transport (OFT). I. HipFT, 2025, [arXiv:2501.06377](https://arxiv.org/abs/2501.06377). Compares both kinds of stages on a GPU.
61. Audusse et al. 2004, A fast and stable well-balanced scheme with hydrostatic reconstruction for shallow water flows, SIAM Journal on Scientific Computing 25, 2050.
62. Bollermann, Chen, Kurganov and Noelle 2013, A well-balanced reconstruction of wet/dry fronts for the shallow water equations, Journal of Scientific Computing, [arXiv:1412.3580](https://arxiv.org/abs/1412.3580).
63. Ritter 1892, and Stoker 1957, Water Waves, for dams that break.
64. Thacker 1981, Some exact solutions to the nonlinear shallow-water wave equations, Journal of Fluid Mechanics 107, 499.
65. Synolakis 1987, The runup of solitary waves, Journal of Fluid Mechanics 185, 523.
66. Li and Raichlen 2001, Solitary wave runup on plane slopes, Journal of Waterway, Port, Coastal, and Ocean Engineering 127, 33.
67. Jeschke and Wojtan 2023, Generalizing Shallow Water Simulations with Dispersive Surface Waves, ACM Transactions on Graphics.
68. Havelock 1908, The propagation of groups of waves in dispersive media, with application to waves on water produced by a travelling disturbance, Proceedings of the Royal Society A 81, 398. The wake of a ship on water that isn't deep.
69. Lam, Leung and Young 1992, Explicit asymptotic formulas for the positions, widths, and strengths of resonances in Mie scattering, Journal of the Optical Society of America B 9, 1585.
70. Mekis et al. 1996, High transmission through sharp bends in photonic crystal waveguides, Physical Review Letters 77, 3787.
71. Harper and Brown 1922, Mathematical equations for heat conduction in the fins of air-cooled engines, NACA report 158.
72. Lee, Song, Au and Moran 1995, Constriction/spreading resistance model for electronics packaging, ASME/JSME Thermal Engineering Conference 4, 199.
73. Rayleigh 1897, On the passage of waves through apertures in plane screens, and allied problems, Philosophical Magazine 43, 259. Kashyap and Hamid 1971, Diffraction characteristics of a slit in a thick conducting screen, IEEE Transactions on Antennas and Propagation 19, 499, solve the same problem in another way.
74. Geier, Schönherr, Pasquali and Krafczyk 2015, The cumulant lattice Boltzmann equation in three dimensions, Computers & Mathematics with Applications 70, 507.
75. Geier, Pasquali and Schönherr 2017, Parametrization of the cumulant lattice Boltzmann method for fourth order accurate diffusion, part II, [Journal of Computational Physics](https://doi.org/10.1016/j.jcp.2017.07.004).
76. Geier and Pasquali 2018, Fourth order Galilean invariance for the lattice Boltzmann method, [Computers & Fluids](https://doi.org/10.1016/j.compfluid.2018.01.015).
77. Bouzidi, Firdaouss and Lallemand 2001, Momentum transfer of a Boltzmann-lattice fluid with boundaries, Physics of Fluids 13, 3452.
78. Wen et al. 2014, Galilean invariant fluid-solid interfacial dynamics in lattice Boltzmann simulations, Journal of Computational Physics 266, 161, [arXiv:1303.0625](https://arxiv.org/abs/1303.0625).
79. Aidun, Lu and Ding 1998, Direct analysis of particulate suspensions with inertia using the discrete Boltzmann equation, Journal of Fluid Mechanics 373, 287.
80. Klass, Gabbana and Bartel 2023, Characteristic boundary condition for thermal lattice Boltzmann methods, [arXiv:2307.16766](https://arxiv.org/abs/2307.16766).
81. Schäfer and Turek 1996, Benchmark computations of laminar flow around a cylinder, Notes on Numerical Fluid Mechanics 52, 547. The digits are from the later reference values of FeatFlow.
82. Williamson 1989, Oblique and parallel modes of vortex shedding in the wake of a circular cylinder at low Reynolds numbers, Journal of Fluid Mechanics 206, 579.
83. Schiller and Naumann 1933, Über die grundlegenden Berechnungen bei der Schwerkraftaufbereitung, Zeitschrift des Vereines Deutscher Ingenieure 77, 318.
84. van Rees, Leonard, Pullin and Koumoutsakos 2011, A comparison of vortex and pseudo-spectral methods for the simulation of periodic vortical flows at high Reynolds numbers, Journal of Computational Physics 230, 2794.
85. Stam 1999, Stable fluids, SIGGRAPH.
86. Selle, Fedkiw, Kim, Liu and Rossignac 2008, An unconditionally stable MacCormack method, Journal of Scientific Computing 35, 350.
87. Zehnder, Narain and Thomaszewski 2018, An advection-reflection solver for detail-preserving fluid simulation, ACM TOG 37(4), 85.
88. Nabizadeh, Wang, Ramamoorthi and Chern 2022, Covector fluids, [ACM TOG 41(4)](https://doi.org/10.1145/3528223.3530120).
89. Sun et al. 2025, Leapfrog flow maps for real-time fluid simulation, [ACM TOG 44(4), 94](https://doi.org/10.1145/3731180).
90. Leonard 1991, The ULTIMATE conservative difference scheme applied to unsteady one-dimensional advection, Computer Methods in Applied Mechanics and Engineering 88, 17.
91. Skamarock 2006, Positive-definite and monotonic limiters for unrestricted-time-step transport schemes, Monthly Weather Review 134, 2241.
92. McGrattan et al., Fire Dynamics Simulator technical reference guide, NIST Special Publication 1018.
93. Taylor and Green 1937, Mechanism of the production of small eddies from large ones, Proceedings of the Royal Society A 158, 499.
94. de Vahl Davis 1983, Natural convection of air in a square cavity: a bench mark numerical solution, International Journal for Numerical Methods in Fluids 3, 249.
95. Michalke 1964, On the inviscid instability of the hyperbolic-tangent velocity profile, Journal of Fluid Mechanics 19, 543.
96. Saffman 1970, The velocity of viscous vortex rings, Studies in Applied Mathematics 49, 371.
97. Wrenninge, Kulla and Lundqvist 2013, Oz: the great and volumetric, SIGGRAPH Talks.
98. Hillaire 2015, Physically based and unified volumetric rendering in Frostbite, SIGGRAPH course.
99. Cabral and Leedom 1993, Imaging vector fields using line integral convolution, SIGGRAPH.
100. Hunt, Wray and Moin 1988, Eddies, streams, and convergence zones in turbulent flows, Center for Turbulence Research, Report CTR-S88.
101. Kugelstadt, Longva, Thuerey and Bender 2021, Implicit density projection for volume conserving liquids, IEEE TVCG 27(4), 2385.
102. Nesterov 1983, A method for solving the convex programming problem with convergence rate O(1/k²), Soviet Mathematics Doklady 27, 372.
103. O'Donoghue and Candès 2015, Adaptive restart for accelerated gradient schemes, Foundations of Computational Mathematics 15, 715, [arXiv:1204.3982](https://arxiv.org/abs/1204.3982).
104. Bonet and Lok 1999, Variational and momentum preservation aspects of smooth particle hydrodynamic formulations, Computer Methods in Applied Mechanics and Engineering 180, 97.
105. Monaghan 1992, Smoothed particle hydrodynamics, Annual Review of Astronomy and Astrophysics 30, 543.
106. Weiler, Koschier, Brand and Bender 2018, A physically consistent implicit viscosity solver for SPH fluids, Computer Graphics Forum 37(2).
107. Lafaurie et al. 1994, Modelling merging and fragmentation in multiphase flows with SURFER, Journal of Computational Physics 113, 134.
108. Akinci et al. 2012, Versatile rigid-fluid coupling for incompressible SPH, ACM TOG 31(4).
109. Brackbill, Kothe and Zemach 1992, A continuum method for modeling surface tension, Journal of Computational Physics 100, 335.
110. Truong and Yuksel 2018, A narrow-range filter for screen-space fluid rendering, Proceedings of the ACM on Computer Graphics and Interactive Techniques 1(1), 17.
111. Landet, Mardal and Mortensen 2018, Slope limiting the velocity field in a discontinuous Galerkin divergence free two-phase flow solver, [arXiv:1803.06976](https://arxiv.org/abs/1803.06976). We read the numbers of Martin and Moyce off its figure 6.
112. Rayleigh 1879, On the capillary phenomena of jets, Proceedings of the Royal Society 29, 71. For 2D.
113. Lamb 1932, Hydrodynamics, article 275. For 3D.
114. Liu et al. 2021, Turbulent details simulation for SPH fluids via vorticity refinement, Computer Graphics Forum 40(1), 54, [arXiv:2009.14535](https://arxiv.org/abs/2009.14535).
115. Bender et al. 2026, Primal SPH solver for strongly coupled multiphase simulations with high density ratios, [Computer Graphics Forum](https://onlinelibrary.wiley.com/doi/10.1111/cgf.70559).
116. Jiang et al. 2015, The affine particle-in-cell method, ACM TOG 34(4), 51.
117. Klár et al. 2016, Drucker-Prager elastoplasticity for sand animation, ACM TOG 35(4), 103.
118. Tampubolon et al. 2017, Multi-species simulation of porous sand and water mixtures, ACM TOG 36(4), 105. Sand that keeps its volume.
119. Stomakhin et al. 2013, A material point method for snow simulation, ACM TOG 32(4), 102.
120. Yue et al. 2015, Continuum foam: a material point method for shear-dependent flows, ACM TOG 34(5), 160.
121. Lewin 2024, A position based material point method, SIGGRAPH Talks. PB-MPM.
122. Fei et al. 2021, Revisiting integration in the material point method: a scheme for easier separation and less dissipation, ACM TOG 40(4), 109. ASFLIP.
123. Liu, Wang and Li 2025, CK-MPM: a compact-kernel material point method, ACM TOG, [arXiv:2412.10399](https://arxiv.org/abs/2412.10399).
124. Lube et al. 2005, Collapses of two-dimensional granular columns, Physical Review E 72, 041301.
125. Schaeffer 1987, Instability in the evolution equations describing incompressible granular flow, Journal of Differential Equations 66, 19.
126. Barker, Schaeffer, Shearer and Gray 2017, Well-posed continuum equations for granular flow with compressibility and mu(I)-rheology, Proceedings of the Royal Society A 473, 20160846, [arXiv:1610.05135](https://arxiv.org/abs/1610.05135).
127. Van der Laan, Green and Sainz 2009, Screen space fluid rendering with curvature flow, Symposium on Interactive 3D Graphics and Games.
128. Staron and Hinch 2005, Study of the collapse of granular columns using two-dimensional discrete-grain simulation, Journal of Fluid Mechanics 545, 1, [arXiv:physics/0501022](https://arxiv.org/abs/physics/0501022).
129. Balmforth and Kerswell 2005, Granular collapse in two dimensions, Journal of Fluid Mechanics 538, 399.
130. Warnett et al. 2014, Scalings of axisymmetric granular column collapse, Granular Matter 16, 115.
131. Georgiev, Křivánek, Davidovič and Slusallek 2012, Light transport simulation with vertex connection and merging, ACM TOG 31(6). The weights are those of Veach 1997, Robust Monte Carlo methods for light transport simulation, Stanford, and Davidovič et al. 2014 compare such methods on the GPU, ACM TOG 33(3).
132. Knaus and Zwicker 2011, Progressive photon mapping: a probabilistic approach, ACM TOG 30(3).
133. Hedstrom, Kettunen, Lin, Wyman and Li 2025, [ReSTIR BDPT](https://research.nvidia.com/labs/rtr/publication/hedstrom2025restir): bidirectional ReSTIR path tracing with caustics, ACM TOG 44(5).
134. Kern, Brüll, Kastning and Grosch 2026, Guided ReSTIR FG+: photon resampling for large scenes and many lights, Eurographics Symposium on Rendering, [doi:10.2312/sr.20261001](https://doi.org/10.2312/sr.20261001).
135. Lin, Kettunen and Wyman 2026, ReSTIR PT Enhanced, Proceedings of the ACM on Computer Graphics and Interactive Techniques 9(1).
136. Zeltner, Georgiev and Jakob 2020, [Specular manifold sampling](https://rgl.epfl.ch/publications/Zeltner2020Specular) for rendering high-frequency caustics and glints, ACM TOG 39(4).
137. Hong et al. 2025, [Sample space partitioning and spatiotemporal resampling](https://graphics.cs.utah.edu/research/projects/psms-restir/psms-restir.pdf) for specular manifold sampling, SIGGRAPH Asia.
138. Fan et al. 2024, Specular polynomials, ACM TOG 43(4), [arXiv:2405.13409](https://arxiv.org/abs/2405.13409).
139. Fan et al. 2023, Manifold path guiding for importance sampling specular chains, ACM TOG 42(6), [arXiv:2311.12818](https://arxiv.org/abs/2311.12818).
140. Křivánek et al. 2014, Unifying points, beams, and paths in volumetric light transport simulation, ACM TOG 33(4).
141. Wilkie et al. 2014, Hero wavelength spectral sampling, Computer Graphics Forum 33(4).
142. Grittmann, Georgiev and Slusallek 2021, Correlation-aware multiple importance sampling for bidirectional rendering algorithms, Computer Graphics Forum 40(2).
143. Polyanskiy 2024, Refractiveindex.info database of optical constants, Scientific Data 11, 94. The code names the measurement behind each glass and metal.
144. Dupuy and Benyoub 2023, Sampling visible GGX normals with spherical caps, Computer Graphics Forum 42(8), [arXiv:2306.05044](https://arxiv.org/abs/2306.05044).
145. Kulla and Conty 2017, Revisiting physically based shading at Imageworks, SIGGRAPH course.
146. Kulla and Fajardo 2012, Importance sampling techniques for path tracing in participating media, Computer Graphics Forum 31(4).
147. Jakob and Hanika 2019, A low-dimensional function space for efficient spectral upsampling, Computer Graphics Forum 38(2).
148. Keeton and Petters 2005, Formalism for testing theories of gravity using lensing by compact objects, Physical Review D 72, 104006, [arXiv:gr-qc/0511019](https://arxiv.org/abs/gr-qc/0511019).
149. Chapront-Touzé and Chapront 1988, ELP 2000-85: a semi-analytical lunar ephemeris adequate for historical times, Astronomy and Astrophysics 190, 342.
150. Archinal et al. 2018, Report of the IAU working group on cartographic coordinates and rotational elements: 2015, Celestial Mechanics and Dynamical Astronomy 130, 22.
151. Hestroffer and Magnan 1998, Wavelength dependency of the solar limb darkening, Astronomy and Astrophysics 333, 338.
152. Dones, Cuzzi and Showalter 1993, Voyager photometry of Saturn's A ring, Icarus 105, 184. How much light the rings let through is from Colwell et al. 2010, Cassini UVIS stellar occultation observations of Saturn's rings, The Astronomical Journal 140, 1569.
153. Bruneton and Neyret 2008, Precomputed atmospheric scattering, Computer Graphics Forum 27(4).
154. Hillaire 2020, A scalable and production ready sky and atmosphere rendering technique, Computer Graphics Forum 39(4).
155. Cox and Munk 1954, Measurement of the roughness of the sea surface from photographs of the Sun's glitter, Journal of the Optical Society of America 44, 838.
156. Vollmer and Gedzelman 2008, Simulating irradiance during lunar eclipses: the spherically symmetric case, Applied Optics 47, H52.
157. Serdyuchenko et al. 2014, High spectral resolution ozone absorption cross-sections, part 2, Atmospheric Measurement Techniques 7, 625.
158. McEwen 1991, Photometric functions for photoclinometry and other applications, Icarus 92, 298.
159. Mallama and Hilton 2018, Computing apparent planetary magnitudes for The Astronomical Almanac, Astronomy and Computing 25, 10. For the Moon, Allen's Astrophysical Quantities.
160. Espenak, NASA's Goddard Space Flight Center, [eclipse.gsfc.nasa.gov](https://eclipse.gsfc.nasa.gov).
161. Herald and Sinnott 2014, Analysis of lunar crater timings, 1842-2011, Journal of the British Astronomical Association 124, 247.
162. Banks, Henshaw, Schwendeman and Tang 2017, A stable partitioned FSI algorithm for rigid bodies and incompressible flow, part I, Journal of Computational Physics 343, 432.
163. Schwarz, Kempe and Fröhlich 2015, A temporal discretization scheme to compute the motion of light particles in viscous flows by an immersed boundary method, Journal of Computational Physics 281, 591.
164. Gissler, Peer, Band, Bender and Teschner 2019, Interlinked SPH pressure solvers for strong fluid-rigid coupling, ACM TOG 38(1).
165. Peskin 2002, The immersed boundary method, Acta Numerica 11, 479.
166. Roma, Peskin and Berger 1999, An adaptive version of the immersed boundary method, Journal of Computational Physics 153, 509.
167. Uhlmann 2005, An immersed boundary method with direct forcing for the simulation of particulate flows, Journal of Computational Physics 209, 448.
168. Simon, Hanika, Zirr and Dachsbacher 2017, [Line integration for rendering heterogeneous emissive volumes](https://doi.org/10.1111/cgf.13228), Computer Graphics Forum 36(4), 101.
169. Huang, Shin and Sung 2007, Simulation of flexible filaments in a uniform flow by the immersed boundary method, Journal of Computational Physics 226, 2206.
170. Favier, Revell and Pinelli 2014, A lattice Boltzmann-immersed boundary method to simulate the fluid interaction with moving and slender flexible objects, Journal of Computational Physics 261, 145.
171. Tekinalp et al. 2024, Soft, slender and active structures in fluids: embedding Cosserat rods in vortex methods, [arXiv:2401.09506](https://arxiv.org/abs/2401.09506).
172. Huang and Sung 2010, Three-dimensional simulation of a flapping flag in a uniform flow, Journal of Fluid Mechanics 653, 301.
173. Arranz, Martínez-Muriel, Flores and García-Villalba 2022, Fluid-structure interaction of multi-body systems: methodology and applications, Journal of Fluids and Structures 110, 103519, [arXiv:2201.08411](https://arxiv.org/abs/2201.08411).
174. Uehara, Ambroso, Ojha and Durian 2003, Low-speed impact craters in loose granular media, Physical Review Letters 90, 194301, [arXiv:cond-mat/0301549](https://arxiv.org/abs/cond-mat/0301549).
175. Newhall and Durian 2003, Projectile-shape dependence of impact craters in loose granular media, Physical Review E 68, 060301.
176. Áfra 2026, [Intel Open Image Denoise](https://github.com/RenderKit/oidn), version 3.0.0-alpha, branch `oidn3`, with the weights in [RenderKit/oidn-weights](https://github.com/RenderKit/oidn-weights).
177. Thomas, Liktor, Peters, Kim, Vaidyanathan and Forbes 2022, [Temporally stable real-time joint neural denoising and supersampling](https://diglib.eg.org/handle/10.1145/3543870), Proceedings of the ACM on Computer Graphics and Interactive Techniques 5(3), 21.
178. Schied et al. 2017, [Spatiotemporal variance-guided filtering](https://research.nvidia.com/publication/2017-07_spatiotemporal-variance-guided-filtering-real-time-reconstruction-path-traced): real-time reconstruction for path-traced global illumination, High Performance Graphics.
179. Zhu and Bridson 2005, [Animating sand as a fluid](https://www.cs.ubc.ca/~rbridson/docs/zhu-siggraph05-sandfluid.pdf), ACM TOG 24(3), 965.
180. Solenthaler, Schläfli and Pajarola 2007, A unified particle model for fluid-solid interactions, Computer Animation and Virtual Worlds 18(1), 69.
181. Yu and Turk 2013, [Reconstructing surfaces of particle-based fluids using anisotropic kernels](https://faculty.cc.gatech.edu/~turk/my_papers/particle_surfaces_tog.pdf), ACM TOG 32(1), 5.
182. Quispe and Paiva 2022, Counting particles: a simple and fast surface reconstruction method for particle-based fluids, SIBGRAPI. Extended in 2023: Surface reconstruction method for particle-based fluids using discrete indicator functions, Computers & Graphics 114, 26.
183. Löschner, Böttcher, Jeske and Bender 2023, [Weighted Laplacian smoothing for surface reconstruction of particle-based fluids](https://animation.rwth-aachen.de/media/papers/83/2023-VMV-SurfaceSmoothing.pdf), Vision, Modeling, and Visualization.
184. Bhattacharya, Gao and Bargteil 2015, A level-set method for skinning animated particle data, IEEE Transactions on Visualization and Computer Graphics 21(3), 315.
185. Taubin 1995, A signal processing approach to fair surface design, Proceedings of SIGGRAPH, 351.
186. Parker, Shirley, Livnat, Hansen and Sloan 1998, Interactive ray tracing for isosurface rendering, IEEE Visualization, 233.
187. Marmitt, Kleer, Wald, Friedrich and Slusallek 2004, [Fast and accurate ray-voxel intersection techniques for iso-surface ray tracing](https://www.sci.utah.edu/~wald/Publications/2004/iso/IsoIsec_VMV2004.pdf), Vision, Modeling, and Visualization, 429.
188. Levoy 1988, Display of surfaces from volume data, IEEE Computer Graphics and Applications 8(3), 29.
189. Keller et al. 2017, [The Iray light transport simulation and rendering system](https://arxiv.org/abs/1705.01263).
190. Mallett and Yuksel 2019, [Spectral primary decomposition for rendering with sRGB reflectance](https://diglib.eg.org/items/bbffa865-e99c-4c1f-bd33-70102dc8af78/full), Eurographics Symposium on Rendering.
191. Strang 1968, On the construction and comparison of difference schemes, SIAM Journal on Numerical Analysis 5, 506.
192. Jarabo et al. 2014, [A framework for transient rendering](https://doi.org/10.1145/2661229.2661251), ACM Transactions on Graphics 33(6), 177.
193. Shapiro 1964, [Fourth test of general relativity](https://doi.org/10.1103/PhysRevLett.13.789), Physical Review Letters 13, 789.
194. Velten et al. 2013, [Femto-photography: capturing and visualizing the propagation of light](https://doi.org/10.1145/2461912.2461928), ACM Transactions on Graphics 32(4), 44.
530. Bruneton 2017, [A qualitative and quantitative evaluation of 8 clear sky models](https://doi.org/10.1109/TVCG.2016.2622272), IEEE Transactions on Visualization and Computer Graphics 23(12), 2641.
531. Wilkie et al. 2021, [A fitted radiance and attenuation model for realistic atmospheres](https://doi.org/10.1145/3450626.3459758), ACM Transactions on Graphics 40(4). Its data come from Vévoda et al. 2022, [A wide spectral range sky radiance model](https://doi.org/10.1111/cgf.14677), Computer Graphics Forum 41(7), 291.
532. Schneegans, Meyran, Ginkel, Zachmann and Gerndt 2024, [Physically based real-time rendering of atmospheres using Mie theory](https://doi.org/10.1111/cgf.15010), Computer Graphics Forum 43(2), e15010.
533. Mirbauer, Rittig, Iser, Křivánek and Šikudová 2023, [SkyGAN: realistic cloud imagery for image-based lighting](https://doi.org/10.1111/cgf.14990), Computer Graphics Forum 43(1), e14990.
534. Kider, Knowlton, Newlin, Li and Greenberg 2014, [A framework for the experimental comparison of solar and skydome illumination](https://doi.org/10.1145/2661229.2661259), ACM Transactions on Graphics 33(6).
535. Janiczek and DeYoung 1987, Computer programs for Sun and Moon illuminance with contingent tables and diagrams, U.S. Naval Observatory Circular 171.
536. Patat, Ugolnikov and Postylyakov 2006, [UBVRI twilight sky brightness at ESO-Paranal](https://doi.org/10.1051/0004-6361:20064992), Astronomy & Astrophysics 455, 385.
537. NOAA, NASA and U.S. Air Force 1976, U.S. Standard Atmosphere, NOAA-S/T 76-1562.
538. Bodhaine, Wood, Dutton and Slusser 1999, On Rayleigh optical depth calculations, Journal of Atmospheric and Oceanic Technology 16, 1854.
539. Serdyuchenko, Gorshelev, Weber, Chehade and Burrows 2014, [High spectral resolution ozone absorption cross-sections, part 2](https://doi.org/10.5194/amt-7-625-2014), Atmospheric Measurement Techniques 7, 625.
540. Krueger and Minzner 1976, [A mid-latitude ozone model for the 1976 U.S. Standard Atmosphere](https://doi.org/10.1029/JC081i024p04477), Journal of Geophysical Research 81, 4477.
541. Hess, Koepke and Schult 1998, Optical properties of aerosols and clouds: the software package OPAC, Bulletin of the American Meteorological Society 79, 831.
542. Bohren and Huffman 1983, Absorption and scattering of light by small particles, Wiley.
543. Van de Hulst 1948, [Scattering in a planetary atmosphere](https://doi.org/10.1086/145005), Astrophysical Journal 107, 220.
544. Wiscombe 1977, The delta-M method, Journal of the Atmospheric Sciences 34, 1408. Light that was scattered once is put back as in Nakajima and Tanaka 1988, [Algorithms for radiative intensity calculations in moderately thick atmospheres using a truncation approximation](https://doi.org/10.1016/0022-4073(88)90031-3), Journal of Quantitative Spectroscopy and Radiative Transfer 40, 51.
545. Coddington et al. 2021, [The TSIS-1 hybrid solar reference spectrum](https://doi.org/10.1029/2020GL091709), Geophysical Research Letters 48(12).
546. Meeus 1998, Astronomical algorithms, second edition, Willmann-Bell.
547. Allen 1973, Astrophysical quantities, third edition, Athlone Press.
548. Krisciunas and Schaefer 1991, [A model of the brightness of moonlight](https://doi.org/10.1086/132921), Publications of the Astronomical Society of the Pacific 103, 1033.
549. Van Rhijn 1921, On the brightness of the sky at night and the total amount of starlight, Publications of the Astronomical Laboratory at Groningen 31.
550. Leinert et al. 1998, [The 1997 reference of diffuse night sky brightness](https://doi.org/10.1051/aas:1998105), Astronomy and Astrophysics Supplement Series 127, 1.
551. Masana, Carrasco, Bará and Ribas 2021, [A multiband map of the natural night sky brightness including Gaia and Hipparcos integrated starlight](https://doi.org/10.1093/mnras/staa4005), Monthly Notices of the Royal Astronomical Society 501, 5443.
552. Van de Hulst 1980, Multiple light scattering: tables, formulas, and applications, Academic Press. Doubling as in Hansen 1971, Multiple scattering of polarized light in planetary atmospheres, part I, Journal of the Atmospheric Sciences 28, 120.
553. Hulburt 1953, [Explanation of the brightness and color of the sky, particularly the twilight sky](https://doi.org/10.1364/JOSA.43.000113), Journal of the Optical Society of America 43, 113.
554. Kasten and Young 1989, [Revised optical air mass tables and approximation formula](https://doi.org/10.1364/AO.28.004735), Applied Optics 28, 4735.
555. Bennett 1982, [The calculation of astronomical refraction in marine navigation](https://doi.org/10.1017/S0373463300022037), Journal of Navigation 35, 255.
556. Reda and Andreas 2008, [Solar position algorithm for solar radiation applications](https://doi.org/10.2172/15003974), NREL/TP-560-34302.
557. Galtier et al. 2013, [Integral formulation of null-collision Monte Carlo algorithms](https://doi.org/10.1016/j.jqsrt.2013.04.001), Journal of Quantitative Spectroscopy and Radiative Transfer 125, 57.
558. Khronos Group 2021, [glTF 2.0 specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html), with its [extensions](https://github.com/KhronosGroup/glTF/tree/main/extensions).
559. Mikkelsen 2008, Simulation of wrinkled surfaces revisited, University of Copenhagen.
560. Schüssler, Heitz, Hanika and Dachsbacher 2017, [Microfacet-based normal mapping for robust Monte Carlo path tracing](https://doi.org/10.1145/3130800.3130806), ACM Transactions on Graphics 36(6).
195. Müller, Gross and Novák 2017, Practical path guiding for efficient light-transport simulation, Computer Graphics Forum 36(4).
196. Rath, Grittmann, Herholz, Vévoda, Slusallek and Křivánek 2020, Variance-aware path guiding, ACM TOG 39(4).
197. Talbot, Cline and Egbert 2005, Importance resampling for global illumination, Eurographics Symposium on Rendering.
198. Jensen 1995, Importance driven path tracing using the photon map, Eurographics Workshop on Rendering.
199. Walker 1974, New fast method for generating discrete random numbers with arbitrary frequency distributions, Electronics Letters 10, 127. The table is made as in Vose 1991, IEEE Transactions on Software Engineering 17, 972.
200. Clarberg 2008, Fast equal-area mapping of the (hemi)sphere using SIMD, Journal of Graphics Tools 13(3).
201. Schied, Peters and Dachsbacher 2018, Gradient estimation for real-time adaptive temporal filtering, Proceedings of the ACM on Computer Graphics and Interactive Techniques 1(2).
202. Banerjee, Dhillon, Ghosh and Sra 2005, Clustering on the unit hypersphere using von Mises-Fisher distributions, Journal of Machine Learning Research 6.
203. Zirr, Hanika and Dachsbacher 2018, [Re-weighting firefly samples for improved finite-sample Monte Carlo estimates](https://diglib.eg.org/handle/10.1111/cgf13335), Computer Graphics Forum.
204. Roberts 2018, The unreasonable effectiveness of quasirandom sequences, on the author's website.
205. Akenine-Möller, Crassin, Boksansky, Belcour, Panteleev and Wright 2021, Improved shader and texture level of detail using ray cones, Journal of Computer Graphics Techniques 10(1).
206. Heitz 2018, Sampling the GGX distribution of visible normals, Journal of Computer Graphics Techniques 7(4).
207. Portsmouth, Kutz and Hill 2025, [EON: a practical energy-preserving rough diffuse BRDF](https://arxiv.org/abs/2410.18026), Journal of Computer Graphics Techniques 14(1), 116.
208. Turquin 2019, Practical multiple scattering compensation for microfacet models, Industrial Light & Magic.
209. Kelemen and Szirmay-Kalos 2001, A microfacet based coupled specular-matte BRDF model with importance sampling, Eurographics short presentations.
210. Toksvig 2005, Mipmapping normal maps, Journal of Graphics Tools 10(3).
211. Wald 2007, On fast construction of SAH-based bounding volume hierarchies, IEEE Symposium on Interactive Ray Tracing.
212. Vos and van den Berg 1999, Report on disability glare, CIE Collection 135/1.
213. Thompson, Shirley and Ferwerda 2002, A spatial post-processing algorithm for images of night scenes, Journal of Graphics Tools 7(1).
214. CIE 191:2010, Recommended system for mesopic photometry based on visual performance.
215. CIE 159:2004, A colour appearance model for colour management systems: CIECAM02.
216. Binder, Fricke and Keller 2019, [Massively parallel path space filtering](https://arxiv.org/abs/1902.05942).
217. Boissé, Meunier, de Dinechin et al. 2022, [GI-1.0: a fast and scalable two-level radiance caching scheme for real-time global illumination](https://arxiv.org/abs/2310.19855), AMD Technical Report 22-10-9831.
218. Sobotka 2022, AgX, a display rendering transform.
219. Van Antwerpen 2023, [Solving self-intersection artifacts in DirectX Raytracing](https://developer.nvidia.com/blog/solving-self-intersection-artifacts-in-directx-raytracing/), NVIDIA.
220. Zhang and Chen 2026, [KPolaris: GPU-accelerated polarized radiative transfer in general relativity](https://arxiv.org/abs/2609.26298).
221. Prather et al. 2023, [Comparison of polarized radiative transfer codes used by the EHT Collaboration](https://arxiv.org/abs/2303.12004), ApJ 950, 35.
222. Gold et al. 2020, Verification of radiative transfer schemes for the EHT, ApJ 897, 148.
223. Dexter 2016, [A public code for general relativistic, polarised radiative transfer around spinning black holes](https://arxiv.org/abs/1602.03184), MNRAS 462, 115.
224. Marszewski et al. 2021, [Updated transfer coefficients for magnetized plasmas](https://arxiv.org/abs/2108.10359), ApJ 921, 17.
225. Pu and Broderick 2018, [Probing the innermost accretion flow geometry of Sgr A* with Event Horizon Telescope](https://arxiv.org/abs/1807.01817), ApJ 863, 148.
226. Johnson et al. 2020, [Universal interferometric signatures of a black hole's photon ring](https://arxiv.org/abs/1907.04329), Science Advances 6, eaaz1310.
227. Gralla and Lupsasca 2020, [Null geodesics of the Kerr exterior](https://arxiv.org/abs/1910.12881), Physical Review D 101, 044032.
228. Event Horizon Telescope Collaboration 2019, First M87 Event Horizon Telescope results VI: the shadow and mass of the central black hole, ApJL 875, L6.
229. Event Horizon Telescope Collaboration 2021, First M87 Event Horizon Telescope results VII and VIII: polarization of the ring, and magnetic field structure near the event horizon, ApJL 910, L12 and L13.
230. Event Horizon Telescope Collaboration 2022, [First Sagittarius A* Event Horizon Telescope results I](https://arxiv.org/abs/2311.08680), ApJL 930, L12.
231. Event Horizon Telescope Collaboration 2024, First Sagittarius A* Event Horizon Telescope results VII and VIII: polarization of the ring, and [physical interpretation of the polarized ring](https://iopscience.iop.org/article/10.3847/2041-8213/ad2df1), ApJL 964, L25 and L26.
232. GRAVITY Collaboration 2018, [Detection of orbital motions near the last stable circular orbit of the massive black hole SgrA*](https://arxiv.org/abs/1810.12641), A&A 618, L10.
233. GRAVITY Collaboration 2022, [Mass distribution in the Galactic Center based on interferometric astrometry of multiple stellar orbits](https://arxiv.org/abs/2112.07478), A&A 657, L12.
234. GRAVITY Collaboration 2023, [Polarimetry and astrometry of NIR flares as event horizon scale, dynamical probes for the mass of Sgr A*](https://arxiv.org/abs/2307.11821), A&A 677, L10.
235. Wielgus et al. 2022, [Orbital motion near Sagittarius A*](https://arxiv.org/abs/2209.09926), A&A 665, L6.
236. Combi and Ressler 2024, [A binary black hole metric approximation from inspiral to merger](https://arxiv.org/abs/2403.13308), published in 2026 in Physical Review D 113, 044023.
237. Kidder 1995, Coalescing binary systems of compact objects to (post)^5/2-Newtonian order V: spin effects, Physical Review D 52, 821.
238. Peters 1964, Gravitational radiation and the motion of two point masses, Physical Review 136, B1224.
239. Barausse, Morozova and Rezzolla 2012, [On the mass radiated by coalescing black-hole binaries](https://arxiv.org/abs/1206.3803), ApJ 758, 63, and Barausse and Rezzolla 2009, [Predicting the direction of the final spin from the coalescence of two black holes](https://arxiv.org/abs/0904.2577), ApJ 704, L40, as written by Gerosa and Kesden 2016, [Precession](https://arxiv.org/abs/1605.01067), Physical Review D 93, 124066.
240. Berti, Cardoso and Will 2006, On gravitational-wave spectroscopy of massive black holes with the space interferometer LISA, Physical Review D 73, 064030.
241. Scheel et al. 2009, [High-accuracy waveforms for binary black hole inspiral, merger, and ringdown](https://arxiv.org/abs/0810.1767), Physical Review D 79, 024003.
242. Poisson and Israel 1990, Internal structure of black holes, Physical Review D 41, 1796.
243. Page and Thorne 1974, Disk-accretion onto a black hole: time-averaged structure of accretion disk, ApJ 191, 499.
244. Hammersley 1960, Monte Carlo methods for solving multivariable problems, Annals of the New York Academy of Sciences 86, 844.
245. Eggleton 1983, Approximations to the radii of Roche lobes, ApJ 268, 368.
250. Steinberg and Pharr 2025, [Wave tracing: generalizing the path integral to wave optics](https://arxiv.org/abs/2508.17386).
251. Mojzík, Skřivan, Wilkie and Křivánek 2016, [Bi-directional polarised light transport](https://cgg.mff.cuni.cz/~jaroslav/papers/2016-polarised-bidir/), Eurographics Symposium on Rendering, Experimental Ideas and Implementations.
252. Jarabo and Arellano 2018, [Bidirectional rendering of vector light transport](https://graphics.unizar.es/projects/Jarabo2018bidirectional/), Computer Graphics Forum 37(6), 96.
253. Airy 1833, On the phænomena of Newton's rings when formed between two transparent substances of different refractive powers, Philosophical Magazine 2, 20. Rouard 1937, Études des propriétés optiques des lames métalliques très minces, Annales de Physique 11(7), 291, for many layers.
254. Belcour and Barla 2017, [A practical extension to microfacet theory for the modeling of varying iridescence](https://hal.science/hal-01518344v2), ACM TOG 36(4), 65.
255. Kneiphof, Golla and Klein 2019, [Real-time image-based lighting of microfacet BRDFs with varying iridescence](https://doi.org/10.1111/cgf.13772), Computer Graphics Forum 38(4), 77.
256. Couder, Chomaz and Rabaud 1989, On the hydrodynamics of soap films, Physica D 37, 384.
257. Chomaz 2001, The dynamics of a viscous soap film with soluble surfactant, Journal of Fluid Mechanics 442, 387.
258. Mysels, Shinoda and Frankel 1959, Soap films: studies of their thinning, Pergamon.
259. Huang, Iseringhausen, Kneiphof, Qu, Jiang and Hullin 2020, [Chemomechanical simulation of soap film flow on spherical bubbles](https://doi.org/10.1145/3386569.3392094), ACM TOG 39(4).
260. Maxwell 1853, On the equilibrium of elastic solids, Transactions of the Royal Society of Edinburgh 20, 87.
261. Hertz 1883, in Timoshenko and Goodier, Theory of Elasticity, section 41. The stress-optic coefficient of polycarbonate is from [DoITPoMS](https://doitpoms.ac.uk/tlplib/photoelasticity/activities.php), University of Cambridge.
262. McClain, Hillman and Chipman 1993, Polarization ray tracing in anisotropic optically active media, Journal of the Optical Society of America A 10, 2371.
263. Weidlich and Wilkie 2008, [Realistic rendering of birefringency in uniaxial crystals](https://cgg.mff.cuni.cz/wp-content/uploads/2021/05/weidlich_2007_rrbuc-paper.pdf), ACM TOG 27(1), 6.
264. Ghosh 1999, Dispersion-equation coefficients for the refractive index and birefringence of calcite and quartz crystals, Optics Communications 163, 95.
265. Dodge 1984, Refractive properties of magnesium fluoride, Applied Optics 23, 1980.
266. Malitson and Dodge 1972, Refractive index and birefringence of synthetic sapphire, Journal of the Optical Society of America 62, 1405.
267. Botten, Craig, McPhedran, Adams and Andrewartha 1981, The dielectric lamellar diffraction grating, Optica Acta 28, 413.
268. Li 1993, [A modal analysis of lamellar diffraction gratings in conical mountings](https://ntrs.nasa.gov/api/citations/19930006330/downloads/19930006330.pdf), Journal of Modern Optics 40, 553.
269. [ECMA-130](https://ecma-international.org/publications-and-standards/standards/ecma-130/) for the CD and [ECMA-267](https://ecma-international.org/publications-and-standards/standards/ecma-267/) for the DVD.
270. Mie 1908, Beiträge zur Optik trüber Medien, speziell kolloidaler Metallösungen, Annalen der Physik 330, 377.
271. Bohren and Huffman 1983, Absorption and scattering of light by small particles, Wiley. Its appendix A has the example.
272. Wiscombe 1980, Improved Mie scattering algorithms, Applied Optics 19, 1505, and the test cases of his program MIEV0.
273. Hansen and Travis 1974, Light scattering in planetary atmospheres, Space Science Reviews 16, 527.
274. Wegener 1926, Theorie der Haupthalos, Aus dem Archiv der Deutschen Seewarte 43.
275. Tricker 1970, Introduction to meteorological optics, and Greenler 1980, Rainbows, halos, and glories, Cambridge.
276. Wendling, Wendling and Weickmann 1979, Scattering of solar radiation by hexagonal ice crystals, Applied Optics 18, 2663.
277. Warren and Brandt 2008, [Optical constants of ice from the ultraviolet to the microwave](https://atmos.uw.edu/ice_optical_constants/), Journal of Geophysical Research 113, D14220.
278. Veach and Guibas 1995, Optimally combining sampling techniques for Monte Carlo rendering, Proceedings of SIGGRAPH, 419.
279. Born and Wolf, Principles of Optics, sections 8.3 and 8.5.
280. Glynn 2010, The permanent of a square matrix, European Journal of Combinatorics 31, 1887.
281. Bulmer, Paesani, Chadwick and Quesada 2022, Threshold detection statistics of bosonic states, [arXiv:2202.04600](https://arxiv.org/abs/2202.04600).
282. Heurtel, Mansfield, Senellart and Valiron 2022, Strong simulation of linear optical processes, [arXiv:2206.10549](https://arxiv.org/abs/2206.10549).
283. Shchesnovich 2015, Partial indistinguishability theory for multiphoton experiments in multiport devices, Physical Review A 91, 013844.
284. Hong, Ou and Mandel 1987, Measurement of subpicosecond time intervals between two photons by interference, Physical Review Letters 59, 2044.
285. Clauser, Horne, Shimony and Holt 1969, Proposed experiment to test local hidden-variable theories, Physical Review Letters 23, 880.
286. Elitzur and Vaidman 1993, Quantum mechanical interaction-free measurements, Foundations of Physics 23, 987.
287. Kwiat, Weinfurter, Herzog, Zeilinger and Kasevich 1995, Interaction-free measurement, Physical Review Letters 74, 4763.
288. Walborn, Terra Cunha, Pádua and Monken 2002, Double-slit quantum eraser, Physical Review A 65, 033818.
289. Jacques et al. 2007, Experimental realization of Wheeler's delayed-choice gedanken experiment, Science 315, 966.
290. Bouwmeester, Pan, Daniell, Weinfurter and Zeilinger 1999, Observation of three-photon Greenberger-Horne-Zeilinger entanglement, Physical Review Letters 82, 1345.
291. Mermin 1990, Extreme quantum entanglement in a superposition of macroscopically distinct states, Physical Review Letters 65, 1838.
292. Bouwmeester et al. 1997, Experimental quantum teleportation, Nature 390, 575.
293. Aaronson and Arkhipov 2011, The computational complexity of linear optics, [arXiv:1011.3245](https://arxiv.org/abs/1011.3245).
294. Matsushima and Shimobaba 2009, Band-limited angular spectrum method for numerical simulation of free-space propagation in far and near fields, Optics Express 17, 19662.
295. Englert 1996, Fringe visibility and which-way information: an inequality, Physical Review Letters 77, 2154.
296. Kocsis et al. 2011, Observing the average trajectories of single photons in a two-slit interferometer, Science 332, 1170.
297. Yoshida 1990, Construction of higher order symplectic integrators, Physics Letters A 150, 262.
298. Blanes and Moan 2002, Practical symplectic partitioned Runge-Kutta and Runge-Kutta-Nyström methods, Journal of Computational and Applied Mathematics 142, 313.
299. Chin and Chen 2002, Gradient symplectic algorithms for solving the Schrödinger equation with time-dependent potentials, [arXiv:nucl-th/0203008](https://arxiv.org/abs/nucl-th/0203008).
300. Liu and Zhang 2026, A simple GPU-accelerated solver for the Schrödinger operator with applications to ground states and Hamiltonian simulation, [arXiv:2605.20491](https://arxiv.org/abs/2605.20491).
301. Askar and Cakmak 1978, Explicit integration method for the time-dependent Schrödinger equation for collision problems, Journal of Chemical Physics 68, 2794.
302. Feng, Chan and Tew 2026, Improved grid-based simulation of Coulombic dynamics, [arXiv:2603.02954](https://arxiv.org/abs/2603.02954).
303. Caliari, Ostermann and Piazzola 2016, A splitting approach for the magnetic Schrödinger equation, [arXiv:1604.08044](https://arxiv.org/abs/1604.08044).
304. Manolopoulos 2002, Derivation and reflection properties of a transmission-free absorbing potential, Journal of Chemical Physics 117, 9552.
305. Eckart 1930, The penetration of a potential barrier by electrons, Physical Review 35, 1303.
306. Aharonov and Bohm 1959, Significance of electromagnetic potentials in the quantum theory, Physical Review 115, 485.
307. Crommie, Lutz and Eigler 1993, Confinement of electrons to quantum corrals on a metal surface, Science 262, 218.
308. Heller, Crommie, Lutz and Eigler 1994, Scattering and absorption of surface electron waves in quantum corrals, Nature 369, 464.
309. Tonomura, Endo, Matsuda, Kawasaki and Ezawa 1989, Demonstration of single-electron buildup of an interference pattern, American Journal of Physics 57, 117.
310. Davisson and Germer 1927, Diffraction of electrons by a crystal of nickel, Physical Review 30, 705.
311. Jaynes and Cummings 1963, Comparison of quantum and semiclassical radiation theories with application to the beam maser, Proceedings of the IEEE 51, 89.
312. Eberly, Narozhny and Sanchez-Mondragon 1980, Periodic spontaneous collapse and revival in a simple quantum model, Physical Review Letters 44, 1323.
313. Brune et al. 1996, Quantum Rabi oscillation: a direct test of field quantization in a cavity, Physical Review Letters 76, 1800.
314. Gea-Banacloche 1990, Collapse and revival of the state vector in the Jaynes-Cummings model: an example of state preparation by a quantum apparatus, Physical Review Letters 65, 3385.
315. Caruso, Giovannetti and Holevo 2006, One-mode bosonic Gaussian channels: a full weak-degradability classification, New Journal of Physics 8, 310.
316. Appelö and Cheng 2024, Kraus is king: high-order completely positive and trace preserving (CPTP) low rank method for the Lindblad master equation, [arXiv:2409.08898](https://arxiv.org/abs/2409.08898).
317. Hu, Appelö and Cheng 2025, Arbitrary high order low-rank completely positive and trace preserving (CPTP) schemes for Lindblad equations with time-dependent Hamiltonian, [arXiv:2511.12012](https://arxiv.org/abs/2511.12012).
318. Dalibard, Castin and Mølmer 1992, Wave-function approach to dissipative processes in quantum optics, Physical Review Letters 68, 580.
319. Kimble, Dagenais and Mandel 1977, Photon antibunching in resonance fluorescence, Physical Review Letters 39, 691.
320. Carmichael and Walls 1976, A quantum-mechanical master equation treatment of the dynamical Stark effect, Journal of Physics B 9, 1199.
321. Wigner 1932, On the quantum correction for thermodynamic equilibrium, Physical Review 40, 749.
322. Kenfack and Życzkowski 2004, Negativity of the Wigner function as an indicator of non-classicality, Journal of Optics B 6, 396.
323. Ottosson 2020, [A perceptual color space for image processing](https://bottosson.github.io/posts/oklab/).
324. Harshman and Singh 2008, Entanglement mechanisms in one-dimensional potential scattering, Journal of Physics A 41, 155304, [arXiv:0712.0014](https://arxiv.org/abs/0712.0014).
325. Najafian and Van Raamsdonk 2025, Entanglement spectrum and Schmidt mode evolution during two-particle scattering, [arXiv:2512.02239](https://arxiv.org/abs/2512.02239).
326. Kinoshita, Wenger and Weiss 2006, A quantum Newton's cradle, Nature 440, 900.
340. Kastaun, Kalinani and Ciolfi 2021, [Robust recovery of primitive variables in relativistic ideal magnetohydrodynamics](https://arxiv.org/abs/2005.01821), Physical Review D 103, 023018.
341. Miyoshi and Kusano 2005, A multi-state HLL approximate Riemann solver for ideal magnetohydrodynamics, Journal of Computational Physics 208, 315.
342. Mignone, Ugliano and Bodo 2009, [A five-wave HLL Riemann solver for relativistic MHD](https://arxiv.org/abs/0811.1483), MNRAS 393, 1141.
343. White, Stone and Gammie 2016, [An extension of the Athena++ code framework for GRMHD based on advanced Riemann solvers and staggered-mesh constrained transport](https://arxiv.org/abs/1511.00943), ApJS 225, 22.
344. Gardiner and Stone 2005, [An unsplit Godunov method for ideal MHD via constrained transport](https://arxiv.org/abs/astro-ph/0501557), Journal of Computational Physics 205, 509.
345. Balsara and Spicer 1999, A staggered mesh algorithm using high order Godunov fluxes to ensure solenoidal magnetic fields in magnetohydrodynamic simulations, Journal of Computational Physics 149, 270.
346. Borges et al. 2008, An improved weighted essentially non-oscillatory scheme for hyperbolic conservation laws, Journal of Computational Physics 227, 3191.
347. Stone and Gardiner 2009, A simple unsplit Godunov method for multidimensional MHD, New Astronomy 14, 139.
348. Mignone and Del Zanna 2021, [Systematic construction of upwind constrained transport schemes for MHD](https://arxiv.org/abs/2004.10542), Journal of Computational Physics 424, 109748.
349. Porth et al. 2019, [The Event Horizon general relativistic magnetohydrodynamic code comparison project](https://arxiv.org/abs/1904.04923), ApJS 243, 26.
350. Komissarov 1999, A Godunov-type scheme for relativistic magnetohydrodynamics, MNRAS 303, 343.
351. Brio and Wu 1988, An upwind differencing scheme for the equations of ideal magnetohydrodynamics, Journal of Computational Physics 75, 400.
352. Orszag and Tang 1979, Small-scale structure of two-dimensional magnetohydrodynamic turbulence, Journal of Fluid Mechanics 90, 129.
353. Martí and Müller 1994, The analytical solution of the Riemann problem in relativistic hydrodynamics, Journal of Fluid Mechanics 258, 317.
354. Michalke 1964, On the inviscid instability of the hyperbolic-tangent velocity profile, Journal of Fluid Mechanics 19, 543.
355. Balbus and Hawley 1991, A powerful local shear instability in weakly magnetized disks, ApJ 376, 214.
356. Michel 1972, Accretion of matter by condensed objects, Astrophysics and Space Science 15, 153.
357. Fishbone and Moncrief 1976, Relativistic fluid disks in orbit around Kerr black holes, ApJ 207, 962.
358. Blandford and Znajek 1977, Electromagnetic extraction of energy from Kerr black holes, MNRAS 179, 433.
359. Tchekhovskoy, Narayan and McKinney 2010, [Black hole spin and the radio loud/quiet dichotomy of active galactic nuclei](https://arxiv.org/abs/0911.2228), ApJ 711, 50.
360. Tchekhovskoy, Narayan and McKinney 2011, [Efficient generation of jets from magnetically arrested accretion on a rapidly spinning black hole](https://arxiv.org/abs/1108.0412), MNRAS 418, L79.
361. Martí et al. 1997, Morphology and dynamics of relativistic jets, ApJ 479, 151.
362. Huang and Bhattacharjee 2010, [Scaling laws of resistive magnetohydrodynamic reconnection in the high-Lundquist-number, plasmoid-unstable regime](https://arxiv.org/abs/1003.5951), Physics of Plasmas 17, 062104.
363. Török, Kliem and Titov 2004, Ideal kink instability of a magnetic loop equilibrium, Astronomy and Astrophysics 413, L27.
364. Mościbrodzka, Falcke and Shiokawa 2016, [General relativistic magnetohydrodynamical simulations of the jet in M 87](https://arxiv.org/abs/1510.07243), Astronomy and Astrophysics 586, A38.
365. Novikov and Thorne 1973, Astrophysics of black holes, in Black Holes (Les Astres Occlus), Gordon and Breach.
366. Hill 1878, Researches in the lunar theory, American Journal of Mathematics 1, 5.
367. Cabral and Leedom 1993, Imaging vector fields using line integral convolution, SIGGRAPH 93.
368. Liska et al. 2022, [H-AMR: A new GPU-accelerated GRMHD code for exascale computing with 3D adaptive mesh refinement and local adaptive time-stepping](https://arxiv.org/abs/1912.10192), ApJS 263, 26.
370. Groom, Mokhov and Striganov 2001, [Muon stopping power and range tables 10 MeV–100 TeV](https://pdg.web.cern.ch/2020/AtomicNuclearProperties/adndt.pdf), Atomic Data and Nuclear Data Tables 78, 183.
371. Cullen, Hubbell and Kissel 1997, [EPDL97: the Evaluated Photon Data Library, '97 version](https://www-nds.iaea.org/epics2014/document/EPDL97.pdf), Lawrence Livermore National Laboratory, UCRL-50400 vol. 6, rev. 5.
372. Elam, Ravel and Sieber 2002, A new atomic database for X-ray spectroscopic calculations, Radiation Physics and Chemistry 63, 121. Taken from [XrayDB](https://xraypy.github.io/XrayDB).
373. Brown et al. 2018, [ENDF/B-VIII.0](https://doi.org/10.1016/j.nds.2018.02.001), Nuclear Data Sheets 148, 1. Its part about electrons is EEDL. The files are from the [National Nuclear Data Center](https://www.nndc.bnl.gov/endf-b8.0/).
374. Baró, Sempau, Fernández-Varea and Salvat 1995, [PENELOPE: an algorithm for Monte Carlo simulation of the penetration and energy loss of electrons and positrons in matter](https://doi.org/10.1016/0168-583X(95)00349-5), Nuclear Instruments and Methods in Physics Research B 100, 31.
375. Sternheimer and Peierls 1971, General expression for the density effect for the ionization loss of charged particles, Physical Review B 3, 3681.
376. Barkas and Berger 1964, [Tables of energy losses and ranges of heavy charged particles](https://voyager.gsfc.nasa.gov/Library/Energy_Loss_Tables.pdf), NASA SP-3013.
377. Tsai 1974, Pair production and bremsstrahlung of charged leptons, Reviews of Modern Physics 46, 815.
378. Lynch and Dahl 1991, Approximations to multiple Coulomb scattering, Nuclear Instruments and Methods in Physics Research B 58, 6.
379. Butcher and Messel 1960, Electron number distribution in electron-photon showers in air and aluminium absorbers, Nuclear Physics 20, 15.
380. Longo and Sestili 1975, [Monte Carlo calculation of photon-initiated electromagnetic showers in lead glass](https://doi.org/10.1016/0029-554X(75)90679-5), Nuclear Instruments and Methods 128, 283.
381. Heath 1964, [Scintillation spectrometry gamma-ray spectrum catalogue](https://inl.gov/content/uploads/2023/07/naicat.pdf), IDO-16880.
382. Daimon and Masumura 2007, Measurement of the refractive index of distilled water from the near-infrared region to the ultraviolet region, Applied Optics 46, 3811.
383. Pope and Fry 1997, [Absorption spectrum (380–700 nm) of pure water. II. Integrating cavity measurements](https://doi.org/10.1364/AO.36.008710), Applied Optics 36, 8710.
384. Price and Woschnagg 2001, [Role of group and phase velocity in high-energy neutrino observatories](https://arxiv.org/abs/hep-ex/0008001), Astroparticle Physics 15, 97.
385. Malitson 1965, [Interspecimen comparison of the refractive index of fused silica](https://doi.org/10.1364/JOSA.55.001205), Journal of the Optical Society of America 55, 1205.
386. Ciddor 1996, [Refractive index of air: new equations for the visible and near infrared](https://doi.org/10.1364/AO.35.001566), Applied Optics 35, 1566.
387. Fukuda et al. 2003, [The Super-Kamiokande detector](https://doi.org/10.1016/S0168-9002(03)00425-X), Nuclear Instruments and Methods in Physics Research A 501, 418.
388. Abe et al. 2011, [Solar neutrino results in Super-Kamiokande-III](https://arxiv.org/abs/1010.0118), Physical Review D 83, 052010.
389. Abe et al. 2014, [Calibration of the Super-Kamiokande detector](https://arxiv.org/abs/1307.0162), Nuclear Instruments and Methods in Physics Research A 737, 253.
390. Aartsen et al. 2013, [Measurement of South Pole ice transparency with the IceCube LED calibration system](https://arxiv.org/abs/1301.5361), Nuclear Instruments and Methods in Physics Research A 711, 73.
391. Aartsen et al. 2014, [Energy reconstruction methods in the IceCube neutrino telescope](https://arxiv.org/abs/1311.4767), Journal of Instrumentation 9, P03009.
392. Chirkin 2013, [Photon tracking with GPUs in IceCube](https://icecube.wisc.edu/~dima/work/BKP/DCS/VLVNT11/paper/ppc.pdf).
393. Rubbia 2009, [Underground neutrino detectors for particle and astroparticle science](https://arxiv.org/abs/0908.1286), Journal of Physics: Conference Series 171, 012020.
394. Nakahata et al. 1999, [Calibration of Super-Kamiokande using an electron linac](https://arxiv.org/abs/hep-ex/9807027), Nuclear Instruments and Methods in Physics Research A 421, 113.
395. Blyth 2025, [Opticks: GPU ray traced optical photon simulation](https://doi.org/10.1051/epjconf/202533701093), EPJ Web of Conferences 337, 01093.
396. Galgoczi 2026, [Mitigating warp divergence in GPU optical photon Monte Carlo](https://arxiv.org/abs/2608.21396).
397. Wald 2007, [On fast construction of SAH-based bounding volume hierarchies](https://www.sci.utah.edu/~wald/Publications/2007/ParallelBVHBuild/fastbuild.pdf), IEEE Symposium on Interactive Ray Tracing, 33.
398. Möller and Trumbore 1997, [Fast, minimum storage ray-triangle intersection](https://doi.org/10.1080/10867651.1997.10487468), Journal of Graphics Tools 2(1), 21.
399. International Atomic Energy Agency, Calibration of reference dosimeters for diagnostic radiology at the IAEA Dosimetry Laboratory, DOLA.013-B, rev. 7, tables I to III.
400. Feldkamp, Davis and Kress 1984, Practical cone-beam algorithm, Journal of the Optical Society of America A 1(6), 612.
401. Ramachandran and Lakshminarayanan 1971, [Three-dimensional reconstruction from radiographs and electron micrographs](https://pmc.ncbi.nlm.nih.gov/articles/PMC389392), Proceedings of the National Academy of Sciences 68(9), 2236.
402. Shepp and Logan 1974, The Fourier reconstruction of a head section, IEEE Transactions on Nuclear Science 21(3), 21.
403. Spiers 1946, [Effective atomic number and energy absorption in tissues](https://doi.org/10.1259/0007-1285-19-218-52), British Journal of Radiology 19(218), 52.
404. Bartlett 2018, [Nautilus spirals and the meta-golden ratio chi](https://doi.org/10.1007/s00004-018-0419-3), Nexus Network Journal 21, 641. How fast the chambers grow is worked out there from scans by Tajika et al. 2015.
405. Lane and Parma 2015, Delayed fission gamma-ray characteristics of 232Th, 233U, 235U, 238U, and 239Pu, Sandia National Laboratories, SAND2015-7024. We use its table of the prompt ones.
406. Cammi et al. 2015, [Characterization of the TRIGA Mark II reactor full-power steady state](https://arxiv.org/abs/1503.00873).
407. Dorer et al. 2026, [Reactor operation induced thermal effects on neutron flux measurements using 3He neutron detectors at a TRIGA Mk II research reactor](https://arxiv.org/abs/2606.21744). Only for the size of the pool in Vienna.
408. Ravnik, [Reactor physics of pulsing: Fuchs-Hansen adiabatic model](https://ric.ijs.si/wp-content/uploads/2026/04/Reactor_Physics_Pulsing.pdf), lecture, Jožef Stefan Institute.
409. Barros et al. 2026, [Evaluation of the Fuchs-Nordheim model including heat capacity variation for a TRIGA reactor](https://doi.org/10.15392/2319-0612.2026.3071), Brazilian Journal of Radiation Sciences 14(3), e3071.
410. Castagna et al. 2018, [A new model with Serpent for the first criticality benchmarks of the TRIGA Mark II reactor](https://arxiv.org/abs/1707.05194), Annals of Nuclear Energy 113, 171.
411. National Institute of Standards and Technology, [XCOM](https://www.nist.gov/pml/xcom-photon-cross-sections-database), and [ESTAR and PSTAR](https://www.nist.gov/pml/data/star/index.cfm).
412. [Research on detection performance of NaI(Tl) detector based on Monte Carlo method](https://www.mdpi.com/1424-8220/26/12/3913), Sensors 26(12), 3913, 2026. It lists the measured values.
413. van Sluis et al. 2019, [Performance characteristics of the digital Biograph Vision PET/CT system](https://doi.org/10.2967/jnumed.118.215418), Journal of Nuclear Medicine 60(7), 1031.
414. Conti and Eriksson 2016, [Physics of pure and non-pure positron emitters for PET: a review and a discussion](https://doi.org/10.1186/s40658-016-0144-5), EJNMMI Physics 3, 8.
415. Shibuya et al. 2007, [Annihilation photon acollinearity in PET: volunteer and phantom FDG studies](https://doi.org/10.1088/0031-9155/52/17/010), Physics in Medicine and Biology 52(17), 5249.
416. Moses 2011, [Fundamental limits of spatial resolution in PET](https://doi.org/10.1016/j.nima.2010.11.092), Nuclear Instruments and Methods A 648, S236.
417. Jødal, Le Loirec and Champion 2012, [Positron range in PET imaging: an alternative approach for assessing and correcting the blurring](https://doi.org/10.1088/0031-9155/57/12/3931), Physics in Medicine and Biology 57(12), 3931.
418. Cal-González et al. 2013, [Positron range estimations with PeneloPET](https://doi.org/10.1088/0031-9155/58/15/5127), Physics in Medicine and Biology 58(15), 5127.
419. Gavriilidis et al. 2024, [Performance evaluation of iterative PET reconstruction with resolution recovery incorporating Gallium-68 positron range correction](https://doi.org/10.1002/mp.17259), Medical Physics 51(9), 5927. It says how far the positrons of gallium get, which a test compares with.
420. Hudson and Larkin 1994, [Accelerated image reconstruction using ordered subsets of projection data](https://doi.org/10.1109/42.363108), IEEE Transactions on Medical Imaging 13(4), 601.
421. Peña-Acosta et al. 2025, [Application of NEMA protocols to verify GATE models based on the Digital Biograph Vision and the Biograph Vision Quadra scanners](https://doi.org/10.1016/j.zemedi.2024.01.005), Zeitschrift für Medizinische Physik 35(3), 318.
422. Marquez Damian, Granada and Malaspina 2014, [CAB models for water](https://doi.org/10.1016/j.anucene.2013.11.014), Annals of Nuclear Energy 65, 280.
423. Cranberg, Frye, Nereson and Rosen 1956, [Fission neutron spectrum of U-235](https://doi.org/10.1103/PhysRev.103.662), Physical Review 103(3), 662.
424. DeJuren and Rosenwasser 1953, [Diffusion length of thermal neutrons in water](https://doi.org/10.6028/jres.051.027), Journal of Research of the National Bureau of Standards 51(4), 203.
425. Lombard and Blanchard 1960, [Fission-to-indium age in water](https://doi.org/10.13182/nse60-a25743), Nuclear Science and Engineering 7(5), 448. We only read its summary.
440. Ganslandt and Hofmann 1992, Handbook of Lighting Design, ERCO and Vieweg. Its table of what materials reflect.
441. Pomerantz et al. 2003, [Examples of cooler reflective streets for urban heat-island mitigation: Portland cement concrete and chip seals](https://eta-publications.lbl.gov/sites/default/files/lbnl-49283.pdf), Lawrence Berkeley National Laboratory, LBNL-49283.
442. Lekner and Dorf 1988, [Why some things are darker when wet](https://www.wgtn.ac.nz/scps/staff/pdf/darkerwhenwet.pdf), Applied Optics 27(7), 1278.
443. Indiana Limestone Company, solar reflectance of its stones, as in [Stone World, February 2017](https://www.stoneworld.com/articles/89318-fact-sheet-shows-sri-advantages-of-indiana-limestone).
444. Majasalmi and Bright 2019, [Evaluation of leaf-level optical properties employed in land surface models](https://doi.org/10.5194/gmd-12-3923-2019), Geoscientific Model Development 12, 3923.
445. Masaryk University, [Luminances of a flame of a candle](https://amper.ped.muni.cz/light/luminance/candle/).
446. FH Münster, [Light sources: candle](https://en.fh-muenster.de/ciw/downloads/personal/juestel/juestel/Light_sources_Information_Leaflet_Candle.pdf), information leaflet.
447. Sygns, [Neon tube lights](https://sygns.com/blogs/magazine/neon-tube-lights), a maker of signs.
448. SCHOTT, [optical glass, data sheets](https://uio.no/studier/emner/matnat/fys/FYS2150/v17/kursmateriell/datablader-og-brukermanualer/schott-optical-glass-collection-datasheets-english-17012017.pdf), 2017. SF10 has an index of 1.72825 and an Abbe number of 28.41.
449. Lamb 1932, Hydrodynamics, chapter 9.
450. Simmons and Mysak 2010, [Transmissive properties of Medieval and Renaissance stained glass in European churches](https://doi.org/10.3763/asre.2009.0073), Architectural Science Review 53, 251.
451. Perlin 2002, [Improving noise](https://doi.org/10.1145/566654.566636), ACM Transactions on Graphics 21(3), 681.
452. Worley 1996, [A cellular texture basis function](https://doi.org/10.1145/237170.237267), SIGGRAPH 1996, 291.
453. Jarzynski and Olano 2020, [Hash functions for GPU rendering](https://www.jcgt.org/published/0009/03/02/paper.pdf), Journal of Computer Graphics Techniques 9(3).
454. Gibson 1998, [Constrained elastic surface nets](https://doi.org/10.1007/BFb0056277), MICCAI 1998, 888.
461. Perlin and Neyret 2001, Flow noise, SIGGRAPH Technical Sketches and Applications, 187.
462. Hestroffer and Magnan 1998, Wavelength dependency of the solar limb darkening, Astronomy & Astrophysics 333, 338.
463. Tatum and Fairbairn, [Planetary photometry](https://phys.libretexts.org/Bookshelves/Astronomy__Cosmology/Planetary_Photometry_(Tatum_and_Fairbairn)), chapter 1.
464. International Astronomical Union, [Gazetteer of planetary nomenclature](https://planetarynames.wr.usgs.gov/), kept by the U.S. Geological Survey.
465. Hoffleit and Warren 1991, The bright star catalogue, fifth revised edition, Yale University Observatory.
466. Ballesteros 2012, [New insights into black bodies](https://doi.org/10.1209/0295-5075/97/34008), Europhysics Letters 97, 34008.
467. Portsmouth, Kutz and Hill 2025, EON: a practical energy-preserving rough diffuse BRDF, Journal of Computer Graphics Techniques 14(1), [arXiv:2410.18026](https://arxiv.org/abs/2410.18026).
468. Turquin 2019, [Practical multiple scattering compensation for microfacet models](https://blog.selfshadow.com/publications/turquin/ms_comp_final.pdf), Industrial Light & Magic.
469. Heitz 2014, [Understanding the masking-shadowing function in microfacet-based BRDFs](https://jcgt.org/published/0003/02/03/), Journal of Computer Graphics Techniques 3(2).
470. Belcour and Barla 2017, [A practical extension to microfacet theory for the modeling of varying iridescence](https://doi.org/10.1145/3072959.3073620), ACM Transactions on Graphics 36(4).
471. Academy Software Foundation 2024, [OpenPBR surface specification](https://academysoftwarefoundation.github.io/OpenPBR/).
472. Zeltner, Burley and Chiang 2022, [Practical multiple-scattering sheen using linearly transformed cosines](https://tizianzeltner.com/projects/Zeltner2022Practical/), SIGGRAPH Talks. The formulas are from their [code](https://github.com/tizian/ltc-sheen) and from [MaterialX](https://github.com/AcademySoftwareFoundation/MaterialX), both under the Apache License 2.0.
473. Estevez and Kulla 2017, [Production friendly microfacet sheen BRDF](https://blog.selfshadow.com/publications/s2017-shading-course/imageworks/s2017_pbs_imageworks_sheen.pdf), SIGGRAPH course on physically based shading.
474. Jensen, Marschner, Levoy and Hanrahan 2001, [A practical model for subsurface light transport](https://graphics.stanford.edu/papers/bssrdf/), SIGGRAPH.
475. Chiang, Kutz and Burley 2016, [Practical and controllable subsurface scattering for production path tracing](https://doi.org/10.1145/2897839.2927433), SIGGRAPH Talks.
476. Christensen and Burley 2015, [Approximate reflectance profiles for efficient subsurface scattering](https://graphics.pixar.com/library/ApproxBSSRDF/), Pixar Technical Memo 15-04.
477. King, Kulla, Conty and Fajardo 2013, [BSSRDF importance sampling](https://doi.org/10.1145/2504459.2504520), SIGGRAPH Talks.
478. Zhang and d'Eon 2025, [Real-time subsurface scattering via hybrid ReSTIR path tracing and diffusion](https://www.advances.realtimerendering.com/s2025/content/sss-siggraph-2025-advances-published.pdf), SIGGRAPH course on advances in real-time rendering in games.
479. Khronos Group 2024, [Khronos Data Format Specification 1.4](https://registry.khronos.org/DataFormat/specs/1.4/dataformat.1.4.html), with the formats BC4, BC5, BC7, ETC1S and UASTC.
480. Collet and Kucherawy 2021, [RFC 8878: Zstandard compression and the application/zstd media type](https://www.rfc-editor.org/rfc/rfc8878.html), IETF.
481. Khronos Group 2025, [KTX file format specification 2.0](https://registry.khronos.org/KTX/specs/2.0/ktxspec.v2.html), with BasisLZ in its appendices.
482. Kapoulkine and others, [KHR_meshopt_compression](https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_meshopt_compression), an extension of glTF 2.0, a release candidate. `EXT_meshopt_compression` is its older form.
483. Khronos Group 2021, [KHR_texture_basisu](https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_texture_basisu), an extension of glTF 2.0.
484. Binomial, [Basis Universal](https://github.com/BinomialLLC/basis_universal), version 2.50. The program only made and read files for tests.
485. Schneider 2023, [Nubis Cubed](https://advances.realtimerendering.com/s2023/Nubis%20Cubed%20(Advances%202023).pdf), SIGGRAPH course on advances in real-time rendering in games.
486. Hillaire 2020, [Slides on the atmosphere and clouds of Unreal Engine](https://blog.selfshadow.com/publications/s2020-shading-course/hillaire/s2020_pbs_hillaire_slides.pdf), SIGGRAPH course on physically based shading.
487. Wrenninge, Kulla and Lundqvist 2013, [Oz: the great and volumetric](https://doi.org/10.1145/2504459.2504518), SIGGRAPH Talks. We only read about it in [486].
488. Hu, Yu, Liu, Yan, Wu and Jin 2023, [Deep real-time volumetric rendering using multi-feature fusion](https://doi.org/10.1145/3588432.3591493), SIGGRAPH Conference Proceedings.
489. Stadlbauer et al. 2025, [Adaptive multi-view radiance caching for heterogeneous participating media](https://doi.org/10.1111/cgf.70051), Computer Graphics Forum 44(2), e70051. We only read its summary.
490. Brenguier et al. 2000, [Radiative properties of boundary layer clouds: droplet effective radius versus number concentration](https://doi.org/10.1175/1520-0469(2000)057%3C0803:RPOBLC%3E2.0.CO;2), Journal of the Atmospheric Sciences 57(6), 803.
491. Goudsmit and Saunderson 1940, [Multiple scattering of electrons](https://doi.org/10.1103/PhysRev.57.24), Physical Review 57, 24.
492. Hardin and Sloane 1996, [McLaren's improved snub cube and other new spherical designs in three dimensions](https://doi.org/10.1007/BF02711518), Discrete & Computational Geometry 15, 429.
493. Novák, Selle and Jarosz 2014, [Residual ratio tracking for estimating attenuation in participating media](https://doi.org/10.1145/2661229.2661292), ACM Transactions on Graphics 33(6).
494. World Meteorological Organization, [Guide to Instruments and Methods of Observation](https://community.wmo.int/cimo-guide), WMO-No. 8, chapter 9, on visibility.
495. Jendersie and d'Eon 2023, [An approximate Mie scattering function for fog and cloud rendering](https://research.nvidia.com/labs/rtr/approximate-mie/), SIGGRAPH Talks.
496. Henyey and Greenstein 1941, [Diffuse radiation in the galaxy](https://doi.org/10.1086/144246), Astrophysical Journal 93, 70.
497. Draine 2003, [Scattering by interstellar dust grains. I. Optical and ultraviolet](https://doi.org/10.1086/379118), Astrophysical Journal 598, 1017.
498. Novák, Georgiev, Hanika and Jarosz 2018, [Monte Carlo methods for volumetric light transport simulation](https://doi.org/10.1111/cgf.13383), Computer Graphics Forum 37(2).
499. Chandrasekhar 1950, Radiative Transfer, Oxford University Press.
500. Stamnes, Tsay, Wiscombe and Jayaweera 1988, [Numerically stable algorithm for discrete-ordinate-method radiative transfer in multiple scattering and emitting layered media](https://ntrs.nasa.gov/citations/19880058113), Applied Optics 27, 2502.
501. Kalloniatis and Luu 2007, [Temporal resolution](https://www.webvision.pitt.edu/?p=159), Webvision.
502. Mulholland and Croarkin 2000, Specific extinction coefficient of flame generated smoke, Fire and Materials 24(5), 227.
503. Bond and Bergstrom 2006, [Light absorption by carbonaceous particles: an investigative review](https://doi.org/10.1080/02786820500421521), Aerosol Science and Technology 40, 27.
504. Quintiere and McCaffrey 1980, [The burning of wood and plastic cribs in an enclosure](https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nbsir80-2054v1.pdf), NBSIR 80-2054, table 6-8, which has the values that Hägglund and Persson measured in 1974.
505. Kirchhoff 1860, [Ueber das Verhältniss zwischen dem Emissionsvermögen und dem Absorptionsvermögen der Körper für Wärme und Licht](https://doi.org/10.1002/andp.18601850205), Annalen der Physik 185, 275.
506. Laine, Karras and Aila 2013, [Megakernels considered harmful: wavefront path tracing on GPUs](https://doi.org/10.1145/2492045.2492060), High-Performance Graphics, 137.
507. Aila and Laine 2009, [Understanding the efficiency of ray traversal on GPUs](https://doi.org/10.1145/1572769.1572792), High-Performance Graphics, 145.
508. Ruppert, Herholz and Lensch 2020, [Robust fitting of parallax-aware mixtures for path guiding](https://doi.org/10.1145/3386569.3392421), ACM TOG 39(4), article 147.
610. Nagra and York 1998, FDTD analysis of wave propagation in nonlinear absorbing and gain media, IEEE Transactions on Antennas and Propagation 46, 334.
611. Andreasen and Cao 2009, Finite-difference time-domain formulation of stochastic noise in macroscopic atomic systems, Journal of Lightwave Technology 27, 4530, [arXiv:0901.0430](https://arxiv.org/abs/0901.0430).
612. Andreasen and Cao 2010, Numerical study of amplified spontaneous emission and lasing in random media, Physical Review A 82, 063835, [arXiv:1008.3993](https://arxiv.org/abs/1008.3993).
613. Tang, Statz and deMars 1963, Spectral output and spiking behavior of solid-state lasers, Journal of Applied Physics 34, 2289.
614. Bokil, Cheng, Jiang, Li and Sakkaplangkul 2018, [High spatial order energy stable FDTD methods for Maxwell's equations in nonlinear optical media in one dimension](https://link.springer.com/doi/10.1007/s10915-018-0716-8), Journal of Scientific Computing 77, 330.
615. Milam 1998, Review and assessment of measured values of the nonlinear refractive-index coefficient of fused silica, Applied Optics 37, 546.
616. Morgenthaler 1958, Velocity modulation of electromagnetic waves, IRE Transactions on Microwave Theory and Techniques 6, 167.
617. Segal et al. 2026, About time: observation of time-reflection at optical frequencies, [arXiv:2605.15632](https://arxiv.org/abs/2605.15632).
618. Tirole et al. 2023, Double-slit time diffraction at optical frequencies, Nature Physics 19, 999, [arXiv:2206.04362](https://arxiv.org/abs/2206.04362).
619. Lyubarov, Lumer, Dikopoltsev, Lustig, Sharabi and Segev 2022, Amplified emission and lasing in photonic time crystals, Science 377, 425, [arXiv:2201.12116](https://arxiv.org/abs/2201.12116).
620. Kogelnik 1969, Coupled wave theory for thick hologram gratings, Bell System Technical Journal 48, 2909.
621. Pham, Nore and Brachet 2005, Boundary layers and emitted excitations in nonlinear Schrödinger superflow past a disk, Physica D 210, 203, [arXiv:cond-mat/0408113](https://arxiv.org/abs/cond-mat/0408113).
622. Glorieux, Piekarski, Schibler, Aladjidi and Baker-Rasooli 2025, Paraxial fluids of light, [arXiv:2504.06262](https://arxiv.org/abs/2504.06262).
623. Weideman and Herbst 1986, Split-step methods for the solution of the nonlinear Schrödinger equation, SIAM Journal on Numerical Analysis 23, 485.
624. Blanes and Moan 2002, Practical symplectic partitioned Runge-Kutta and Runge-Kutta-Nyström methods, Journal of Computational and Applied Mathematics 142, 313.
625. Bogoliubov 1947, On the theory of superfluidity, Journal of Physics USSR 11, 23.
626. Tsuzuki 1971, Nonlinear waves in the Pitaevskii-Gross equation, Journal of Low Temperature Physics 4, 441.
627. Kuznetsov and Turitsyn 1988, Instability and collapse of solitons in media with a defocusing nonlinearity, JETP 67, 1583.
628. Rica 2001, A remark on the critical speed for vortex nucleation in the nonlinear Schrödinger equation, Physica D 148, 221.
629. Astrakharchik and Pitaevskii 2004, Motion of a heavy impurity through a Bose-Einstein condensate, Physical Review A 70, 013608.
630. Larré, Recati, Carusotto and Pavloff 2012, Quantum fluctuations around black hole horizons in Bose-Einstein condensates, Physical Review A 85, 013621, [arXiv:1110.4464](https://arxiv.org/abs/1110.4464).
631. Vlasov, Petrishchev and Talanov 1971, Averaged description of wave beams in linear and nonlinear media (the method of moments), Radiophysics and Quantum Electronics 14, 1062.
632. Fibich and Gaeta 2000, Critical power for self-focusing in bulk media and in hollow waveguides, Optics Letters 25, 335.
633. Love 1893, On the motion of paired vortices with a common axis, Proceedings of the London Mathematical Society 25, 185.
634. Pendry, Schurig and Smith 2006, Controlling electromagnetic fields, Science 312, 1780.
635. Kohn, Shen, Vogelius and Weinstein 2008, Cloaking via change of variables in electric impedance tomography, Inverse Problems 24, 015016.
636. Schurig et al. 2006, Metamaterial electromagnetic cloak at microwave frequencies, Science 314, 977.
637. Veselago 1968, The electrodynamics of substances with simultaneously negative values of ε and μ, Soviet Physics Uspekhi 10, 509.
638. Pendry 2000, Negative refraction makes a perfect lens, Physical Review Letters 85, 3966.
639. Werner, Bauer and Cary 2013, A more accurate, stable, FDTD algorithm for electromagnetics in anisotropic dielectrics, Journal of Computational Physics 255, 436, [arXiv:1212.4857](https://arxiv.org/abs/1212.4857).
640. Nehls, Dineen, Liu, Poole, Brio and Moloney 2018, Stable 3D FDTD method for arbitrary fully electric and magnetic anisotropic Maxwell equations, [arXiv:1801.08506](https://arxiv.org/abs/1801.08506).
641. Ashkin, Dziedzic, Bjorkholm and Chu 1986, Observation of a single-beam gradient force optical trap for dielectric particles, Optics Letters 11, 288.
642. Bécache, Fauqueux and Joly 2003, Stability of perfectly matched layers, group velocities and anisotropic waves, Journal of Computational Physics 188, 399.
643. Mie 1908, Beiträge zur Optik trüber Medien, Annalen der Physik 330, 377.
644. Debye 1909, Der Lichtdruck auf Kugeln von beliebigem Material, Annalen der Physik 335, 57.
645. MolTech, [Calomel](https://mt-berlin.com/frames_ao/descriptions/calomel.htm), data sheet with its indices.
650. Goodman 2007, Speckle phenomena in optics, Roberts, section 4.4.
651. Bar, Alterman, Gkioulekas and Levin 2019, [A Monte Carlo framework for rendering speckle statistics in scattering media](https://arxiv.org/abs/1901.06931), ACM TOG 38(4).
652. Steinberg and Yan 2022, [Rendering of subjective speckle formed by rough statistical surfaces](https://sites.cs.ucsb.edu/~lingqi/publications/paper_subjective_speckle.pdf), ACM TOG 41(1).
653. [miepython 3.2](https://github.com/scottprahl/miepython), whose tests list the published numbers.
654. Airy 1838, On the intensity of light in the neighbourhood of a caustic, Transactions of the Cambridge Philosophical Society 6, 379.
655. Airy 1835, On the diffraction of an object-glass with circular aperture, Transactions of the Cambridge Philosophical Society 5, 283.
656. Steinberg, Ramamoorthi, Bitterli, Mollazainali, d'Eon and Pharr 2024, [A free-space diffraction BSDF](https://research.nvidia.com/labs/rtr/publication/steinberg2024diffraction/), ACM TOG 43(4), 113.
657. Georgiev, Křivánek, Hachisuka, Nowrouzezahrai and Jarosz 2013, [Joint importance sampling of low-order volumetric scattering](https://doi.org/10.1145/2508363.2508411), ACM TOG 32(6).
658. Zimmer, Rousselle, Jakob, Wang, Adler, Jarosz, Sorkine-Hornung and Sorkine-Hornung 2015, [Path-space motion estimation and decomposition for robust animation filtering](https://doi.org/10.1111/cgf.12685), Computer Graphics Forum 34(4), 131.
659. Page 1954, [Continuous inspection schemes](https://doi.org/10.1093/biomet/41.1-2.100), Biometrika 41(1/2).
660. Metropolis, Rosenbluth, Rosenbluth, Teller and Teller 1953, [Equation of state calculations by fast computing machines](https://doi.org/10.1063/1.1699114), Journal of Chemical Physics 21(6).
