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
| `ferron-view` | Colour science, tone mapping, drawing points, solid shapes, things that glow, fields, volumes, water, flows, liquids, matter made of grains, smoke and fire, PNG output | both | both |
| `ferron-grid` | Finds which particles are near each other, and the surface around them | GPU | both |
| `ferron-denoise` | Makes clear pictures from a few paths of light for each pixel, and larger ones | GPU | pictures |
| `ferron-particles` | Particle life, flocking, Particle Lenia, springs | GPU | both |
| `ferron-bodies` | Rigid and soft bodies, joints, contacts | CPU, rigid bodies also GPU | both |
| `ferron-gravity` | Orbits, and gravity between many bodies | CPU `f64`, many bodies on the GPU | both |
| `ferron-fluids` | Liquids, smoke, fire, airflow | GPU | both |
| `ferron-materials` | Sand, snow, mud, elastic solids, simple liquids | GPU | both |
| `ferron-fields` | Heat, sound, water waves, electromagnetism | GPU | both |
| `ferron-photons` | Light: refraction, scattering, curved space | GPU | both |
| `ferron-blackhole` | Rotating black hole renderer | GPU | 3D |
| `ferron-radiation` | Fast particles, the light they make, X-rays, gamma rays and neutrons, and what detects them | CPU `f64`, light and pictures on the GPU | both |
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
simulations   particles  bodies  gravity  fluids  materials  fields  photons  blackhole  radiation
scenes        ferron-space  ferron-coupling
programs      ferron-app
```

* A crate may depend on layers above it in this list, never on its own layer or a lower one. Tests may break this rule: `ferron-photons` checks itself against `ferron-blackhole`, `ferron-denoise` is compared on pictures of `ferron-photons`, and `ferron-grid` finds surfaces around liquids of `ferron-fluids` and matter of `ferron-materials`.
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

wgpu counts the rounds of every loop in a shader, to stop one that never ends. A driver can't write such a loop out by itself then, and arrays that the loop indexes stay in memory. `write_out_loops` in `ferron-gpu` does it in the source, for loops of up to 8 rounds, such as those over the axes. The results are the same but for rounding. It isn't done for every shader, because it only pays off for some: a step of smoke with 128 x 128 x 128 cells went from 11.4 to 7.2 ms on an RTX 4080, a pass of light in 3D became 1.1 to 2.3 times as fast in nearly all scenes, and heat 1.1 to 1.2 times. For sand, airflow, particles, sound and shallow water it changed nothing, and liquids took 5% longer.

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
* **Fire.** Fuel is a gas that burns where it is hot enough and has air. It turns into heat, smoke and burnt air. Hot smoke glows its heat away with the fourth power of the temperature. How fast depends on the smoke in it with `smoke_glow`, for [light in 3D](#coupling-ferron-coupling). The heat that is left after a step is exact, so long steps don't cool it below its surroundings.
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

What it can't do: materials that bend light differently in different directions, light that is strong enough to change them, magnets, sound in solids, wind that carries sound, air that dampens it, heat that shines or flows with air, metal that melts, and waves that break on deep water. Two of the numbers in the studio are only estimates by nature: how long a room sounds (Eyring's formula), and how fast sound comes around corners.

`ferron-photons` traces rays without wave phase, so the two are only comparable where waves don't matter, such as the angle at which light bends at a glass surface.

### Light, relativity and space

`ferron-photons` follows light forward in a plane, `ferron-space` puts the solar system in that plane, and `ferron-blackhole` traces a rotating black hole backwards in 3D. They keep their methods and tests. Light and the solar system in 3D are new code next to them.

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

In the [benchmark](benchmarks.md#light-in-3d), ours beats the plain method at equal time where light goes through glass or from mirrors to walls, except in the diamond. There, and where a simple lamp shines on simple things, it loses a little. Joining by lines is the part that gains least: without it, the pictures are about as good.

What it can't do or gets wrong:

* Light is rays. There is no diffraction or interference, so no colours of thin films, and no polarisation: glass reflects the mean of both kinds.
* Bright patterns are a little blurred in the first passes, by as much as the distance at which paths meet.
* A scene has at most 48 things, 32 of them clear, and 16 lamps. All rays try all things, which is fast for these numbers and slow for thousands. That is the place for a tree of boxes, or for ray tracing hardware.
* Space near a mass must be clear, without haze.
* Sapphire has no double refraction, and the stars in the background are made up.
* Stained glass is worked out in red, green and blue, not wavelength by wavelength, because nobody knows the spectrum of three numbers in a deep layer.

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
* **How the hardware is turned on.** `wgpu` counts ray queries as an experiment, and gives out the token for experiments only in `unsafe` code, which ferron doesn't have. `GpuContext::new_headless_with_rays` asks `khal` for the device instead, which comes with Nexus and makes one in a safe function. It can't make a device for a window, so the studio uses the tree. A host that makes its own device can turn ray queries on, and `Way::best` then finds them.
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

This is the plan for stages 11 to 17. Everything in it is a *candidate* until its stage is done, and then its text moves to the part of its crate.

**Light in slow motion.** Every path also carries the time that its light took, with the group index of the glass. The film gets a slice for each moment, so a flash is followed once and can then be watched forwards, backwards and from the same place at any speed. What it is checked against: a flash in a room must add up to the picture that the same lamp gives when it stays on, echoes arrive after their length over the speed of light, and blue falls behind red in glass by the measured index. Three things follow from it:

* An observer who moves at almost the speed of light sees places at the time when their light left, brighter and bluer ahead. A ball still has a round outline, and a cube looks turned (Terrell and Penrose, photographed in 2025).
* A camera that measures when light comes back from a wall can find what is around the corner. Migration in the frequency domain (Lindell, Wetzstein and O'Toole 2019) turns the echoes into a shape.
* A flash that moves is the wrong thing for a denoiser that keeps its last picture. Slices are cleaned by gathering more light, and ray reconstruction stays for pictures that move without a flash.

**Black holes with gas.** Light is gathered along each ray through gas that glows and absorbs, with its polarisation carried along the ray. The published tests between the codes of the Event Horizon Telescope are the known answers. Two black holes use the metric of Combi and Ressler (2024), which adds two boosted black holes and joins them to the one that is left. The gas itself needs magnetohydrodynamics in the metric of Kerr. That is a crate of its own, `ferron-plasma`, whose cells the renderer reads.

**Waves in 3D light.** Following waves through a whole scene (Steinberg and Pharr 2026) takes minutes to hours for a picture. Formulas for each thing are exact enough where the waves only matter in a small place: the layers of a film, the lines of a grating, a drop, a crystal. Light then carries its polarisation between them.

**Single photons.** A photon in a set of mirrors and glass is a sum of ways with an amplitude each. Which detector clicks is drawn from the exact chances. ferron never draws a path that a photon took, because there is none.

**Strong and fast light.** `ferron-fields` follows the field itself, so it can also follow atoms that give light more energy, glass whose index grows with the light in it, and an index that jumps while a wave is inside.

**Light in large scenes.** Then light in 3D gets the same hardware, which lifts its limit of 48 things. Whether paths that are used again (ReSTIR with paths from both ends, 2025) beat ours at the same time is measured first.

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

* **Each step waits for the graphics card.** Rapier runs on the processor and needs the pushes before it can go on. Finding the speed and waiting for it add 0.15 to 0.4 ms to a step of the air, however small the scene is ([benchmarks](benchmarks.md#coupling)). Cloth and air stay on the graphics card, so many of their steps go in one piece.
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

Stages 1 to 10 are done. The next ones take light further. What they build on is in [Light, taken further](#light-taken-further).

11. **Light in slow motion.** The time that light takes, in `ferron-photons`.
12. **Black holes with gas.** `ferron-blackhole` gets glowing gas with depth, polarised light, two black holes that merge, and an observer who falls in. Then the magnetised gas itself, in `ferron-plasma`.
13. **Waves in 3D light.** Polarised light, thin films, crystals, gratings, small drops and ice, in `ferron-photons`.
14. **Single photons.** `ferron-quantum`.
15. **Strong and fast light.** Lasers, light that changes what it goes through, and matter that changes while light is in it, in `ferron-fields`.
16. **Radiation.** Cherenkov light, X-rays, PET, neutrons, and what detects them, in `ferron-radiation`. [Done](#radiation-ferron-radiation).
17. **Light in large scenes.** The ray tracing hardware of graphics cards, and paths that are used again in the next picture.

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
168. Simon, Hanika, Zirr and Dachsbacher 2017, Line integration for rendering heterogeneous emissive volumes, Computer Graphics Forum 36(4), 101.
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
