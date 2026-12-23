# ferron

Modular GPU physics engine in pure safe Rust, with an interactive studio. So far it simulates particle life, flocks, jelly and cloth in 2D and 3D, and light: a Solar System at exact `1:1` NASA scale or as an exaggerated Orrery, a verified rotating Kerr black hole, an optical sandbox, and continuous graded-index (GRIN) optics.

![Exaggerated Orrery Solar System with 5778K Sun, all 8 planets, moons, Rayleigh skies, and Saturn rings](docs/solar-system.png)

![Particle life in 2D, where 60,000 particles of six species form cells with rings around them](docs/particle-life.png)

![Particle life in 3D, with 40,000 particles in a cube](docs/particle-life-3d.png)

![12,000 particles of three species in 3D, split into flocks that each fly together](docs/flock-3d.png)

![The Vicsek model in 2D, where 60,000 particles coloured by direction move in dense bands](docs/vicsek.png)

![Particle Lenia in 2D, where 9,000 particles form a web of cells and small rings](docs/particle-lenia.png)

![Twelve soft balls, blocks and rings in 3D that fell on top of each other](docs/jelly-3d.png)

![A cloth in 3D that hangs from its corners and holds five balls](docs/cloth-3d.png)

![Binary star system with Red Dwarf and Blue Giant casting real dual-colored overlapping shadows behind Earth](docs/binary-stars.png)

![Rogue Schwarzschild black hole dropped in front of Earth bending sunlight into crossed lensed shadows](docs/blackhole-lensing.png)

![True-ratio 1:1 Solar Eclipse with Moon at exact 363,300 km perigee casting a tapering umbra onto Earth](docs/solar-eclipse.png)

![Saturn at exact 1:1 scale with 1.28-2.35 R icy rings casting translucent shadows in 5778K sunlight](docs/saturn-rings.png)

![Multi-emitter photon sandbox with green laser, white beam, beam splitter, diamond prism, and planetary atmosphere](docs/sandbox.png)

![Dispersive prism and concave mirror spectral caustic](docs/photons-prism.png)

![Rotating Kerr black hole rendered by ferron](docs/kerr-blackhole.png)

## Overview

`ferron` is a modular GPU physics engine built on `wgpu` (Vulkan) and WGSL compute shaders, with no `unsafe` code. Each simulation is a library crate of its own, so a program can take only what it needs. The `ferron` binary puts them all in one studio with a headless command line. More kinds of physics are planned in 2D and 3D: see the [design](docs/design.md).

* **ferron-core**: 2D and 3D types, and random numbers from a seed or for any step and particle.
* **ferron-gpu**: The GPU device that the simulations share, timing, reading results back, random numbers, prefix sums, and sorting.
* **ferron-view**: AgX tone mapping, light spectra to colours, drawing particles, and writing images.
* **ferron-grid**: Finds which particles are near each other in 2D and 3D, the base for the particle simulations.
* **ferron-particles**: Particle life, where species attract, repel and chase each other, flocks, the Vicsek model, Particle Lenia, and springs for jelly, cloth and ropes.
* **ferron-blackhole**: Backward-traced 3D rotating Kerr black hole renderer verified against an independent Boyer-Lindquist CPU `f64` oracle.
* **ferron-photons**: Real-time forward-in-time spectral (`380..780 nm`) photon engine for optical sandboxes with many light sources, continuous GRIN eikonal fields, and curved equatorial Ingoing Kerr-Schild spacetime.
* **ferron-space**: True-ratio `f64` Keplerian Solar System with planet pictures, drawn by `ferron-photons`.
* **ferron-app**: The `egui` studio and headless command line for rendering, benchmarking, and physics verification.

## Features

* **Real (1:1) & Orrery Solar System modes**: Switch live between exact `1:1` NASA radii, J2000 mean semi-major axes, eccentricities, Kepler's Third Law periods, and Bond albedos for the Sun, all 8 planets, Moon, Io, Europa, and Saturn's rings (`1.28-2.35 R`), or an exaggerated `Orrery` view where the Sun, every planet, moon, Rayleigh atmosphere, and ring shadow fit together on one screen — all rendered with real 2K spacecraft textures, mipmapped 3D sphere lighting, live axial rotation, Cassini ring banding, and eclipse umbra/penumbra shading.
* **Floating-origin camera & frustum-sampled sunlight**: Computes camera-relative `f64` coordinates before GPU upload and switches automatically to frustum importance-sampled finite-angular-disk `5778 K` sunlight (`0.533 deg` at Earth, `0.056 deg` at Saturn, `0.018 deg` at Neptune), enabling seamless zoom across more than six orders of magnitude (`90 AU` down to `7,500 km`) with true total/annular solar eclipses, Rayleigh-refracted lunar eclipses, Saturn ring shadows, and Io transits.
* **Editable Space (Star Classes, Binary Stars & Rogue Black Hole)**: Swap the Sun's Planck spectrum live between **Red Dwarf (`3,100 K`)**, **Sun (`5,778 K`)**, and **Blue Giant (`12,500 K`)**; spawn a draggable orbiting **Binary Companion Star** that casts real dual-colored overlapping shadows across every planet; or drop a draggable **Schwarzschild Black Hole** into the Solar System to bend sunlight and planet shadows via exact isotropic General Relativity (`n(r) = (1+u)^3/(1-u)` with Shapiro delay in Wavefront mode).
* **KSP/KSA map view & staged astronomical events**: Draws live Keplerian orbit ellipses, clickable body reticles, logarithmic time warp (`1x` to `30d/s`), live telemetry (view height, Sun distance, solar angular diameter, and light-travel delay), and one-click presets for `Lunar Eclipse`, `Solar Eclipse`, `Saturn Rings`, `Io Transit`, `Binary Shadows`, and `BH Lensing`.
* **Multi-emitter physical light sources**: Combine up to 16 simultaneous emitters (`Beam`, `Point`, `Spotlight`, `Star Disk`) with equal-energy white, true Planck blackbody temperatures (`2000-15000 K`), or monochromatic lasers (`400-700 nm`).
* **Interactive photon sandbox & real glass catalog**: Click to move, `Shift+drag` to rotate, add (`Prism`, `Lens`, `Mirror`, `Arc`, `Beam Splitter`, `Matte Wall`, `Planet`, `Stop`), or delete elements live using published refractive dispersion (`Water`, `BK7 Glass`, `SF11 Flint`, `Diamond`, plus studio `High-Disp`), exact unpolarized Fresnel reflection/refraction, TIR, and Lambertian albedo scattering.
* **Continuous GRIN eikonal optics**: Integrates Fermat's eikonal Hamiltonian `H = 1/2 (|p|^2 - n(x, lambda)^2) = 0` via RK4 across an aberration-free **Luneburg Lens**, a chromatic inverse-square **Optical Black Hole**, and a **Thermal Mirage** caustic.
* **Exact rotating Kerr geodesics (3D & 2D)**: Traces 3D Outgoing Kerr-Schild geodesics with a Page-Thorne (1974) accretion disk and 2D forward Ingoing Kerr-Schild photon wavefronts with Shapiro delay and frame-dragging asymmetry across `a in [-0.998, +0.998]`.
* **High-FPS stochastic strided spectral splatting**: Accumulates strictly non-negative fixed-point CIE 1931 XYZ with unbiased strided arc-length splatting, smooth temporal EMA for animated orbits, and automatic idle convergence.
* **Independent verification**: Tests GPU black hole outputs against a CPU `f64` Boyer-Lindquist DOPRI5 oracle, alongside unit tests for NASA radii/Kepler's Third Law/eclipse geometry, Fresnel/prism refraction, Planck/Rayleigh physics, GRIN lensing, and headless `lavapipe` determinism.
* **Particle life in 2D and 3D**: Up to a million particles of 1 to 16 species, with rules you can change while it runs. A step with a million takes 0.6 ms in 2D and 1.7 ms in 3D on an RTX 4080 ([benchmarks](docs/benchmarks.md#particles)).
* **Flocks and the Vicsek model in 2D and 3D**: Boids that keep apart, fly the same way and stay together, with a field of view, and the standard physics model of flocking, whose order matches [published values](docs/design.md#particles-ferron-particles).
* **Jelly and cloth in 2D and 3D**: Soft things made of particles and springs that you can grab, throw and tear. Swings, sound waves and hanging chains [match their formulas](docs/design.md#particles-ferron-particles), and a step with a million particles takes 0.9 ms in 3D.
* **Particle Lenia in 2D and 3D**: Artificial life in which particles gather into cells and rings that turn, crawl and divide.
* **Fast neighbour search**: Sorts a million particles into a 2D or 3D grid in 0.07 ms on an RTX 4080 ([benchmarks](docs/benchmarks.md)), in boxes with walls or wrap-around, and is checked against brute force.
* **Same input, same result**: `clippy.toml` bans hash maps, wall-clock reads and platform float functions in every crate, which use `libm` instead.
* **Pure safe Rust**: Compiles with `unsafe_code = "forbid"`, embedded WGSL shaders, and no C/C++ build toolchain.

## Installation

### Requirements

* Rust `1.100` or newer (edition 2024)
* GNU Make
* A Vulkan 1.2+ driver (NVIDIA, AMD, Intel, or Mesa `lavapipe` for software headless verification; `make test` requires `lavapipe`)

### Build

```sh
git clone https://github.com/grunclepug/ferron
cd ferron
make build
sudo make install
```

## Usage

### Unified Interactive Studio

Launch the unified studio — it opens in the **Space** tab on the exaggerated **Orrery** Solar System view, with a minimal three-tab top bar (**Space**, **Sandbox**, defaulting to **Prism**, and **Particles**) and presets inside each tab's controls panel:

```sh
ferron
ferron photons view --scene solar-system --solar-scale real --solar-focus solar-eclipse
ferron photons view --scene solar-system --solar-scale orrery
ferron photons view --scene prism
ferron view --spin 0.95 --radius 22 --inclination 82
ferron particles view --count 60000
ferron particles view --scene life-3d --species 4 --seed 3
ferron particles view --scene flock-3d --count 12000
ferron particles view --scene vicsek-2d
ferron particles view --scene lenia-2d --count 9000
ferron particles view --scene jelly-3d --species 12
ferron particles view --scene cloth-3d
```

Tabs & built-in presets:

* **Space**: `Solar System` (`Orrery` & `Real (1:1)`, `4`), `Black Hole 3D` (`0`), `Kerr Beam` (`9`), `Kerr Pulsar`
* **Sandbox**: `Prism` (`1`, default), `Cavity` (`2`), `Lens` (`3`), `Multi-Lab` (`5`), `Luneburg` (`6`), `Optical BH` (`7`), `Mirage` (`8`)
* **Particles**: `Life 2D` (`L`, default), `Life 3D` (`K`), `Flock 2D` (`B`), `Flock 3D` (`F`), `Vicsek 2D` (`V`), `Vicsek 3D` (`X`), `Lenia 2D` (`U`), `Lenia 3D` (`I`), `Jelly 2D` (`J`), `Jelly 3D` (`G`), `Cloth 2D` (`T`), `Cloth 3D` (`Y`)

### Headless Rendering, Benchmarks & Verification

```sh
ferron photons render --scene solar-system --solar-focus solar-eclipse --frames 120 --output solar-eclipse.png
ferron photons render --scene solar-system --solar-focus lunar-eclipse --frames 120 --output lunar-eclipse.png
ferron photons render --scene solar-system --solar-focus saturn --frames 120 --output saturn.png
ferron photons render --scene solar-system --solar-focus io-transit --frames 120 --output io-transit.png
ferron photons render --scene solar-system --solar-focus solar-eclipse --mode pulse --frames 72 --output solar-pulse.png
ferron photons bench --scene solar-system --solar-focus lunar-eclipse --width 1920 --height 1080

ferron render --spin 0.998 --radius 20 --inclination 82 --output kerr.png
ferron bench --spin 0.998
ferron verify --width 512 --height 512

ferron --software photons view --scene prism --width 640 --height 400 --headless out/
ferron --software view --width 640 --height 400 --headless out/ --frames 4
```

`--headless DIR` renders the full studio (simulation plus UI overlay) offscreen on a fixed 60 Hz clock instead of opening a window, and writes `studio.png` and a deterministic `studio-state.txt` into `DIR`. Identical runs on the same adapter produce byte-identical state dumps. `--input FILE` plays back keys, clicks, drags and scrolls while it runs; [`tests/input`](crates/ferron-app/tests/input) has examples.

### Interactive controls

| Key / Input | Action |
| --- | --- |
| `0` / `1`-`9` | Switch named mode (`0` = Kerr Black Hole 3D, `1`-`9` = forward photon presets) |
| `H` / `Tab` | Toggle minimal floating HUD visibility |
| `P` | Pause / resume the orbital clock (Solar System) or the particles |
| Left click / drag | Focus clicked body or pan (Solar System), orbit (3D Black Hole), drag emitter / optical element, or pan / orbit the particles |
| `Shift` + Left drag | Rotate selected optical element |
| Right drag | Aim active photon emitter beam angle, or grab jelly and cloth |
| Scroll wheel | Seamless zoom across 6+ orders of magnitude (Solar System), adjust camera field of view, or zoom in on the particles |
| `M` | Toggle Steady accumulation vs Wavefront pulse mode |
| `Space` | Fire synchronized photon wavefront pulse (Wavefront mode), or pause / resume the particles |
| `L` / `K` / `B` / `F` / `V` / `X` / `U` / `I` / `J` / `G` / `T` / `Y` | Switch to a particle preset |
| `N` / `C` | New rules, noise or shapes for the particles / start them over |
| `[` / `]` | Halve / double Solar System time warp, or decrease / increase Kerr spin `a` / dispersion scale |
| `Q` / `E` | Rotate selected object or emitter angle |
| `Delete` / `Backspace` | Delete selected object or extra emitter |
| `-` / `=` | Decrease / increase exposure |
| `S` | Save full-resolution PNG screenshot |
| `R` | Reset current mode |
| `Esc` | Quit |

### Configuration (Forward Photons, Solar System & GRIN)

| Flag | Default | Description |
| --- | --- | --- |
| `--scene` | `prism` | Preset: `prism`, `cardioid`, `lens`, `solar-system`, `sandbox`, `luneburg`, `optical-bh`, `mirage`, `kerr-beam`, `kerr-pulsar` |
| `--solar-focus` | `system` | Solar System focus or event: `system`, `inner`, `lunar-eclipse`, `solar-eclipse`, `saturn`, `io-transit`, `sun`, `mercury`, `venus`, `earth`, `moon`, `mars`, `jupiter`, `io`, `uranus`, `neptune` |
| `--solar-scale` | `orrery` | Solar System scale: `orrery` / `cartoon` (exaggerated all-in-one view) or `real` (`1:1` exact NASA ratios) |
| `--mode` | `accumulate` | Transport mode: `accumulate` (Steady) or `pulse` (Wavefront) |
| `--photons` | `1000000` | Photon pool size (persistent count in Wavefront; scaled per-frame batch in Steady) |
| `--substeps` | `4` | Integration substeps per frame in Wavefront mode |
| `--spin` | `0.95` | Kerr black hole spin `a` in `[-0.998, +0.998]` |
| `--dispersion` | preset | Dispersion multiplier (`0.0` = achromatic) |
| `--strength` | `1.0` | GRIN refractive field strength multiplier |
| `--exposure` | `1.0` | Radiance exposure multiplier |
| `--seed` | `42` | Deterministic PRNG seed |
| `--software` | `false` | Force the Mesa `lavapipe` (`llvmpipe`) software Vulkan adapter; fails if it is not installed |
| `--headless` | unset | `view` / `photons view`: render the studio offscreen into this directory instead of opening a window |
| `--frames` | `8` | With `--headless`: studio frames to step before capturing |
| `--input` | unset | With `--headless`: script of keys and pointer actions to play back |

### Configuration (Particles)

The box is 1.6 x 1 in 2D and 1 x 1 x 1 in 3D. `ferron particles view` also takes `--headless`, `--frames` and `--input` from the table above. The other flags are for the scene it opens with. The rest start with their defaults.

| Flag | Default | Description |
| --- | --- | --- |
| `--scene` | `life-2d` | `life-2d`, `life-3d`, `flock-2d`, `flock-3d`, `vicsek-2d`, `vicsek-3d`, `lenia-2d`, `lenia-3d`, `jelly-2d`, `jelly-3d`, `cloth-2d` or `cloth-3d` |
| `--count` | see below | How many particles, up to `1000000`. Jelly and cloth take about as many, and need more steps the more there are, so with too many they move in slow motion |
| `--species` | see below | How many species, up to `16`. The Vicsek model and Particle Lenia only have one. For jelly and cloth, how many things there are |
| `--radius` | see below | How far particles notice each other, `0.001` to `0.3`. The default shrinks when there are more particles, and the maximum when there are very many. Has no effect on jelly and cloth, where it follows from the count |
| `--seed` | see below | Chooses where the particles start, the rules of particle life, the noise of the Vicsek model, and the shapes of jelly |

| Scenes | Count | Species | Radius | Seed |
| --- | --- | --- | --- | --- |
| `life-2d`, `life-3d` | `20000` | `6` | `0.03`, `0.09` | `8` |
| `flock-2d`, `flock-3d` | `4000`, `8000` | `3` | `0.05`, `0.1` | `1` |
| `vicsek-2d`, `vicsek-3d` | `32000` | `1` | `0.01`, `0.025` | `1` |
| `lenia-2d`, `lenia-3d` | `4500`, `4000` | `1` | `0.1`, `0.25` | `1` |
| `jelly-2d`, `jelly-3d` | `6000`, `12000` | `6` | | `1` |
| `cloth-2d`, `cloth-3d` | `3000`, `14000` | `4` | | `1` |

## Using the Crates

A program that already has a `wgpu` device can run the simulations on it. Each GPU crate publishes the limits it needs, and draws into your command encoder and texture:

```rust
use ferron_gpu::GpuContext;
use ferron_photons::gpu_sim::{PhotonPipeline, PhotonSettings, required_limits};
use ferron_photons::scene::{PhotonScene, PhotonSceneId};

// Ask for these limits when you create the device.
let limits = required_limits(width, height, 1_000_000, None);

let gpu = GpuContext::from_wgpu(instance, adapter, device, queue);
let mut photons = PhotonPipeline::new(&gpu, width, height, 1_000_000, format, None)?;
let prism = PhotonScene::preset(PhotonSceneId::Prism).frame();
photons.encode_frame(&gpu, &mut encoder, &view, &prism, &PhotonSettings::default(), false);
```

`GpuContext::new_headless` creates a device instead, for programs without one.

## Development

```sh
make run
make test       # includes the reference images
make lint
make fmt
make fmt-check
make ci
make build
make bench      # every benchmark: blackhole-bench, photons-bench, grid-bench and particles-bench
make render
make golden     # rewrite the reference images and studio states after an intended change
make clean
```

To add a simulation to the studio, write a module that implements the `Simulation` trait in [`studio/simulation.rs`](crates/ferron-app/src/studio/simulation.rs) and add a line to `simulations` in [`studio.rs`](crates/ferron-app/src/studio.rs).

## Texture Credits

* **Sun, Mercury, Venus, Earth (+ Clouds), Moon, Mars, Jupiter, Saturn (+ Rings), Uranus, Neptune**: [Solar System Scope Textures](https://www.solarsystemscope.com/textures/) (NASA elevation and spacecraft imagery, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
* **Io & Europa**: NASA / JPL / USGS Galileo and Voyager global mosaics (Public Domain / CC0 via Wikimedia Commons). See [crates/ferron-space/assets/planets/CREDITS.md](crates/ferron-space/assets/planets/CREDITS.md).

## Contributing

Fork the repository and open a pull request.

## License

MIT. See [LICENSE](LICENSE).

## Author

Chad Humphries | [Website](https://grunclepug.com/) | [GitHub](https://github.com/GrunclePug) | [More projects](https://github.com/GrunclePug?tab=repositories)
