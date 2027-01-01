# ferron

Modular physics engine in pure safe Rust, with an interactive studio. So far it simulates airflow, smoke and fire, liquids, sand, snow and mud, rigid and soft bodies, orbits, particle life, flocks, jelly and cloth, heat, sound, water waves and electromagnetic fields in 2D and 3D, fast particles with the light they make and what detects them, neutrons, X-rays, CT and PET scans, and light: glass, metal, water and haze in 3D, soap bubbles, crystals, halos and other things that light does because it is a wave, the solar system in 3D on real dates, a flat Solar System at exact `1:1` NASA scale or as an exaggerated Orrery, rotating black holes with glowing gas, alone and in pairs that merge, an optical sandbox, and continuous graded-index (GRIN) optics. Single photons, electrons and atoms follow quantum physics, on an optical table that you can build on, and as waves in 2D and 3D. Gas that conducts drags magnetic fields along, in boxes and into a rotating black hole. They also meet: bodies float, fly and drive through sand, flags wave in the wind, and a fire lights up what is around it.

![Exaggerated Orrery Solar System with 5778K Sun, all 8 planets, moons, Rayleigh skies, and Saturn rings](docs/solar-system.png)

![A street at night after the rain, whose neon signs shine on the wet road. All light in it is photons, at about 60 pictures a second](docs/place-street.png)

![The church of an abbey in the morning, with the Sun through its coloured windows, also live](docs/place-church.png)

![A kitchen in the light of three bulbs, with a laid table, copper pots and a radio, also live](docs/place-kitchen.png)

![A dam broke, and 300,000 particles of water hit a block and splash up, with sunlight on the floor below](docs/dam-break.png)

![A drop of water fell into a pool, and a jet shoots up where it went in. The waves gather sunlight in bright lines](docs/water-drop.png)

![White smoke in the sun that rolls up around a ball of copper, in 3D](docs/smoke.png)

![Glass balls and a gold ring in 3D that gather the light of a lamp on a table](docs/glass-balls.png)

![Sunlight through the waves of a pool in 3D, with bright lines on its floor](docs/pool.png)

![A soap bubble in 3D whose film drains, with bands of colour from its thin top to its thick bottom](docs/soap-bubble.png)

![A ring and two sundogs around a low Sun, with the arcs that crystals of ice in the air make](docs/ice-halos.png)

![The same pool while its water moves, on the left with one path of light for each pixel, and on the right after ray reconstruction](docs/ray-reconstruction.png)

![The shadow of the Moon on Romania on 11 August 1999 at 11:03 UT, in the solar system in 3D](docs/eclipse-1999.png)

![Saturn in 3D with the shadow that it throws on its rings](docs/saturn-3d.png)

![A flash of light that is half way through a bottle of water, 750 trillionths of a second after it started](docs/slow-light.png)

![A disk of glowing gas around a black hole that spins. Its far side is bent up over the shadow and its underside shows below](docs/black-hole-disk.png)

![Two black holes shortly before they merge, each with a small disk of gas, in front of the Milky Way that both bend](docs/black-holes.png)

![A core of 90 fuel rods that glows blue in a deep pool of water](docs/reactor.png)

![A muon in a tank with 11,129 sensors, and the ring of blue light that it makes on them](docs/cherenkov-tank.png)

![A wrecking ball on a chain that breaks through a brick wall in 3D](docs/wrecking-ball.png)

![A fire at night whose flames are the only light on the stones, a log, a rock and a tarp around it](docs/firelight.png)

![A buggy that drove over dunes of 150,000 grains of sand and left its tracks in them](docs/buggy.png)

![A barge with boxes on it that floats in water, in 3D](docs/barge.png)

![A campfire in 3D whose flames light the stones, logs and trees around it](docs/campfire.png)

![Air that rolls up behind the tips of a wing in the wind, in 3D](docs/wing-tips.png)

![A pyramid of 50,000 boxes in 3D, simulated on the GPU, with two large balls that were thrown into its side](docs/pyramid-gpu.png)

![1,500 boxes, balls, cones, stones and jacks in 3D that fell into a pile](docs/pile-3d.png)

![Soft and hard cubes and balloons in a cloth between four posts](docs/soft-bodies.png)

![An hourglass with 300,000 grains of sand in layers, which mix below](docs/hourglass.png)

![A heavy ball that rolls a track into 300,000 grains of snow](docs/ball-on-snow.png)

![A star of 0.8 suns flew past the Sun, 15 times as far away as Earth, and flung the outer planets off their orbits](docs/passing-star.png)

![Two galaxies with a million stars and bodies of dark matter that passed each other, with a bridge between them and long tails](docs/galaxies.png)

![A galaxy with a million stars and bodies of dark matter that has grown spiral arms](docs/galaxy.png)

![A ball of a million pieces of the universe, which gravity has pulled into threads and clumps](docs/cosmic-web.png)

![The Pythagorean problem, where three bodies that start at rest fall past each other in chaos](docs/three-bodies.png)

![60 double pendulums in 2D that started almost the same and end up all over the place](docs/pendulums.png)

![A tsunami that has passed an island and is about to reach the coast](docs/tsunami.png)

![Light as waves, which a glass lens gathers in a spot](docs/field-lens.png)

![A laser: light that runs around in a glass disc full of pumped atoms, and leaves through a strip of glass](docs/disc-laser.png)

![Radar waves that a cloak leads around a metal rod, so that behind it they look as if there was nothing](docs/cloak.png)

![Particle life in 2D, where 60,000 particles of six species form cells with rings around them](docs/particle-life.png)

![Particle life in 3D, with 40,000 particles in a cube](docs/particle-life-3d.png)

![12,000 particles of three species in 3D, split into flocks that each fly together](docs/flock-3d.png)

![The Vicsek model in 2D, where 60,000 particles coloured by direction move in dense bands](docs/vicsek.png)

![Particle Lenia in 2D, where 9,000 particles form a web of cells and small rings](docs/particle-lenia.png)

![Twelve soft balls, blocks and rings in 3D that fell on top of each other](docs/jelly-3d.png)

![A cloth in 3D that hangs from its corners and holds five balls](docs/cloth-3d.png)

![Binary star system with Red Dwarf and Blue Giant casting real dual-colored overlapping shadows behind Earth](docs/binary-stars.png)

![Rogue Schwarzschild black hole dropped in front of Earth bending sunlight into crossed lensed shadows](docs/blackhole-lensing.png)

![True-ratio 1:1 Solar Eclipse with the Moon 356,700 km away casting a tapering umbra onto Earth](docs/solar-eclipse.png)

![Saturn at exact 1:1 scale with 1.28-2.35 R icy rings casting translucent shadows in 5778K sunlight](docs/saturn-rings.png)

![Multi-emitter photon sandbox with green laser, white beam, beam splitter, diamond prism, and planetary atmosphere](docs/sandbox.png)

![Dispersive prism and concave mirror spectral caustic](docs/photons-prism.png)

![Rotating Kerr black hole rendered by ferron](docs/kerr-blackhole.png)

![Single photons that went through two slits in 3D. Behind the plate is the wave, cut open, and on the screen are the dots where photons arrived](docs/single-photons.png)

![Two jets that a rotating black hole drives with the magnetic field it has wound up, in 3D. The threads follow the field](docs/plasma-jets.png)

![Gas that falls into a rotating black hole, cut open on the right, and on the left the radio waves that a telescope would see from it, with streaks along their polarisation](docs/plasma-telescope.png)

![48 iron atoms in a circle on copper, and the waves of the electrons that they keep in](docs/quantum-corral.png)

## Overview

`ferron` is a modular physics engine in Rust. Most of it runs on the GPU, with `wgpu` (Vulkan) and WGSL compute shaders. Bodies run on the CPU with [Rapier](https://rapier.rs), or on the GPU with [Nexus](https://github.com/dimforge/nexus). Each simulation is a library crate of its own, so a program can take only what it needs. The `ferron` binary puts them all in one studio with a headless command line. More kinds of physics are planned in 2D and 3D: see the [design](docs/design.md).

* **ferron-core**: 2D and 3D types, and random numbers from a seed or for any step and particle.
* **ferron-gpu**: The GPU device that the simulations share, timing, reading results back, random numbers, prefix sums, and sorting.
* **ferron-view**: AgX tone mapping, light spectra to colours, drawing particles, solid shapes, fields, volumes, water, flows, liquids, matter made of grains, smoke and fire, and writing images.
* **ferron-grid**: Finds which particles are near each other in 2D and 3D, the base for the particle simulations, and turns particles into a smooth surface.
* **ferron-particles**: Particle life, where species attract, repel and chase each other, flocks, the Vicsek model, Particle Lenia, and springs for jelly, cloth and ropes.
* **ferron-bodies**: Rigid and soft bodies, joints and contacts. Uses Rapier, and Nexus for tens of thousands of rigid bodies on the GPU. Adds free spin that keeps its energy, and the energy and momentum of a whole world.
* **ferron-gravity**: Orbits of a few bodies to the limit of `f64`, with general relativity if you like, and gravity between millions of stars on the GPU. Has the solar system on 1 January 2000, eight orbits of three bodies that repeat, star clusters, galaxies and a young universe to start with.
* **ferron-fluids**: Air that flows around fixed and moving things, with the forces on them, smoke, fire and warm air on a grid, and liquids made of particles, with pressure, viscosity from water to honey, surface tension, several liquids in one tank, and solids that feel the liquid push back.
* **ferron-materials**: Sand, snow, mud, jelly that can break, and water, made of grains that push each other through a grid, with solid things that can move and feel the push.
* **ferron-fields**: Heat, sound, water waves, and light and radio waves on grids, in 2D and 3D on the GPU. Light also meets atoms that make it stronger, matter that it changes, matter that changes in time or has a direction, and it pushes things.
* **ferron-blackhole**: Rotating black holes in 3D: gas that glows and absorbs, radio waves with their polarisation, two holes that merge, and the view of someone who falls in. Gas comes from formulas or from cells that another program fills. Checked against `f64` on the CPU and published tests.
* **ferron-photons**: Real-time forward-in-time spectral (`380..780 nm`) photon engine for optical sandboxes with many light sources, continuous GRIN eikonal fields, and curved equatorial Ingoing Kerr-Schild spacetime. In 3D, a camera sees glass, gems, metals, water, haze, smoke, drops, surfaces on a grid and a mass that bends light, with paths of light from both ends. Light there can also be polarised, and show the colours of films, stress, crystals, grooves, small drops and ice.
* **ferron-light**: Lighting for games by photons: triangle meshes with pictures, glass, water, metals and thousands of lamps in lumens, fog, smoke and fire, a sky that follows from the air, worlds from glTF files, and what an eye makes of the light. In real time, with nothing baked, and an exact tracer to check it.
* **ferron-radiation**: Electrons, muons, protons, pions, X-rays and gamma rays in any matter, the light that they make in water and crystals, every photon of it until a sensor sees it, X-ray pictures, CT and PET scans, neutrons in water, and the glow of a reactor. In 2D and 3D.
* **ferron-denoise**: Ray reconstruction: clear pictures in real time from one path of light for each pixel, up to three times as large on each side, with Intel's open network and shaders that run on any graphics card. On RTX cards, NVIDIA's DLSS can do it instead.
* **ferron-quantum**: Single photons on an optical table and behind slits and lenses, waves of matter in 2D and 3D, electrons between atoms on copper, two atoms that are entangled when they meet, and atoms with light. Most of it needs no GPU.
* **ferron-plasma**: Gas that conducts and its magnetic field, in 2D and 3D: slow, about as fast as light, and around a rotating black hole. A field never begins or ends anywhere, to the last bit. Writes the gas around a hole for the pictures of `ferron-blackhole`.
* **ferron-space**: The solar system at its true scale, moved by `ferron-gravity`, with planet pictures, and drawn by `ferron-photons`. In 3D, where everything is on a date from 1900 to 2099, its eclipses, and pictures from anywhere.
* **ferron-coupling**: Bodies that liquids, air and sand push around and that push back, cloth in the wind, and hot smoke that gives off light. A program can take any one of these pairings alone.
* **ferron-app**: The `egui` studio and headless command line for rendering, benchmarking, and physics verification.

## Features

* **Real (1:1) & Orrery Solar System modes**: Switch live between exact `1:1` NASA radii, orbits that follow from gravity and relativity, and Bond albedos for the Sun, all 8 planets, Moon, Io, Europa, and Saturn's rings (`1.28-2.35 R`), or an exaggerated `Orrery` view where the Sun, every planet, moon, Rayleigh atmosphere, and ring shadow fit together on one screen — all rendered with real 2K spacecraft textures, mipmapped 3D sphere lighting, live axial rotation, Cassini ring banding, and eclipse umbra/penumbra shading.
* **Floating-origin camera & frustum-sampled sunlight**: Computes camera-relative `f64` coordinates before GPU upload and switches automatically to frustum importance-sampled finite-angular-disk `5778 K` sunlight (`0.533 deg` at Earth, `0.056 deg` at Saturn, `0.018 deg` at Neptune), enabling seamless zoom across more than six orders of magnitude (`90 AU` down to `7,500 km`) with true total/annular solar eclipses, Rayleigh-refracted lunar eclipses, Saturn ring shadows, and Io transits.
* **Editable Space (Star Classes, Binary Stars & Rogue Black Hole)**: Swap the Sun's Planck spectrum live between **Red Dwarf (`3,100 K`)**, **Sun (`5,778 K`)**, and **Blue Giant (`12,500 K`)**; spawn a draggable orbiting **Binary Companion Star** that casts real dual-colored overlapping shadows across every planet; or drop a draggable **Schwarzschild Black Hole** into the Solar System to bend sunlight and planet shadows via exact isotropic General Relativity (`n(r) = (1+u)^3/(1-u)` with Shapiro delay in Wavefront mode).
* **KSP/KSA map view & staged astronomical events**: Draws the ellipse that each body is on right now, clickable body reticles, logarithmic time warp (`1x` to `30d/s`), live telemetry (view height, Sun distance, solar angular diameter, and light-travel delay), and one-click presets for `Lunar Eclipse`, `Solar Eclipse`, `Saturn Rings`, `Io Transit`, `Binary Shadows`, and `BH Lensing`.
* **Multi-emitter physical light sources**: Combine up to 16 simultaneous emitters (`Beam`, `Point`, `Spotlight`, `Star Disk`) with equal-energy white, true Planck blackbody temperatures (`2000-15000 K`), or monochromatic lasers (`400-700 nm`).
* **Interactive photon sandbox & real glass catalog**: Click to move, `Shift+drag` to rotate, add (`Prism`, `Lens`, `Mirror`, `Arc`, `Beam Splitter`, `Matte Wall`, `Planet`, `Stop`), or delete elements live using published refractive dispersion (`Water`, `BK7 Glass`, `SF11 Flint`, `Diamond`, plus studio `High-Disp`), exact unpolarized Fresnel reflection/refraction, TIR, and Lambertian albedo scattering.
* **Continuous GRIN eikonal optics**: Integrates Fermat's eikonal Hamiltonian `H = 1/2 (|p|^2 - n(x, lambda)^2) = 0` via RK4 across an aberration-free **Luneburg Lens**, a chromatic inverse-square **Optical Black Hole**, and a **Thermal Mirage** caustic.
* **Exact rotating Kerr geodesics (3D & 2D)**: Traces 3D Outgoing Kerr-Schild geodesics with a Page-Thorne (1974) accretion disk and 2D forward Ingoing Kerr-Schild photon wavefronts with Shapiro delay and frame-dragging asymmetry across `a in [-0.998, +0.998]`.
* **Black holes with gas**: A disk with depth and clouds, a flare, a jet, and M87\* and Sgr A\* as radio telescopes see them, sharp and blurred, next to [what was measured](docs/design.md#black-holes-ferron-blackhole). Five test problems for codes of the Event Horizon Telescope come out within 0.03%, and a disk with clouds takes 6.5 ms at 1920x1080 on an RTX 4080 ([benchmarks](docs/benchmarks.md#black-holes)).
* **Two black holes that merge, and falling into one**: Change masses, spins and tilts, and watch both shadows with their gravitational wave. Or look around on the way through the horizon, with your own clock. How far space around two holes is from exact is [measured](docs/design.md#black-holes-ferron-blackhole).
* **High-FPS stochastic strided spectral splatting**: Accumulates strictly non-negative fixed-point CIE 1931 XYZ with unbiased strided arc-length splatting, smooth temporal EMA for animated orbits, and automatic idle convergence.
* **Independent verification**: Tests GPU black hole outputs against a CPU `f64` Boyer-Lindquist DOPRI5 oracle, alongside unit tests for NASA radii/Kepler's Third Law/eclipse geometry, Fresnel/prism refraction, Planck/Rayleigh physics, GRIN lensing, and headless `lavapipe` determinism.
* **Light in 3D with real glass**: Bright patterns behind lenses, gems and waves, spectra, rainbows and beams in haze gather while you watch and come closer to the right picture the longer you wait. The bright patterns and beams have [much less noise](docs/benchmarks.md#light-in-3d) after the same time than with plain path tracing, which gives the same light in every test.
* **Light in slow motion**: Watch a flash cross a bottle of water or a room, stop it, and run it at any speed. Colours fall behind each other in glass by its measured index, and one film holds all moments.
* **Light as a wave in 3D**: Turn a polarising filter in front of the camera, stir the film of a soap bubble, and see oil on a wet road, the layers of a beetle, stress in plastic, two pictures through calcite, the colours of a CD, a white bow in fog, and halos around the Sun at any height. Each is checked against [its formula or published tables](docs/design.md#light-as-a-wave-ferron-photons), and scenes that don't need it [don't pay for it](docs/benchmarks.md#light-in-3d).
* **Stars and grains of a camera**: Small bright lights get spikes or rings from the true shape of the camera's opening, and the light of a laser gets its grains.
* **Lighting for games, made of photons**: Lamps, the Sun and the sky send photons into a world, and what they do is all the light there is: shadows, light from wall to wall, bright patterns behind glass. Nothing is baked and everything can move, fog shows beams of light, and a camp fire lights a room as its flames move. Rooms get within 0.5% of the light of [an exact tracer](docs/benchmarks.md#lighting-for-games).
* **A house, a church and a street to walk through**: In first person, by day and by night. Open doors and shutters, switch lamps, take things and throw them, carry a torch, and let the Sun go down a thousand times as fast. Your eye gets used to the dark, and glare spreads around lamps as it does in an eye.
* **Fog, dust and smoke**: Photons meet them on their way, so beams from windows and torches hang in the air, lamps get a glow, and streets fade with the distance. They have the thickness and the colours of real ones, and nothing is painted over the picture.
* **A sky from what the air is made of**: The blue of noon, the red Sun and the blue hour are worked out from molecules, ozone and haze, for any place and time, with the Moon, and with clouds that throw shadows over the land. They are [compared with measurements](docs/design.md#the-sky-ferron-light).
* **Worlds from files**: Walk through any glTF scene, with its materials, lamps, skins and motions. Shapes and pictures can be packed (meshopt, KTX2).
* **Ray reconstruction**: Light in 3D, water, sand, jelly, smoke and campfires stay clear while things move. A neural network cleans each picture with the help of those before, and enlarges it. An RTX 4080 makes a picture of 1920x1080 clear in 11 ms, and one path of light for each pixel then comes [closer to the right picture](docs/benchmarks.md#ray-reconstruction) than 32 without it. At rest, the exact picture slowly takes over.
* **DLSS on RTX cards**: A build with NVIDIA's DLSS Ray Reconstruction makes the same pictures clear in 1.2 ms instead of 11. Water, sand and glass look sharper with it, and fire looks better with ferron's own network. A switch in the studio changes between them while things move ([comparison](docs/benchmarks.md#ray-reconstruction)).
* **A sandbox of light in 3D**: Take things, move, turn, raise and scale them, add new ones, and change their glass, metal, haze or lamp, next to [formulas and what the scene shows](docs/design.md#light-in-3d-ferron-photons).
* **The solar system in 3D on real dates**: Fly from the whole system down to the ground at true scale, with phases, eclipses, ring shadows, the red Moon and the Earth's air. The Moon's shadow falls [within 7 km of where NASA has it](docs/design.md#the-solar-system-in-3d-ferron-space) while the Sun is high, and up to 12 km near sunrise and sunset.
* **Eclipses from 1900 to 2099**: Go to the next or last one, or to any date, and see it from space or from any place on the ground. The greatest moments of all 44 from 2021 to 2030 are within 8 seconds of NASA's predictions.
* **Particle life in 2D and 3D**: Up to a million particles of 1 to 16 species, with rules you can change while it runs. A step with a million takes 0.6 ms in 2D and 1.7 ms in 3D on an RTX 4080 ([benchmarks](docs/benchmarks.md#particles)).
* **Flocks and the Vicsek model in 2D and 3D**: Boids that keep apart, fly the same way and stay together, with a field of view, and the standard physics model of flocking, whose order matches [published values](docs/design.md#particles-ferron-particles).
* **Jelly and cloth in 2D and 3D**: Soft things made of particles and springs that you can grab, throw and tear. Swings, sound waves and hanging chains [match their formulas](docs/design.md#particles-ferron-particles), and a step with a million particles takes 0.9 ms in 3D.
* **Particle Lenia in 2D and 3D**: Artificial life in which particles gather into cells and rings that turn, crawl and divide.
* **Rigid and soft bodies in 2D and 3D**: Piles, chains, bridges, ragdolls, cloth and balloons that you can grab and throw things at. A step with 10,000 bodies in a pile takes 10 ms in 3D and 3.7 ms in 2D on a Ryzen 9 5950X ([benchmarks](docs/benchmarks.md#bodies)). Sliding, rolling, bouncing, swinging and spinning [match their formulas](docs/design.md#bodies-ferron-bodies), and a pile falls the same way to the last bit with any number of threads.
* **50,000 bodies on the GPU**: Piles and pyramids that you can still grab and throw things at. A step with 50,000 bodies in a 3D pile takes 9 ms on an RTX 4080, and 107 ms on a Ryzen 9 5950X.
* **Sand, snow, mud and jelly in 2D and 3D**: Scenes such as an hourglass, snowballs, thrown mud and a bucket of water, whose matter you can grab, push and cut. A step with a million grains takes 0.6 ms in 2D and 1.1 to 1.3 ms in 3D on an RTX 4080 ([benchmarks](docs/benchmarks.md#materials)), and two runs give the same bytes. Waves, bending, sliding, flowing and floating are [compared with their formulas](docs/design.md#materials-ferron-materials), and falling columns of sand with experiments.
* **Orbits to the limit of `f64`**: Planets, stars and the three-body problem. A century of the solar system takes 0.44 s, and Mercury ends 10 km from where NASA has it, and Earth 30 km ([comparison](docs/benchmarks.md#gravity)). With relativity on, Mercury's orbit turns by the famous 43 arcseconds a century.
* **Gravity between a million stars**: Galaxies that grow spiral arms, collide and merge, and a universe that turns into a web. A step with a million stars takes 6 ms on an RTX 4080, and the force on half of them is off by less than 0.06% ([benchmarks](docs/benchmarks.md#many-bodies)). Every star pulls on every other, and what one pulls on another, the other pulls back.
* **Airflow in 2D and 3D**: A wind tunnel with a cylinder, a car, a wing or walls that you draw, eddies behind wing tips, and dust and streaks that show where the air goes. Drag, lift and the rate at which eddies leave a cylinder [match published values](docs/design.md#fluids-ferron-fluids) to about 1%, and an RTX 4080 moves 4,600 million cells a second in 3D ([benchmarks](docs/benchmarks.md#airflow)).
* **Smoke, fire and warm air in 2D and 3D**: Smoke in the sun that you can stir and push a ball through, a campfire that lights up a clearing at night, rings that leap through each other, and warm air that turns over. Hot air takes up more room, none of the smoke gets lost, and swirls last [much longer](docs/benchmarks.md#smoke-and-fire) than with the usual method. A step with two million cells takes 7 ms on an RTX 4080.
* **Liquids in 2D and 3D**: Dams, drops, waves, honey, oil on water, fountains and droplets that you can push, pull and pour into. Pressure, waves, drag and wobbling drops are checked [against formulas and an experiment](docs/design.md#fluids-ferron-fluids), with a list of what isn't right yet. A step with 95,000 particles takes 2 ms in 3D on an RTX 4080 ([benchmarks](docs/benchmarks.md#liquids)).
* **Light, radio waves and sound as waves**: Lenses, slits, photonic crystals, antennas, radar, and rooms with echoes, in 2D and 3D. The numbers on screen stand next to [their formulas](docs/design.md#fields-ferron-fields), and a step for light with 17 million cells in 3D takes 2.4 ms on an RTX 4080 ([benchmarks](docs/benchmarks.md#fields)).
* **Lasers, solitons and cloaks**: Atoms that make light stronger, red light that turns blue, a mirror and slits in time, a cloak, a flat lens, and a bead that a beam holds and you drag. What a laser needs to start, how fast colours change and how hard light pushes is checked [against theory](docs/design.md#strong-and-fast-light-ferron-fields).
* **Fluids of light**: Beams that flow like a superfluid, without drag below a critical speed, with vortices that leapfrog and braid, and an edge that sound can't leave, as at a black hole.
* **Things that push each other, in 2D and 3D**: A barge with a load, a buggy that drives over dunes, cards that flutter through the air and a flag in the wind, all of which you can pull at. However light a thing is for what is around it, both sides move together, and [no momentum gets lost](docs/design.md#coupling-ferron-coupling) between them.
* **Places lit by photons**: A house by day, at sunset and at night, a street after the rain, and the church of an abbey, for programs that use `ferron-light`. All of it is [made in code](docs/design.md#places-made-in-code-ferron-light) from a seed, with nothing to download: wood, marble, cloth and glass that reflect as much light as real ones, lamps with real lumens, and doors, shutters and switches that move. On an RTX 4080 with DLSS, whole pictures of 2560x1440 take 8 to 12 ms, and in 117 of 124 views the light is within 2% [of the exact one](docs/benchmarks.md#places-made-in-code).
* **Firelight**: A campfire whose flames are the only lamp. The light that they send is the heat that they lose.
* **Fast particles and what sees them, in 2D and 3D**: Shoot muons and electrons into a tank of water or a cubic kilometre of ice with thousands of sensors, flash a crystal with gamma rays, watch a shower grow, and look into a reactor's pool. The numbers match [published tables and measurements](docs/design.md#radiation-ferron-radiation), and an RTX 4080 follows [about 500 million photons a second](docs/benchmarks.md#radiation) in the tank, one by one.
* **X-rays and CT**: Take pictures of a hand or a shell, look into suitcases on a belt with colours by the kind of matter, and turn a scanner around things until the slices appear. All of it comes from the light of a tube and measured tables, with noise and scattered light.
* **PET**: Watch a picture of a head appear from pairs of photons that a ring of 60,800 crystals sees, with a tracer that you choose and with or without their times. How many pairs it sees and how sharp it is come [close to a real scanner](docs/design.md#radiation-ferron-radiation).
* **Neutrons**: Let go a burst in the middle of a tank, on a clock that goes from nanoseconds to milliseconds. They slow down, get as warm as the water and are caught, and boron stops them sooner.
* **Heat and water**: Coolers for chips, floods, tsunamis that run up an island, rain on a pond, and the wake of a boat that you steer. You can make waves, warm things, build walls and dig while it runs.
* **An optical table for single photons**: Place, turn and remove splitters, crystals and detectors, and count click by click. Ready tables show Bell's test, the quantum eraser, a bomb that is found without touching it, teleportation and more, and [their chances are exact](docs/design.md#single-photons-and-matter-waves-ferron-quantum).
* **Waves of matter and light, piece by piece, in 2D and 3D**: Photons behind slits and lenses, electrons that tunnel or feel a magnet that they never touch, hydrogen, a corral of atoms, and the light of a single atom. Everything stands next to its formula, and a step with 17 million cells takes 3.2 ms on an RTX 4080 ([benchmarks](docs/benchmarks.md#single-photons-and-matter-waves)).
* **Magnetised gas in 2D and 3D**: Shocks, jets, fields that join, an arch as on the Sun and a piece of a disk that falls apart, all of which you can stir, heat, and give new rings of field. Waves, shocks and growth stand next to [their formulas](docs/design.md#magnetised-gas-ferron-plasma), and a step with a million cells takes 1.7 ms in 2D on an RTX 4080 ([benchmarks](docs/benchmarks.md#magnetised-gas)).
* **Gas that falls into a black hole**: A ring of gas becomes turbulent by itself, falls in, and jets take energy out of the hole's spin. How much falls in, with how much spin and field, is [compared with nine other programs](docs/design.md#magnetised-gas-ferron-plasma), and radio waves from the moving gas show what a telescope would see.
* **Fast neighbour search**: Sorts a million particles into a 2D or 3D grid in 0.07 ms on an RTX 4080 ([benchmarks](docs/benchmarks.md)), in boxes with walls or wrap-around, and is checked against brute force.
* **Same input, same result**: `clippy.toml` bans hash maps, wall-clock reads and platform float functions in every crate, which use `libm` instead.
* **Safe Rust**: Compiles with `unsafe_code = "forbid"` and embedded shaders, except for two lines: one turns on ray tracing hardware, and one leaves out checks of `wgpu` that a shader has been shown not to need. Only the shader compiler for bodies on the GPU, which `make tools` installs, needs C++.

## Installation

### Requirements

* Rust `1.100` or newer (edition 2024)
* GNU Make
* A C++ compiler, once: `make tools` installs [`cargo-gpu`](https://github.com/Rust-GPU/cargo-gpu) and the nightly Rust that it needs through `rustup`, and the first build compiles its shader compiler
* A Vulkan 1.2+ driver (NVIDIA, AMD, Intel, or Mesa `lavapipe` for software headless verification; `make test` requires `lavapipe`). Mesa 25.2's `lavapipe` crashes in the live lighting; 26.2 and later work
* Only for DLSS: an RTX card with NVIDIA's driver, a C++ compiler and `libclang`

### Build

```sh
git clone https://github.com/grunclepug/ferron
cd ferron
make tools
make build
sudo make install
```

### DLSS

NVIDIA's DLSS is not a part of ferron. `make dlss-sdk` downloads its SDK from NVIDIA, 190 MB together with the Vulkan headers that it needs, to `~/.local/share/ferron`. From then on, `make build` and `make run` use it, and `make install` puts its two libraries next to the program.

```sh
make dlss-sdk
make build
```

* **License**: The SDK has [a license of its own](https://github.com/NVIDIA/DLSS/blob/v310.9.1/LICENSE.txt), which you accept by using it. Among other things, it is only for NVIDIA's cards, may not be handed out by itself, and NVIDIA wants to hear about commercial programs before they come out.
* **Updates**: When ferron starts with it, NVIDIA's library may ask NVIDIA for a newer network over the internet.
* **Without it**: `make build DLSS=` leaves it out, and `ferron --no-dlss` doesn't load it.

## Usage

### Unified Interactive Studio

Launch the unified studio — it opens in the **Space** tab on the exaggerated **Orrery** Solar System view, with a minimal top bar of tabs (**Space**, **Sandbox**, defaulting to **Prism**, **Light 3D**, **Lighting**, **Particles**, **Bodies**, **Air**, **Liquids**, **Materials**, **Gravity**, **Fields**, **Coupling**, **Quantum**, **Radiation** and **Plasma**) and presets inside each tab's controls panel:

```sh
ferron
ferron photons view --scene solar-system --solar-scale real --solar-focus solar-eclipse
ferron photons view --scene solar-system --solar-scale orrery
ferron photons view --scene prism
ferron view --spin 0.95 --radius 22 --inclination 82
ferron light view
ferron light view --scene pool
ferron light view --scene bubble
ferron lighting view
ferron lighting view --hour 21 --view kitchen
ferron lighting view --scene church --fog 60
ferron lighting view --hour 21 --view terrace --fire
ferron lighting view --scene street
ferron lighting view --file world.glb
ferron space view --scene shadow
ferron space view --scene totality --date 2026-08-12T18:28 --place 43.36 -8.41
ferron blackhole view
ferron blackhole view --scene fall --spin 0.5
ferron blackhole view --scene merger --ratio 0.3 --at 1500
ferron particles view --count 60000
ferron particles view --scene life-3d --species 4 --seed 3
ferron particles view --scene flock-3d --count 12000
ferron particles view --scene vicsek-2d
ferron particles view --scene lenia-2d --count 9000
ferron particles view --scene jelly-3d --species 12
ferron particles view --scene cloth-3d
ferron bodies view --scene wrecking-3d
ferron bodies view --scene pile-3d --count 1500
ferron bodies view --scene pile-3d --count 50000 --gpu
ferron bodies view --scene pendulums-2d
ferron gravity view
ferron gravity view --scene planets --speed 30
ferron gravity view --scene passing-star --seed 3
ferron air view
ferron air view --scene wing-tips --cells 256
ferron air view --scene campfire
ferron air view --scene smoke-3d --quick
ferron liquids view
ferron liquids view --scene dam-3d --count 100000
ferron liquids view --scene drop-3d --viscosity 5
ferron materials view
ferron materials view --scene hourglass-3d --count 300000
ferron gravity view --scene collision --count 1000000
ferron gravity view --scene cosmic-web
ferron fields view
ferron fields view --scene tsunami-3d --seed 4
ferron fields view --scene lens-2d --cells 1280 --ahead 10
ferron fields view --scene laser-2d
ferron fields view --scene braid-3d
ferron coupling view
ferron coupling view --scene buggy-3d
ferron coupling view --scene firelight --detail 160
ferron quantum view
ferron quantum view --scene bell --seed 7
ferron quantum view --scene photon-slits-3d --ahead 60
ferron quantum view --scene hydrogen-3d

ferron radiation view
ferron radiation view --scene ice --particle electron --energy 1e8
ferron radiation view --scene luggage
ferron radiation view --scene pet --tracer gallium
ferron radiation view --scene neutrons --boron 1000
ferron plasma view
ferron plasma view --scene ring-3d --spin 0.5
ferron plasma view --scene gas-telescope-3d --ahead 700
```

Tabs & built-in presets:

* **Space**: `Solar System` (`Orrery` & `Real (1:1)`, `4`), `Black Hole 3D` (`0`), `Kerr Beam` (`9`), `Kerr Pulsar`, and in 3D `Planets 3D`, `Earthrise`, `Eclipse 1999`, `Eclipse 2026`, `Red Moon`, `Ring of Sunsets`, `Earthshine`, `Venus Transit`, `Jupiter and Io`, `Saturn's Rings`, and black holes in `Glowing Disk`, `Bent Stars`, `Falling In`, `M87*`, `Sgr A*`, `Flare`, `Jet`, `Merger`
* **Sandbox**: `Prism` (`1`, default), `Cavity` (`2`), `Lens` (`3`), `Multi-Lab` (`5`), `Luneburg` (`6`), `Optical BH` (`7`), `Mirage` (`8`)
* **Light 3D**: `Prism 3D`, `Glass Balls`, `Wine`, `Diamond`, `Rainbow`, `Pool`, `Disco Ball`, `Telescope`, `Einstein Ring`, `Room`, `Metals`, `Bottle`, `Race`, `Polarisers`, `Pond`, `Soap Bubble`, `Oil`, `Newton's Rings`, `Beetle`, `Coated Lens`, `Stress`, `Ruler`, `Calcite`, `Crystal Rings`, `CD and DVD`, `Fog Bow`, `Corona`, `Ice Halos`, `Night Lamps`, `Laser Light`
* **Lighting**: `House` (default), `Church`, `Street` and `Room`, or a file with `--file`
* **Particles**: `Life 2D` (`L`, default), `Life 3D` (`K`), `Flock 2D` (`B`), `Flock 3D` (`F`), `Vicsek 2D` (`V`), `Vicsek 3D` (`X`), `Lenia 2D` (`U`), `Lenia 3D` (`I`), `Jelly 2D` (`J`), `Jelly 3D` (`G`), `Cloth 2D` (`T`), `Cloth 3D` (`Y`)
* **Bodies**: `Pyramid 2D` (default), `Pile 2D`, `Bridge 2D`, `Soft 2D`, `Cradle`, `Pendulums`, `Pyramid 3D`, `Pile 3D`, `Bridge 3D`, `Soft 3D`, `Wrecking Ball`, `Ragdolls`, `Free Spin`
* **Air**: `Wind Tunnel` (default), `Vortex Street`, `Wing`, `Cavity`, `Wind 3D`, `Wing Tips`, `Shear Waves`, `Convection`, `Smoke 2D`, `Fire 2D`, `Leaping Rings`, `Smoke 3D`, `Campfire`, `Convection 3D`
* **Liquids**: `Dam Break 2D` (default), `Drop 2D`, `Tap`, `Honey 2D`, `Oil 2D`, `Waves 2D`, `Shake 2D`, `Wetting`, `Dam Break 3D`, `Drop 3D`, `Fountain`, `Honey 3D`, `Oil 3D`, `Waves 3D`, `Shake 3D`, `Drops`
* **Materials**, each in 2D and 3D: `Column` (`Column 3D` is the default), `Hourglass`, `Snowball`, `Roller`, `Sandpit`, `Mud`, `Stretch`, `Bucket`
* **Gravity**: `Three Bodies` (default), `Pythagorean`, `Relativity`, `Planets`, `Passing Star`, `Tilted Triple`, `Trojans`, `Galaxy`, `Collision`, `Cartwheel`, `Cosmic Web`, `Star Cluster`, `Flat Collapse`
* **Fields**: `Slits` (default), `Lens`, `Metal Film`, `Crystal`, `Disc`, `Antenna Array`, `Radar`, `Antenna`, `Horn`, `Flat`, `Whispering`, `Room`, `Cooler`, `Cooler 3D`, `Flood`, `Beach`, `Wave Group`, `Tsunami`, `Pond`, `Boat`, `Laser`, `Pulses`, `Disc Laser`, `Powder`, `Gap Laser`, `Red to Blue`, `Mixing`, `Soliton`, `Mirror in Time`, `Slits in Time`, `Crystal in Time`, `Moving Waves`, `Superfluid`, `Leapfrog`, `Dark Lines`, `Horizon`, `Vortex Lines`, `Braid`, `Filament`, `Cloak`, `Negative Lens`, `Two Beams`, `Tweezers`
* **Coupling**: `What Floats`, `Barge`, `Flag`, `Cards` and `Buggy`, each in 2D and 3D (`What Floats 2D` is the default), and `Firelight`
* **Quantum**: `One photon` (default), `Delayed choice`, `Eraser`, `Two photons meet`, `Bell's test`, `Untouched bomb`, `Three photons`, `Teleportation`, `Boson sampler`, `Your own table`, `Slits`, `Slits 3D`, `Grating`, `Lens`, `Bright spot 3D`, `Tunnel`, `Quantum dot`, `Bowl 3D`, `Hydrogen`, `Electrons`, `Atoms in rows`, `Hidden magnet`, `Corral`, `Atom and light`, `Revival`, `Cat`, `Squeezed`, `One by one`, `Two atoms`
* **Radiation**: `Tank` (default), `Ice`, `Crystal`, `Shower`, `Pool`, `X-Ray`, `Luggage`, `CT`, `PET`, `Neutrons`, `Bubbles`, `Flat Tank`, `Slice`, `Flat PET`, `Shield`
* **Plasma**: `Vortices` (default), `Rotor`, `Blast`, `Blast 3D`, `Jet`, `Jet 3D`, `Islands`, `Arch 3D`, `Piece of a disk`, `Ring`, `Ring 3D`, `Spin`, `Jets`, `Held back 3D`, `Telescope`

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
| `P` | Pause / resume the orbital clock (Solar System) or the simulation |
| Left click / drag | Focus clicked body or pan (Solar System), orbit (3D Black Hole), drag emitter / optical element, pan / orbit the other simulations, or follow the clicked planet or star |
| `Shift` + Left drag | Rotate selected optical element |
| Right drag | Aim active photon emitter beam angle, grab jelly, cloth and bodies, also where they float, fly or drive, blow at the air, draw walls and move things in it, stir, pull, push and pour liquids, grab, push and cut sand, snow and mud, or use the tool that is chosen on the fields: make waves, warm things, draw walls, dig, and in Quantum: move, turn, add and take away parts, cover slits, push particles and light, look at an atom, and in Plasma: stir, heat, add gas or rings of field |
| Scroll wheel | Seamless zoom across 6+ orders of magnitude (Solar System), adjust camera field of view, or zoom in on the other simulations |
| `M` | Toggle Steady accumulation vs Wavefront pulse mode |
| `Space` | Fire synchronized photon wavefront pulse (Wavefront mode), or pause / resume the simulation |
| `L` / `K` / `B` / `F` / `V` / `X` / `U` / `I` / `J` / `G` / `T` / `Y` | Switch to a particle preset |
| `N` / `C` | New rules, noise or shapes for the particles, or a new start for the simulations that have one / start over |
| `W` | Throw a heavy ball at the bodies under the pointer |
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
| `--no-dlss` | `false` | Clear pictures with ferron's own network, even in a build with DLSS on an RTX card. For all tabs |
| `--headless` | unset | `view` / `photons view`: render the studio offscreen into this directory instead of opening a window |
| `--frames` | `8` | With `--headless`: studio frames to step before capturing |
| `--input` | unset | With `--headless`: script of keys and pointer actions to play back |
| `--times` | off | With `--headless`, for air, liquids and materials: hurry as in a window, and print how long frames take |

### Configuration (Light in 3D)

`ferron light view` also takes `--headless`, `--frames` and `--input` from the table above. The other flags are for the scene it opens with. What a scene is made of is in the controls panel.

| Flag | Default | Description |
| --- | --- | --- |
| `--scene` | `prism` | `prism`, `balls`, `wine`, `diamond`, `rainbow`, `pool`, `disco`, `telescope`, `ring`, `room`, `metals`, in slow motion `bottle` and `race`, and where light is a wave `sheets`, `pond`, `bubble`, `oil`, `newton`, `beetle`, `lenses`, `stress`, `ruler`, `calcite`, `cross`, `discs`, `fog`, `corona`, `halo`, `night` or `laser` |
| `--moment` | off | Stops in slow motion so many nanoseconds after the lamps flash, in any of the scenes. Light goes 30 cm in each |
| `--seed` | `0` | Start of the random numbers |
| `--plain` | off | Follows light from the eye only. This is slower, and what the other way is checked against |
| `--raw` | off | Shows the film as it is, without ray reconstruction |
| `--bounces` | per scene | Most straight pieces from a lamp to the eye |

Drag things to move them, or the floor and the background to turn the camera. `Shift` + drag turns a thing, and `Shift` + scroll raises it. `Q` and `E` turn it, `[` and `]` change its size, and `Delete` takes it away. In slow motion, `Space` stops time or lets it go on, and `,` and `.` go back and on in small steps. Dragging over the soap bubble stirs its film. The controls panel also has a polarising filter for the camera, its opening, and a laser as the light of a scene whose opening is on.

### Configuration (Lighting)

`ferron lighting view` also takes `--headless`, `--frames`, `--input` and `--times` from the first table.

| Flag | Default | Description |
| --- | --- | --- |
| `--scene` | `house` | `house`, `church`, `street`, `room` or `file` |
| `--file` | | A glTF file (`.gltf` or `.glb`) to walk through |
| `--view` | the first one | Where to stand at the start, such as `kitchen`. The panel lists the names |
| `--hour` | `14.2` | Hour of the day, `0` to `24`. The church begins at `10.6` and the street at `21` |
| `--clouds` | `0.15` | The part of the sky with clouds, `0` to `1` |
| `--fog` | | Fills the air with fog in which one can see so many metres, `1` to `100000` |
| `--fire` | off | Lights a camp fire where one looks at the start |
| `--raw` | off | Shows light as it comes, without ray reconstruction |
| `--exact` | off | Follows every path from the eye, without cells. This is slower, and what the light of a game is checked against |
| `--no-dlss` | off | Uses ferron's own network, even where DLSS is there |

Click to walk around. Then these keys belong to the one who walks:

| Key / Input | Action |
| --- | --- |
| Mouse | Look around |
| `W` `A` `S` `D` or arrows | Walk. `Shift` runs, `C` crouches, `Space` jumps |
| `E` or right click | Open, switch or take what is in front of you, or put it down |
| Left click | Throw what you hold, or a ball |
| `1`-`4` | Which ball: one that glows, glass, a mirror or rubber |
| `F` | Torch |
| `G` | Lights a camp fire on the ground in front of you, or puts it out |
| Scroll wheel | Look closer |
| `Esc` / `Tab` | Give the mouse back to the panel, which has the time, the weather, fog, dust and smoke, all lamps, shutters and doors, and how long each step of the light takes |

### Configuration (Space in 3D)

`ferron space view` also takes `--headless`, `--frames` and `--input` from the first table. The other flags are for the scene it opens with.

| Flag | Default | Description |
| --- | --- | --- |
| `--scene` | `system` | See below |
| `--date` | per scene | When, in Universal Time, such as `2026-08-12T17:46`, from 1900 to 2099 |
| `--place` | per scene | Stand on the Earth, at a latitude and a longitude in degrees, such as `43.36 -8.41`. North and east are positive |
| `--seed` | `0` | Start of the random numbers |

| Scene | What it shows |
| --- | --- |
| `system` | The Sun, the planets and their orbits |
| `earthrise` | The Earth above the Moon, as the crew of Apollo 8 saw it on 24 December 1968 |
| `shadow` | The Moon's shadow on Romania on 11 August 1999 |
| `totality` | The Sun behind the Moon on 12 August 2026, from the sea west of Iceland |
| `redmoon` | The Moon in the shadow of the Earth on 3 March 2026 |
| `ring` | The same eclipse from the Moon: the Earth in front of the Sun, with a red ring |
| `crescent` | A thin Moon whose dark side is lit by the Earth |
| `transit` | Venus in front of the Sun in 2012 |
| `jupiter` | Io and its shadow on Jupiter |
| `saturn` | Saturn, its rings, and their shadows |

Click on a body to go there. Drag to fly around it, `Shift` + drag to look aside, scroll to get closer, and `Shift` + scroll to change the lens. `Space` starts and stops the time.

### Configuration (Black holes)

`ferron blackhole view` also takes `--headless`, `--frames` and `--input` from the first table. The other flags are for the scene it opens with. Times and lengths are in units of the mass: for Sgr A\*, 1 is 21 seconds or 6.3 million km.

| Flag | Default | Description |
| --- | --- | --- |
| `--scene` | `disk` | See below |
| `--spin` | per scene | Spin of the hole, or of both, from `-0.998` to `0.998`. Two holes take up to `0.95` |
| `--speed` | per scene | Time that goes by in a second, from `0.02` to `400` |
| `--at` | `0` | When to start |
| `--ratio` | `0.7` | Only for `merger`: mass of the lighter hole over that of the heavier one, from `0.1` to `1` |
| `--apart` | `13` | Only for `merger`: how far apart both start, from `6` to `30` |
| `--seed` | `1` | Chooses the faint stars, and the clouds in the gas |

| Scene | What it shows |
| --- | --- |
| `disk` | A disk of glowing gas with depth and clouds, in front of the stars |
| `stars` | The stars and the Milky Way, bent by a hole without gas |
| `fall` | The view of someone who falls through the horizon, with their clock. They can also be at rest or in orbit |
| `m87` | M87\* in radio waves, sharp and as the Event Horizon Telescope sees it, next to what was measured |
| `sgr-a` | The same for Sgr A\*, in the middle of the Milky Way |
| `flare` | A hot spot in orbit around Sgr A\*, with its light curve and its loop of polarisation |
| `jet` | The foot of a jet |
| `merger` | Two holes that merge, with their gravitational wave. Drag along the wave to go to a time |

Drag to turn, scroll to zoom, `Space` to pause and `C` to start over. `D` takes the gas away or brings it back, and `N` makes new stars. `ferron view` still opens the first black hole, with its flat disk.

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

### Configuration (Bodies)

`ferron bodies view` also takes `--headless`, `--frames` and `--input` from the first table. The other flags are for the scene it opens with. Gravity, friction, bounciness and the length of a step are in the controls panel.

| Flag | Default | Description |
| --- | --- | --- |
| `--scene` | `pyramid-2d` | `pyramid-2d`, `pile-2d`, `bridge-2d`, `soft-2d`, `cradle-2d`, `pendulums-2d`, `pyramid-3d`, `pile-3d`, `bridge-3d`, `soft-3d`, `wrecking-3d`, `ragdolls-3d` or `spin-3d` |
| `--count` | see below | How many things there are. Each scene has a maximum. If a step takes too long, they move in slow motion |
| `--seed` | `1` | Chooses shapes, colours and where things start |
| `--gpu` | off | Moves things with the GPU, for pyramids and piles. The other scenes need Rapier, and nothing bounces on the GPU. The first time, the graphics driver takes a while to compile the shaders: 15 s on an RTX 4080 |

| Scenes | Count | Most | With `--gpu` |
| --- | --- | --- | --- |
| `pyramid-2d`, `pyramid-3d` | `210`, `385` | `5000`, `10000` | `50000` |
| `pile-2d`, `pile-3d` | `400`, `500` | `5000`, `10000` | `50000` |
| `bridge-2d`, `bridge-3d` | `60` | `1000` | |
| `soft-2d`, `soft-3d` | `24` | `300`, `200` | |
| `cradle-2d` | `5` | `12` | |
| `pendulums-2d` | `60` | `500` | |
| `wrecking-3d` | `300` | `5000` | |
| `ragdolls-3d` | `24` | `400` | |
| `spin-3d` | `12` | `400` | |

### Configuration (Gravity)

`ferron gravity view` also takes `--headless`, `--frames` and `--input` from the first table. The other flags are for the scene it opens with. What else a scene can change is in the controls panel, such as the mass of the passing star.

| Flag | Default | Description |
| --- | --- | --- |
| `--scene` | `three-bodies` | One of the scenes below |
| `--count` | `100000`, `60000` for `cluster` | How many stars there are, up to 4,000,000, from `galaxy` on |
| `--seed` | `1` | Chooses what is random at the start, in the Pythagorean problem, for the passing star, for the asteroids and for the stars |
| `--speed` | see below | How much time goes by in a second |

| Scene | What it shows | Speed |
| --- | --- | --- |
| `three-bodies` | Eight orbits that repeat, such as the figure eight | `1` |
| `pythagorean` | Three bodies of mass 3, 4 and 5 that start at rest in the corners of a triangle, until two of them throw out the third. Other seeds choose other corners | `1` |
| `relativity` | An orbit that turns, as Mercury's does, but with light much slower | `3` |
| `planets` | The Sun, the planets, the Moon and Pluto from 1 January 2000 | `20` days |
| `passing-star` | What a star does to the planets when it comes too close | `10` years |
| `tilted-triple` | A planet whose orbit stretches and tilts because of a second sun | `20` |
| `trojans` | Asteroids that share Jupiter's orbit, seen from a turning camera | `1.5` of Jupiter's years |
| `galaxy` | A galaxy like ours that grows spiral arms, inside a halo of dark matter that you can show | `60` million years |
| `collision` | Two galaxies that pull tails out of each other and merge | `90` million years |
| `cartwheel` | A small galaxy that falls through a large one and leaves a ring that spreads | `50` million years |
| `cosmic-web` | Part of the universe, from smooth to threads and clumps | `600` million years |
| `cluster` | Clumps of young stars that fall together | `0.15` million years |
| `flat-collapse` | A disc in 2D that turns too slowly to hold itself up | `0.15` |

Scenes with many stars run on the GPU. The panel has their number, how exact the forces are, and one thing about the start, such as how close two galaxies pass each other.

### Configuration (Fields)

`ferron fields view` also takes `--headless`, `--frames` and `--input` from the first table. The other flags are for the scene it opens with. What else a scene can change is in the controls panel, such as the width of the slits.

| Flag | Default | Description |
| --- | --- | --- |
| `--scene` | `slits-2d` | One of the scenes below |
| `--cells` | see below | How many cells there are along the longest side. More are more exact and slower. Each scene has its own limits, and for deep water and fluids of light it is a power of two |
| `--speed` | `1` | How many times as fast as normal |
| `--ahead` | `0` | Start as if it had already run for this many seconds, up to `3600` |
| `--seed` | `1` | Chooses the land that the tsunami reaches, where drops fall on the pond, how atoms glow, and what is random in powder and beams |

| Scene | What it shows | Cells |
| --- | --- | --- |
| `slits-2d` | Light through one, two or five slits | `640` |
| `lens-2d` | Light that a glass lens gathers in a spot | `640` |
| `film-2d` | Light on a thin film of potassium, which is clear for ultraviolet | `960` |
| `crystal-2d` | Light that turns a sharp corner between rods of silicon, and what a plain strip loses there | `640` |
| `disc-2d` | Light that changes from one line to another through a disc | `640` |
| `array-2d` | Many antennas that turn their beam without moving | `640` |
| `radar-2d` | A pulse that comes back from an airliner, and hardly from a flying wing | `640` |
| `antenna-3d` | What a straight antenna sends into space | `128` |
| `horn-3d` | Microwaves in a pipe that ends in a horn | `160` |
| `flat-2d` | A clap or a tone that goes from room to room | `640` |
| `dishes-2d` | Two dishes that carry a whisper across a hall | `640` |
| `room-3d` | How long a clap sounds in a room with furniture | `120` |
| `cooler-2d`, `cooler-3d` | A hot chip under copper and fins | `640`, `90` |
| `flood-2d` | A dam that breaks | `1000` |
| `beach-2d` | Waves that break and run up a beach | `1000` |
| `group-2d` | A group of waves that is half as fast as its crests | `1024` |
| `tsunami-3d` | A tsunami that reaches an island and a coast | `512` |
| `pond-3d` | Rain on a pond, or a finger that taps it | `512` |
| `boat-3d` | A boat with its wake, which you can steer | `1024` |
| `laser-2d` | Atoms between two mirrors, a pump that you turn up, and the first spikes | `800` |
| `pulses-2d` | A laser with an absorber in its ring, which makes it tick | `640` |
| `microdisc-2d` | Light that runs around in a glass disc and gets stronger | `720` |
| `powder-2d` | A laser without mirrors, out of grains | `720` |
| `gap-2d` | A laser in the gap of a crystal, with a path out | `800` |
| `doubler-2d` | Red light that turns blue, in flipped layers or in one piece | `960` |
| `mixing-2d` | Two colours that cross in glass and make two more | `960` |
| `soliton-2d` | A pulse that keeps its shape, next to one that spreads | `1280` |
| `timemirror-2d` | Matter that jumps, so that light turns around and draws a face again. You can draw too | `960` |
| `timeslits-2d` | A mirror that is there for two moments, and the stripes in the colours | `960` |
| `timecrystal-2d` | Matter that swings, in which light grows by itself | `720` |
| `grating-2d` | Waves that run through glass and make light bluer or redder | `960` |
| `stir-2d` | A thing that moves through a superfluid of light. You can lead it | `1024` |
| `leapfrog-2d` | Two pairs of vortices that go through each other | `512` |
| `snake-2d` | Dark lines that bend and break up into vortices | `1024` |
| `horizon-2d` | Light that flows faster than its sound, so nothing gets back | `1024` |
| `tank-3d` | Vortex lines behind a rod in a whole beam | `128` |
| `braid-3d` | Vortices that wind around each other along a beam | `128` |
| `filament-3d` | A beam in glass that is strong enough to hold itself together | `256` |
| `cloak-2d` | Radar waves around a rod with a cloak, and without | `960` |
| `backwards-2d` | A flat slab with an index of −1 that makes a picture | `960` |
| `split-3d` | A crystal that splits a beam in two | `288` |
| `tweezers-2d` | A bead that a beam holds, and that you drag along | `640` |

### Configuration (Air, smoke and fire)

`ferron air view` also takes `--headless`, `--frames` and `--input` from the first table. The other flags are for the scene it opens with. What is in the wind, the Reynolds number, the heat and what to show are in the controls panel. For `smoke-3d` and `campfire` it also has the choice between followed light and the quick way.

| Flag | Default | Description |
| --- | --- | --- |
| `--scene` | `wind-tunnel` | One of the scenes below |
| `--cells` | see below | Cells along the longest side of the box, from `32` to the most for the scene, in steps of 16. More of them show finer eddies and take longer. If a picture takes too long, time slows down |
| `--seed` | `1` | Chooses what is random at the start |
| `--speed` | see below | Simulated time in a second: seconds for smoke and fire, and for the others the time in which the air gets as far as the thing in it is long |
| `--quick` | off | Draws `smoke-3d` and `campfire` the quick way, without following light through them |
| `--raw` | off | Shows followed light without ray reconstruction |

| Scene | What it shows | Cells | Most | Speed |
| --- | --- | --- | --- | --- |
| `wind-tunnel` | Wind around a car, a wing, simple shapes, or walls that you draw | `768` | `1536` | `3` |
| `vortex-street` | Eddies that leave a cylinder in turn | `768` | `1536` | `5` |
| `wing` | A wing that lifts, until it is turned too far | `768` | `1536` | `1.5` |
| `cavity` | Air in a box whose lid moves | `192` | `512` | `4` |
| `wind-3d` | Wind around a ball, a cube, a plate or a wing in 3D, which you can move | `192` | `384` | `1.5` |
| `wing-tips` | Air that rolls up behind the tips of a wing | `192` | `384` | `1.5` |
| `waves` | Two winds in opposite directions, which roll up into waves | `768` | `1536` | `0.9` |
| `convection` | Air between a hot floor and a cold ceiling | `576` | `1152` | `1.5` |
| `smoke-2d` | Hot smoke that rises past a disc, which you can move | `384` | `768` | `1` |
| `fire-2d` | A flat fire | `384` | `768` | `0.7` |
| `rings` | Two rings of smoke that pass through each other in turn | `192` | `384` | `0.4` |
| `smoke-3d` | Hot smoke that rises past a ball, which you can move | `144` | `288` | `1` |
| `campfire` | A fire on the floor between logs | `144` | `288` | `0.7` |
| `convection-3d` | Air between a hot floor and a cold ceiling in 3D | `128` | `256` | `1.5` |

### Configuration (Liquids)

`ferron liquids view` also takes `--headless`, `--frames` and `--input` from the first table. The other flags are for the scene it opens with. What the right mouse button does, gravity, how strong a pump or a wave machine is, and whether to follow light are in the controls panel. If a step takes too long, time slows down.

| Flag | Default | Description |
| --- | --- | --- |
| `--scene` | `dam-2d` | One of the scenes below |
| `--count` | see below | How many particles the liquid is made of, `500` to `1000000`. More of them also need more steps |
| `--seed` | `1` | Every number makes the liquid splash in another way |
| `--viscosity` | that of the liquid | How thick the first liquid is, in pascal seconds: `0.001` for water, `10` for honey |
| `--quick` | off | Draws liquids in 3D the quick way, without following light through them |
| `--raw` | off | Shows followed light without ray reconstruction |

| Scenes | What it shows | Count |
| --- | --- | --- |
| `dam-2d`, `dam-3d` | A column of water that falls apart and runs into a block | `8000`, `60000` |
| `drop-2d`, `drop-3d` | A drop that falls into a pool | `10000`, `60000` |
| `tap-2d` | Water that runs down shelves | `4000` |
| `fountain-3d` | A jet in a basin | `60000` |
| `honey-2d`, `honey-3d` | Water and honey side by side in a tank as large as a hand, 3 times slower | `6000`, `50000` |
| `oil-2d`, `oil-3d` | Water that finds its way under oil | `12000`, `60000` |
| `waves-2d`, `waves-3d` | A wave machine and a beach | `20000`, `60000` |
| `shake-2d`, `shake-3d` | A tank that shakes as fast as the water in it sloshes | `8000`, `50000` |
| `wetting-2d` | Drops of a syrup on three floors that it likes more or less, 33 times slower | `1500` |
| `drops-3d` | Two drops of water that meet without gravity, 20 times slower | `30000` |

### Configuration (Materials)

`ferron materials view` also takes `--headless`, `--frames` and `--input` from the first table. The other flags are for the scene it opens with. How stiff, rough or thick a material is, and whether to follow light, can be changed in the controls panel.

| Flag | Default | Description |
| --- | --- | --- |
| `--scene` | `column-3d` | One of the names below with `-2d` or `-3d`, such as `mud-2d` |
| `--count` | see below | About how many grains there are, `500` to `1000000`. More of them show smaller things and need shorter steps, so with too many, matter moves in slow motion |
| `--seed` | `1` | Chooses how irregular the grains are at the start |
| `--speed` | `1` | Simulated seconds in a second. The controls panel goes from `0.05` to `2` |
| `--quick` | off | Draws matter in 3D the quick way, without following light through it |
| `--raw` | off | Shows followed light without ray reconstruction |

| Scene | What it shows | Count in 2D | Count in 3D |
| --- | --- | --- | --- |
| `column` | A column of sand in layers that collapses | `40000` | `200000` |
| `hourglass` | Sand that runs through an hourglass, which turns over every 14 s | `30000` | `150000` |
| `snowball` | Three snowballs that burst on a wall and on each other | `15000` | `50000` |
| `roller` | A heavy ball that rolls to and fro over snow. The panel shows the force on it | `20000` | `200000` |
| `sandpit` | Jelly that falls into sand | `40000` | `200000` |
| `mud` | Mud that is thrown at a wall and creeps down | `25000` | `120000` |
| `stretch` | Jelly that is pulled until it tears, with the force that takes | `20000` | `120000` |
| `bucket` | A bucket of water with a ball in it that is poured over a heap of sand | `30000` | `200000` |

### Configuration (Coupling)

`ferron coupling view` also takes `--headless`, `--frames` and `--input` from the first table. The other flags are for the scene it opens with. The controls panel can change how heavy things are, the wind, the motor or the fuel. Pull at bodies and cloth with the right mouse button.

| Flag | Default | Description |
| --- | --- | --- |
| `--scene` | `barge-3d` | One of the names below, with `-2d` or `-3d` for all but the last |
| `--detail` | see below | How fine the scene is, `12` to `500000`. What it counts depends on the scene |
| `--speed` | see below | Simulated seconds in a second. The controls panel goes from `0.01` to `2` |
| `--raw` | off | Shows `firelight` without ray reconstruction |

| Scene | What it shows | Detail | In 2D | In 3D | Speed |
| --- | --- | --- | --- | --- | --- |
| `float` | Boxes and balls from much lighter to heavier than water | particles | `8000` | `50000` | `1` |
| `barge` | A barge with boxes on it. The panel shows what they weigh and what the water carries | particles | `8000` | `50000` | `1` |
| `flag` | A flag in the wind, with how far and how often its end swings | cells along the flag | `40` | `20` | `1` |
| `cards` | Cards that glide, flutter and tumble through air | cells across the box | `384` | `72` | `0.2` in 2D, `0.3` in 3D |
| `buggy` | A buggy with driven wheels that crosses dunes of sand and turns around at the end | grains | `9000` | `60000` | `1` |
| `firelight` | A campfire that lights up a camp at night | cells up |  | `96` | `1` |

### Configuration (Quantum)

`ferron quantum view` also takes `--headless`, `--frames`, `--input` and `--times` from the first table. The other flags are for the scene it opens with. What else a scene can change is in the controls panel, and for an optical table also in the part that you click.

| Flag | Default | Description |
| --- | --- | --- |
| `--scene` | `one-photon` | One of the scenes below |
| `--seed` | `1` | Chooses all clicks, dots and jumps |
| `--cells` | see below | Cells along the longest side of a wave: a power of two, from a half or a quarter of the default to two or four times as many |
| `--speed` | `1` | How many times as fast as normal |
| `--ahead` | `0` | Start as if it had already run for this many seconds, up to `3600` |

| Scene | What it shows | Cells |
| --- | --- | --- |
| `one-photon` | Two ways for one photon at a time, which clicks once and still depends on both (Mach and Zehnder) |  |
| `delayed-choice` | The same, but a coin decides about the last splitter when the photon is already inside |  |
| `eraser` | A partner photon that knows the way, and stripes that come back if nobody can ask it any more |  |
| `photons-meet` | Two photons that always leave a splitter together (Hong, Ou and Mandel) |  |
| `bell` | Bell's inequality with entangled photons: S over 2, up to 2.828 |  |
| `bomb` | A bomb that is found by a photon that never touched it (Elitzur and Vaidman) |  |
| `three-photons` | Three entangled photons, for which a single set of clicks says what Bell's test needs many for |  |
| `teleport` | A polarisation that goes to another photon, with news that travel the normal way |  |
| `sampler` | Four photons in a net of 16 splitters |  |
| `your-table` | An empty table to build on |  |
| `photon-slits-2d`, `photon-slits-3d` | The wave of one photon behind slits, dots on a screen, and marks that tell the slit | `1024`, `256` |
| `photon-grating-2d` | Images of a grating that light makes without a lens (Talbot) | `1024` |
| `photon-lens-2d` | A lens or a zone plate that gathers a photon | `1024` |
| `photon-spot-3d` | A bright spot in the middle of a disc's shadow | `256` |
| `tunnel-2d` | An electron that gets through a hill that it can't get over | `512` |
| `bowl-2d`, `bowl-3d` | An electron that swings in a bowl | `128`, `64` |
| `hydrogen-3d` | Hydrogen in two states at once, whose cloud swings, or that light lifts to the next state | `128` |
| `electrons-2d` | Electrons at two slits, one dot after the other | `512` |
| `bragg-2d` | An electron that a crystal sends back at certain angles | `512` |
| `coil-2d` | A magnetic field that no electron ever touches, and that still moves their stripes (Aharonov and Bohm) | `512` |
| `corral-3d` | Electrons on copper in a circle of iron atoms, which you can move | `128` |
| `swing` | An atom between two mirrors that gives its photon away and takes it back | `128` |
| `revival` | Swings that stop and come back, because photons come in whole pieces | `256` |
| `cat` | Light in two states at once, and how it loses that | `256` |
| `squeezed` | Light that is quieter than a laser's | `128` |
| `fluorescence-3d` | An atom in a laser whose photons never come in pairs | `128` |
| `two-atoms` | Two atoms that meet and are entangled after that, as one wave in a plane. Look at one, and see where the other is | `512` |

### Configuration (Radiation)

`ferron radiation view` also takes `--headless`, `--frames`, `--input` and `--times` from the first table. The other flags are for the scene it opens with, and each scene has its own defaults. A line at the bottom says what is real, and what is only drawn for the eye.

| Flag | Default | Description |
| --- | --- | --- |
| `--scene` | `tank` | One of the names below |
| `--seed` | `1` | Chooses all that is random |
| `--particle` | see below | `gamma`, `electron`, `positron`, `muon`, `antimuon`, `pion`, `antipion` or `proton`, where that can be chosen |
| `--energy` | see below | Energy of the particle in MeV, up to `10` for neutrons, or the voltage of the X-ray tube in kV |
| `--speed` | see below | Nanoseconds that a scene shows in a second. For neutrons, how many times it grows tenfold |
| `--turn` | `10` | Seconds that a scanner takes to go around |
| `--cells` | `320`, `120` for `pet`, `212` for `pet-2d` | Cells of a scan from top to bottom, `32` to `640` |
| `--tracer` | `fluorine` | What decays in a PET scanner: `fluorine`, `carbon`, `oxygen` or `gallium` |
| `--quick` | `5` in 3D, `10` in 2D | How many seconds of a PET scan pass in one |
| `--boron` | `0` | Boron in the water around neutrons, in millionths of its mass, up to `100000` |

| Scene | What it shows | Particle | Energy | Speed |
| --- | --- | --- | --- | --- |
| `tank` | 32,000 tonnes of water with 11,129 sensors on the walls. Click to shoot | `muon` | `700` | `18` |
| `ice` | A cubic kilometre of ice with 5,160 sensors | `muon` | `5e7` | `600` |
| `crystal` | A crystal that flashes when a gamma ray hits it, and how much energy each one left | `gamma` | `0.66166` | `30` |
| `shower` | One electron that becomes thousands in a block of crystals or metal | `electron` | `20000` | `0.25` |
| `pool` | The blue glow of a reactor, steady or in a pulse | | | |
| `x-ray` | A hand or a nautilus shell. Point at it to see what is in the way | | `55` | |
| `luggage` | Suitcases on a belt, seen from below and from the side | | `160` | |
| `scanner` | A CT scan in 3D that appears while the machine turns | | `100` | |
| `pet` | A PET scan of a head, and the pairs of photons that make it | | | `1` |
| `neutrons` | A burst of neutrons in a tank of water, from fission unless `--energy` is given | | | `0.3` |
| `chamber-2d` | Tracks in a bubble chamber with a magnet. Drag to shoot | `pion` | `70` | `2` |
| `tank-2d` | A flat tank whose photons you can follow | `muon` | `1000` | `14` |
| `scanner-2d` | A slice from rows of shadows. Drag the discs | | `120` | |
| `pet-2d` | A PET scan of rods in a single ring, to see which can be told apart | | | `1` |
| `neutrons-2d` | The same burst next to a sheet of boron. Drag to shoot a beam at it | | | `0.3` |

### Configuration (Plasma)

`ferron plasma view` also takes `--headless`, `--frames`, `--input` and `--times` from the first table. The other flags are for the scene it opens with. Everything else is in the controls panel, with what is measured next to what it should be.

| Flag | Default | Description |
| --- | --- | --- |
| `--scene` | `vortices-2d` | One of the scenes below |
| `--seed` | `1` | Chooses what is uneven at the start |
| `--cells` | see below | Cells along the longest side, or along the radius around a hole |
| `--spin` | `0.9375`, `0.9` in `spokes-2d` | How the hole turns, `-0.95` to `0.97` |
| `--field` | as in the scene | How strong the field is, as on the slider of the scene |
| `--speed` | `1` | How many times as fast as normal |
| `--ahead` | `0` | How much time has passed when it opens, in the units that the scene shows |

| Scene | What it shows | Cells |
| --- | --- | --- |
| `vortices-2d` | Two vortices whose shocks meet and become turbulent (Orszag and Tang) | `512` |
| `rotor-2d` | A heavy disk that winds a field up until that slows it down | `512` |
| `blast-2d`, `blast-3d` | A blast that is faster along the field than across it | `512`, `112` |
| `fast-jet-2d`, `fast-jet-3d` | A jet at 99% of the speed of light that runs into magnetised gas | `720`, `162` |
| `islands-2d` | Two fields that point against each other and join, in islands that swallow each other | `768` |
| `arch-3d` | An arch of field with a cool cloud on it, whose ends the ground turns until it rises | `96` |
| `shear-2d` | A cut through a piece of a disk, which a weak field makes fall apart (Balbus and Hawley) | `256` |
| `ring-2d`, `ring-3d` | A ring of gas around a rotating hole that becomes turbulent and falls in | `256`, `80` |
| `spokes-2d` | A field that takes energy out of the spin of a hole, next to the formula of Blandford and Znajek | `160` |
| `jets-2d` | Jets from a ring with a strong field, by the spin of the hole | `192` |
| `strong-ring-3d` | The same in space, until so much field is at the hole that it holds the gas back | `80` |
| `gas-telescope-3d` | Radio waves from a ring that falls in, as a telescope would see Sgr A\* | `72` |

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

Bodies need no GPU. `ferron-bodies` gives you Rapier's own types, once for 2D and once for 3D, and the features `dim2` and `dim3` choose which of them get built:

```rust
use ferron_bodies::dim3::rapier::prelude::*;
use ferron_bodies::dim3::{Totals, step};

let mut world = PhysicsWorld::new();
world.insert_collider(ColliderBuilder::cuboid(10.0, 0.1, 10.0), None);
let body = RigidBodyBuilder::dynamic().translation(Vector::new(0.0, 5.0, 0.0));
let (ball, _) = world.insert(body, ColliderBuilder::ball(0.5));
for _ in 0..60 {
    step(&mut world);
}
println!("at {}, energy {}", world.bodies[ball].translation(), Totals::of(&world).energy());
```

With the feature `dim3-gpu` or `dim2-gpu`, which needs `make tools`, the same world can go to the GPU and come back:

```rust
use ferron_bodies::dim3::gpu::{GpuBodies, Programs, Room};

let programs = Arc::new(Programs::new(&gpu)?);
let mut bodies = GpuBodies::new(&gpu, &programs, &world, Room::for_pile(&world))?;
for _ in 0..60 {
    bodies.step(&gpu)?;
}
bodies.read_back(&gpu, &mut world)?;
```

Light in 3D gathers on a film, pass by pass. A `Pacer` cuts the passes into pieces that don't keep the graphics card busy for long:

```rust
use ferron_photons::volume::{Pacer, Tracer, presets::PresetId};

let preset = PresetId::Balls.build();
let mut tracer = Tracer::new(&gpu, width, height, 100_000)?;
tracer.set_scene(&preset.scene)?;
tracer.set_eye(preset.eye());
let mut pacer = Pacer::new(&gpu, 10.0);
for _ in 0..100 {
    pacer.pass(&gpu, &mut tracer)?;
}
let film = tracer.read(&gpu)?; // X, Y and Z of each pixel
```

A `SlowFilm` also remembers when the light came, so it can show any moment of a flash:

```rust
use ferron_photons::volume::clock::{Clock, Moment, Pulse, Watch};
use ferron_photons::volume::{Grids, Pacer, SlowFilm, tracer::Look};

let mut film = SlowFilm::new(&gpu, [640, 360], 100_000, 160, Grids::None)?;
film.tracer().set_scene(&scene)?;
film.tracer().set_eye(eye);
// 160 slices of 25 picoseconds.
film.set_clock(Clock { watch: Watch::There, start: 0.0, step: 25e-12, white: 1.0 });
for _ in 0..100 {
    pacer.pass(&gpu, film.tracer())?;
}
let moment = Moment { now: 1.5e-9, pulse: Pulse::Flash(80e-12), still: 0.0 };
film.encode_moment(&gpu, &mut encoder, &moment, &Look::default());
// film.light() is the picture of this moment.
```

When things move there is no time for a film. A `LiveFilm` makes noisy pictures with one path for each pixel, and a `Denoiser` makes them clear, here at twice the width and height:

```rust
use ferron_denoise::{Denoiser, Frame};
use ferron_photons::volume::{LiveFilm, tracer::Look};

let mut live = LiveFilm::new(&gpu, [960, 540], 100_000)?;
let mut denoiser = Denoiser::new(&gpu, [960, 540], [1920, 1080])?;
let (look, mut pacer) = (Look::default(), Pacer::new(&gpu, 10.0));
let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());
loop {
    live.tracer().set_scene(&scene)?;
    live.tracer().set_eye(eye);
    live.picture(&gpu, &mut pacer, &look)?;
    let guides = live.guides();
    denoiser.encode(&gpu, &mut encoder, &Frame {
        light: &view(live.light()),
        knows_noise: false,
        diffuse: &view(guides.diffuse()),
        specular: &view(guides.specular()),
        normal: &view(guides.normal()),
        motion: &view(guides.motion()),
        jitter: live.jitter(),
        exposure: look.exposure,
    });
    // Submit the encoder, and draw `denoiser.picture()`.
}
```

Dates and eclipses need no GPU:

```rust
use ferron_space::volume::eclipses::{Of, next_eclipse};
use ferron_space::volume::{Almanac, Date, Moment};

let mut almanac = Almanac::new();
let start: Date = "2026-08-01".parse()?;
let eclipse = next_eclipse(&mut almanac, Of::Sun, Moment::from(start), false)?;
println!("{} at {}", eclipse.kind.label(), eclipse.greatest.date());
```

Orbits need no GPU either, and nothing but `ferron-gravity`, in any units:

```rust
use ferron_gravity::{Body, D2, Elements, Orbits};

// Distances in astronomical units, masses in suns, and times in years.
let gravity = 4.0 * std::f64::consts::PI * std::f64::consts::PI;
let sun = Body::<D2> { mass: 1.0, ..Default::default() };
let comet = Elements { semi_major: 17.8, eccentricity: 0.967, ..Default::default() };
let comet = Body { mass: 0.0, ..comet.body(gravity * sun.mass) };

let mut orbits = Orbits::new(gravity, &[sun, comet]);
orbits.advance_to(75.0)?;
println!("{:?}", orbits.bodies()[1].place);
```

With the feature `gpu`, it moves millions of bodies on the GPU:

```rust
use ferron_gravity::{D3, ManyBodies, ManySettings, Method, starts};

let cluster = starts::plummer(1_000_000, 1.0, 1.0, 1.0, &mut Rng::new(1, 0));
let settings = ManySettings { gravity: 1.0, softening: 0.01, time_step: 0.01, method: Method::default() };
let mut many = ManyBodies::<D3>::new(&gpu, settings, &cluster)?;
many.encode(&gpu, &mut encoder, 1);
// Once in a while, after submitting: go on if the stars crowded together more than there was room for.
many.make_room(&gpu)?;
```

Fields need a GPU. Fill a map with materials, and watch what waves or heat do in it:

```rust
use ferron_core::glam::Vec2;
use ferron_fields::{D2, Map, Shape, Signal, Sound, SoundSettings, SoundSource};

// Two by one metres of air, open on all sides, with a wall in the middle.
let mut map = Map::<D2>::new([200, 100], 0.01);
let wall = Shape::Block { lower: Vec2::new(1.0, 0.0), upper: Vec2::new(1.05, 0.6) };
map.fill(1, &wall);

let mut sound = Sound::new(&gpu, SoundSettings::air(map.spacing()), map)?;
let signal = Signal::tone(2000.0);
sound.set_sources(&gpu, &[SoundSource::Speaker { at: Vec2::new(0.5, 0.3), radius: 0.05, flow: 0.01, signal }]);
sound.encode(&gpu, &mut encoder, 1000);
// Draw from `sound.values()` here, in the same encoder.
```

The force of the wind on a cylinder, in any consistent units. `gpu` and `encoder` are as above, and `Vec2` is from `glam`:

```rust
use ferron_fluids::D2;
use ferron_fluids::air::{Air, AirSettings, Side, Solid};

// A tunnel of 2 m x 1 m with cells of 5 mm, wind of 1 m/s, and a cylinder of 10 cm.
let mut settings = AirSettings::<D2>::new([400, 200], 0.005, 0.00025, 0.001);
let wind = Vec2::new(1.0, 0.0);
settings.density = 1.2;
settings.settle_time = 0.1;
settings.sides = [
    [Side::Wind { velocity: wind, duct: false }, Side::Open],
    [Side::Slip; 2],
];
let mut air = Air::new(&gpu, settings, 1, |_| (wind, 0.0))?;
air.set_solids(&gpu, &mut encoder, |place| Solid {
    distance: place.distance(Vec2::new(0.5, 0.5)) - 0.05,
    body: 0,
});
air.encode(&mut encoder, 200);
gpu.queue.submit(Some(encoder.finish()));
println!("{} N for each metre", air.read_forces(&gpu)?[0].force.x);
```

A liquid needs a tank, something to fill it with, and an encoder. All numbers are in SI units:

```rust
use ferron_core::glam::Vec3;
use ferron_fluids::D3;
use ferron_fluids::liquid::{Fill, Liquid, LiquidSettings, Solid, Substance};

let (corner, size) = (Vec3::ZERO, Vec3::new(1.0, 0.6, 0.4));
let settings = LiquidSettings::<D3>::new(corner, size, 0.02, vec![Substance::WATER]);
let mut fill = Fill::default();
fill.block(settings.spacing, corner, Vec3::new(0.3, 0.4, 0.4), 0);
let tank = Solid::tank(corner, size, settings.spacing);

let mut liquid = Liquid::new(&gpu, settings, &fill, &[tank])?;
liquid.encode(&gpu, &mut encoder, 10);
// Draw from `liquid.positions()`, and read `liquid.loads()` for the force on each solid.
```

Lighting for a game takes a world, and gives back what comes into an eye. A lamp, a glass ball that rolls, and an evening sky:

```rust
use ferron_light::glam::{Affine3A, Vec3};
use ferron_light::{Air, AirKind, Bands, Effort, Eye, Live, Look, Matter, Mesh, Moment, Sight, SightKind, Stage, Way, World};

let mut world = World::new();
let wood = Matter::glossy(Bands::of_srgb([150, 100, 62]), 0.35);
world.add(Mesh::block(Vec3::new(6.0, 0.1, 6.0), 1.0), wood, Affine3A::from_translation(Vec3::new(0.0, -0.05, 0.0)))?;
let bulb = Mesh::ball(0.05, 24);
let warm = Matter::lamp(Bands::of_heat(2700.0), 800.0, bulb.area()); // 2,700 K and 800 lumens
world.add(bulb, warm, Affine3A::from_translation(Vec3::new(0.6, 1.4, -0.4)))?;
let ball = world.add(Mesh::ball(0.15, 64), Matter::glass(), Affine3A::IDENTITY)?;
world.set_sky(Air::new(AirKind::default()).sky(&Moment::sun_at(0.25, 5.4), 0.0));

let mut stage = Stage::new(&gpu, &mut world, Way::best(&gpu))?;
let mut live = Live::new(&gpu, &stage, [960, 540], Effort::default())?;
let mut sight = Sight::new(&gpu, SightKind::default(), format);

// In each frame:
world.move_thing(ball, Affine3A::from_translation(Vec3::new(x, 0.15, 0.0)));
stage.update(&gpu, &mut encoder, &mut world)?;
live.encode(&gpu, &mut encoder, &stage, eye, jitter, exposure)?;
// `ferron-denoise` makes a clear picture of 1920x1080 from it, and then:
let look = Look {
    light: denoiser.picture(),
    uncut: Some(live.light()),
    motion: Some(live.motion()),
    mirrored_motion: Some(live.mirrored_motion()),
    matte: Some(live.diffuse()),
    fov: eye.fov,
    dt,
};
sight.encode(&gpu, &mut encoder, look, (&view, [1920, 1080]));
```

[`examples/first.rs`](crates/ferron-light/examples/first.rs) is all of it, and runs without a window. `World` also takes [glTF files](docs/design.md#worlds-from-files-ferron-light), and `world.set_haze(Some(Haze::fog(60.0).down_to(0.0)))` fills the air with fog down to a ground at that height. `set_smoke` takes smoke with a shape, which shines if it is hot, also from [a simulation on the same card](docs/design.md#smoke-and-fire-in-games-ferron-light). While time goes by, make a sky for every few seconds, and `world.set_sky_between(&from, &to, share)` lets clouds and light glide from one to the next. With `live.set_waits(false)`, a game never stands still while a driver translates shaders for something new.

Particles need no GPU. With the feature `gpu`, the light that they make is followed until a sensor sees it. Lengths are in metres, energies in MeV and times in ns:

```rust
use ferron_radiation::{Cuts, Flight, Kind, Light, LightSettings, Matter, Particle, Sparks, Tank};

let tank = Tank::large().detector(Matter::water(), false);
let space = tank.space()?;
let muon = Particle {
    kind: Kind::Muon,
    at: [0.0; 3],
    along: [1.0, 0.0, 0.0],
    energy: 1000.0,
    time: 0.0,
};
let mut sparks = Sparks::new(&space, [300.0, 700.0], 1.0, 1);
Flight::run(&space, Cuts::default(), &[muon], [1, 0], &mut sparks)?;

let settings = LightSettings::default();
let mut light = Light::new(&gpu, ferron_gpu::Way::best(&gpu), &tank.scenery, settings)?;
let tally = light.follow(&gpu, &sparks.sources)?;
println!("{} sensors saw light", tally.seen.iter().filter(|seen| **seen > 0).count());
```

Two simulations that affect each other are joined by `ferron-coupling`. A block that is half as dense as water, and floats:

```rust
use ferron_coupling::dim3::Floats;
use ferron_coupling::dim3::bodies::rapier::prelude::*;
use ferron_fluids::liquid::{Fill, Liquid, LiquidSettings, Solid, Substance};

let (corner, size, spacing) = (Vec3::ZERO, Vec3::splat(1.0), 0.02);
let solids = [
    Solid::open_tank(corner, size, spacing),
    Solid::block(Vec3::new(0.3, 0.1, 0.2), spacing).at(Vec3::new(0.5, 0.6, 0.5)),
];
let mut fill = Fill::<D3>::default();
fill.shape(spacing, corner, Vec3::new(1.0, 0.4, 1.0), |_| Some(0));
let mut settings = LiquidSettings::new(corner, size, spacing, vec![Substance::WATER]);
settings.time_step = 1.0 / 480.0;
let mut water = Liquid::new(&gpu, settings, &fill, &solids)?;

let mut world = PhysicsWorld::new();
world.integration_parameters.dt = 1.0 / 240.0;
let body = RigidBodyBuilder::dynamic().translation(Vector::new(0.5, 0.6, 0.5));
let shape = ColliderBuilder::cuboid(0.15, 0.05, 0.1).density(500.0);
let (raft, _) = world.insert(body, shape);
let mut floats = Floats::new();
floats.add(raft, 1); // The second of the solids.
for _ in 0..960 {
    floats.step(&gpu, &mut world, &mut water)?;
}
let (height, push) = (world.bodies[raft].translation().y, floats.loads()[0].force.y);
println!("floats at {height} m, and the water carries {push} N");
```

`Flights` does the same for air, `Treads` for sand and other matter, and `Sails` for cloth in the wind. With `default-features = false`, features such as `dim3` and `liquids` choose which of them get built.

Single photons need no GPU. A table finds the exact chances for all clicks, and draws some from them:

```rust
use ferron_core::Rng;
use ferron_quantum::{Counts, Kind, Part, Table};

let half = Kind::Splitter { reflects: 0.5 };
let detector = Kind::Detector { efficiency: 0.9, dark: 0.0 };
let mut table = Table::new([12, 8]);
table.put(Part::new([1, 2], Kind::Photon { angle: 0.0 }));
table.put(Part::new([3, 2], half).turned(2));
table.put(Part::new([8, 2], Kind::Mirror).turned(2));
table.put(Part::new([3, 5], Kind::Mirror).turned(2));
table.put(Part::new([5, 5], Kind::Phase { angle: 60.0 }));
table.put(Part::new([8, 5], half).turned(2));
let right = table.put(Part::new([10, 5], detector));
table.put(Part::new([8, 7], detector));

let chances = table.chances()?;
println!("the right one clicks with {:.3}", chances.of(0, chances.bits(&[right]))); // 0.675
let mut counts = Counts::default();
counts.draw(&chances, 10_000, &mut Rng::new(1, 0));
```

With the feature `gpu`, it moves waves of matter. An electron that meets a hill which is higher than its energy, in atomic units:

```rust
use ferron_quantum::{Wave, WaveSettings};

let mut settings = WaveSettings::new([512, 256, 1], 0.25);
settings.margins = [[8.0; 2], [0.0; 2], [0.0; 2]]; // Open on the left and right.
let hill = settings.sample(|[x, _, _]| if x.abs() < 0.5 { 2.5 } else { 0.0 });
let packet = settings.sample(|[x, y, _]| {
    let size = (-((x + 25.0).powi(2) + y * y) / 60.0).exp();
    [size * (2.0 * x).cos(), size * (2.0 * x).sin()].map(|part| part as f32)
});
let mut wave = Wave::new(&gpu, settings, &packet, &hill)?;
wave.encode(&gpu, &mut encoder, 800);
// After submitting: where it is, how fast, and that it is somewhere for sure.
println!("{:?}", wave.read_totals(&gpu)?);
```

Magnetised gas starts from functions, too. Around a hole, `CellWriter` hands it to the pictures of `ferron-blackhole`:

```rust
use ferron_plasma::known::{Loops, Spread, Torus};
use ferron_plasma::{Edge, Hole, Plasma, Settings, Start};

let ring = Torus::COMPARED;
let settings = Settings::hole(Hole {
    cells: [64, 48, 48],
    spin: ring.spin,
    inner: 1.2,
    outer: 50.0,
    squeeze: 0.3,
    beyond: Edge::Open,
});
let loops = Loops::new(ring, Spread::Weak, 100.0);
let gas = |[r, theta, _]: [f64; 3]| ring.at(r, theta).unwrap_or_default();
let field = |at: [f64; 3]| loops.at(at);
let mut plasma = Plasma::new(&gpu, settings, &Start::new(&gas).potential(&field))?;
plasma.watch(&gpu, 1.35, 10); // What falls through the horizon, in every tenth step.
plasma.encode(&gpu, &mut encoder, 1000);
// After submitting: how much falls in, and with how much spin, energy and field.
println!("{:?}", plasma.read_falls(&gpu)?.last());
```

## Development

```sh
make tools      # once, the shader compiler for bodies on the GPU
make run
make test       # includes the reference images
make dlss-sdk   # once, NVIDIA's DLSS, see above
make dlss-test  # DLSS itself, which needs an RTX card
make card-test  # what only shows on a card with ray tracing hardware
make lint
make fmt
make fmt-check
make ci
make build
make bench      # every benchmark: blackhole-bench, photons-bench, grid-bench, surface-bench, particles-bench, bodies-bench, gravity-bench, fields-bench, air-bench, smoke-bench, liquids-bench, materials-bench, light-bench, denoise-bench, space-bench, coupling-bench, hole-bench, quantum-bench, radiation-bench and plasma-bench
make denoise-compare # how close clear pictures come to the right ones, which takes a quarter of an hour the first time, or only with DLSS with ARGS=--dlss
make light-compare # the light for games against the exact tracer, with pictures in target/light
make light-haze   # the same in fog and smoke
make light-speed # how long each step of it takes in a place, such as ARGS="street bar"
make light-crowd # how long a world with up to 100,000 things takes
make light-assets # worlds and models to try the lighting with, 240 MB, to ~/.local/share/ferron/worlds
make light-look # pictures of a place outdoors from noon to full moon, in target/look
make light-sky-report # everything that the docs say about the sky
make plasma-accretion # follow gas that falls into a hole for as long as other programs did, which takes half an hour on an RTX 4080
make render
make golden     # rewrite the reference images and studio states after an intended change, or some with ONLY=gravity
make clean
```

To add a simulation to the studio, write a module that implements the `Simulation` trait in [`studio/simulation.rs`](crates/ferron-app/src/studio/simulation.rs) and add a line to `simulations` in [`studio.rs`](crates/ferron-app/src/studio.rs).

## Credits

* **Sun, Mercury, Venus, Earth (+ Clouds), Moon, Mars, Jupiter, Saturn (+ Rings), Uranus, Neptune**: [Solar System Scope Textures](https://www.solarsystemscope.com/textures/) (NASA elevation and spacecraft imagery, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
* **Io & Europa**: NASA / JPL / USGS Galileo and Voyager global mosaics (Public Domain / CC0 via Wikimedia Commons). See [crates/ferron-space/assets/planets/CREDITS.md](crates/ferron-space/assets/planets/CREDITS.md).
* **Data for the solar system in 3D**: places from [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/), the stars of the [Bright Star Catalogue](https://heasarc.gsfc.nasa.gov/w3browse/star-catalog/bsc5p.html), and Saturn's rings as Cassini's ultraviolet spectrograph measured them (Colwell et al. 2010, [NASA PDS Ring-Moon Systems Node](https://pds-rings.seti.org/)). The tests compare with eclipse predictions by Fred Espenak, NASA's Goddard Space Flight Center.
* **Data for radiation**: what photons do at each element from [XrayDB](https://github.com/xraypy/XrayDB) (CC0), which has copies of EPDL97 and of the tables of Elam, Ravel and Sieber, and the light of electrons (EEDL) and what neutrons do from [ENDF/B-VIII.0](https://www.nndc.bnl.gov/endf-b8.0/). The design has [all sources](docs/design.md#sources).

The network in `ferron-denoise` is that of [Intel Open Image Denoise 3](https://github.com/RenderKit/oidn), under the Apache License 2.0. See [crates/ferron-denoise/assets/CREDITS.md](crates/ferron-denoise/assets/CREDITS.md).

DLSS Ray Reconstruction is by NVIDIA. ferron contains none of it and isn't endorsed by NVIDIA.

## Contributing

Fork the repository and open a pull request.

## License

MIT. See [LICENSE](LICENSE). The network in `ferron-denoise` has the [Apache License 2.0](crates/ferron-denoise/assets/LICENSE-APACHE). NVIDIA's DLSS, which isn't included, has [NVIDIA's license](https://github.com/NVIDIA/DLSS/blob/v310.9.1/LICENSE.txt).

## Author

Chad Humphries | [Website](https://grunclepug.com/) | [GitHub](https://github.com/GrunclePug) | [More projects](https://github.com/GrunclePug?tab=repositories)
