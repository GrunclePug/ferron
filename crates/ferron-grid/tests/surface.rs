//! Surfaces against a slow version on the CPU, and against shapes whose surface is known.

mod slow_surface;

use ferron_core::Rng;
use ferron_core::glam::{Quat, Vec3};
use ferron_gpu::{GpuContext, read_buffer};
use ferron_grid::surface::{
    MAX_SOLIDS, Particles, Room, Solid, Surface, SurfaceError, SurfaceSettings, pack_colour,
};
use ferron_grid::{D2, D3, Dim};

use slow_surface::Nodes;

/// Between particles at rest. Tests count in these.
const SPACING: f32 = 0.02;

fn lavapipe() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// Particles as a simulation has them, with lengths in spacings.
#[derive(Clone, Default)]
struct Matter {
    places: Vec<Vec3>,
    velocities: Vec<Vec3>,
    labels: Vec<u32>,
}

impl Matter {
    /// Particles at the middles of cubes wherever `inside` says so, up to `jitter` away from there
    /// along each axis. In 2D there is one layer.
    fn fill<D: Dim>(size: [i32; 3], jitter: f32, inside: impl Fn(Vec3) -> bool) -> Self {
        let mut rng = Rng::new(7, 0);
        let mut matter = Self::default();
        let layers = if D::AXES == 2 { 1 } else { size[2] };
        for z in 0..layers {
            for y in 0..size[1] {
                for x in 0..size[0] {
                    let mut place = Vec3::new(x as f32, y as f32, z as f32) + 0.5;
                    if D::AXES == 2 {
                        place.z = 0.0;
                    }
                    if inside(place) {
                        let off = [0; 3].map(|_| (2.0 * rng.next_f32() - 1.0) * jitter);
                        matter.add(place + Vec3::from_array(off));
                    }
                }
            }
        }
        matter
    }

    fn add(&mut self, place: Vec3) {
        self.places.push(place);
        self.velocities.push(Vec3::ZERO);
        self.labels.push(0);
    }

    fn count(&self) -> u32 {
        self.places.len() as u32
    }
}

fn upload<D: Dim>(gpu: &GpuContext, vectors: &[Vec3], scale: f32) -> wgpu::Buffer {
    let packed: Vec<f32> = vectors
        .iter()
        .flat_map(|v| v.to_array().into_iter().take(D::AXES))
        .map(|v| v * scale)
        .collect();
    let buffer = gpu.storage_buffer("vectors", packed.len() as u32);
    gpu.queue
        .write_buffer(&buffer, 0, bytemuck::cast_slice(&packed));
    buffer
}

fn upload_numbers(gpu: &GpuContext, numbers: &[u32]) -> wgpu::Buffer {
    let buffer = gpu.storage_buffer("numbers", numbers.len() as u32);
    gpu.queue
        .write_buffer(&buffer, 0, bytemuck::cast_slice(numbers));
    buffer
}

/// Nodes `step` spacings apart from `low` to `high`, which count in spacings, too. They don't
/// line up with whole spacings.
fn settings<D: Dim>(step: f32, low: Vec3, high: Vec3) -> SurfaceSettings<D> {
    let lower = low - Vec3::new(0.13, 0.37, 0.71) * step;
    let nodes = ((high - lower) / step)
        .ceil()
        .to_array()
        .map(|n| n as u32 + 1);
    SurfaceSettings::new(
        D::vec(|axis| lower[axis] * SPACING),
        step * SPACING,
        D::per_axis(|axis| nodes[axis]),
        SPACING,
    )
}

/// What came out, with lengths in spacings.
struct Found {
    nodes: Nodes,
    lower: Vec3,
    step: f32,
    bytes: Vec<f32>,
    colours: Vec<u32>,
    velocities: Vec<[u32; 2]>,
}

fn run<D: Dim>(
    gpu: &GpuContext,
    settings: &SurfaceSettings<D>,
    matter: &Matter,
    own_colours: Option<&[u32]>,
) -> Found {
    let [positions, velocities] =
        [&matter.places, &matter.velocities].map(|vectors| upload::<D>(gpu, vectors, SPACING));
    let labels = upload_numbers(gpu, &matter.labels);
    let own_colours = own_colours.map(|colours| upload_numbers(gpu, colours));
    let room = Room {
        colours: settings.colours.is_some(),
        velocities: settings.velocities,
        ..Room::new(settings.nodes, matter.count())
    };
    let surface = Surface::<D>::new(gpu, room).expect("the device can hold it");
    let particles = Particles {
        positions: &positions,
        velocities: &velocities,
        labels: &labels,
        colours: own_colours.as_ref(),
        count: matter.count(),
    };
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    surface
        .encode(gpu, &mut encoder, settings, &particles)
        .expect("the settings are right");
    gpu.queue.submit(Some(encoder.finish()));

    let counts = std::array::from_fn(|axis| match axis {
        _ if axis < D::AXES => settings.nodes[axis] as usize,
        _ => 1,
    });
    let len = counts.iter().product();
    let bytes: Vec<f32> = read_buffer(gpu, surface.distances(), len).expect("read the distances");
    let mut lower = Vec3::ZERO;
    for axis in 0..D::AXES {
        lower[axis] = settings.lower[axis] / SPACING;
    }
    Found {
        nodes: Nodes {
            counts,
            values: bytes.iter().map(|d| f64::from(d / SPACING)).collect(),
        },
        lower,
        step: settings.step / SPACING,
        bytes,
        colours: surface.colours().map_or(vec![], |buffer| {
            read_buffer(gpu, buffer, len).expect("read the colours")
        }),
        velocities: surface.velocities().map_or(vec![], |buffer| {
            read_buffer(gpu, buffer, len).expect("read the velocities")
        }),
    }
}

impl Found {
    fn place(&self, at: [usize; 3]) -> Vec3 {
        let mut place = self.lower + Vec3::from_array(at.map(|n| n as f32)) * self.step;
        if self.nodes.counts[2] == 1 {
            place.z = 0.0;
        }
        place
    }

    fn all(&self) -> impl Iterator<Item = [usize; 3]> {
        let [x, y, z] = self.nodes.counts;
        (0..x * y * z).map(move |i| [i % x, i / x % y, i / (x * y)])
    }

    fn index(&self, at: [usize; 3]) -> usize {
        at[0] + self.nodes.counts[0] * (at[1] + self.nodes.counts[1] * at[2])
    }

    /// The corners of all cells that the surface goes through, some more than once.
    fn corners(&self) -> Vec<[usize; 3]> {
        let mut corners = vec![];
        for first in self.all() {
            let cell: Vec<[usize; 3]> = (0..if self.nodes.counts[2] == 1 { 4 } else { 8 })
                .map(|c| std::array::from_fn(|axis| first[axis] + (c >> axis & 1)))
                .collect();
            let inside = |at: &[usize; 3]| (0..3).all(|axis| at[axis] < self.nodes.counts[axis]);
            if cell.iter().all(inside) {
                let below = cell.iter().filter(|at| self.nodes.get(**at) < 0.0).count();
                if below != 0 && below != cell.len() {
                    corners.extend(cell);
                }
            }
        }
        corners
    }

    /// Straight lines between the nodes around a place, for anything that nodes have.
    fn between(&self, place: Vec3, of: impl Fn([usize; 3]) -> f32) -> f32 {
        let at = (place - self.lower) / self.step;
        let mut sum = 0.0;
        for corner in 0..8 {
            let mut weight = 1.0;
            let mut node = [0; 3];
            for axis in 0..3 {
                if self.nodes.counts[axis] == 1 {
                    weight *= if corner >> axis & 1 == 0 { 1.0 } else { 0.0 };
                    continue;
                }
                let first = at[axis].floor();
                let part = at[axis] - first;
                let next = corner >> axis & 1;
                weight *= if next == 1 { part } else { 1.0 - part };
                node[axis] = (first as usize + next).min(self.nodes.counts[axis] - 1);
            }
            if weight > 0.0 {
                sum += weight * of(node);
            }
        }
        sum
    }

    fn distance(&self, place: Vec3) -> f32 {
        self.between(place, |at| self.nodes.get(at) as f32)
    }

    /// From the slopes at the nodes.
    fn normal(&self, place: Vec3) -> Vec3 {
        let slope = |axis: usize| {
            if self.nodes.counts[axis] == 1 {
                return 0.0;
            }
            self.between(place, |at| {
                let (mut below, mut above) = (at, at);
                below[axis] = at[axis].max(1) - 1;
                above[axis] = (at[axis] + 1).min(self.nodes.counts[axis] - 1);
                (self.nodes.get(above) - self.nodes.get(below)) as f32
            })
        };
        Vec3::new(slope(0), slope(1), slope(2)).normalize_or_zero()
    }

    /// Where the surface is on a line, at most 1.5 away from `place`. Closest to it if there are
    /// more places.
    fn crossing(&self, place: Vec3, outwards: Vec3) -> Option<f32> {
        let value = |i: i32| self.distance(place + outwards * (i as f32 * 0.1));
        let mut found: Option<f32> = None;
        for i in -15..15 {
            let (before, after) = (value(i), value(i + 1));
            if before < 0.0 && after >= 0.0 {
                let away = 0.1 * (i as f32 + before / (before - after));
                if found.is_none_or(|found| away.abs() < found.abs()) {
                    found = Some(away);
                }
            }
        }
        found
    }

    /// The largest error of the height, and the root of the mean square of the error of the
    /// normal in degrees.
    fn errors(&self, marks: &[(Vec3, Vec3)]) -> (f32, f32) {
        let mut worst: f32 = 0.0;
        let mut squares = 0.0;
        for (place, normal) in marks {
            let away = self
                .crossing(*place, *normal)
                .unwrap_or_else(|| panic!("no surface at {place}"));
            let angle = self.normal(*place + *normal * away).angle_between(*normal);
            worst = worst.max(away.abs());
            squares += angle.to_degrees() * angle.to_degrees();
        }
        (worst, (squares / marks.len() as f32).sqrt())
    }

    /// The volume or area inside, from many samples in each cell.
    fn volume(&self) -> f32 {
        const PARTS: usize = 4;
        let flat = self.nodes.counts[2] == 1;
        let small = self.step / PARTS as f32;
        let samples = self.nodes.counts.map(|n| ((n - 1) * PARTS).max(1));
        let mut inside = 0;
        for z in 0..samples[2] {
            for y in 0..samples[1] {
                for x in 0..samples[0] {
                    let mut place =
                        self.lower + (Vec3::new(x as f32, y as f32, z as f32) + 0.5) * small;
                    if flat {
                        place.z = 0.0;
                    }
                    inside += u32::from(self.distance(place) < 0.0);
                }
            }
        }
        inside as f32 * small * small * if flat { 1.0 } else { small }
    }
}

/// Places all around a ball, or a circle in 2D, with the direction outwards.
fn around<D: Dim>(middle: Vec3, radius: f32) -> Vec<(Vec3, Vec3)> {
    (0..300)
        .map(|i| {
            let angle = i as f32 * 2.399_963;
            let (sin, cos) = libm::sincosf(angle);
            let up = if D::AXES == 2 {
                0.0
            } else {
                1.0 - (2 * i + 1) as f32 / 300.0
            };
            let across = (1.0 - up * up).sqrt();
            let outwards = Vec3::new(cos * across, sin * across, up);
            (middle + outwards * radius, outwards)
        })
        .collect()
}

/// A bit of everything: waves, a stray particle, walls on some sides, solids that are turned,
/// kinds that don't belong, and particles that move.
fn busy<D: Dim>(step: f32) -> (SurfaceSettings<D>, Matter) {
    let mut matter = Matter::fill::<D>([14, 12, 9], 0.25, |place| {
        place.y < 6.0 + 1.5 * libm::sinf(place.x) || (place.x < 2.0 && place.y < 10.0)
    });
    let flat = if D::AXES == 2 { 0.0 } else { 1.0 };
    matter.add(Vec3::new(9.3, 11.2, 4.4 * flat));
    let mut rng = Rng::new(3, 1);
    for velocity in &mut matter.velocities {
        *velocity = Vec3::from_array([0; 3].map(|_| rng.next_f32() - 0.5));
    }
    for (i, label) in matter.labels.iter_mut().enumerate() {
        // Kinds 0 and 2 belong, and 9 and 200 don't.
        *label = (i as u32) << 8 | [0, 2, 0, 2, 0, 0, 2, 0, 0, 0, 0][i % 11];
    }
    for _ in 0..40 {
        let place = [rng.next_f32() * 14.0, 9.0, rng.next_f32() * 9.0 * flat];
        matter.add(Vec3::from_array(place));
        *matter.labels.last_mut().expect("just added") = if rng.next_f32() < 0.5 { 9 } else { 200 };
    }
    let mut settings = settings::<D>(step, Vec3::splat(-2.0), Vec3::new(17.0, 14.0, 11.0));
    settings.kinds = 0b101;
    settings.ahead = 0.3;
    settings.walls = D::per_axis(|axis| match axis {
        0 => [Some(0.0), Some(14.0 * SPACING)],
        1 => [Some(0.0), None],
        _ => [None; 2],
    });
    let turn = Quat::from_rotation_z(0.4)
        * if D::AXES == 2 {
            Quat::IDENTITY
        } else {
            Quat::from_rotation_x(0.7)
        };
    settings.solids = vec![
        Solid::ball(
            [10.0 * SPACING, 5.5 * SPACING, 4.0 * SPACING * flat],
            2.2 * SPACING,
        ),
        Solid {
            half: [2.0 * SPACING, 0.5 * SPACING, 1.0 * SPACING],
            rotation: turn.to_array(),
            ..Solid::ball(
                [4.0 * SPACING, 3.0 * SPACING, 5.0 * SPACING * flat],
                0.4 * SPACING,
            )
        },
    ];
    (settings, matter)
}

fn agrees_with_the_slow_version<D: Dim>(step: f32) {
    let gpu = lavapipe();
    let (settings, matter) = busy::<D>(step);
    let found = run(&gpu, &settings, &matter, None);
    let places: Vec<[f64; 3]> = (0..matter.places.len())
        .filter(|i| [0, 2].contains(&(matter.labels[*i] & 0xff)))
        .map(|i| {
            std::array::from_fn(|axis| {
                let [place, velocity] = [matter.places[i], matter.velocities[i]]
                    .map(|v| f64::from(v[axis]) * f64::from(SPACING));
                if axis >= D::AXES {
                    return 0.0;
                }
                let [low, high] = settings.walls[axis].map(|wall| wall.map(f64::from));
                let ahead = place + f64::from(settings.ahead) * velocity;
                let low = low.map_or(f64::MIN, |low| low.min(place));
                let high = high.map_or(f64::MAX, |high| high.max(place));
                ahead.clamp(low, high)
            })
        })
        .collect();
    let right = slow_surface::surface(&settings, &places);
    let mut worst: f64 = 0.0;
    let mut inside = 0;
    for at in found.all() {
        let (found, right) = (found.nodes.get(at), right.get(at) / f64::from(SPACING));
        // Further away than any slope at the surface reaches, about right is enough.
        if right.abs() < 1.9 * f64::from(step) {
            worst = worst.max((found - right).abs());
        } else {
            let far = found.abs() > 1.8 * f64::from(step) && (found < 0.0) == (right < 0.0);
            assert!(far, "{at:?}: {found} instead of {right}");
        }
        inside += usize::from(right < 0.0);
    }
    assert!(inside > right.values.len() / 10, "{inside}");
    assert!(worst < 0.01, "{worst}");
}

#[test]
fn flat_surfaces_agree_with_the_slow_version() {
    for step in [0.4, 0.7, 1.1] {
        agrees_with_the_slow_version::<D2>(step);
    }
}

#[test]
fn deep_surfaces_agree_with_the_slow_version() {
    for step in [0.5, 0.8] {
        agrees_with_the_slow_version::<D3>(step);
    }
}

/// Directions that a dimension has.
fn axes<D: Dim>() -> Vec3 {
    if D::AXES == 2 {
        Vec3::new(1.0, 1.0, 0.0)
    } else {
        Vec3::ONE
    }
}

/// Water in a tank up to 8 spacings, with the middle of its surface.
fn pool<D: Dim>(step: f32) -> (SurfaceSettings<D>, Matter, Vec<(Vec3, Vec3)>) {
    let matter = Matter::fill::<D>([16, 8, 12], 0.25, |_| true);
    let mut settings = settings::<D>(step, Vec3::splat(-2.5), Vec3::new(18.5, 12.0, 14.5));
    let size = [16.0, 0.0, 12.0].map(|size| size * SPACING);
    settings.walls = D::per_axis(|axis| match axis {
        1 => [Some(0.0), None],
        _ => [Some(0.0), Some(size[axis])],
    });
    let marks = (0..300)
        .map(|i| {
            let [x, z] = [i % 20, i / 20].map(|n| n as f32);
            let place = Vec3::new(2.0 + 0.63 * x, 8.0, 2.0 + 0.57 * z);
            (place * axes::<D>(), Vec3::Y)
        })
        .collect();
    (settings, matter, marks)
}

/// How wrong a shape may be: its height in spacings, its normal in degrees, and its volume as a
/// part of what it should be. The particles are much more disordered here than those of a
/// simulation, and the edges of what is round have steps.
struct Bounds(f32, f32, f32);

fn check_shape<D: Dim>(
    gpu: &GpuContext,
    name: &str,
    (settings, matter): (&SurfaceSettings<D>, &Matter),
    marks: &[(Vec3, Vec3)],
    bounds: &Bounds,
) {
    let found = run(gpu, settings, matter, None);
    let (height, normal) = found.errors(marks);
    let volume = found.volume() / matter.count() as f32 - 1.0;
    let name = format!("{name} in {}D with nodes {} apart", D::AXES, found.step);
    assert!(height < bounds.0, "{name}: height {height}");
    assert!(normal < bounds.1, "{name}: normal {normal}");
    assert!(volume.abs() < bounds.2, "{name}: volume {volume}");
}

#[test]
fn a_pool_is_flat_and_as_high_as_it_should_be() {
    fn check<D: Dim>(gpu: &GpuContext) {
        for step in [0.5, 0.7, 1.0] {
            let (mut tank, matter, marks) = pool::<D>(step);
            tank.overlap = 0.0;
            check_shape(
                gpu,
                "a pool",
                (&tank, &matter),
                &marks,
                &Bounds(0.4, 10.0, 0.02),
            );
        }
    }
    let gpu = lavapipe();
    check::<D2>(&gpu);
    check::<D3>(&gpu);
}

/// Grains that lie as unevenly as those of sand.
#[test]
fn a_calmer_surface_is_smoother_and_as_high() {
    fn check<D: Dim>(gpu: &GpuContext) {
        let (mut heap, _, marks) = pool::<D>(0.5);
        let matter = Matter::fill::<D>([16, 8, 12], 0.45, |_| true);
        let [liquid, sand] = [1.0, 2.0].map(|calm| {
            heap.calm = calm;
            let found = run(gpu, &heap, &matter, None);
            let heights = marks.iter().map(|(place, up)| {
                let height = found.crossing(*place, *up);
                height.expect("there is a surface")
            });
            let heights: Vec<f32> = heights.collect();
            let count = heights.len() as f32;
            let mean = heights.iter().sum::<f32>() / count;
            let uneven = heights
                .iter()
                .map(|height| (height - mean) * (height - mean));
            (mean, (uneven.sum::<f32>() / count).sqrt())
        });
        println!("{}D: mean and unevenness {liquid:?} and {sand:?}", D::AXES);
        assert!(sand.1 < 0.75 * liquid.1, "{liquid:?} {sand:?}");
        assert!((sand.0 - liquid.0).abs() < 0.1, "{liquid:?} {sand:?}");
    }
    let gpu = lavapipe();
    check::<D2>(&gpu);
    check::<D3>(&gpu);
}

#[test]
fn balls_are_round() {
    fn check<D: Dim>(gpu: &GpuContext) {
        let middle = Vec3::splat(6.0) * axes::<D>();
        let ball = Matter::fill::<D>([12; 3], 0.25, |place| place.distance(middle) < 5.0);
        let marks = around::<D>(middle, 5.0);
        for step in [0.5, 0.7, 1.0] {
            let room = settings::<D>(step, Vec3::splat(-2.0), Vec3::splat(14.0));
            check_shape(
                gpu,
                "a ball",
                (&room, &ball),
                &marks,
                &Bounds(1.0, 17.0, 0.05),
            );
        }
    }
    let gpu = lavapipe();
    check::<D2>(&gpu);
    check::<D3>(&gpu);
}

#[test]
fn single_drops_are_kept() {
    fn check<D: Dim>(gpu: &GpuContext) {
        let radius = if D::AXES == 2 { 0.564 } else { 0.620 };
        let mut rng = Rng::new(5, 0);
        let mut drops = Matter::default();
        for i in 0..16 {
            // In different places between the nodes.
            let place = Vec3::new((i % 4) as f32, (i / 4) as f32, 0.0) * 6.0 + 3.0;
            let off = Vec3::from_array([0; 3].map(|_| rng.next_f32()));
            drops.add((place + off) * axes::<D>());
        }
        let marks: Vec<_> = drops
            .places
            .iter()
            .flat_map(|p| around::<D>(*p, radius))
            .collect();
        // A drop is just wider than one of the largest cells.
        let bounds = [
            Bounds(0.1, 3.0, 0.02),
            Bounds(0.17, 2.5, 0.07),
            Bounds(0.6, 3.0, 0.3),
        ];
        for (step, bounds) in [0.5, 0.7, 1.0].into_iter().zip(bounds) {
            let room = settings::<D>(step, Vec3::ZERO, Vec3::new(25.0, 25.0, 7.0));
            check_shape(gpu, "drops", (&room, &drops), &marks, &bounds);
        }
    }
    let gpu = lavapipe();
    check::<D2>(&gpu);
    check::<D3>(&gpu);
}

#[test]
fn thin_sheets_and_jets_have_no_holes() {
    fn check<D: Dim>(gpu: &GpuContext) {
        for step in [0.5, 0.7, 1.0] {
            for thickness in [1, 2] {
                let sheet = Matter::fill::<D>([20, thickness, 20], 0.2, |_| true);
                let room = settings::<D>(step, Vec3::splat(-3.0), Vec3::new(23.0, 5.0, 23.0));
                let marks: Vec<_> = (0..400)
                    .map(|i| {
                        let [x, z] = [i % 20, i / 20].map(|n| 4.0 + 0.61 * n as f32);
                        let (y, up) = if i % 2 == 0 {
                            (thickness as f32, Vec3::Y)
                        } else {
                            (0.0, -Vec3::Y)
                        };
                        (Vec3::new(x, y, z) * axes::<D>(), up)
                    })
                    .collect();
                let name = format!("a sheet of {thickness}");
                check_shape(
                    gpu,
                    &name,
                    (&room, &sheet),
                    &marks,
                    &Bounds(0.5, 14.0, 0.17),
                );
            }
        }
    }
    let gpu = lavapipe();
    check::<D2>(&gpu);
    check::<D3>(&gpu);

    // Four particles in each spacing.
    let radius = (4.0 / std::f32::consts::PI).sqrt();
    let middle = Vec3::new(2.0, 2.0, 0.0);
    let jet = Matter::fill::<D3>([4, 4, 24], 0.2, |place| {
        (place * Vec3::new(1.0, 1.0, 0.0)).distance(middle) < 1.0
    });
    let marks: Vec<_> = (0..12)
        .flat_map(|i| around::<D2>(middle + Vec3::Z * (5.0 + i as f32), radius))
        .collect();
    for step in [0.5, 0.7, 1.0] {
        let room = settings::<D3>(step, Vec3::splat(-2.0), Vec3::new(6.0, 6.0, 26.0));
        check_shape(
            &gpu,
            "a jet",
            (&room, &jet),
            &marks,
            &Bounds(0.5, 11.0, 0.2),
        );
    }
}

#[test]
fn matter_reaches_walls_and_solids() {
    fn check<D: Dim>(gpu: &GpuContext) {
        for step in [0.5, 0.7] {
            // Water with something round and something with edges in it, both below the surface,
            // and a ball that the surface goes around.
            let turn = if D::AXES == 2 {
                Quat::from_rotation_z(0.5)
            } else {
                Quat::from_rotation_z(0.5) * Quat::from_rotation_y(0.4)
            };
            let at = |x: f32, y: f32| (Vec3::new(x, y, 6.0) * axes::<D>() * SPACING).to_array();
            let solids = vec![
                Solid::ball(at(3.5, 3.5), 2.0 * SPACING),
                Solid {
                    half: [1.5 * SPACING, 1.0 * SPACING, 2.0 * SPACING],
                    rotation: turn.to_array(),
                    ..Solid::ball(at(9.0, 3.0), 0.2 * SPACING)
                },
                Solid::ball(at(13.0, 8.0), 2.0 * SPACING),
            ];
            // How far a place is from the solids.
            let away = |place: Vec3| {
                let [low, edges, high] = [&solids[0], &solids[1], &solids[2]];
                let from = |solid: &Solid| place - Vec3::from_array(solid.position) / SPACING;
                let mut q =
                    (turn.inverse() * from(edges)).abs() - Vec3::from_array(edges.half) / SPACING;
                if D::AXES == 2 {
                    q.z = f32::MIN;
                }
                let edges = q.max(Vec3::ZERO).length() + q.max_element().min(0.0) - 0.2;
                (from(low).length() - 2.0)
                    .min(from(high).length() - 2.0)
                    .min(edges)
            };
            let mut matter = Matter::fill::<D>([16, 8, 12], 0.2, |place| away(place) > 0.0);
            // Like a simulation, which keeps particles half a spacing away.
            for place in &mut matter.places {
                let slope = Vec3::AXES.map(|axis| away(*place + 0.01 * axis) - away(*place));
                let outwards = (Vec3::from_array(slope) * axes::<D>()).normalize_or_zero();
                *place += outwards * (0.5 - away(*place)).max(0.0);
            }
            let (mut tank, _, _) = pool::<D>(step);
            tank.solids.clone_from(&solids);
            let found = run(gpu, &tank, &matter, None);

            let size = Vec3::new(16.0, f32::MAX, 12.0);
            let overlap = tank.overlap / SPACING;
            let (mut wet, mut dry) = (0, 0);
            for node in found.all() {
                let place = found.place(node);
                let mut out = away(place).min(place.min_element());
                if D::AXES == 2 {
                    out = away(place).min(place.x).min(place.y);
                }
                let far = (size - place) * axes::<D>();
                out = out.min(far.x);
                if D::AXES == 3 {
                    out = out.min(far.z);
                }
                let value = found.nodes.get(node) as f32;
                // Exactly the overlap further in is the end, wherever it is wet.
                if place.y < 7.0 && out < 1.0 {
                    let right = (-out - overlap).min(3.0 * step);
                    if right > 0.0 {
                        assert!(
                            (value - right).abs() < 0.001,
                            "{place}: {value}, not {right}"
                        );
                    } else {
                        assert!(value < 0.0, "air at {place}, {out} away: {value}");
                    }
                    wet += 1;
                }
                if place.y > 9.0 {
                    assert!(value > 0.0, "water at {place}, {out} away: {value}");
                    dry += i32::from(out < 1.0);
                }
            }
            assert!(wet > 100 && dry > 20, "{wet} {dry}");
        }
    }
    let gpu = lavapipe();
    check::<D2>(&gpu);
    check::<D3>(&gpu);
}

#[test]
fn dry_solids_stay_dry_and_do_not_pull() {
    fn check<D: Dim>(gpu: &GpuContext) {
        for step in [0.5, 0.7] {
            let (mut tank, matter, marks) = pool::<D>(step);
            let without = run(gpu, &tank, &matter, None);
            // A plate over a part of the water, 1.2 above it.
            tank.solids = vec![Solid {
                half: [4.0 * SPACING, 0.6 * SPACING, 4.0 * SPACING],
                ..Solid::ball(
                    (Vec3::new(4.0, 10.0, 6.0) * axes::<D>() * SPACING).to_array(),
                    0.2 * SPACING,
                )
            }];
            let with = run(gpu, &tank, &matter, None);
            let mut pulled: f32 = 0.0;
            for (place, up) in &marks {
                let [before, after] = [&without, &with]
                    .map(|found| found.crossing(*place, *up).expect("there is water"));
                pulled = pulled.max((before - after).abs());
            }
            assert!(pulled < 0.04, "{pulled}");
            for node in with.all().filter(|node| with.place(*node).y > 9.0) {
                assert!(with.nodes.get(node) > 0.0, "water at {}", with.place(node));
            }
        }
    }
    let gpu = lavapipe();
    check::<D2>(&gpu);
    check::<D3>(&gpu);
}

#[test]
fn the_water_line_at_a_wall_is_nearly_as_calm_as_the_water() {
    let gpu = lavapipe();
    let (tank, matter, _) = pool::<D3>(0.5);
    let found = run(&gpu, &tank, &matter, None);
    // The mean height along a line, and how much it goes up and down.
    let line = |z: f32| {
        let heights = (0..100).map(|i| {
            let place = Vec3::new(2.0 + 0.12 * i as f32, 8.0, z);
            found.crossing(place, Vec3::Y).expect("there is water")
        });
        let heights: Vec<f32> = heights.collect();
        let mean = heights.iter().sum::<f32>() / 100.0;
        let squares: f32 = heights.iter().map(|h| (h - mean) * (h - mean)).sum();
        (mean, (squares / 100.0).sqrt())
    };
    let [wall, open] = [0.05, 6.0].map(line);
    assert!((wall.0 - open.0).abs() < 0.12, "{wall:?} {open:?}");
    assert!(wall.1 < 2.5 * open.1, "{wall:?} {open:?}");
}

#[test]
fn a_full_tank_has_no_holes() {
    fn check<D: Dim>(gpu: &GpuContext) {
        for step in [0.4, 0.5, 0.7, 1.0] {
            let matter = Matter::fill::<D>([20; 3], 0.35, |_| true);
            let mut tank = settings::<D>(step, Vec3::splat(-2.5), Vec3::splat(22.5));
            tank.walls = D::per_axis(|_| [Some(0.0), Some(20.0 * SPACING)]);
            let found = run(gpu, &tank, &matter, None);
            for node in found.all() {
                let place = found.place(node);
                let inside = (0..D::AXES).all(|axis| (0.0..=20.0).contains(&place[axis]));
                let value = found.nodes.get(node);
                assert!(!inside || value < 0.0, "a hole at {place}: {value}");
            }
        }
    }
    let gpu = lavapipe();
    check::<D2>(&gpu);
    check::<D3>(&gpu);
}

#[test]
fn every_run_gives_the_same_bytes_in_any_order() {
    fn check<D: Dim>(gpu: &GpuContext) {
        let (mut settings, matter) = busy::<D>(0.5);
        settings.colours = Some(vec![[0.1, 0.4, 0.9], [0.0; 3], [0.8, 0.3, 0.1]]);
        settings.velocities = true;
        let first = run(gpu, &settings, &matter, None);
        let again = run(gpu, &settings, &matter, None);
        assert_eq!(first.bytes, again.bytes);
        assert_eq!(first.colours, again.colours);
        assert_eq!(first.velocities, again.velocities);

        // The last particle first.
        let mut turned = matter.clone();
        turned.places.reverse();
        turned.velocities.reverse();
        turned.labels.reverse();
        assert_eq!(run(gpu, &settings, &turned, None).bytes, first.bytes);
    }
    let gpu = lavapipe();
    check::<D2>(&gpu);
    check::<D3>(&gpu);
}

#[test]
fn other_kinds_leave_no_trace() {
    fn check<D: Dim>(gpu: &GpuContext) {
        let (mut settings, matter) = busy::<D>(0.6);
        let keep: Vec<usize> = (0..matter.places.len())
            .filter(|i| [0, 2].contains(&(matter.labels[*i] & 0xff)))
            .collect();
        assert!(keep.len() < matter.places.len());
        let only = Matter {
            places: keep.iter().map(|i| matter.places[*i]).collect(),
            velocities: keep.iter().map(|i| matter.velocities[*i]).collect(),
            labels: keep.iter().map(|i| matter.labels[*i]).collect(),
        };
        let found = run(gpu, &settings, &only, None);
        assert_eq!(run(gpu, &settings, &matter, None).bytes, found.bytes);

        // With fewer bits, kind 200 becomes 8 and 9 stays 9.
        settings.kind_bits = 0xf;
        assert_eq!(run(gpu, &settings, &matter, None).bytes, found.bytes);
        settings.kinds |= 1 << 8;
        assert_ne!(run(gpu, &settings, &matter, None).bytes, found.bytes);

        // Without any there is nothing.
        settings.kinds = 0;
        settings.solids.clear();
        settings.walls = D::per_axis(|_| [None; 2]);
        let nothing = run(gpu, &settings, &matter, None);
        assert!(nothing.bytes.iter().all(|d| *d == 3.0 * settings.step));
    }
    let gpu = lavapipe();
    check::<D2>(&gpu);
    check::<D3>(&gpu);
}

#[test]
fn particles_are_drawn_ahead_but_not_through_walls() {
    fn check<D: Dim>(gpu: &GpuContext) {
        let mut matter = Matter::fill::<D>([12, 6, 9], 0.2, |_| true);
        let speed = Vec3::new(3.0, 1.0, -2.0) * axes::<D>();
        matter.velocities.fill(speed);
        let mut room = settings::<D>(0.5, Vec3::splat(-3.0), Vec3::new(18.0, 11.0, 13.0));
        room.ahead = 0.5;
        let found = run(gpu, &room, &matter, None);
        for place in &mut matter.places {
            *place += 0.5 * speed;
        }
        room.ahead = 0.0;
        let right = run(gpu, &room, &matter, None);
        let pairs = found.nodes.values.iter().zip(&right.nodes.values);
        let worst = pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(worst < 0.004, "{worst}");

        // Everything ends at a wall.
        matter.velocities.fill(Vec3::X);
        room.walls[0] = [None, Some(14.0 * SPACING)];
        room.ahead = 10.0;
        room.overlap = 0.0;
        let found = run(gpu, &room, &matter, None);
        for node in found.all().filter(|node| found.place(*node).x > 14.0) {
            assert!(found.nodes.get(node) > 0.0, "{}", found.place(node));
        }
        assert!(found.nodes.values.iter().any(|d| *d < 0.0));
    }
    let gpu = lavapipe();
    check::<D2>(&gpu);
    check::<D3>(&gpu);
}

/// What `unpack2x16float` gives.
fn unpack_halves(pair: u32) -> [f32; 2] {
    [pair & 0xffff, pair >> 16].map(|half| {
        let sign = if half >> 15 == 1 { -1.0 } else { 1.0 };
        let (exponent, rest) = ((half >> 10 & 31) as i32, (half & 1023) as f32);
        sign * match exponent {
            0 => rest * libm::exp2f(-24.0),
            _ => (1024.0 + rest) * libm::exp2f((exponent - 25) as f32),
        }
    })
}

#[test]
fn colours_and_velocities_come_from_the_matter_nearby() {
    fn check<D: Dim>(gpu: &GpuContext) {
        let mut matter = Matter::fill::<D>([16, 8, 12], 0.2, |_| true);
        let spin =
            |place: Vec3| Vec3::new(4.0 - place.y, place.x - 8.0, 0.5 * place.x) * axes::<D>();
        for i in 0..matter.places.len() {
            let place = matter.places[i];
            matter.velocities[i] = spin(place);
            // Kind 0 on the left and 1 on the right, where some have a colour of their own.
            let own = u32::from(place.x > 12.0);
            matter.labels[i] = own << 8 | u32::from(place.x > 5.0);
        }
        let kinds = [[0.04, 0.25, 1.0], [1.0, 0.49, 0.0]];
        let own = pack_colour([0.0, 0.64, 0.16]);
        for step in [0.5, 0.7] {
            let mut tank = pool::<D>(step).0;
            tank.colours = Some(kinds.to_vec());
            tank.velocities = true;
            let found = run(gpu, &tank, &matter, Some(&[0, own]));

            let mut corners = 0;
            let mut wrong: f32 = 0.0;
            for at in found.corners() {
                corners += 1;
                let place = found.place(at);
                // Nothing says what it is like in between.
                let right = match place.x {
                    ..2.4 => Some(pack_colour(kinds[0])),
                    7.6..9.4 => Some(pack_colour(kinds[1])),
                    14.6.. => Some(own),
                    _ => None,
                };
                if let Some(right) = right {
                    assert_eq!(found.colours[found.index(at)], right, "{place}");
                }
                let [xy, z] = found.velocities[found.index(at)].map(unpack_halves);
                let velocity = Vec3::new(xy[0], xy[1], z[0]) / SPACING;
                assert_eq!(z[1], 0.0);
                // At a wall it is that of the closest matter.
                let size = Vec3::new(16.0, 8.0, 12.0) * axes::<D>();
                let close = place.clamp(Vec3::ZERO, size);
                wrong = wrong.max(velocity.distance(spin(close)));
            }
            assert!(corners > 100);
            // The speed changes by 1 with every spacing.
            assert!(wrong < 1.4, "{wrong}");
        }
    }
    let gpu = lavapipe();
    check::<D2>(&gpu);
    check::<D3>(&gpu);
}

/// Light that goes through matter needs its colours everywhere in it.
#[test]
fn nodes_inside_have_colours_if_asked_for() {
    fn check<D: Dim>(gpu: &GpuContext) {
        let mut matter = Matter::fill::<D>([16, 8, 12], 0.2, |_| true);
        for (label, place) in matter.labels.iter_mut().zip(&matter.places) {
            *label = u32::from(place.x > 8.0);
        }
        let kinds = [[0.04, 0.25, 1.0], [1.0, 0.49, 0.0]];
        let mut tank = pool::<D>(0.5).0;
        tank.colours = Some(kinds.to_vec());
        let shell = run(gpu, &tank, &matter, None);
        tank.inside = true;
        let whole = run(gpu, &tank, &matter, None);
        assert_eq!(shell.bytes, whole.bytes);
        for at in shell.corners() {
            let index = shell.index(at);
            assert_eq!(shell.colours[index], whole.colours[index]);
        }
        let mut deep = 0;
        for at in whole.all() {
            let index = whole.index(at);
            let x = whole.place(at).x;
            // Nothing says what it is like in between.
            if whole.bytes[index] < 0.0 && (x - 8.0).abs() > 2.6 {
                let right = pack_colour(kinds[usize::from(x > 8.0)]);
                assert_eq!(whole.colours[index], right, "{}", whole.place(at));
                deep += u32::from(whole.bytes[index] < -SPACING);
            }
        }
        assert!(deep > 100, "{deep}");
    }
    let gpu = lavapipe();
    check::<D2>(&gpu);
    check::<D3>(&gpu);
}

#[test]
fn no_place_on_the_surface_is_without_a_colour() {
    fn check<D: Dim>(gpu: &GpuContext) {
        for step in [0.4, 0.7, 1.1] {
            let (mut settings, matter) = busy::<D>(step);
            settings.colours = Some(vec![[1.0; 3]; 3]);
            let found = run(gpu, &settings, &matter, None);
            let corners = found.corners();
            assert!(corners.len() > 100);
            for at in corners {
                assert_eq!(
                    found.colours[found.index(at)],
                    u32::MAX,
                    "{}",
                    found.place(at)
                );
            }
        }
    }
    let gpu = lavapipe();
    check::<D2>(&gpu);
    check::<D3>(&gpu);
}

#[test]
fn wrong_settings_are_refused() {
    let gpu = lavapipe();
    let good = SurfaceSettings::<D2>::new(ferron_core::glam::Vec2::ZERO, 0.5, [16, 24], 1.0);
    let surface = Surface::<D2>::new(&gpu, Room::new([16, 24], 100)).expect("it is small");
    let vectors = gpu.storage_buffer("vectors", 200);
    let labels = gpu.storage_buffer("labels", 100);
    let refused = |settings: &SurfaceSettings<D2>, count| {
        let particles = Particles {
            positions: &vectors,
            velocities: &vectors,
            labels: &labels,
            colours: None,
            count,
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let result = surface.encode(&gpu, &mut encoder, settings, &particles);
        gpu.queue.submit(Some(encoder.finish()));
        result.err()
    };
    use SurfaceError as E;
    assert!(refused(&good, 100).is_none());
    assert!(refused(&good, 0).is_none());
    assert!(matches!(
        refused(&good, 101),
        Some(E::Particles {
            count: 101,
            room: 100
        })
    ));
    let change = |with: &dyn Fn(&mut SurfaceSettings<D2>)| {
        let mut settings = good.clone();
        with(&mut settings);
        refused(&settings, 100)
    };
    for spacing in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            change(&|s| s.spacing = spacing),
            Some(E::Spacing(_))
        ));
    }
    for calm in [0.0, -1.0, 2.1, f32::NAN] {
        assert!(matches!(change(&|s| s.calm = calm), Some(E::Calm(_))));
    }
    for step in [0.0, 0.3, f32::NAN, f32::INFINITY] {
        assert!(matches!(change(&|s| s.step = step), Some(E::Step { .. })));
    }
    assert!(matches!(
        change(&|s| s.nodes = [16, 25]),
        Some(E::Nodes {
            axis: 1,
            nodes: 25,
            room: 24
        })
    ));
    assert!(matches!(
        change(&|s| s.nodes = [0, 24]),
        Some(E::Nodes {
            axis: 0,
            nodes: 0,
            room: 16
        })
    ));
    let solids = vec![Solid::ball([0.0; 3], 1.0); MAX_SOLIDS + 1];
    assert!(matches!(
        change(&|s| s.solids.clone_from(&solids)),
        Some(E::Solids(257))
    ));
    assert!(change(&|s| s.solids = solids[1..].to_vec()).is_none());
    assert!(matches!(
        change(&|s| s.colours = Some(vec![[0.0; 3]; 33])),
        Some(E::Colours(33))
    ));
    assert!(matches!(
        change(&|s| s.colours = Some(vec![])),
        Some(E::Unprepared("colours"))
    ));
    assert!(matches!(
        change(&|s| s.velocities = true),
        Some(E::Unprepared("velocities"))
    ));

    assert!(matches!(
        Surface::<D2>::new(&gpu, Room::new([16, 24], 0)),
        Err(E::Room(0))
    ));
    assert!(matches!(
        Surface::<D2>::new(&gpu, Room::new([16, 0], 10)),
        Err(E::Nodes {
            axis: 1,
            nodes: 0,
            ..
        })
    ));
}
