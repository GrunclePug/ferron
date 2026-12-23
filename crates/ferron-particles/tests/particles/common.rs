//! Running particles and comparing the results.

use ferron_gpu::{GpuContext, read_buffer};
use ferron_particles::{Dim, GridSettings, Particles, Rules, Start};

pub fn lavapipe() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// Position and velocity of each particle, by its number at the start.
pub type State<D> = Vec<(<D as Dim>::PerAxis<f64>, <D as Dim>::PerAxis<f64>)>;

/// Record and submit `steps` steps.
pub fn advance<R: Rules>(gpu: &GpuContext, particles: &mut Particles<R>, steps: u32) {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    particles.encode(gpu, &mut encoder, steps);
    gpu.queue.submit(Some(encoder.finish()));
}

/// Run steps on the GPU, `at_once` in each submission.
pub fn run<R: Rules>(
    gpu: &GpuContext,
    rules: &R,
    start: &Start<R::Dim>,
    steps: u32,
    at_once: u32,
) -> State<R::Dim> {
    let mut particles = Particles::new(gpu, rules.clone(), start).expect("valid rules");
    for _ in 0..steps / at_once {
        advance(gpu, &mut particles, at_once);
    }
    read(gpu, &particles, start)
}

pub fn read<R: Rules>(
    gpu: &GpuContext,
    particles: &Particles<R>,
    start: &Start<R::Dim>,
) -> State<R::Dim> {
    type Vector<R> = <<R as Rules>::Dim as Dim>::Vec;
    let count = particles.count() as usize;
    let positions: Vec<Vector<R>> =
        read_buffer(gpu, particles.positions(), count).expect("positions");
    let velocities: Vec<Vector<R>> =
        read_buffer(gpu, particles.velocities(), count).expect("velocities");
    let labels: Vec<u32> = read_buffer(gpu, particles.labels(), count).expect("labels");
    let mut state = vec![None; count];
    for ((p, v), label) in positions.iter().zip(&velocities).zip(&labels) {
        let number = (label >> 8) as usize;
        assert_eq!(label & 0xff, start.species[number], "a species changed");
        assert_eq!(
            state[number].replace((wide::<R::Dim>(p), wide::<R::Dim>(v))),
            None,
            "seen twice"
        );
    }
    state
        .into_iter()
        .map(|s| s.expect("each seen once"))
        .collect()
}

fn wide<D: Dim>(v: &D::Vec) -> D::PerAxis<f64> {
    D::per_axis(|axis| f64::from(v[axis]))
}

/// The start as a state.
pub fn state<D: Dim>(start: &Start<D>) -> State<D> {
    start
        .positions
        .iter()
        .zip(&start.velocities)
        .map(|(p, v)| (wide::<D>(p), wide::<D>(v)))
        .collect()
}

pub fn length<D: Dim>(v: &D::PerAxis<f64>) -> f64 {
    (0..D::AXES)
        .map(|axis| v[axis] * v[axis])
        .sum::<f64>()
        .sqrt()
}

/// The way from `a` to the nearest copy of `b`.
pub fn offset<D: Dim>(
    grid: &GridSettings<D>,
    a: &D::PerAxis<f64>,
    b: &D::PerAxis<f64>,
) -> D::PerAxis<f64> {
    D::per_axis(|axis| {
        let size = f64::from(grid.size[axis]);
        let d = b[axis] - a[axis];
        if grid.wrap[axis] {
            d - (d / size).round() * size
        } else {
            d
        }
    })
}

/// Move by `way` for each unit of speed, with walls or wrap-around.
pub fn drift<D: Dim>(
    grid: &GridSettings<D>,
    (p, v): &mut (D::PerAxis<f64>, D::PerAxis<f64>),
    way: f64,
) {
    for axis in 0..D::AXES {
        let lower = f64::from(grid.lower[axis]);
        let size = f64::from(grid.size[axis]);
        p[axis] += v[axis] * way;
        if grid.wrap[axis] {
            p[axis] = lower + (p[axis] - lower).rem_euclid(size);
        } else if p[axis] < lower {
            p[axis] = 2.0 * lower - p[axis];
            v[axis] = -v[axis];
        } else if p[axis] > lower + size {
            p[axis] = 2.0 * (lower + size) - p[axis];
            v[axis] = -v[axis];
        }
    }
}

/// How far each particle is from its place in another state.
pub fn differences<D: Dim>(grid: &GridSettings<D>, a: &State<D>, b: &State<D>) -> Vec<f64> {
    a.iter()
        .zip(b)
        .map(|((p, _), (q, _))| length::<D>(&offset(grid, p, q)))
        .collect()
}

pub fn largest(values: &[f64]) -> f64 {
    values.iter().copied().fold(0.0, f64::max)
}

/// How much the particles agree on a direction: 1 if they all move the same way, 0 if they cancel
/// out.
pub fn order<D: Dim>(state: &State<D>) -> f64 {
    let mut sum = D::per_axis(|_| 0.0);
    for (_, v) in state {
        let speed = length::<D>(v);
        for axis in 0..D::AXES {
            sum[axis] += v[axis] / speed;
        }
    }
    length::<D>(&sum) / state.len() as f64
}
