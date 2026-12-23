//! The grid against brute force over all pairs.

use ferron_core::Rng;
use ferron_gpu::{GpuContext, prelude, read_buffer};
use ferron_grid::{D2, D3, Dim, Grid, GridSettings, WGSL};

/// Positions and lengths are multiples of 1/64, so `f32` holds every distance exactly and the
/// GPU has to agree with whole numbers about every single pair.
const UNIT: f32 = 1.0 / 64.0;

fn lavapipe() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// A box in units of 1/64.
#[derive(Clone, Copy, Debug)]
struct Units<D: Dim> {
    lower: i32,
    size: D::PerAxis<i32>,
    wrap: D::PerAxis<bool>,
    radius: i32,
}

impl<D: Dim> Units<D> {
    fn settings(&self) -> GridSettings<D> {
        GridSettings {
            lower: D::vec(|_| self.lower as f32 * UNIT),
            size: D::vec(|axis| self.size[axis] as f32 * UNIT),
            wrap: self.wrap,
            radius: self.radius as f32 * UNIT,
        }
    }

    /// The number of neighbours of each particle and a number made from which they are, as in
    /// `neighbours.wgsl`.
    fn brute_force(&self, particles: &[D::PerAxis<i32>]) -> Vec<[u32; 2]> {
        let mut found = vec![[0_u32; 2]; particles.len()];
        for (i, a) in particles.iter().enumerate() {
            for (j, b) in particles.iter().enumerate() {
                let mut squared = 0;
                for axis in 0..D::AXES {
                    let mut d = i64::from(a[axis].abs_diff(b[axis]));
                    if self.wrap[axis] {
                        let size = i64::from(self.size[axis]);
                        d %= size;
                        d = d.min(size - d);
                    }
                    squared += d * d;
                }
                if i != j && squared < i64::from(self.radius).pow(2) {
                    found[i][0] += 1;
                    found[i][1] =
                        found[i][1].wrapping_add((j as u32 + 1).wrapping_mul(2_654_435_761));
                }
            }
        }
        found
    }
}

/// Sort particles and search their neighbours. Returns the starts, the order and the neighbours.
fn search<D: Dim>(
    gpu: &GpuContext,
    grid: &Grid<D>,
    radius: f32,
    positions: &[D::Vec],
) -> (Vec<u32>, Vec<u32>, Vec<[u32; 2]>) {
    let count = positions.len() as u32;
    let buffer = gpu.storage_buffer("positions", count * D::AXES as u32);
    gpu.queue
        .write_buffer(&buffer, 0, bytemuck::cast_slice(positions));
    let sorted = gpu.storage_buffer("sorted", count * D::AXES as u32);
    let found = gpu.storage_buffer("found", count * 2);
    let source = [
        &prelude::<D>(),
        &format!("const RADIUS: f32 = {radius:?};\n"),
        WGSL,
        include_str!("neighbours.wgsl"),
    ]
    .concat();
    let rearrange = gpu.compute_pipeline(&source, "rearrange");
    let search = gpu.compute_pipeline(&source, "search");
    let rearrange_group =
        gpu.bind_group(&rearrange, &[(1, &buffer), (3, grid.order()), (4, &sorted)]);
    let search_group = gpu.bind_group(
        &search,
        &[
            (0, grid.params()),
            (2, grid.starts()),
            (3, grid.order()),
            (4, &sorted),
            (5, &found),
        ],
    );

    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    grid.encode(gpu, &mut encoder, &buffer);
    let mut pass = encoder.begin_compute_pass(&Default::default());
    for (pipeline, group) in [(&rearrange, &rearrange_group), (&search, &search_group)] {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(count.div_ceil(256), 1, 1);
    }
    drop(pass);
    gpu.queue.submit(Some(encoder.finish()));

    let starts = (grid.starts().size() / 4) as usize;
    (
        read_buffer(gpu, grid.starts(), starts).expect("read the starts"),
        read_buffer(gpu, grid.order(), positions.len()).expect("read the order"),
        read_buffer(gpu, &found, positions.len()).expect("read the neighbours"),
    )
}

/// The cell of each particle, after checking that every particle has one and that they are in
/// order within it.
fn cells(starts: &[u32], order: &[u32]) -> Vec<u32> {
    assert_eq!(starts[0], 0);
    assert_eq!(starts.last(), Some(&(order.len() as u32)));
    let mut cells = vec![u32::MAX; order.len()];
    for (cell, range) in starts.windows(2).enumerate() {
        let inside = &order[range[0] as usize..range[1] as usize];
        assert!(inside.is_sorted_by(|a, b| a < b), "cell {cell}: {inside:?}");
        for particle in inside {
            cells[*particle as usize] = cell as u32;
        }
    }
    assert!(!cells.contains(&u32::MAX), "a particle is missing");
    cells
}

fn check<D: Dim>(gpu: &GpuContext, grid: &mut Grid<D>, units: Units<D>, rng: &mut Rng) {
    let mut place = |low: f32, high: f32| {
        D::per_axis(|axis| {
            let size = units.size[axis] as f32;
            units.lower + ((low + (high - low) * rng.next_f32()) * size) as i32
        })
    };
    let spreads: [(&str, usize, f32, f32); 5] = [
        ("one particle", 1, 0.0, 1.0),
        ("even", 900, 0.0, 1.0),
        ("crowded", 700, 0.45, 0.6),
        ("in one place", 300, 0.5, 0.5),
        ("outside the box", 600, -0.6, 1.6),
    ];
    for (name, count, low, high) in spreads {
        let particles: Vec<_> = (0..count).map(|_| place(low, high)).collect();
        let positions: Vec<D::Vec> = particles
            .iter()
            .map(|p| D::vec(|axis| p[axis] as f32 * UNIT))
            .collect();
        let settings = units.settings();
        grid.resize(gpu, &settings, count as u32)
            .expect("valid settings");
        let (starts, order, found) = search(gpu, grid, settings.radius, &positions);
        cells(&starts, &order);
        assert!(
            found == units.brute_force(&particles),
            "{name}, {units:?}: wrong neighbours"
        );
    }
}

fn boxes<D: Dim>() {
    let gpu = lavapipe();
    let mut rng = Rng::new(11, 0);
    let mut grid = Grid::<D>::new(
        &gpu,
        &GridSettings {
            lower: D::vec(|_| 0.0),
            size: D::vec(|_| 1.0),
            wrap: D::per_axis(|_| false),
            radius: 1.0,
        },
        1,
    )
    .expect("a grid");
    for (size, radius) in [
        // From the smallest box that can wrap around to many cells.
        ([192, 192, 192], 64),
        ([193, 255, 320], 64),
        ([640, 200, 448], 64),
        ([1000, 700, 900], 61),
    ] {
        // Walls, wrapping, and both at once.
        for wrap in [
            [false; 3],
            [true; 3],
            [true, false, true],
            [false, true, false],
        ] {
            let units = Units::<D> {
                lower: -100,
                size: D::per_axis(|axis| size[axis]),
                wrap: D::per_axis(|axis| wrap[axis]),
                radius,
            };
            check(&gpu, &mut grid, units, &mut rng);
        }
    }
    // Between walls the box can be smaller than the radius.
    let units = Units::<D> {
        lower: 5,
        size: D::per_axis(|axis| [30, 100, 300][axis]),
        wrap: D::per_axis(|_| false),
        radius: 64,
    };
    check(&gpu, &mut grid, units, &mut rng);
}

#[test]
fn neighbours_match_brute_force_in_2d() {
    boxes::<D2>();
}

#[test]
fn neighbours_match_brute_force_in_3d() {
    boxes::<D3>();
}

/// Particles right at the edges of cells, where rounding decides which cell they are in. Any two
/// closer than the radius have to end up in the same cell or next to each other.
#[test]
fn rounding_never_hides_a_neighbour() {
    let gpu = lavapipe();
    let mut rng = Rng::new(21, 0);
    let near = |x: f64| {
        let x = x as f32;
        let (down, up) = (x.next_down(), x.next_up());
        [down.next_down(), down, x, up, up.next_up()]
    };
    for (whole, lower, wrap) in [
        (10, 0.0, false),
        (10, 0.0, true),
        (1000, 0.0, false),
        (1000, 0.0, true),
        (5000, 0.0, false),
        (5000, 0.0, true),
        (1000, -0.4, false),
        (1000, -0.4, true),
    ] {
        // The box is a whole number of radii long and no more, so the cells would be exactly as
        // wide as the radius if there were no margin for rounding.
        let radius = 0.01 + rng.next_f32();
        let exact = f64::from(whole) * f64::from(radius);
        let mut size = exact as f32;
        if f64::from(size) < exact {
            size = size.next_up();
        }
        let lower = lower * size;
        let settings = GridSettings::<D2> {
            lower: [lower, 0.0].into(),
            // A single row of cells.
            size: [size, radius].into(),
            wrap: [wrap, false],
            radius,
        };
        let mut grid = Grid::new(&gpu, &settings, 1).expect("a grid");
        let row = (grid.starts().size() / 4) as u32 - 1;

        let (start, end) = (f64::from(lower), f64::from(lower) + f64::from(size));
        let mut positions: Vec<f32> = (0..=row)
            .map(|i| start + f64::from(size) * f64::from(i) / f64::from(row))
            .flat_map(|edge| [edge, edge - f64::from(radius), edge + f64::from(radius)])
            .flat_map(near)
            .filter(|x| (start..=end).contains(&f64::from(*x)))
            .collect();
        positions.sort_by(f32::total_cmp);
        let vecs: Vec<_> = positions.iter().map(|x| [*x, 0.0].into()).collect();
        grid.resize(&gpu, &settings, vecs.len() as u32)
            .expect("valid settings");
        let (starts, order, _) = search(&gpu, &grid, radius, &vecs);
        let cells = cells(&starts, &order);

        // Once around, or twice to compare the end of the box with the start.
        let count = positions.len();
        let rounds = if wrap { 2 } else { 1 };
        let mut pairs = 0;
        for i in 0..count {
            for j in i + 1..rounds * count {
                let ahead = f64::from(positions[j % count]) + (j / count) as f64 * f64::from(size);
                if ahead - f64::from(positions[i]) >= f64::from(radius) {
                    break;
                }
                let apart = cells[i].abs_diff(cells[j % count]);
                let apart = if wrap { apart.min(row - apart) } else { apart };
                assert!(
                    apart <= 1,
                    "{whole} radii of {radius}: {} and {ahead} are {apart} cells apart",
                    positions[i]
                );
                pairs += 1;
            }
        }
        assert!(pairs > 10 * row, "only {pairs} pairs");
    }
}

#[test]
fn broken_positions_stay_in_the_grid() {
    let gpu = lavapipe();
    let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, -1e20];
    let positions: Vec<_> = bad
        .iter()
        .flat_map(|x| bad.map(|y| [*x, y].into()))
        .collect();
    for wrap in [false, true] {
        let settings = GridSettings::<D2> {
            lower: [0.0; 2].into(),
            size: [10.0; 2].into(),
            wrap: [wrap; 2],
            radius: 1.0,
        };
        let grid = Grid::new(&gpu, &settings, positions.len() as u32).expect("a grid");
        let (starts, order, _) = search(&gpu, &grid, 1.0, &positions);
        cells(&starts, &order);
    }
}
