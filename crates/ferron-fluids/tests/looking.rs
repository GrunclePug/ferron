//! Dust and sums, which tell what a flow does.

use ferron_core::Dim;
use ferron_fluids::dust::{Dust, DustSettings, Grain};
use ferron_fluids::totals::Totals;
use ferron_fluids::{D2, D3};
use ferron_gpu::{GpuContext, read_buffer};

/// `DIM + 1` values for each cell of a grid.
fn flow<D: Dim>(
    gpu: &GpuContext,
    cells: D::PerAxis<u32>,
    cell_size: f32,
    velocity: impl Fn(D::Vec) -> D::Vec,
) -> wgpu::Buffer {
    let count: u32 = (0..D::AXES).map(|axis| cells[axis]).product();
    let values: Vec<f32> = (0..count)
        .flat_map(|cell| {
            let velocity = velocity(place::<D>(cell, cells, cell_size));
            (0..=D::AXES).map(move |axis| if axis < D::AXES { velocity[axis] } else { 0.0 })
        })
        .collect();
    let buffer = gpu.storage_buffer("flow", values.len() as u32);
    gpu.queue
        .write_buffer(&buffer, 0, bytemuck::cast_slice(&values));
    buffer
}

fn place<D: Dim>(mut cell: u32, cells: D::PerAxis<u32>, cell_size: f32) -> D::Vec {
    D::vec(|axis| {
        let at = cell % cells[axis];
        cell /= cells[axis];
        (at as f32 + 0.5) * cell_size
    })
}

/// Dust that turns around the middle of a box for a while.
fn turning<D: Dim>(gpu: &GpuContext, steps: u32) -> Vec<Grain> {
    let cells = D::per_axis(|_| 24);
    let flow = flow::<D>(gpu, cells, 0.25, |at| {
        D::vec(|axis| [3.0 - at[1], at[0] - 3.0, 0.0][axis])
    });
    let mut dust = Dust::<D>::new(
        gpu,
        cells,
        0.25,
        &flow,
        DustSettings {
            count: 500,
            line: [3.5, 5.0].map(|x| D::vec(|axis| if axis == 0 { x } else { 3.0 })),
            places: 10,
            life: 6.0,
        },
    );
    for _ in 0..steps {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        dust.encode(gpu, &mut encoder, 6.0 / steps as f32);
        gpu.queue.submit(Some(encoder.finish()));
    }
    read_buffer(gpu, dust.grains(), 500).expect("read the dust")
}

fn dust_goes_around<D: Dim>() {
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    let worst = |grains: &[Grain]| {
        grains
            .iter()
            .enumerate()
            .filter(|(_, grain)| grain.age > 0.0)
            .map(|(i, grain)| {
                // Its place on the line, turned by its age.
                let radius = 0.5 + ((i % 10) as f32 + 0.5) * 0.15;
                let (sin, cos) = libm::sincosf(grain.age);
                let off = [
                    grain.place[0] - 3.0 - radius * cos,
                    grain.place[1] - 3.0 - radius * sin,
                ];
                libm::hypotf(off[0], off[1])
            })
            .fold(0.0_f32, f32::max)
    };
    let [coarse, fine] = [60, 120].map(|steps| turning::<D>(&gpu, steps));
    // All of it is there after the first life.
    assert!(fine.iter().filter(|grain| grain.age > 0.0).count() >= 490);
    let (a, b) = (worst(&coarse), worst(&fine));
    println!("{} axes: off by {a:e} and {b:e}", D::AXES);
    assert!(b < 6e-3 && a / b > 3.5, "{a:e} and {b:e}");
    // The same again.
    assert_eq!(fine, turning::<D>(&gpu, 120));
}

#[test]
fn dust_goes_where_the_air_goes() {
    dust_goes_around::<D2>();
    dust_goes_around::<D3>();
}

fn sums_are_right<D: Dim>(cells: D::PerAxis<u32>) {
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    let count: u32 = (0..D::AXES).map(|axis| cells[axis]).product();
    let velocity = |at: D::Vec| D::vec(|axis| 0.3 * axis as f32 + libm::sinf(at[0] + 2.0 * at[1]));
    let stuff = |at: D::Vec| [at[0], 0.5 * at[1] - 0.2, 2.0, at[0] * at[1]];
    let flow = flow::<D>(&gpu, cells, 0.1, velocity);
    let amounts: Vec<[f32; 4]> = (0..count)
        .map(|cell| stuff(place::<D>(cell, cells, 0.1)))
        .collect();
    let buffer = gpu.storage_buffer("stuff", 4 * count);
    gpu.queue
        .write_buffer(&buffer, 0, bytemuck::cast_slice(&amounts));
    let totals = Totals::<D>::new(&gpu, cells, 0.1, &flow, Some(&buffer));
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    totals.encode(&mut encoder);
    gpu.queue.submit(Some(encoder.finish()));
    let total = totals.read(&gpu).expect("read the sums");

    let mean = |value: &dyn Fn(D::Vec) -> f32| -> f64 {
        let sum: f64 = (0..count)
            .map(|cell| f64::from(value(place::<D>(cell, cells, 0.1))))
            .sum();
        sum / f64::from(count)
    };
    let square = |at| {
        let v = velocity(at);
        (0..D::AXES).map(|axis| v[axis] * v[axis]).sum::<f32>()
    };
    let near = |got: f64, wanted: f64| {
        assert!(
            (got - wanted).abs() < 1e-6 * wanted.abs().max(1.0),
            "{got} but should be {wanted}"
        );
    };
    for (i, found) in total.stuff.iter().enumerate() {
        near(*found, mean(&|at| stuff(at)[i]));
    }
    for axis in 0..D::AXES {
        let along = |at| velocity(at)[axis] * velocity(at)[axis];
        near(total.energy[axis], 0.5 * mean(&along));
        near(total.velocity[axis], mean(&|at| velocity(at)[axis]));
        near(
            total.heat_flow[axis],
            mean(&|at| velocity(at)[axis] * stuff(at)[1]),
        );
        near(
            total.smoke_place[axis],
            mean(&|at| at[axis] * stuff(at)[0]) / mean(&|at| stuff(at)[0]),
        );
    }
    let most = |value: &dyn Fn(D::Vec) -> f32| {
        (0..count)
            .map(|cell| value(place::<D>(cell, cells, 0.1)))
            .fold(f32::MIN, f32::max)
    };
    near(total.hottest, f64::from(most(&|at| stuff(at)[1])));
    near(total.fastest, libm::sqrt(f64::from(most(&square))));
}

#[test]
fn sums_are_those_of_all_cells() {
    sums_are_right::<D2>([90, 71]);
    sums_are_right::<D3>([22, 31, 17]);
}
