//! Gas on the graphics card against the slow way in `f64`.

use ferron_blackhole::cells::{Cell, CellGas, CellGrid, Plasma};
use ferron_blackhole::gas::{Blob, FieldLines, HotFlow, Jet, Radio, RadioGas, Shape};
use ferron_blackhole::gas_tracer::{CellSource, Eye, GasKind, GasTracer, GasView, Kind, Source};
use ferron_blackhole::rays::{Kerr, Place};
use ferron_blackhole::reference::{Afar, Gas};
use ferron_gpu::{GpuContext, read_buffer, wgpu};

const PIXELS: u32 = 48;

/// Sgr A* at 230 GHz.
const RADIO: Radio = Radio {
    suns: 4.3e6,
    frequency: 2.3e11,
    faraday: true,
};

fn flow() -> HotFlow {
    HotFlow {
        density: 2e7,
        heat: 90.0,
        height: 0.6,
        magnetism: 0.1,
        infall: 0.3,
        lines: FieldLines {
            radial: 0.6,
            vertical: 1.0,
            around: 0.4,
        },
    }
}

fn card() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// The picture from the graphics card.
fn draw(gpu: &GpuContext, kind: Kind, view: &GasView) -> Vec<[f32; 4]> {
    let mut tracer = GasTracer::new(gpu, PIXELS, PIXELS, kind).expect("the size is fine");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    tracer
        .encode(gpu, &mut encoder, view, [None, None])
        .expect("the gas is of that kind");
    gpu.queue.submit(Some(encoder.finish()));
    read_buffer(gpu, tracer.light(), (PIXELS * PIXELS) as usize).expect("the device works")
}

/// How far two pictures are apart, for each of the four parts, against all light: the mean over the
/// pixels, and the worst one against the brightest.
fn compare(name: &str, fast: &[[f32; 4]], slow: &[[f64; 4]]) -> ([f64; 4], f64) {
    let all: f64 = slow.iter().map(|light| light[0]).sum();
    let most = slow.iter().fold(0.0, |most: f64, light| most.max(light[0]));
    let mut mean = [0.0; 4];
    let mut worst: f64 = 0.0;
    for (fast, slow) in fast.iter().zip(slow) {
        for part in 0..4 {
            let apart = (f64::from(fast[part]) - slow[part]).abs();
            mean[part] += apart / all;
            worst = worst.max(apart / most);
        }
    }
    println!(
        "{name}: {:.1e}, {:.1e}, {:.1e} and {:.1e} on average, {worst:.1e} at worst",
        mean[0], mean[1], mean[2], mean[3]
    );
    (mean, worst)
}

/// One picture by formula from both, with polarisation that turns.
fn check(name: &str, spin: f64, theta: f64, shape: Shape, blobs: &[Blob]) {
    let gpu = card();
    let kerr = Kerr { spin };
    let time = 140.0;
    let kind = Kind {
        gas: match shape {
            Shape::Jet(_) => GasKind::Jet,
            _ => GasKind::HotFlow,
        },
        polarised: true,
        faraday: true,
        blobs: !blobs.is_empty(),
        frozen: false,
        fine: false,
    };
    let view = GasView {
        kerr,
        eye: Eye::Afar {
            theta,
            phi: 0.3,
            width: 24.0,
            time,
            roll: 0.0,
        },
        gas: Source::Formula(shape),
        blobs,
        radio: RADIO,
        reach: 50.0,
        fineness: 1.0,
    };
    let fast = draw(&gpu, kind, &view);
    let gas = RadioGas {
        shape,
        blobs: blobs.to_vec(),
        radio: RADIO,
        reach: 50.0,
        frozen: None,
    };
    let camera = Afar {
        theta,
        phi: 0.3,
        width: 24.0,
        time,
        pixels: PIXELS as usize,
    };
    let slow = camera.picture(kerr, &gas, 3.0);
    let (mean, worst) = compare(name, &fast, &slow);
    assert!(mean.iter().all(|part| *part < 2e-3) && worst < 0.015);
}

#[test]
fn a_hot_flow_agrees() {
    check("hot flow", 0.9, 1.0, Shape::HotFlow(flow()), &[]);
}

#[test]
fn a_hot_flow_from_the_side_agrees() {
    check("from the side", 0.5, 1.5, Shape::HotFlow(flow()), &[]);
}

#[test]
fn a_hot_flow_that_spins_the_other_way_agrees() {
    check("from below", -0.7, 2.7, Shape::HotFlow(flow()), &[]);
}

#[test]
fn a_jet_agrees() {
    let jet = Jet {
        density: 3e3,
        heat: 30.0,
        field: 8.0,
        opening: 2.0,
        thickness: 0.3,
        speed: 3.0,
        still: 5.0,
    };
    check("jet", 0.9, 0.6, Shape::Jet(jet), &[]);
}

/// Light also has to see the blob where it was when the light left.
#[test]
fn a_blob_agrees() {
    let blob = Blob {
        radius: 8.0,
        phase: 1.0,
        size: 1.2,
        density: 3e7,
        heat: 100.0,
        shear: 0.5,
    };
    check("blob", 0.5, 0.7, Shape::HotFlow(flow()), &[blob]);
}

/// Cells that hold the hot flow give its picture, and more of them give it better. The graphics
/// card reads them as the processor does.
#[test]
fn cells_agree_with_the_formula() {
    let gpu = card();
    let kerr = Kerr { spin: 0.7 };
    let shape = Shape::HotFlow(flow());
    let camera = Afar {
        theta: 1.1,
        phi: 0.0,
        width: 24.0,
        time: 0.0,
        pixels: PIXELS as usize,
    };
    let formula = RadioGas {
        shape,
        blobs: vec![],
        radio: RADIO,
        reach: 40.0,
        frozen: None,
    };
    let exact = camera.picture(kerr, &formula, 2.0);
    let mut errors = Vec::new();
    for counts in [[32, 24, 8], [64, 48, 8]] {
        let grid = CellGrid {
            inner: 0.95 * kerr.horizon(),
            outer: 40.0,
            counts,
            squeeze: 0.3,
        };
        let plasma = Plasma {
            density: 1.672_621_923_69e-24 * 1e6,
            ratios: [1.0, 1.0],
            most_magnetic: 1e9,
        };
        let gauss = plasma.electrons(1.0, 1.0, 0.0).2;
        let warm = plasma.electrons(1.0, 1.0, 1e-9).1;
        let mut cells = vec![Cell::default(); 2 * grid.len()];
        for k in 0..counts[2] {
            for j in 0..counts[1] {
                for i in 0..counts[0] {
                    let (radius, theta, phi) = grid.middle([i, j, k]);
                    let place = Place::new(0.0, radius, theta, phi);
                    let matter = shape.matter(kerr, &place);
                    let density = matter.density / 1e6;
                    let cell = Cell::new(
                        kerr,
                        &place,
                        [density, density * matter.heat / warm],
                        matter.velocity,
                        matter.field / gauss,
                    );
                    for snapshot in 0..2 {
                        cells[grid.index(snapshot, [i, j, k])] = cell;
                    }
                }
            }
        }
        let times = vec![-30.0, 5.0];
        let buffer = gpu.storage_buffer("cells", (cells.len() * 8) as u32);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        gpu.record_write(&mut encoder, &buffer, &cells);
        gpu.queue.submit(Some(encoder.finish()));
        let kind = Kind {
            gas: GasKind::Cells,
            polarised: true,
            faraday: true,
            blobs: false,
            frozen: false,
            fine: false,
        };
        let view = GasView {
            kerr,
            eye: Eye::Afar {
                theta: 1.1,
                phi: 0.0,
                width: 24.0,
                time: 0.0,
                roll: 0.0,
            },
            gas: Source::Cells(CellSource {
                grid,
                plasma,
                buffer: &buffer,
                times: &times,
            }),
            blobs: &[],
            radio: RADIO,
            reach: 40.0,
            fineness: 1.0,
        };
        let fast = draw(&gpu, kind, &view);
        let gas = CellGas {
            grid,
            cells,
            times,
            plasma,
            radio: RADIO,
        };
        assert_eq!(gas.reach(), 40.0);
        let slow = camera.picture(kerr, &gas, 2.0);
        let (mean, _) = compare(&format!("{counts:?} on the card"), &fast, &slow);
        assert!(mean.iter().all(|part| *part < 4e-3));
        errors.push(compare(&format!("{counts:?} against the formula"), &fast, &exact).0[0]);
    }
    assert!(errors[1] < 0.5 * errors[0] && errors[1] < 0.02);
}

/// The same picture twice is the same to the last bit, and a wrong kind of gas is an error.
#[test]
fn pictures_repeat() {
    let gpu = card();
    let kind = Kind {
        gas: GasKind::HotFlow,
        polarised: false,
        faraday: false,
        blobs: false,
        frozen: false,
        fine: false,
    };
    let view = GasView {
        kerr: Kerr { spin: 0.9 },
        eye: Eye::Afar {
            theta: 1.2,
            phi: 0.0,
            width: 30.0,
            time: 0.0,
            roll: 0.0,
        },
        gas: Source::Formula(Shape::HotFlow(flow())),
        blobs: &[],
        radio: RADIO,
        reach: 50.0,
        fineness: 1.0,
    };
    assert_eq!(draw(&gpu, kind, &view), draw(&gpu, kind, &view));
    let other = Kind {
        gas: GasKind::Jet,
        ..kind
    };
    let mut tracer = GasTracer::new(&gpu, 8, 8, other).unwrap();
    let mut encoder: wgpu::CommandEncoder = gpu.device.create_command_encoder(&Default::default());
    assert!(
        tracer
            .encode(&gpu, &mut encoder, &view, [None, None])
            .is_err()
    );
}
