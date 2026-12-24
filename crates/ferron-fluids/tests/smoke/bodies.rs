//! Things that move through the air, and forces from outside.

use std::f64::consts::PI;

use ferron_core::Rng;
use ferron_fluids::smoke::{Border, Force, Form, Motion, Shape, Smoke, SmokeSettings, turned};
use ferron_fluids::{D2, D3, Dim};
use ferron_gpu::GpuContext;

use crate::common::{gpu, run};

fn endless<D: Dim>(cells: u32, time_step: f32) -> SmokeSettings<D> {
    let mut settings = SmokeSettings::<D>::new(D::per_axis(|_| cells), 1.0, time_step);
    settings.sides = D::per_axis(|_| [Border::Wrap; 2]);
    settings.pressure_rounds = 6;
    settings
}

fn still<D: Dim>(_: D::Vec) -> (D::Vec, [f32; 3]) {
    (D::vec(|_| 0.0), [0.0; 3])
}

fn along<D: Dim>(speed: f32) -> D::Vec {
    D::vec(|axis| if axis == 0 { speed } else { 0.0 })
}

fn ball<D: Dim>(radius: f32, cells: u32) -> Shape<D> {
    Shape {
        form: Form::Ball { radius },
        place: D::vec(|axis| 0.5 * cells as f32 + [0.2, 0.1, 0.3][axis]),
        turn: turned(0.0),
        body: 0,
    }
}

fn step<D: Dim>(
    gpu: &GpuContext,
    smoke: &mut Smoke<D>,
    shape: Shape<D>,
    velocity: D::Vec,
) -> Force<D> {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let motion = Motion {
        velocity,
        centre: shape.place,
        spin: [0.0; 3],
    };
    smoke.set_motions(gpu, &mut encoder, &[motion]);
    smoke.set_shapes(gpu, &mut encoder, &[shape]);
    smoke.encode(&mut encoder, 1);
    gpu.queue.submit(Some(encoder.finish()));
    smoke.read_forces(gpu).expect("the device works")[0]
}

/// Air that is pushed but can't move presses on things in it with the weight of the air they
/// replace (Archimedes). The outside push does the same as the one in the settings.
#[test]
fn a_ball_floats_on_the_air_it_replaces() {
    fn check<D: Dim>(gpu: &GpuContext, outside: bool) {
        let (cells, radius, push) = (32, 6.0, 0.01);
        let mut settings = endless::<D>(cells, 0.5);
        settings.density = 1.3;
        settings.sides = D::per_axis(|_| {
            [Border::Wall {
                heat: None,
                sticky: false,
            }; 2]
        });
        settings.pressure_rounds = 10;
        settings.outside_push = outside;
        if !outside {
            settings.push = along::<D>(push);
        }
        let mut smoke = Smoke::new(gpu, settings, 1, still::<D>).expect("the settings are fine");
        if let Some(pushes) = smoke.outside_push() {
            let all = vec![along::<D>(1.3 * push); 32_usize.pow(D::AXES as u32)];
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            gpu.record_write(&mut encoder, pushes, &all);
            gpu.queue.submit(Some(encoder.finish()));
        }
        let shape = ball::<D>(radius, cells);
        let mut force = step(gpu, &mut smoke, shape, along::<D>(0.0));
        for _ in 0..2 {
            force = step(gpu, &mut smoke, shape, along::<D>(0.0));
        }
        let radius = f64::from(radius);
        let volume = if D::AXES == 2 {
            PI * radius * radius
        } else {
            4.0 / 3.0 * PI * radius * radius * radius
        };
        let wanted = -1.3 * f64::from(push) * volume;
        let off = force.force[0] / wanted - 1.0;
        println!(
            "{}D, from outside: {outside}: force off by {off:.1e}",
            D::AXES
        );
        assert!(off.abs() < 0.02);
    }
    let gpu = gpu();
    check::<D2>(&gpu, false);
    check::<D2>(&gpu, true);
    check::<D3>(&gpu, true);
}

/// A ball that starts to move takes some air along: as much as half of what it replaces, and a
/// cylinder all of it.
#[test]
fn a_ball_is_heavier_by_the_air_it_takes_along() {
    fn check<D: Dim>(gpu: &GpuContext, cells: u32) -> f64 {
        let radius = cells as f32 / 12.0;
        let mut settings = endless::<D>(cells, 0.2);
        settings.sides = D::per_axis(|_| [Border::Open; 2]);
        let mut smoke = Smoke::new(gpu, settings, 1, still::<D>).expect("the settings are fine");
        let mut shape = ball::<D>(radius, cells);
        // The first step has no pressure from before, so it doesn't count.
        let (mut sum, faster) = (0.0, 0.004);
        let steps = 6;
        for i in 1..=steps {
            let speed = i as f32 * faster * 0.2;
            shape.place = shape.place + along::<D>(speed * 0.2);
            let force = step(gpu, &mut smoke, shape, along::<D>(speed));
            if i > 1 {
                sum += force.force[0] / f64::from(steps - 1);
            }
        }
        let radius = f64::from(radius);
        let wanted = if D::AXES == 2 {
            PI * radius * radius
        } else {
            2.0 / 3.0 * PI * radius * radius * radius
        };
        let found = -sum / f64::from(faster);
        println!(
            "{}D, {cells} cells: takes {:.3} of the published mass along",
            D::AXES,
            found / wanted
        );
        found / wanted
    }
    let gpu = gpu();
    assert!((check::<D2>(&gpu, 96) - 1.0).abs() < 0.05);
    assert!((check::<D3>(&gpu, 48) - 1.0).abs() < 0.05);
}

/// What a body gets, the air loses, as well as this method can. It moves speeds instead of
/// momentum, so some gets lost or made.
#[test]
fn air_and_body_nearly_keep_their_momentum() {
    fn check<D: Dim>(gpu: &GpuContext, cells: u32) {
        let mut smoke = Smoke::new(gpu, endless::<D>(cells, 0.5), 1, still::<D>)
            .expect("the settings are fine");
        let mut shape = ball::<D>(5.0, cells);
        let (mut given, mut worst, mut most) = (0.0, 0.0_f64, 0.0_f64);
        for i in 0..160 {
            let velocity = along::<D>(0.8 * libm::sinf(i as f32 * 0.05));
            shape.place = shape.place + velocity * 0.5;
            given += step(gpu, &mut smoke, shape, velocity).force[0] * 0.5;
            if i % 8 == 7 {
                let now = smoke.read_momentum(gpu).expect("the device works")[0];
                worst = worst.max((now + given).abs());
                most = most.max(now.abs());
            }
        }
        println!(
            "{}D: the air has up to {most:.2}, off by up to {worst:.2}",
            D::AXES
        );
        assert!(worst < 0.2 * most);
    }
    let gpu = gpu();
    check::<D2>(&gpu, 48);
    check::<D3>(&gpu, 32);
}

/// The air gets as much momentum as is put in.
#[test]
fn a_push_from_outside_ends_up_in_the_air() {
    fn check<D: Dim>(gpu: &GpuContext) {
        let mut settings = endless::<D>(16, 0.1);
        settings.cell_size = 0.5;
        settings.density = 1.3;
        settings.outside_push = true;
        let mut smoke = Smoke::new(gpu, settings, 0, still::<D>).expect("the settings are fine");
        let mut rng = Rng::new(3, 0);
        let pushes: Vec<D::Vec> = (0..16_usize.pow(D::AXES as u32))
            .map(|_| D::vec(|axis| 0.02 * rng.next_f32() - [0.0, 0.005, 0.015][axis]))
            .collect();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        gpu.record_write(
            &mut encoder,
            smoke.outside_push().expect("it is on"),
            &pushes,
        );
        gpu.queue.submit(Some(encoder.finish()));
        run(gpu, &mut smoke, 10);
        let mut wanted = D::dvec(|_| 0.0);
        for push in &pushes {
            let volume = libm::pow(0.5, D::AXES as f64);
            wanted += D::dvec(|axis| f64::from(push[axis]) * volume * 10.0 * 0.1);
        }
        let off = smoke.read_momentum(gpu).expect("the device works") - wanted;
        let off = (D::dot(off, off) / D::dot(wanted, wanted)).sqrt();
        println!("{}D: off by {off:.1e}", D::AXES);
        assert!(off < 1e-2);
    }
    let gpu = gpu();
    check::<D2>(&gpu);
    check::<D3>(&gpu);
}
