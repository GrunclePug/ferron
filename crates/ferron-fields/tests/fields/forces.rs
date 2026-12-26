//! How light pushes things, against Rayleigh's and Mie's formulas.

use std::f64::consts::PI;

use ferron_core::glam::{Vec2, Vec3};
use ferron_fields::{
    Beam, Cage, D2, D3, Dim, Edge, Envelope, Map, Matter, Maxwell, MaxwellSettings, MaxwellSource,
    Polarisation, Shape, Signal, Stencil, known,
};
use ferron_gpu::GpuContext;

use crate::common::{close, lavapipe, read};
use crate::maxwell::run;

const WIDE: Stencil = Stencil::Wide { shortest: 8.0 };

struct Scene<D: Dim> {
    size: D::PerAxis<u32>,
    /// How many cells a wave has.
    long: f32,
    steps: u32,
    polarisation: Polarisation,
    beam: Beam<D>,
    electric: Vec3,
    index: f32,
    centre: D::Vec,
    radius: f32,
}

impl<D: Dim> Scene<D> {
    /// The force on a glass ball, and how bright it would be in the middle of it without it: the mean
    /// square of the electric field there, and how it changes along the second axis.
    fn run(&self, gpu: &GpuContext, turns: u32, half: f32) -> ([f64; 3], [f64; 2]) {
        let run_with = |there: bool| {
            let matter = vec![Matter::empty(), Matter::glass(self.index)];
            let mut settings = MaxwellSettings::<D>::new(matter, 1.0);
            settings.edges = D::per_axis(|_| [Edge::Open; 2]);
            settings.polarisation = self.polarisation;
            settings.stencil = WIDE;
            settings.time_step = self.long / self.steps as f32;
            let mut map = Map::<D>::new(self.size, 1.0);
            if there {
                let (centre, radius) = (self.centre, self.radius);
                map.fill(1, &Shape::Ball { centre, radius });
            }
            let mut maxwell = Maxwell::new(gpu, settings, map).expect("valid settings");
            let source = MaxwellSource::Beam {
                beam: self.beam,
                electric: self.electric,
            };
            maxwell.set_sources(gpu, &[source]);
            let corner = D::vec(|_| half);
            let cage = Cage {
                lower: self.centre - corner,
                upper: self.centre + corner,
            };
            maxwell.set_cages(gpu, &[cage], self.steps);
            run(gpu, &mut maxwell, self.steps * turns);
            maxwell.set_average(gpu, Some(1e9));
            run(gpu, &mut maxwell, self.steps * 2);
            maxwell
        };
        let with = run_with(true);
        let rows = read(gpu, with.forces(), 0, 4 * self.steps as usize);
        let force = [0, 1, 2]
            .map(|axis| rows.iter().skip(axis).step_by(4).sum::<f64>() / f64::from(self.steps));
        let without = run_with(false);
        let rows = read(gpu, without.forces(), 0, 4 * self.steps as usize);
        let empty = rows.iter().step_by(4).sum::<f64>() / f64::from(self.steps);
        let bright = read(gpu, without.average(), 0, without.map().cells().len());
        let own = without.map().cell_at(self.centre).expect("it is inside");
        let at = |aside: i32| {
            let mut own = own;
            own[1] = own[1].checked_add_signed(aside).expect("far from the edge");
            bright[without.map().index(own)]
        };
        // Nothing pushes empty space, but for the little by which both sides aren't measured alike.
        let side = f64::from(2.0 * half);
        let whole = at(0) * libm::pow(side, D::AXES as f64 - 1.0);
        println!("  empty box: {:.1e} of what falls on it", empty / whole);
        assert!(empty.abs() < 0.02 * whole, "{empty}");
        let slope = (at(3) - at(-3)) / 6.0;
        // It is the mean of the square, which is half the square of the amplitude.
        ([force[0], force[1], force[2]], [at(0), slope])
    }
}

fn beam<D: Dim>(at: D::Vec, width: f32, long: f32) -> Beam<D> {
    Beam {
        at,
        towards: D::vec(|axis| if axis == 0 { 1.0 } else { 0.0 }),
        width,
        focus: None,
        amplitude: 1.0,
        signal: Signal {
            envelope: Envelope::Steady { rise: 4.0 * long },
            ..Signal::tone(1.0 / long)
        },
    }
}

#[test]
fn light_pushes_rods_as_mie_said() {
    let gpu = lavapipe();
    let long = 24.0;
    for (polarisation, electric, which) in [
        (Polarisation::Across, Vec3::Z, 0),
        (Polarisation::Within, Vec3::Y, 1),
    ] {
        for (index, waves) in [(1.5, 0.3), (1.5, 0.7), (2.0, 0.4)] {
            let scene = Scene::<D2> {
                size: [190, 220],
                long,
                steps: 60,
                polarisation,
                beam: beam(Vec2::new(20.0, 110.0), f32::INFINITY, long),
                electric,
                index,
                centre: Vec2::new(100.0, 110.0),
                radius: waves * long,
            };
            let (force, [bright, _]) = scene.run(&gpu, 16, waves * long + 8.0);
            // The electric and the magnetic half together are as much as the mean square.
            let got = force[0] / bright / f64::from(long);
            let expected = known::rod_push(f64::from(index), f64::from(waves))[which];
            let name = format!("{polarisation:?}, index {index}, {waves} waves");
            close(&name, got, expected, 0.05);
            assert!(force[1].abs() < 0.01 * force[0], "{force:?}");
        }
    }
}

#[test]
fn light_pushes_a_ball_as_mie_said() {
    let gpu = lavapipe();
    let long = 14.0;
    let scene = Scene::<D3> {
        size: [58, 74, 74],
        long,
        steps: 40,
        polarisation: Polarisation::Across,
        beam: beam(Vec3::new(13.0, 37.0, 37.0), f32::INFINITY, long),
        electric: Vec3::Z,
        index: 1.5,
        centre: Vec3::new(31.0, 37.0, 37.0),
        radius: 0.6 * long,
    };
    let (force, [bright, _]) = scene.run(&gpu, 10, 0.6 * long + 4.0);
    let got = force[0] / bright / f64::from(long * long);
    close("a ball", got, known::ball_push(1.5, 0.6), 0.08);
}

#[test]
fn a_beam_pulls_a_small_bead_to_its_middle() {
    // Rayleigh: a small thing is pulled to where light is brighter, by how much its field polarises it.
    let gpu = lavapipe();
    let long = 40.0;
    let radius = 4.0;
    let index = 1.4;
    let scene = Scene::<D2> {
        size: [180, 240],
        long,
        steps: 100,
        polarisation: Polarisation::Across,
        beam: beam(Vec2::new(20.0, 120.0), 50.0, long),
        electric: Vec3::Z,
        index,
        centre: Vec2::new(100.0, 142.0),
        radius,
    };
    let (force, [_, slope]) = scene.run(&gpu, 14, 12.0);
    let index = f64::from(index);
    let bend = PI * f64::from(radius * radius) * (index * index - 1.0);
    close("sideways", force[1], 0.5 * bend * slope, 0.06);
    assert!(force[1] < 0.0);
}

#[test]
fn a_narrow_beam_holds_a_rod_as_the_sum_of_its_waves_says() {
    // Tweezers of light, far from both short formulas: the rod is as wide as the beam.
    let gpu = lavapipe();
    let (long, steps) = (20.0_f32, 50);
    let (width, focus, radius, index) = (3.0, 6.0, 0.6, 1.2);
    let start = Vec2::new(20.0, 150.0);
    let waves = known::FlatWaves::new(width, Some(focus));
    // How much there is at all, to compare the parts of the force with.
    let whole = waves.power();
    for place in [[5.0, 0.4], [6.0, -0.7], [7.5, 0.0]] {
        let centre = start + long * Vec2::from_array(place);
        let matter = vec![Matter::empty(), Matter::glass(index as f32)];
        let mut settings = MaxwellSettings::<D2>::new(matter, 1.0);
        settings.stencil = WIDE;
        settings.time_step = long / steps as f32;
        let mut map = Map::<D2>::new([240, 300], 1.0);
        let radius_here = radius as f32 * long;
        map.fill(
            1,
            &Shape::Ball {
                centre,
                radius: radius_here,
            },
        );
        let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
        let mut beam = beam::<D2>(start, width as f32 * long, long);
        beam.focus = Some(focus as f32 * long);
        maxwell.set_sources(
            &gpu,
            &[MaxwellSource::Beam {
                beam,
                electric: Vec3::Z,
            }],
        );
        let corner = Vec2::splat(radius_here + 6.0);
        let cage = Cage {
            lower: centre - corner,
            upper: centre + corner,
        };
        maxwell.set_cages(&gpu, &[cage], steps);
        run(&gpu, &mut maxwell, 24 * steps);
        let rows = read(&gpu, maxwell.forces(), 0, 4 * steps as usize);
        let got = [0, 1].map(|axis| {
            let sum: f64 = rows.iter().skip(axis).step_by(4).sum();
            sum / f64::from(steps) / f64::from(long) / whole
        });
        let expected = waves
            .push(place.map(f64::from), radius, index)
            .map(|push| push / whole);
        println!(
            "at {place:?}: pushed by {:.4} and {:.4} of all light, {:.4} and {:.4} expected",
            got[0], got[1], expected[0], expected[1]
        );
        for (got, expected) in got.iter().zip(expected) {
            assert!((got - expected).abs() < 5e-3, "{got} {expected}");
        }
    }
}
