//! The GPU against the plain version on the processor.

use ferron_core::{D2, D3, Dim, Rng};
use ferron_materials::glam::{DMat3, Quat, Vec3};
use ferron_materials::plain::{Plain, Transfer};
use ferron_materials::{Contact, Material, Matter, Obstacle, Piece, Push, Shape, Start};

use crate::common::gpu;
use crate::experiments::{quiet, run};

/// All materials fall onto obstacles that move and onto the floor, in one box.
fn a_bit_of_everything<D: Dim>(wrap: bool) {
    let gpu = gpu();
    let materials = vec![
        Material::JELLY,
        Material::SAND,
        Material::SNOW,
        Material::MUD,
        Material::WATER,
    ];
    let cell = 0.05;
    let mut settings = quiet::<D>(cell, [40, 24, 8], materials);
    settings.lower = D::vec(|axis| axis as f32 * 0.5 - 1.0);
    settings.gravity = D::vec(|axis| if axis == 1 { -9.8 } else { 0.0 });
    settings.walls = D::per_axis(|axis| {
        let rough = Contact::Slide { friction: 0.4 };
        (axis == 1 || !wrap).then_some([rough, Contact::Stick])
    });
    let mut rng = Rng::new(5, 0);
    let mut start = Start::<D>::default();
    let lower = settings.lower;
    for material in 0..5 {
        let left = material as f32 * 0.4 - 0.1 * f32::from(wrap);
        let corner = D::vec(|axis| lower[axis] + [left, 0.05 + 0.1 * material as f32, 0.0][axis]);
        let piece = Piece {
            material,
            lower: corner,
            upper: D::vec(|axis| corner[axis] + [0.4, 0.3, 0.4][axis]),
            spacing: cell / 2.0,
            velocity: D::vec(|axis| [0.5, -2.0, 0.3][axis]),
            jitter: 0.5,
        };
        let inside = |place: D::Vec| (0..D::AXES).all(|axis| place[axis] >= lower[axis]);
        start.fill(&piece, &mut rng, inside);
    }
    let middle = |x: f32, y: f32| D::vec(|axis| lower[axis] + [x, y, 0.2][axis]);
    let mut ball = Obstacle::resting(
        Shape::Ball { radius: 0.2 },
        middle(0.6, 0.1),
        Contact::Slide { friction: 0.3 },
    );
    ball.velocity = D::vec(|axis| [1.0, 0.5, 0.0][axis]);
    ball.spin = Vec3::new(0.0, 0.0, 3.0);
    let mut block = Obstacle::resting(
        Shape::Block {
            half: D::vec(|_| 0.12),
        },
        middle(1.4, 0.2),
        Contact::Stick,
    );
    block.turn = Quat::from_rotation_z(0.5);
    let obstacles = [ball, block];

    let mut plain = Plain::new(&settings, &start, Transfer::Smooth).expect("it makes sense");
    let mut matter = Matter::new(&gpu, &settings, &start).expect("lavapipe is enough");
    plain.set_obstacles(&obstacles);
    matter.set_obstacles(&obstacles).expect("they make sense");
    let (steps, last) = (60, 20);
    let mut known = [Push::default(); 2];
    for step in 0..steps {
        plain.step();
        if step >= steps - last {
            for (sum, push) in known.iter_mut().zip(plain.pushes()) {
                sum.force += push.force / last as f32;
                sum.torque += push.torque / last as f32;
            }
        }
    }
    run(&gpu, &mut matter, steps - last);
    run(&gpu, &mut matter, last);
    let grains = matter.read(&gpu).expect("read the particles");
    let mut off: [Vec<f64>; 5] = Default::default();
    for (a, b) in grains.iter().zip(&plain.grains) {
        assert_eq!(a.material, b.material);
        let far = |a: DMat3, b: DMat3| (a - b).abs_max();
        let mut way = (a.place - b.place).abs();
        for axis in 0..D::AXES {
            // Around the corner is close, too.
            let size = f64::from(settings.upper()[axis] - settings.lower[axis]);
            way[axis] = way[axis].min(size - way[axis]);
        }
        off[0].push(way.max_element() / f64::from(cell));
        off[1].push((a.velocity - b.velocity).abs().max_element());
        off[2].push(far(a.rate, b.rate) * f64::from(cell));
        off[3].push(far(a.strain, b.strain));
        off[4].push((a.memory - b.memory).abs());
    }
    // A few particles are so close to a surface that rounding decides whether they touch it.
    let [most, worst] = [0.99, 1.0].map(|part| {
        off.each_mut().map(|off| {
            off.sort_by(f64::total_cmp);
            off[((off.len() - 1) as f64 * part) as usize]
        })
    });
    println!(
        "{}D, wrap {wrap}, {} particles after {steps} steps, 99% of them and all: places off by \
         {:.1e} and {:.1e} cells, velocities by {:.1e} and {:.1e} m/s, their change over a cell \
         by {:.1e} and {:.1e} m/s, strains by {:.1e} and {:.1e}, memories by {:.1e} and {:.1e}",
        D::AXES,
        grains.len(),
        most[0],
        worst[0],
        most[1],
        worst[1],
        most[2],
        worst[2],
        most[3],
        worst[3],
        most[4],
        worst[4]
    );
    let pushes = matter.read_pushes(&gpu).expect("read the pushes");
    for (a, b) in pushes.obstacles.iter().zip(known) {
        println!("  pushed with {a:?}, plain {b:?}");
        assert!((a.force - b.force).length() < 1.0e-2 * b.force.length());
        assert!((a.torque - b.torque).length() < 1.0e-2 * b.force.length());
    }
    assert!(most[0] < 2.0e-3 && most[1] < 2.0e-3 && most[2] < 2.0e-3);
    assert!(most[3] < 2.0e-4 && most[4] < 2.0e-4);
    assert!(worst[0] < 2.0e-2 && worst[3] < 5.0e-3);
}

/// The largest entry of a matrix.
trait AbsMax {
    fn abs_max(self) -> f64;
}

impl AbsMax for DMat3 {
    fn abs_max(self) -> f64 {
        self.to_cols_array()
            .iter()
            .fold(0.0, |most, value| value.abs().max(most))
    }
}

#[test]
fn plane_with_walls() {
    a_bit_of_everything::<D2>(false);
}

#[test]
fn plane_without_walls() {
    a_bit_of_everything::<D2>(true);
}

#[test]
fn space_with_walls() {
    a_bit_of_everything::<D3>(false);
}

#[test]
fn space_without_walls() {
    a_bit_of_everything::<D3>(true);
}
