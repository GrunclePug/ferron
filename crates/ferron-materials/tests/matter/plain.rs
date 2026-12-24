//! The GPU against the plain version on the processor.

use ferron_core::{D2, D3, Dim, Rng};
use ferron_materials::glam::{Quat, Vec3};
use ferron_materials::plain::{Plain, Transfer};
use ferron_materials::{Contact, Material, Matter, Obstacle, Piece, Shape, Start};

use crate::common::{gpu, quiet, run};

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
    let steps = 60;
    for _ in 0..steps {
        plain.step();
    }
    run(&gpu, &mut matter, steps - 1);
    run(&gpu, &mut matter, 1);
    let grains = matter.read(&gpu).expect("read the particles");
    let mut worst = [0.0_f64; 5];
    for (a, b) in grains.iter().zip(&plain.grains) {
        assert_eq!(a.material, b.material);
        let far =
            |value: f64, known: f64, worst: &mut f64| *worst = worst.max((value - known).abs());
        for axis in 0..D::AXES {
            // Around the corner is close, too.
            let size = f64::from(settings.upper()[axis] - settings.lower[axis]);
            let off = (a.place[axis] - b.place[axis]).abs();
            worst[0] = worst[0].max(off.min(size - off) / f64::from(cell));
            far(a.velocity[axis], b.velocity[axis], &mut worst[1]);
        }
        for (x, y) in a.rate.to_cols_array().iter().zip(b.rate.to_cols_array()) {
            far(*x * f64::from(cell), y * f64::from(cell), &mut worst[2]);
        }
        for (x, y) in a
            .strain
            .to_cols_array()
            .iter()
            .zip(b.strain.to_cols_array())
        {
            far(*x, y, &mut worst[3]);
        }
        far(a.memory, b.memory, &mut worst[4]);
    }
    println!(
        "{}D, wrap {wrap}, {} particles after {steps} steps: places off by {:.1e} cells, \
         velocities by {:.1e} m/s, their change over a cell by {:.1e} m/s, strains by {:.1e}, \
         memories by {:.1e}",
        D::AXES,
        grains.len(),
        worst[0],
        worst[1],
        worst[2],
        worst[3],
        worst[4]
    );
    let pushes = matter.read_pushes(&gpu).expect("read the pushes");
    for (a, b) in pushes.obstacles.iter().zip(plain.pushes()) {
        println!("  pushed with {:?}, plain {:?}", a, b);
        assert!((a.force - b.force).length() < 1.0e-3 * b.force.length());
        assert!((a.torque - b.torque).length() < 1.0e-3 * b.force.length());
    }
    assert!(worst[0] < 3.0e-3 && worst[1] < 3.0e-3 && worst[2] < 3.0e-3);
    assert!(worst[3] < 1.0e-3 && worst[4] < 1.0e-3);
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
