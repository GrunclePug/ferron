//! What the parts of an optical table look like.

use std::f32::consts::{FRAC_PI_2, PI};

use ferron_core::glam::{Quat, Vec3};
use ferron_gpu::GpuContext;
use ferron_quantum::Kind;
use ferron_view::solids::{Batch, Mesh, Shape, Solid};

/// How high above the table light goes.
pub const HIGH: f32 = 0.6;

/// Solid things, sorted by their form.
pub struct Models {
    shapes: [Shape; 3],
    solids: [Vec<Solid>; 3],
}

#[derive(Clone, Copy)]
enum Form {
    Box,
    Rod,
    Ball,
}

const METAL: [f32; 3] = [0.10, 0.11, 0.13];
const BLACK: [f32; 3] = [0.022, 0.024, 0.03];
const BRASS: [f32; 3] = [0.42, 0.28, 0.10];

/// Which way something looks that is turned by sixteenths.
pub fn ahead(turn: u8) -> Vec3 {
    let (sin, cos) = libm::sincosf(f32::from(turn) * PI / 8.0);
    Vec3::new(cos, 0.0, -sin)
}

impl Models {
    pub fn new(gpu: &GpuContext) -> Self {
        Self {
            shapes: [Mesh::cuboid(), Mesh::cylinder(), Mesh::ball()]
                .map(|mesh| Shape::new(gpu, &mesh)),
            solids: [vec![], vec![], vec![]],
        }
    }

    pub fn clear(&mut self) {
        self.solids.iter_mut().for_each(Vec::clear);
    }

    pub fn batches(&self) -> [Batch<'_>; 3] {
        [0, 1, 2].map(|i| Batch {
            shape: &self.shapes[i],
            solids: &self.solids[i],
        })
    }

    fn add(&mut self, form: Form, at: Vec3, rotation: Quat, half: [f32; 3], colour: [f32; 3]) {
        // Balls only have a radius, and boxes get slightly round edges.
        let (half, radius) = match form {
            Form::Box => (half.map(|h| h - 0.012), 0.012),
            Form::Rod => (half, 0.0),
            Form::Ball => ([1e-6; 3], half[0]),
        };
        self.solids[form as usize].push(Solid {
            position: at.to_array(),
            radius,
            rotation: rotation.to_array(),
            half,
            border: 0.0,
            colour,
            _pad: 0.0,
        });
    }

    fn cuboid(&mut self, at: Vec3, turn: Quat, half: [f32; 3], colour: [f32; 3]) {
        self.add(Form::Box, at, turn, half, colour);
    }

    /// A rod along `towards`.
    fn rod(&mut self, at: Vec3, towards: Vec3, radius: f32, half: f32, colour: [f32; 3]) {
        let turn = Quat::from_rotation_arc(Vec3::Y, towards);
        self.add(Form::Rod, at, turn, [radius, half, radius], colour);
    }

    fn ball(&mut self, at: Vec3, radius: f32, colour: [f32; 3]) {
        self.add(Form::Ball, at, Quat::IDENTITY, [radius; 3], colour);
    }

    /// The table itself: black, with holes to screw things down.
    pub fn table(&mut self, size: [i32; 2]) {
        let [wide, high] = size.map(|n| n as f32 * 0.5);
        let half = [wide + 0.4, 0.2, high + 0.4];
        let turn = Quat::IDENTITY;
        self.cuboid(Vec3::Y * -0.2, turn, half, [0.019, 0.022, 0.029]);
        for i in 0..size[0] {
            for j in 0..size[1] {
                let at = Vec3::new(i as f32 + 0.5 - wide, 0.0, j as f32 + 0.5 - high);
                self.rod(at, Vec3::Y, 0.05, 0.002, [0.006, 0.007, 0.009]);
            }
        }
    }

    /// A foot and a post below something.
    fn post(&mut self, at: Vec3, top: f32) {
        let on_table = Vec3::new(at.x, 0.0, at.z);
        self.rod(on_table + Vec3::Y * 0.03, Vec3::Y, 0.2, 0.03, BLACK);
        self.rod(
            on_table + Vec3::Y * top * 0.5,
            Vec3::Y,
            0.045,
            top * 0.5,
            METAL,
        );
    }

    /// A round frame that light goes through along `along`, with a needle on it that shows an angle.
    fn ring(&mut self, at: Vec3, along: Vec3, colour: [f32; 3], needle: Option<f32>) {
        self.post(at, HIGH - 0.24);
        self.rod(at, along, 0.29, 0.045, BLACK);
        self.rod(at, along, 0.22, 0.055, colour);
        if let Some(angle) = needle {
            let across = along.cross(Vec3::Y);
            let towards = across * libm::cosf(angle) + Vec3::Y * libm::sinf(angle);
            let turn = Quat::from_rotation_arc(Vec3::Y, towards);
            for side in [-1.0, 1.0] {
                self.cuboid(
                    at + along * 0.058 * side,
                    turn,
                    [0.018, 0.21, 0.018],
                    [0.85, 0.87, 0.9],
                );
            }
        }
    }

    /// A part with the middle of its light at `at`. `along` is the way that light goes through it, for
    /// those that aren't turned themselves. `lit` is from 0 to 1 for something that just clicked.
    pub fn part(&mut self, kind: &Kind, turn: u8, at: Vec3, along: Vec3, lit: f32) {
        let towards = ahead(turn);
        let turned = Quat::from_rotation_y(f32::from(turn) * PI / 8.0);
        let degrees = |angle: f64| angle.to_radians() as f32;
        match *kind {
            Kind::Gap => self.ring(at, along, [0.015, 0.018, 0.024], None),
            Kind::Photon { .. } => {
                self.source(at, towards, [0.05, 0.20, 0.42]);
            }
            Kind::Laser { .. } => {
                self.source(at, towards, [0.45, 0.05, 0.04]);
                self.rod(at - towards * 0.55, towards, 0.2, 0.25, [0.45, 0.05, 0.04]);
            }
            Kind::Lamp { .. } => {
                self.source(at, towards, BRASS);
                self.ball(at - towards * 0.35, 0.24, [0.9, 0.62, 0.25]);
            }
            Kind::Crystal { .. } => {
                self.post(at, HIGH - 0.16);
                self.cuboid(at - Vec3::Y * 0.18, turned, [0.24, 0.03, 0.24], BLACK);
                self.cuboid(at, turned, [0.15, 0.15, 0.15], [0.62, 0.36, 0.80]);
            }
            Kind::Mirror => {
                self.post(at, HIGH - 0.25);
                // Its surface is in the hole, and its back behind it. Both sides reflect here.
                self.cuboid(at, turned, [0.34, 0.27, 0.03], [0.55, 0.62, 0.70]);
                self.cuboid(at, turned, [0.37, 0.30, 0.018], BLACK);
            }
            Kind::Splitter { reflects } => {
                self.post(at, HIGH - 0.25);
                let much = 0.35 + 0.65 * reflects as f32;
                let glass = [0.10, 0.42, 0.62].map(|c| c * much);
                self.cuboid(at, turned, [0.34, 0.25, 0.022], glass);
                self.cuboid(at - Vec3::Y * 0.26, turned, [0.36, 0.03, 0.05], BLACK);
            }
            Kind::PolarisingSplitter => {
                self.post(at, HIGH - 0.22);
                // A cube of two halves with the surface between them.
                let square = turned * Quat::from_rotation_y(FRAC_PI_2 * 0.5);
                self.cuboid(at, square, [0.2, 0.2, 0.2], [0.30, 0.34, 0.44]);
                self.cuboid(at, turned, [0.285, 0.204, 0.012], [0.75, 0.45, 0.95]);
            }
            Kind::Phase { .. } => {
                self.post(at, HIGH - 0.2);
                let turn = Quat::from_rotation_arc(Vec3::X, along);
                self.cuboid(at, turn, [0.11, 0.22, 0.22], [0.70, 0.36, 0.08]);
                self.cuboid(at - Vec3::Y * 0.22, turn, [0.15, 0.03, 0.26], BLACK);
            }
            Kind::Delay { length } => {
                self.post(at, HIGH - 0.2);
                let turn = Quat::from_rotation_arc(Vec3::X, along);
                let long = 0.2 + 0.04 * length as f32;
                self.cuboid(at, turn, [long, 0.17, 0.17], [0.10, 0.45, 0.34]);
                self.cuboid(at - Vec3::Y * 0.2, turn, [0.38, 0.03, 0.22], BLACK);
            }
            Kind::Polariser { angle } => {
                self.ring(at, along, [0.05, 0.06, 0.08], Some(degrees(angle)));
            }
            Kind::HalfWave { angle } => {
                self.ring(at, along, [0.10, 0.36, 0.22], Some(degrees(angle)));
            }
            Kind::QuarterWave { angle } => {
                self.ring(at, along, [0.36, 0.30, 0.08], Some(degrees(angle)));
            }
            Kind::Filter { passes } => {
                let grey = 0.03 + 0.3 * passes as f32;
                self.ring(at, along, [grey; 3], None);
            }
            Kind::Detector { .. } => {
                self.post(at, HIGH - 0.2);
                self.cuboid(
                    at + along * 0.3,
                    Quat::from_rotation_arc(Vec3::X, along),
                    [0.26, 0.21, 0.21],
                    [0.06, 0.07, 0.085],
                );
                self.rod(at, along, 0.15, 0.09, METAL);
                let dark = [0.05, 0.10, 0.06];
                let bright = [0.35, 2.2, 0.65];
                let light = std::array::from_fn(|i| dark[i] + lit * (bright[i] - dark[i]));
                self.ball(at + along * 0.3 + Vec3::Y * 0.22, 0.07, light);
            }
            Kind::Bomb { live } => {
                self.post(at, HIGH - 0.24);
                let colour = if live {
                    [0.05, 0.05, 0.06]
                } else {
                    [0.16, 0.17, 0.18]
                };
                let hot = [3.0, 1.1, 0.2];
                let colour = std::array::from_fn(|i| colour[i] + lit * (hot[i] - colour[i]));
                self.ball(at, 0.24, colour);
                self.rod(at + Vec3::Y * 0.26, Vec3::Y, 0.05, 0.05, METAL);
                let spark = if live {
                    [1.6, 0.16, 0.08]
                } else {
                    [0.12, 0.12, 0.12]
                };
                self.ball(at + Vec3::Y * 0.34, 0.05, spark);
            }
            Kind::Stop => {
                self.post(at, HIGH - 0.2);
                self.cuboid(at, Quat::IDENTITY, [0.17, 0.22, 0.17], BLACK);
            }
        }
    }

    /// Something that sends light in a direction.
    fn source(&mut self, at: Vec3, towards: Vec3, colour: [f32; 3]) {
        self.post(at - towards * 0.3, HIGH - 0.18);
        self.rod(at - towards * 0.3, towards, 0.19, 0.3, colour);
        self.rod(at + towards * 0.03, towards, 0.11, 0.05, METAL);
    }
}
