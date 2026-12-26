//! What goes through a scanner at an airport: a suitcase and a teddy bear, with nothing forbidden in
//! them. x is along the belt, y goes up, and z across.

use anyhow::Result;
use ferron_radiation::{Body, Matter, Shape, Space};

type Place = [f64; 3];

/// How long the belt is until everything comes again \[m\].
pub const BELT: f64 = 1.25;

/// Places in the list of matters.
const AIR: usize = 0;
const PLASTIC: usize = 1;
const CLOTH: usize = 2;
const PAPER: usize = 3;
const WATER: usize = 4;
const ALUMINIUM: usize = 5;
const STEEL: usize = 6;
const COPPER: usize = 7;
const GLASS: usize = 8;
const BATTERY: usize = 9;
const RUBBER: usize = 10;
const FRUIT: usize = 11;
const LEATHER: usize = 12;

/// Rows of bodies, in millimetres from a place, and turned around the y axis.
struct Packer {
    bodies: Vec<Body>,
    at: Place,
    turn: [f64; 2],
}

impl Packer {
    /// Begin a thing in the middle of `at` \[mm\], turned by an angle \[degrees\].
    fn begin(&mut self, at: Place, angle: f64) {
        let (sin, cos) = libm::sincos(angle.to_radians());
        self.at = at;
        self.turn = [cos, sin];
    }

    fn way(&self, [x, y, z]: Place) -> Place {
        let [cos, sin] = self.turn;
        [x * cos + z * sin, y, z * cos - x * sin]
    }

    fn place(&self, v: Place) -> Place {
        let v = self.way(v);
        [0, 1, 2].map(|i| (v[i] + self.at[i]) * 1e-3)
    }

    fn block(&mut self, matter: usize, at: Place, half: Place) {
        let body = Body::block(matter, half.map(|v| v * 1e-3))
            .facing(self.way([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0])
            .at(self.place(at));
        self.bodies.push(body);
    }

    fn ball(&mut self, matter: usize, at: Place, half: Place) {
        let body = Body::new(Shape::Ball, matter, half.map(|v| v * 1e-3))
            .facing(self.way([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0])
            .at(self.place(at));
        self.bodies.push(body);
    }

    fn rod(&mut self, matter: usize, a: Place, b: Place, radius: f64) {
        let [a, b] = [a, b].map(|v| self.place(v));
        let along: Place = [0, 1, 2].map(|i| b[i] - a[i]);
        let long = along.iter().map(|v| v * v).sum::<f64>().sqrt();
        let middle = [0, 1, 2].map(|i| 0.5 * (a[i] + b[i]));
        let body = Body::tube(matter, radius * 1e-3, 0.5 * long)
            .pointed(along)
            .at(middle);
        self.bodies.push(body);
    }

    /// Rods around a circle with y up, a part of a turn and more.
    fn coil(&mut self, matter: usize, at: Place, radius: f64, thick: f64, [turns, rise]: [f64; 2]) {
        let count = libm::ceil(turns * 14.0) as i32;
        let on = |i: i32| {
            let part = f64::from(i) / f64::from(count) * turns;
            let (sin, cos) = libm::sincos(part * std::f64::consts::TAU);
            [
                at[0] + radius * cos,
                at[1] + rise * part,
                at[2] + radius * sin,
            ]
        };
        for i in 0..count {
            self.rod(matter, on(i), on(i + 1), thick);
        }
    }

    /// The hull: two shells of plastic with cloth all through it, wheels, and a handle.
    fn suitcase(&mut self) {
        self.block(PLASTIC, [0.0; 3], [262.0, 104.0, 176.0]);
        self.block(CLOTH, [0.0; 3], [258.0, 100.0, 172.0]);
        for z in [-150.0, 150.0] {
            for y in [-72.0, 72.0] {
                self.rod(PLASTIC, [276.0, y, z - 11.0], [276.0, y, z + 11.0], 22.0);
                self.rod(STEEL, [276.0, y, z - 14.0], [276.0, y, z + 14.0], 3.5);
            }
        }
        // The rods of the handle, one tube in another.
        for z in [-62.0, 62.0] {
            for (radius, matter) in [(8.0, ALUMINIUM), (6.6, AIR), (6.0, ALUMINIUM), (4.8, AIR)] {
                self.rod(matter, [-250.0, -92.0, z], [215.0, -92.0, z], radius);
            }
        }
        self.block(PLASTIC, [-268.0, -92.0, 0.0], [9.0, 9.0, 74.0]);
        // The teeth of the zipper.
        for i in 0..36 {
            let x = -245.0 + 14.0 * f64::from(i);
            self.block(COPPER, [x, 0.0, 175.0], [2.6, 2.0, 1.6]);
        }
    }

    fn laptop(&mut self) {
        self.block(ALUMINIUM, [0.0; 3], [152.0, 8.0, 106.0]);
        self.block(PLASTIC, [0.0; 3], [150.6, 6.6, 104.6]);
        self.block(AIR, [0.0, -2.0, 0.0], [149.0, 4.4, 103.0]);
        // Batteries, the board with its chips, a fan with a pipe for heat, and the hinge.
        for i in 0..4 {
            let x = -108.0 + 72.0 * f64::from(i);
            self.block(BATTERY, [x, -2.0, 62.0], [33.0, 3.4, 32.0]);
        }
        self.block(GLASS, [-20.0, -2.0, -45.0], [86.0, 0.6, 38.0]);
        self.block(COPPER, [-20.0, -1.0, -45.0], [86.0, 0.12, 38.0]);
        for (x, z, half) in [
            (-30.0, -48.0, 13.0),
            (12.0, -40.0, 9.0),
            (-70.0, -60.0, 6.0),
        ] {
            self.block(COPPER, [x, 0.6, z], [half, 0.9, half]);
        }
        self.rod(COPPER, [-30.0, 0.5, -48.0], [92.0, 0.5, -70.0], 2.6);
        self.rod(ALUMINIUM, [106.0, -5.0, -60.0], [106.0, 2.0, -60.0], 27.0);
        self.rod(AIR, [106.0, -4.0, -60.0], [106.0, 3.0, -60.0], 25.0);
        self.rod(STEEL, [106.0, -5.0, -60.0], [106.0, 2.0, -60.0], 6.0);
        for i in 0..14 {
            let (sin, cos) = libm::sincos(f64::from(i) * std::f64::consts::TAU / 14.0);
            let from = [106.0 + 7.0 * cos, -1.0, -60.0 + 7.0 * sin];
            let to = [106.0 + 23.0 * cos, -1.0, -60.0 + 23.0 * sin];
            self.rod(PLASTIC, from, to, 1.0);
        }
        self.rod(STEEL, [-120.0, 5.0, -104.0], [120.0, 5.0, -104.0], 2.4);
    }

    fn camera(&mut self) {
        self.block(ALUMINIUM, [0.0; 3], [62.0, 20.0, 40.0]);
        self.block(PLASTIC, [0.0; 3], [60.0, 18.0, 38.0]);
        self.block(AIR, [6.0, 0.0, 0.0], [38.0, 16.0, 30.0]);
        self.block(BATTERY, [-47.0, 0.0, 2.0], [9.0, 14.0, 28.0]);
        self.block(COPPER, [8.0, -12.0, 0.0], [26.0, 0.5, 24.0]);
        self.rod(ALUMINIUM, [8.0, 18.0, 0.0], [8.0, 74.0, 0.0], 33.0);
        self.rod(AIR, [8.0, 16.0, 0.0], [8.0, 75.0, 0.0], 29.0);
        for (y, half) in [(26.0, 3.0), (40.0, 5.0), (52.0, 2.5), (68.0, 5.5)] {
            self.ball(GLASS, [8.0, y, 0.0], [28.0, half, 28.0]);
        }
    }

    fn shoe(&mut self) {
        self.ball(LEATHER, [-6.0, 6.0, 0.0], [138.0, 44.0, 45.0]);
        self.ball(AIR, [-10.0, 10.0, 0.0], [130.0, 40.0, 40.0]);
        self.ball(RUBBER, [0.0, -28.0, 0.0], [142.0, 11.0, 47.0]);
        self.block(RUBBER, [-98.0, -36.0, 0.0], [32.0, 12.0, 34.0]);
        self.block(STEEL, [-28.0, -22.0, 0.0], [52.0, 0.6, 8.0]);
        for i in 0..5 {
            for z in [-13.0, 13.0] {
                let x = 6.0 + 13.0 * f64::from(i);
                self.rod(COPPER, [x, 40.0, z], [x, 43.0, z], 3.0);
            }
        }
    }

    fn umbrella(&mut self) {
        self.rod(CLOTH, [-120.0, 0.0, 0.0], [120.0, 0.0, 0.0], 22.0);
        self.rod(STEEL, [-130.0, 0.0, 0.0], [150.0, 0.0, 0.0], 5.0);
        self.rod(AIR, [-130.0, 0.0, 0.0], [150.0, 0.0, 0.0], 4.0);
        for i in 0..8 {
            let (sin, cos) = libm::sincos(f64::from(i) * std::f64::consts::TAU / 8.0);
            let near = [130.0, 7.0 * sin, 7.0 * cos];
            let far = [-118.0, 17.0 * sin, 17.0 * cos];
            self.rod(STEEL, near, far, 1.1);
        }
        self.rod(PLASTIC, [-175.0, 0.0, 0.0], [-128.0, 0.0, 0.0], 14.0);
        self.rod(STEEL, [-170.0, 0.0, 0.0], [-128.0, 0.0, 0.0], 5.0);
    }

    /// A steel bottle with two walls, nearly full.
    fn bottle(&mut self) {
        for (matter, radius, from, to) in [
            (STEEL, 34.0, -112.0, 92.0),
            (AIR, 33.3, -111.0, 91.0),
            (STEEL, 30.5, -108.0, 90.0),
            (WATER, 29.9, -107.0, 62.0),
        ] {
            self.rod(matter, [from, 0.0, 0.0], [to, 0.0, 0.0], radius);
        }
        self.rod(AIR, [62.0, 0.0, 0.0], [90.0, 0.0, 0.0], 29.9);
        self.rod(PLASTIC, [84.0, 0.0, 0.0], [116.0, 0.0, 0.0], 26.0);
    }

    fn keys(&mut self) {
        self.coil(STEEL, [0.0; 3], 15.0, 1.0, [1.0, 0.0]);
        for (angle, long) in [(0.3, 48.0), (1.1, 56.0), (-0.7, 42.0)] {
            let (sin, cos) = libm::sincos(angle);
            let on = |far: f64| [far * cos, 0.0, far * sin];
            self.rod(COPPER, on(17.0), on(17.0 + long), 3.2);
            let head = on(24.0);
            let [below, above] = [-1.2, 1.2].map(|y| [head[0], y, head[2]]);
            self.rod(COPPER, below, above, 11.0);
            self.rod(AIR, below, above, 4.0);
        }
    }

    /// Yellow, and full of air.
    fn duck(&mut self) {
        for (matter, less) in [(RUBBER, 0.0), (AIR, 2.0)] {
            self.ball(
                matter,
                [0.0, 0.0, 0.0],
                [42.0 - less, 30.0 - less, 32.0 - less],
            );
            self.ball(matter, [24.0, 38.0, 0.0], [23.0 - less; 3]);
            self.ball(
                matter,
                [-38.0, 12.0, 0.0],
                [14.0 - less, 12.0 - less, 14.0 - less],
            );
        }
        self.ball(RUBBER, [48.0, 36.0, 0.0], [10.0, 3.5, 9.0]);
    }

    fn apple(&mut self) {
        self.ball(FRUIT, [0.0; 3], [38.0, 36.0, 38.0]);
        self.ball(AIR, [0.0; 3], [7.0, 11.0, 7.0]);
        for i in 0..5 {
            let (sin, cos) = libm::sincos(f64::from(i) * 1.2566);
            self.ball(PAPER, [6.0 * cos, 0.0, 6.0 * sin], [2.2, 4.0, 2.2]);
        }
        self.rod(PAPER, [0.0, 26.0, 0.0], [3.0, 46.0, 0.0], 1.4);
    }

    fn charger(&mut self) {
        self.block(PLASTIC, [0.0; 3], [34.0, 13.0, 22.0]);
        self.block(AIR, [0.0; 3], [31.5, 10.5, 19.5]);
        self.block(GLASS, [0.0, -7.0, 0.0], [30.0, 0.8, 18.0]);
        self.block(STEEL, [-8.0, 0.0, 2.0], [9.0, 8.0, 9.0]);
        self.rod(COPPER, [-8.0, -7.0, 2.0], [-8.0, 7.0, 2.0], 11.5);
        self.block(STEEL, [-8.0, 0.0, 2.0], [4.0, 8.0, 4.0]);
        self.rod(ALUMINIUM, [18.0, -4.0, -8.0], [18.0, 9.0, -8.0], 7.0);
        for z in [-7.0, 7.0] {
            self.rod(COPPER, [-34.0, 0.0, z], [-52.0, 0.0, z], 2.0);
        }
        self.coil(COPPER, [86.0, -4.0, 0.0], 36.0, 1.1, [3.0, 4.5]);
    }

    fn glasses(&mut self) {
        for z in [-31.0, 31.0] {
            self.coil(STEEL, [0.0, 0.0, z], 23.0, 1.1, [1.0, 0.0]);
            self.rod(GLASS, [0.0, -1.0, z], [0.0, 1.0, z], 22.0);
            self.rod(STEEL, [0.0, 0.0, 2.2 * z], [122.0, 0.0, 1.9 * z], 1.0);
        }
        self.rod(STEEL, [-4.0, 0.0, -9.0], [-4.0, 0.0, 9.0], 1.2);
    }

    /// Soft, with a music box in its belly.
    fn bear(&mut self) {
        for (at, half) in [
            ([0.0, 0.0, 0.0], [95.0, 68.0, 82.0]),
            ([-128.0, 4.0, 0.0], [66.0, 58.0, 64.0]),
            ([-172.0, 4.0, -52.0], [25.0, 14.0, 25.0]),
            ([-172.0, 4.0, 52.0], [25.0, 14.0, 25.0]),
            ([-44.0, 8.0, -108.0], [30.0, 28.0, 58.0]),
            ([-44.0, 8.0, 108.0], [30.0, 28.0, 58.0]),
            ([106.0, 6.0, -56.0], [66.0, 34.0, 34.0]),
            ([106.0, 6.0, 56.0], [66.0, 34.0, 34.0]),
        ] {
            self.ball(CLOTH, at, half);
        }
        for z in [-21.0, 21.0] {
            self.ball(GLASS, [-142.0, 54.0, z], [7.0, 5.0, 7.0]);
        }
        self.ball(PLASTIC, [-118.0, 62.0, 0.0], [8.0, 6.0, 11.0]);
        self.block(PLASTIC, [0.0; 3], [34.0, 19.0, 26.0]);
        self.block(AIR, [0.0; 3], [32.0, 17.0, 24.0]);
        self.block(COPPER, [0.0, -15.0, 0.0], [31.0, 1.2, 23.0]);
        self.rod(COPPER, [-4.0, 0.0, -17.0], [-4.0, 0.0, 17.0], 7.0);
        for i in 0..12 {
            let z = -15.0 + 2.7 * f64::from(i);
            self.block(STEEL, [14.0, 0.0, z], [9.0, 0.6, 1.0]);
        }
        self.coil(STEEL, [-21.0, 6.0, 8.0], 7.0, 0.5, [1.0, 0.0]);
        self.rod(STEEL, [0.0, -19.0, 8.0], [0.0, -42.0, 8.0], 1.8);
        self.block(STEEL, [0.0, -46.0, 8.0], [10.0, 5.0, 1.2]);
    }
}

/// Everything on the belt, from x = 0 to [`BELT`].
pub fn belt() -> Result<Space> {
    let matters = vec![
        Matter::air(0.001_205),
        Matter::plastic(),
        // Folded, with much air: cellulose.
        Matter::molecule("cloth", 0.16, &[(6, 6.0), (1, 10.0), (8, 5.0)], 0.0)?,
        Matter::molecule("paper", 0.8, &[(6, 6.0), (1, 10.0), (8, 5.0)], 0.0)?,
        Matter::water(),
        Matter::aluminium(),
        Matter::element("steel", 26, 7.85)?,
        Matter::copper(),
        Matter::quartz(),
        // Lithium cobalt oxide, graphite and copper, as heavy as a cell is.
        Matter::new(
            "battery",
            2.5,
            &[
                (3, 0.03),
                (6, 0.24),
                (1, 0.02),
                (8, 0.22),
                (13, 0.08),
                (27, 0.27),
                (29, 0.14),
            ],
            0.0,
        )?,
        Matter::molecule("rubber", 1.1, &[(6, 5.0), (1, 8.0)], 0.0)?,
        Matter::new("fruit", 0.85, &[(1, 0.106), (6, 0.06), (8, 0.834)], 0.0)?,
        Matter::molecule(
            "leather",
            0.9,
            &[(6, 4.0), (1, 6.4), (7, 1.0), (8, 1.4)],
            0.0,
        )?,
    ];
    let mut packer = Packer {
        bodies: vec![Body::ball(AIR, 9.0)],
        at: [0.0; 3],
        turn: [1.0, 0.0],
    };
    let case = [350.0, 104.0, 0.0];
    let mut pack = |thing: fn(&mut Packer), at: Place, angle: f64| {
        packer.begin([0, 1, 2].map(|i| case[i] + at[i]), angle);
        thing(&mut packer);
    };
    pack(Packer::suitcase, [0.0; 3], 0.0);
    pack(Packer::laptop, [-88.0, 72.0, -50.0], 0.0);
    pack(Packer::camera, [172.0, 0.0, -112.0], 12.0);
    pack(Packer::shoe, [-92.0, -40.0, -112.0], 4.0);
    pack(Packer::shoe, [-88.0, -40.0, -14.0], 176.0);
    pack(Packer::umbrella, [-60.0, -22.0, 146.0], 2.0);
    pack(Packer::bottle, [-120.0, 14.0, 92.0], -7.0);
    pack(Packer::keys, [160.0, 20.0, 134.0], -120.0);
    pack(Packer::duck, [92.0, -40.0, 108.0], 35.0);
    pack(Packer::apple, [206.0, -46.0, 20.0], 0.0);
    pack(Packer::charger, [92.0, -12.0, 34.0], 25.0);
    pack(Packer::glasses, [130.0, 74.0, 76.0], 60.0);
    pack(Packer::bear, [565.0, -34.0, 0.0], 14.0);
    Ok(Space::new(matters, packer.bodies)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn everything_fits_on_the_belt() {
        let space = belt().unwrap();
        println!("{} bodies", space.bodies.len());
        let mut most = 0;
        for i in 0..20_000 {
            let part = |by: f64| (f64::from(i) * by).fract();
            let from = [part(0.7549) * BELT, -0.5, 0.0];
            let to = [from[0], 0.4, (part(0.5698) - 0.5) * 0.7];
            let along = [0.0, to[1] - from[1], to[2]];
            let crossed = |body: &&Body| body.crossed(from, along).is_some();
            most = most.max(space.bodies.iter().filter(crossed).count());
        }
        println!("up to {most} on a line");
        assert!(most <= 64);
        // Nothing sticks out at the ends, where the belt begins again.
        for x in [0.0, BELT] {
            let open = space.thickness([x, -0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0]);
            assert!(open[1..].iter().all(|v| *v == 0.0), "{open:?}");
        }
    }
}
