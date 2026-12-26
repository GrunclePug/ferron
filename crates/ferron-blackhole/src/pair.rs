//! Space and time around two black holes that move, and light in it.
//!
//! The metric is that of Combi and Ressler (2024): flat, plus what each hole adds to it on its own
//! in the coordinates of Kerr and Schild, seen from a frame that the hole flies through,
//!
//! ```text
//! g = η + f₁ l₁ l₁ + f₂ l₂ l₂        with f = 2 m r³ / (r⁴ + (a·X)²)
//! ```
//!
//! and `l` along the light that falls into the hole. One hole that moves evenly solves Einstein's
//! equations exactly like this. Two don't: how far off it is, `tests/pair.rs` measures.
//!
//! Its inverse is short, because `l₁` and `l₂` are light: with `s = l₁·l₂`,
//!
//! ```text
//! g⁻¹ = η - (f₁ L₁L₁ + f₂ L₂L₂ - f₁ f₂ s (L₁L₂ + L₂L₁)) / (1 - f₁ f₂ s²)
//! ```
//!
//! So a path of light needs no more than the change of `f` and `l` with the place, which is a formula
//! too. Where `f₁ f₂ s²` reaches 1, between two holes that nearly touch, the sum of two holes is no
//! space and time any more. No light comes from there.

use glam::{DMat4, DVec3, DVec4};

/// One of the holes at one moment. Places are in flat coordinates around the middle of all mass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hole {
    pub mass: f64,
    /// Angular momentum over the mass. Shorter than the mass, but for the halves of a hole that two
    /// have become.
    pub spin: DVec3,
    pub place: DVec3,
    pub speed: DVec3,
    /// Light that gets closer than this radius doesn't come back.
    pub closest: f64,
}

/// What one hole adds to flat space at a place.
struct Own {
    /// `f`, and how it changes from place to place at one moment.
    strength: f64,
    slope: DVec3,
    /// `l`, with its index down: time first.
    way: DVec4,
}

impl Hole {
    /// A hole on its own.
    pub fn new(mass: f64, spin: DVec3, place: DVec3, speed: DVec3) -> Self {
        Self {
            mass,
            spin,
            place,
            speed,
            closest: closest(mass, spin),
        }
    }

    /// How much slower its clocks go.
    fn gamma(&self) -> f64 {
        1.0 / libm::sqrt(1.0 - self.speed.length_squared())
    }

    /// Longer along the way that the hole flies.
    fn stretched(&self, x: DVec3) -> DVec3 {
        let gamma = self.gamma();
        x + self.speed * (gamma * gamma / (gamma + 1.0) * self.speed.dot(x))
    }

    /// From the middle of the hole to a place, for somebody who flies with it.
    pub fn to(&self, place: DVec3) -> DVec3 {
        self.stretched(place - self.place)
    }

    /// The radius of Boyer and Lindquist around the hole.
    pub fn radius(&self, to: DVec3) -> f64 {
        radius(self.spin, to)
    }

    /// A vector with its index down, for somebody who flies with the hole.
    pub fn at_rest(&self, down: DVec4) -> DVec4 {
        let (time, space) = split(down);
        let gamma = self.gamma();
        let along = self.speed.dot(space);
        join(
            gamma * (time + along),
            self.stretched(space) + self.speed * (gamma * time),
        )
    }

    /// The other way round.
    fn flying(&self, down: DVec4) -> DVec4 {
        let (time, space) = split(down);
        let gamma = self.gamma();
        join(
            gamma * (time - self.speed.dot(space)),
            self.stretched(space) - self.speed * (gamma * time),
        )
    }

    fn own(&self, place: DVec3) -> Own {
        let (to, a) = (self.to(place), self.spin);
        let r = self.radius(to);
        let along = a.dot(to);
        let below = r * r * r * r + along * along;
        let strength = 2.0 * self.mass * r * r * r / below;
        let slope = radius_slope(a, to, r) * (3.0 / r - 4.0 * r * r * r / below)
            - a * (2.0 * along / below);
        Own {
            strength,
            slope: self.stretched(slope * strength),
            way: self.flying(join(1.0, inwards(a, to, r))),
        }
    }

    /// How `l` changes with the place at one moment: that of its product with `with`, a vector with
    /// its index down.
    fn way_slope(&self, place: DVec3, with: DVec4) -> DVec3 {
        let (to, a) = (self.to(place), self.spin);
        let r = self.radius(to);
        let (_, k) = split(self.at_rest(with));
        let along = a.dot(to);
        let below = 1.0 / (r * r + a.length_squared());
        let down = radius_slope(a, to, r);
        let whole = inwards(a, to, r).dot(k);
        let slope = down * (to.dot(k) - along * a.dot(k) / (r * r) - 2.0 * r * whole) + k * r
            - k.cross(a)
            + a * (a.dot(k) / r);
        self.stretched(slope * below)
    }
}

/// Light around a hole that gets closer than this doesn't come back: halfway from the horizon to
/// the closest orbit of light.
pub fn closest(mass: f64, spin: DVec3) -> f64 {
    let spin = (spin.length() / mass).min(1.0);
    let horizon = 1.0 + libm::sqrt(1.0 - spin * spin);
    let orbit = 2.0 * (1.0 + libm::cos(libm::acos(-spin) / 1.5));
    0.5 * mass * (horizon + orbit)
}

/// The radius of Boyer and Lindquist: `r⁴ - (X² - a²) r² - (a·X)² = 0`.
fn radius(a: DVec3, to: DVec3) -> f64 {
    let along = a.dot(to);
    let wide = to.length_squared() - a.length_squared();
    let root = libm::sqrt(wide * wide + 4.0 * along * along);
    if wide > 0.0 {
        libm::sqrt(0.5 * (wide + root))
    } else {
        // Without the loss of digits.
        libm::sqrt((2.0 * along * along / (root - wide).max(1e-300)).max(1e-300))
    }
}

/// How the radius changes with the place.
fn radius_slope(a: DVec3, to: DVec3, r: f64) -> DVec3 {
    let along = a.dot(to);
    let wide = to.length_squared() - a.length_squared();
    (to * (r * r) + a * along) / (r * (2.0 * r * r - wide))
}

/// The part of `l` in space, for somebody who flies with the hole.
fn inwards(a: DVec3, to: DVec3, r: f64) -> DVec3 {
    (to * r - a.cross(to) + a * (a.dot(to) / r)) / (r * r + a.length_squared())
}

fn split(four: DVec4) -> (f64, DVec3) {
    (four.x, DVec3::new(four.y, four.z, four.w))
}

fn join(time: f64, space: DVec3) -> DVec4 {
    DVec4::new(time, space.x, space.y, space.z)
}

/// Move the index of a vector in flat space up or down.
pub fn flip(four: DVec4) -> DVec4 {
    DVec4::new(-four.x, four.y, four.z, four.w)
}

/// The metric of two holes, for vectors with their index up: time, then the three directions.
pub fn metric(holes: &[Hole; 2], place: DVec3) -> DMat4 {
    let mut metric = DMat4::from_diagonal(DVec4::new(-1.0, 1.0, 1.0, 1.0));
    for hole in holes {
        let Own { strength, way, .. } = hole.own(place);
        metric += DMat4::from_cols(way * way.x, way * way.y, way * way.z, way * way.w) * strength;
    }
    metric
}

/// How much is left of space and time between both holes: 1 far from them, and 0 where their sum
/// makes no sense any more.
pub fn sound(holes: &[Hole; 2], place: DVec3) -> f64 {
    let [one, two] = [holes[0].own(place), holes[1].own(place)];
    let s = flip(one.way).dot(two.way);
    1.0 - one.strength * two.strength * s * s
}

/// How light moves at one moment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rates {
    /// The momentum in time that belongs to that in space, with its index down.
    pub energy: f64,
    /// Change of the place and of the momentum in one unit of time.
    pub place: DVec3,
    pub momentum: DVec3,
}

/// How light with this momentum (index down) moves. `None` where there is no space and time.
pub fn rates(holes: &[Hole; 2], place: DVec3, momentum: DVec3) -> Option<Rates> {
    let [one, two] = [holes[0].own(place), holes[1].own(place)];
    let (f1, f2) = (one.strength, two.strength);
    let (up1, up2) = (flip(one.way), flip(two.way));
    let s = up1.dot(two.way);
    let left = 1.0 - f1 * f2 * s * s;
    if left < 0.01 {
        return None;
    }
    let mixed = f1 * f2 * s;
    // The momentum in time from g⁻¹(p, p) = 0.
    let flat = join(0.0, momentum);
    let (a1, a2) = (up1.dot(flat), up2.dot(flat));
    let square =
        |a: f64, b: f64, c: f64, d: f64| (f1 * a * c + f2 * b * d - mixed * (a * d + b * c)) / left;
    let tt = -1.0 - square(up1.x, up2.x, up1.x, up2.x);
    let ti = -square(up1.x, up2.x, a1, a2);
    let ii = momentum.length_squared() - square(a1, a2, a1, a2);
    // Light flies on into the future.
    let ahead = libm::sqrt((ti * ti - tt * ii).max(0.0));
    let energy = (ahead - ti) / tt;
    let down = join(energy, momentum);
    let (a, b) = (up1.dot(down), up2.dot(down));
    let up = flip(down) - (up1 * (f1 * a - mixed * b) + up2 * (f2 * b - mixed * a)) / left;

    // How (f₁ a² + f₂ b² - 2 f₁ f₂ s a b) / left changes with each of its parts.
    let whole = square(a, b, a, b);
    let cross = whole * s * s - 2.0 * s * a * b;
    let by_f1 = (a * a + f2 * cross) / left;
    let by_f2 = (b * b + f1 * cross) / left;
    let by_a = 2.0 * (f1 * a - mixed * b) / left;
    let by_b = 2.0 * (f2 * b - mixed * a) / left;
    let by_s = 2.0 * f1 * f2 * (whole * s - a * b) / left;
    let slope = one.slope * by_f1
        + two.slope * by_f2
        + holes[0].way_slope(place, down * by_a + two.way * by_s)
        + holes[1].way_slope(place, down * by_b + one.way * by_s);
    let (_, way) = split(up);
    Some(Rates {
        energy,
        place: way / up.x,
        momentum: slope * (0.5 / up.x),
    })
}

/// Light with so much momentum for one unit of energy far away clings to a horizon on the way back,
/// also to one around both holes. Light that gets away has at most a fifth of it, at the closest
/// orbit around a hole with a spin of 0.95.
pub const LOST: f64 = 60.0;

/// Light on its way: where it is and when, and its momentum with the index down.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Beam {
    pub time: f64,
    pub place: DVec3,
    pub momentum: DVec3,
}

/// A flat disk around a hole.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Disk {
    /// Its gas turns around this.
    pub axis: DVec3,
    /// The last stable orbit.
    pub inner: f64,
    pub outer: f64,
}

/// Where light went through the plane of a disk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Crossing {
    /// Which of the holes the disk belongs to.
    pub hole: usize,
    pub radius: f64,
    /// Frequency that the gas there sends out what arrives with 1.
    pub frequency: f64,
    /// Cosine of the angle between the light and the axis, for the gas.
    pub up: f64,
}

/// Where light came from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Origin {
    /// A direction of the sky, and its frequency there, for what `-momentum` in time is at the eye.
    Sky { direction: DVec3, energy: f64 },
    /// One of the holes, or the place between them that is none.
    Dark,
}

impl Beam {
    /// Follow light back until it is `far` from everything or lost. `holes` says where they are at
    /// a time. Steps are `stride` times the distance to the closer hole.
    pub fn back(self, holes: impl Fn(f64) -> [Hole; 2], far: f64, stride: f64) -> Origin {
        self.back_through(holes, |_| None, far, stride).0
    }

    /// The same, with all places on the way where it went through one of the disks, as they were
    /// then.
    pub fn back_through(
        mut self,
        holes: impl Fn(f64) -> [Hole; 2],
        disks: impl Fn(f64) -> Option<[Disk; 2]>,
        far: f64,
        stride: f64,
    ) -> (Origin, Vec<(Crossing, Disk)>) {
        let mut found = Vec::new();
        let mut now = holes(self.time);
        loop {
            let near = now.map(|hole| hole.to(self.place));
            let lost = |index: usize| now[index].radius(near[index]) < now[index].closest;
            if lost(0) || lost(1) || self.momentum.length() > LOST {
                return (Origin::Dark, found);
            }
            let Some(one) = rates(&now, self.place, self.momentum) else {
                return (Origin::Dark, found);
            };
            if self.place.length() > far && one.place.dot(self.place) < 0.0 {
                let (mass, momentum) = (now[0].mass + now[1].mass, self.momentum);
                let origin = Origin::Sky {
                    direction: outside(mass, self.place, momentum / one.energy),
                    energy: -one.energy,
                };
                return (origin, found);
            }
            let step = -stride * near[0].length().min(near[1].length());
            let middle = holes(self.time + 0.5 * step);
            let then = holes(self.time + step);
            let next = |holes: &[Hole; 2], from: &Rates, part: f64| {
                let place = self.place + from.place * (step * part);
                rates(holes, place, self.momentum + from.momentum * (step * part))
            };
            let all = (|| {
                let two = next(&middle, &one, 0.5)?;
                let three = next(&middle, &two, 0.5)?;
                Some([one, two, three, next(&then, &three, 1.0)?])
            })();
            let Some([one, two, three, four]) = all else {
                return (Origin::Dark, found);
            };
            let before = self;
            self.place += (one.place + (two.place + three.place) * 2.0 + four.place) * (step / 6.0);
            self.momentum += (one.momentum + (two.momentum + three.momentum) * 2.0 + four.momentum)
                * (step / 6.0);
            self.time += step;
            now = then;
            if let Some(disks) = disks(before.time) {
                // The whole step again, ever shorter, until it ends on the disk.
                let part = |part: f64| before.along([&one, &four], &self, part);
                for (index, disk) in disks.iter().enumerate() {
                    let above =
                        |beam: &Self| disk.axis.dot(beam.place - holes(beam.time)[index].place);
                    let (mut low, mut high) = (0.0, 1.0);
                    if above(&before) * above(&self) > 0.0 {
                        continue;
                    }
                    for _ in 0..40 {
                        let middle = 0.5 * (low + high);
                        if above(&before) * above(&part(middle)) > 0.0 {
                            low = middle;
                        } else {
                            high = middle;
                        }
                    }
                    let there = part(low);
                    let crossing = there.crossing(&holes(there.time), index, disk);
                    found.extend(crossing.map(|crossing| (crossing, *disk)));
                }
            }
        }
    }
    /// Between this and `end`, which is one step later, on a curve with the right rates at both.
    fn along(&self, rates: [&Rates; 2], end: &Self, t: f64) -> Self {
        let step = end.time - self.time;
        let curve = |start: DVec3, end: DVec3, a: DVec3, b: DVec3| {
            let (a, b, apart) = (a * step, b * step, end - start);
            let (bend, lean) = (a + b - apart * 2.0, apart * 3.0 - a * 2.0 - b);
            start + (a + (lean + bend * t) * t) * t
        };
        let [one, two] = rates;
        Self {
            time: self.time + step * t,
            place: curve(self.place, end.place, one.place, two.place),
            momentum: curve(self.momentum, end.momentum, one.momentum, two.momentum),
        }
    }

    /// What the gas of a disk makes of light that goes through it here, if the disk reaches so far.
    fn crossing(&self, holes: &[Hole; 2], index: usize, disk: &Disk) -> Option<Crossing> {
        let hole = &holes[index];
        let to = hole.to(self.place);
        let radius = hole.radius(to);
        if !(disk.inner..disk.outer).contains(&radius) {
            return None;
        }
        let energy = rates(holes, self.place, self.momentum)?.energy;
        let (time, space) = split(hole.at_rest(join(energy, self.momentum)));
        // It circles its own hole as if there were no other.
        let part = radius / hole.mass;
        let spin = hole.spin.dot(disk.axis) / hole.mass;
        let omega = 1.0 / (hole.mass * (part * libm::sqrt(part) + spin));
        let speed = disk.axis.cross(to) * omega;
        let pull = 2.0 * hole.mass / radius;
        let more = 1.0 + inwards(hole.spin, to, radius).dot(speed);
        let clock = libm::sqrt(1.0 - speed.length_squared() - pull * more * more);
        let frequency = -(time + space.dot(speed)) / clock;
        Some(Crossing {
            hole: index,
            radius,
            frequency,
            up: (space.dot(disk.axis) / frequency).abs(),
        })
    }
}

/// Where on the sky light comes from that is at `place`. `way` is the opposite of its momentum, for
/// an energy of one. So far out there is only one mass, and it bends light a little: this is the first part of
/// a series in `mass / distance`.
fn outside(mass: f64, place: DVec3, way: DVec3) -> DVec3 {
    let r = place.length();
    let round = place.cross(way);
    let b = round.length();
    let out = place / r;
    if b < 1e-9 * r {
        return out;
    }
    let sin = (b / r).min(1.0);
    let cos = libm::sqrt(1.0 - sin * sin);
    let bend = mass / b * ((1.0 + cos * cos) / cos.max(1e-3) - 2.0);
    let (sin, cos) = libm::sincos(libm::asin(sin) - bend);
    let ahead = (round / b).cross(out);
    out * cos + ahead * sin
}

/// Somebody who looks at two holes: how they move, and their three directions, all with the index
/// up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Watcher {
    pub time: f64,
    pub place: DVec3,
    pub velocity: DVec4,
    pub right: DVec4,
    pub up: DVec4,
    pub ahead: DVec4,
    /// The metric where they are.
    pub metric: DMat4,
}

impl Watcher {
    /// Somebody who stays at a place and looks at the middle between the holes, with `z` up.
    /// `None` too close to a hole, where nobody can stay.
    pub fn at_rest(holes: &[Hole; 2], time: f64, place: DVec3) -> Option<Self> {
        let metric = metric(holes, place);
        let ahead = (-place).normalize();
        let right = ahead.cross(DVec3::Z).normalize();
        let mut frame = [
            DVec4::X,
            join(0.0, ahead),
            join(0.0, right.cross(ahead)),
            join(0.0, right),
        ];
        for index in 0..4 {
            let mut vector = frame[index];
            for (earlier, sign) in frame[..index].iter().zip([-1.0, 1.0, 1.0]) {
                vector -= *earlier * (sign * (metric * vector).dot(*earlier));
            }
            let square = (metric * vector).dot(vector) * if index == 0 { -1.0 } else { 1.0 };
            if square <= 0.0 {
                return None;
            }
            frame[index] = vector / libm::sqrt(square);
        }
        let [velocity, ahead, up, right] = frame;
        Some(Self {
            time,
            place,
            velocity,
            right,
            up,
            ahead,
            metric,
        })
    }

    /// The light of frequency 1 that reaches them from the direction `(right, up, ahead)`.
    pub fn sees(&self, direction: DVec3) -> Beam {
        let to = direction.normalize();
        let from = self.right * to.x + self.up * to.y + self.ahead * to.z;
        let (_, momentum) = split(self.metric * (self.velocity - from));
        Beam {
            time: self.time,
            place: self.place,
            momentum,
        }
    }
}
