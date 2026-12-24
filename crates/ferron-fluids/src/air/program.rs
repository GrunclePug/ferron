//! Writes the WGSL of the airflow solver.
//!
//! A cell has a number for each of the `3^DIM` directions, and nearly everything it does with
//! them is a sum over some of them. Loops over small arrays are slow on some GPUs, so this
//! writes out every term instead. It is the same code for 2D and 3D.
//!
//! Direction `i` moves by `i % 3 - 1` cells along x, `i / 3 % 3 - 1` along y and so on, so the
//! opposite of `i` is `Q - 1 - i`, and the one in the middle stays where it is.

use std::fmt::Write as _;

use ferron_core::Dim;
use ferron_gpu::prelude;

use super::{Collision, Storage};
use crate::solids::SOURCE;

const AXIS: [&str; 3] = ["x", "y", "z"];

/// The directions of a lattice.
#[derive(Clone, Copy)]
pub struct Lattice {
    pub axes: usize,
}

impl Lattice {
    pub const fn count(self) -> usize {
        3_usize.pow(self.axes as u32)
    }

    /// The direction that stands still.
    const fn middle(self) -> usize {
        self.count() / 2
    }

    const fn opposite(self, i: usize) -> usize {
        self.count() - 1 - i
    }

    /// How far a direction moves along an axis.
    fn along(self, i: usize, axis: usize) -> i32 {
        (i / 3_usize.pow(axis as u32) % 3) as i32 - 1
    }

    /// How much of still air moves in a direction.
    fn weight(self, i: usize) -> f64 {
        (0..self.axes)
            .map(|axis| {
                if self.along(i, axis) == 0 {
                    2.0 / 3.0
                } else {
                    1.0 / 6.0
                }
            })
            .product()
    }

    /// Direction `i` as a WGSL vector.
    fn vector(self, i: usize) -> String {
        let parts: Vec<_> = (0..self.axes)
            .map(|axis| format!("{}.0", self.along(i, axis)))
            .collect();
        format!("Vec({})", parts.join(", "))
    }
}

/// A sum of the variables `name<i>`, with a sign or a factor each.
fn sum(terms: impl Iterator<Item = (i32, String)>) -> String {
    let mut out = String::new();
    for (sign, name) in terms {
        match (sign, out.is_empty()) {
            (0, _) => {}
            (1, true) => out += &name,
            (1, false) => write!(out, " + {name}").expect("a String takes everything"),
            (-1, _) => write!(out, " - {name}").expect("a String takes everything"),
            (_, true) => write!(out, "{sign}.0 * {name}").expect("a String takes everything"),
            _ => write!(out, " + {sign}.0 * {name}").expect("a String takes everything"),
        }
    }
    if out.is_empty() { "0.0".into() } else { out }
}

/// The whole shader.
pub fn source<D: Dim>(
    collision: Collision,
    storage: Storage,
    eddies: bool,
    outside_push: bool,
    free: bool,
) -> String {
    let lattice = Lattice { axes: D::AXES };
    let parts = &"xyz"[..D::AXES];
    let mut out = prelude::<D>();
    let store = match storage {
        Storage::Full => include_str!("shaders/full.wgsl"),
        Storage::Half => include_str!("shaders/half.wgsl"),
    };
    write!(
        out,
        "const Q: u32 = {}u;\nalias Populations = array<f32, Q>;\n\
         fn own_place(place: vec3<u32>) -> UVec {{\n    return place.{parts};\n}}\n\
         fn side_speed(side: u32) -> Vec {{\n    return air.sides[side].{parts};\n}}\n",
        lattice.count(),
    )
    .expect("a String takes everything");
    out += include_str!("shaders/air.wgsl");
    out += SOURCE;
    out += if free {
        include_str!("shaders/free.wgsl")
    } else {
        "\n// No body is moved by the air.\nfn is_free(body: u32) -> bool {\n    return false;\n}\n\
         fn sums_of(body: u32) -> u32 {\n    return 12u * body;\n}\n\
         fn told_at(body: u32, place: Vec) -> Vec {\n    return motion_at(body, place);\n}\n\
         fn changed_at(body: u32, place: Vec) -> Vec {\n    return Vec(0.0);\n}\n\
         fn note(n: u32) {\n}\n"
    };
    let push = if outside_push {
        "    let place = flow_place(at) / (DIM + 1u) * DIM;\n    var push: Vec;\n    \
         for (var axis = 0u; axis < DIM; axis++) {\n        \
         push[axis] = pushes[place + axis] * air.units.w;\n    }\n    return push;"
    } else {
        "    return Vec(0.0);"
    };
    write!(
        out,
        "\n// What the caller pushes a cell with.\nfn push_outside(at: UVec) -> Vec {{\n{push}\n}}\n"
    )
    .expect("a String takes everything");
    out += store;
    out += &lattice.places();
    out += &lattice.load();
    out += &lattice.save();
    out += &lattice.solids(free);
    out += &lattice.sides();
    out += &lattice.moments();
    out += &lattice.equilibrium();
    if collision == Collision::Sharp {
        out += include_str!("shaders/sharp.wgsl");
    }
    out += &lattice.collide(collision, eddies);
    out += &lattice.shapes();
    out
}

impl Lattice {
    /// Directions after the middle, each of which stands for itself and its opposite.
    fn pairs(self) -> impl Iterator<Item = (usize, usize)> {
        (self.middle() + 1..self.count()).map(move |i| (i, self.opposite(i)))
    }

    /// The cell next to `at` in every direction after the middle.
    fn places(self) -> String {
        let mut out = String::from(
            "\n// The cells ahead, in the directions after the middle.\n\
             fn ahead(at: UVec) -> array<u32, Q> {\n    var next: array<u32, Q>;\n",
        );
        let mut step = "1u".to_owned();
        for (axis, name) in AXIS.iter().enumerate().take(self.axes) {
            // Along the last axis all of these only go up.
            writeln!(
                out,
                "    let {name} = steps(at.{name}, air.cells.{name}, {step});"
            )
            .expect("a String takes everything");
            step = if axis == 0 {
                "air.cells.x".into()
            } else {
                "air.cells.x * air.cells.y".into()
            };
        }
        for (i, _) in self.pairs() {
            let parts: Vec<_> = (0..self.axes)
                .map(|axis| {
                    let part = ["x", "y", "z"][(self.along(i, axis) + 1) as usize];
                    format!("{}.{part}", AXIS[axis])
                })
                .collect();
            writeln!(out, "    next[{i}] = {};", parts.join(" + "))
                .expect("a String takes everything");
        }
        out + "    return next;\n}\n"
    }

    /// Take the populations that have arrived at a cell. A pair of opposite directions uses one
    /// slot of this cell and one of the cell ahead, and swaps their roles with every step.
    fn load(self) -> String {
        let mut out = String::from(
            "\n// What has arrived at cell `n`, as if there were no walls.\n\
             fn load(n: u32, next: ptr<function, array<u32, Q>>) -> Populations {\n    \
             var f: Populations;\n",
        );
        let middle = self.middle();
        writeln!(out, "    f[{middle}] = take({middle}u, n);").expect("a String takes everything");
        out += "    if air.inner.w == 1u {\n";
        for odd in [true, false] {
            for (i, o) in self.pairs() {
                let (own, other) = if odd { (i, o) } else { (o, i) };
                writeln!(out, "        f[{i}] = take({own}u, n);")
                    .and_then(|()| writeln!(out, "        f[{o}] = take({other}u, (*next)[{i}]);"))
                    .expect("a String takes everything");
            }
            out += if odd { "    } else {\n" } else { "    }\n" };
        }
        out + "    return f;\n}\n"
    }

    fn save(self) -> String {
        let mut out = String::from(
            "\n// Send populations on their way from cell `n`.\n\
             fn save(n: u32, next: ptr<function, array<u32, Q>>, f: ptr<function, Populations>) {\n",
        );
        let middle = self.middle();
        writeln!(out, "    give({middle}u, n, (*f)[{middle}]);")
            .expect("a String takes everything");
        out += "    if air.inner.w == 1u {\n";
        for odd in [true, false] {
            for (i, o) in self.pairs() {
                let (own, other) = if odd { (i, o) } else { (o, i) };
                writeln!(out, "        give({other}u, (*next)[{i}], (*f)[{i}]);")
                    .and_then(|()| writeln!(out, "        give({own}u, n, (*f)[{o}]);"))
                    .expect("a String takes everything");
            }
            out += if odd { "    } else {\n" } else { "    }\n" };
        }
        out += "}\n\n// Put them where cell `n` finds them in this step.\n\
             fn arrive(n: u32, next: ptr<function, array<u32, Q>>, f: ptr<function, Populations>) {\n";
        writeln!(out, "    give({middle}u, n, (*f)[{middle}]);")
            .expect("a String takes everything");
        out += "    if air.inner.w == 1u {\n";
        for odd in [true, false] {
            for (i, o) in self.pairs() {
                let (own, other) = if odd { (i, o) } else { (o, i) };
                writeln!(out, "        give({own}u, n, (*f)[{i}]);")
                    .and_then(|()| {
                        writeln!(out, "        give({other}u, (*next)[{i}], (*f)[{o}]);")
                    })
                    .expect("a String takes everything");
            }
            out += if odd { "    } else {\n" } else { "    }\n" };
        }
        out + "}\n"
    }

    /// Where a cell sent its part of direction `i` in the last step, if a wall or a side of the
    /// box is there: in the slot that the other side would have read.
    fn sent(self, i: usize, own: &str, ahead: &str) -> String {
        let o = self.opposite(i);
        let place = if i > o { ahead } else { own };
        format!("take(select({o}u, {i}u, odd), {place})")
    }

    /// Everything about solid cells that depends on the direction.
    fn solids(self, free: bool) -> String {
        let mut into = String::from(
            "\n// What comes back from solid cells.\n\
             fn from_solids(n: u32, at: UVec, next: ptr<function, array<u32, Q>>, \
             f: ptr<function, Populations>, solid: u32, keep: bool) {\n    \
             let odd = air.inner.w == 1u;\n    let here = distance_of(solid);\n    \
             let place = Vec(at);\n",
        );
        let mut out = String::from(
            "\n// Get what goes to solid cells ready to come back.\n\
             fn to_solids(at: UVec, next: ptr<function, array<u32, Q>>, \
             f: ptr<function, Populations>, solid: u32) {\n    \
             let here = distance_of(solid);\n    let place = Vec(at);\n",
        );
        let mut touch = String::from(
            "\n// What `from_solids` does to free bodies.\n\
             fn touch_solids(n: u32, at: UVec, next: ptr<function, array<u32, Q>>, \
             f: ptr<function, Populations>, solid: u32) {\n    \
             let odd = air.inner.w == 1u;\n    let here = distance_of(solid);\n    \
             let place = Vec(at);\n",
        );
        for (i, o) in self.pairs() {
            let (to, away) = (self.vector(i), self.vector(o));
            let weight = self.weight(i);
            let look = format!(
                "    {{\n        let a = solids[(*next)[{i}]];\n        \
                 let b = solids[place_of(IVec(at) + I{away_i})];\n",
                away_i = away.replace(".0", "")
            );
            into += &look;
            write!(
                into,
                "        let tight = is_solid(a) && is_solid(b);\n        \
                 if is_solid(a) {{\n            \
                 (*f)[{o}] = back(place, {to}, {weight:?}, here, a, tight, {}, (*f)[{i}], keep);\n        \
                 }}\n        if is_solid(b) {{\n            \
                 (*f)[{i}] = back(place, {away}, {weight:?}, here, b, tight, {}, (*f)[{o}], keep);\n        \
                 }}\n    }}\n",
                self.sent(i, "n", &format!("(*next)[{i}]")),
                self.sent(o, "n", &format!("(*next)[{i}]")),
            )
            .expect("a String takes everything");
            touch += &look;
            write!(
                touch,
                "        let tight = is_solid(a) && is_solid(b);\n        \
                 if is_solid(a) {{\n            \
                 touch(place, {to}, {weight:?}, here, a, tight, {}, (*f)[{i}]);\n        \
                 }}\n        if is_solid(b) {{\n            \
                 touch(place, {away}, {weight:?}, here, b, tight, {}, (*f)[{o}]);\n        \
                 }}\n    }}\n",
                self.sent(i, "n", &format!("(*next)[{i}]")),
                self.sent(o, "n", &format!("(*next)[{i}]")),
            )
            .expect("a String takes everything");
            out += &look;
            write!(
                out,
                "        if is_solid(a) && !is_solid(b) {{\n            \
                 (*f)[{i}] = turned(place, {to}, {weight:?}, here, a, (*f)[{i}], (*f)[{o}]);\n        \
                 }}\n        if is_solid(b) && !is_solid(a) {{\n            \
                 (*f)[{o}] = turned(place, {away}, {weight:?}, here, b, (*f)[{o}], (*f)[{i}]);\n        \
                 }}\n    }}\n",
            )
            .expect("a String takes everything");
        }
        let mut all = into + "}\n" + &out + "}\n";
        if free {
            all += &touch;
            all += "}\n";
        }
        all
    }

    /// The directions that go out through a side of the box.
    fn outwards(self, axis: usize, high: bool) -> impl Iterator<Item = usize> {
        let way = if high { 1 } else { -1 };
        (0..self.count()).filter(move |i| self.along(*i, axis) == way)
    }

    /// Everything about the sides of the box. What a cell sends through a side goes to a layer
    /// of cells that hold no air, and stays there.
    fn sides(self) -> String {
        let mut out = String::from(
            "\n// What comes in from the sides of the box.\n\
             fn from_sides(n: u32, at: UVec, next: ptr<function, array<u32, Q>>, \
             f: ptr<function, Populations>, keep: bool) {\n    \
             let odd = air.inner.w == 1u;\n    var open = 0u;\n    var side = 0u;\n",
        );
        let sides: Vec<_> = (0..self.axes)
            .flat_map(|axis| [(axis, false), (axis, true)])
            .collect();
        let check = |axis: usize, high: bool| {
            let a = AXIS[axis];
            if high {
                format!("at.{a} + 1u == air.inner.{a}")
            } else {
                format!("at.{a} == 0u")
            }
        };
        for &(axis, high) in &sides {
            let side = 2 * axis + usize::from(high);
            writeln!(
                out,
                "    if {} {{\n        if passes({side}u) {{\n            open += 1u;\n            \
                 side = {side}u;\n        }} else if side_kind({side}u) == WALL {{\n            \
                 let wall = side_speed({side}u);",
                check(axis, high)
            )
            .expect("a String takes everything");
            for i in self.outwards(axis, high) {
                writeln!(
                    out,
                    "            (*f)[{}] = {} - {:?} * dot({}, wall);",
                    self.opposite(i),
                    self.sent(i, "n", &format!("(*next)[{i}]")),
                    6.0 * self.weight(i),
                    self.vector(i),
                )
                .expect("a String takes everything");
            }
            out += "        }\n    }\n";
        }
        for &(axis, high) in &sides {
            let side = 2 * axis + usize::from(high);
            writeln!(
                out,
                "    if {} && side_kind({side}u) == SLIP {{\n        slide{side}(at, f);\n    }}",
                check(axis, high)
            )
            .expect("a String takes everything");
        }
        out += "    if open == 1u {\n        switch side {\n";
        for side in 0..sides.len() {
            writeln!(
                out,
                "            case {side}u: {{\n                open{side}(at, f, keep);\n            }}"
            )
            .expect("a String takes everything");
        }
        out += "            default: {}\n        }\n    } else if open > 1u {\n        \
                *f = corner(at, f, keep);\n    }\n}\n";
        for &(axis, high) in &sides {
            out += &self.slide(axis, high);
            out += &self.open(axis, high);
        }
        out
    }

    /// A side that air slides along: what goes out comes back in like light from a mirror.
    fn slide(self, axis: usize, high: bool) -> String {
        let side = 2 * axis + usize::from(high);
        let mut out = format!(
            "\nfn slide{side}(at: UVec, f: ptr<function, Populations>) {{\n    \
             let odd = air.inner.w == 1u;\n"
        );
        for i in self.outwards(axis, high) {
            // The direction that comes in, and the cell that sent it on its way to the side.
            let back = if high { -1 } else { 1 };
            let m = (i as i32 + 2 * back * 3_i32.pow(axis as u32)) as usize;
            let from: Vec<_> = (0..self.axes)
                .map(|a| {
                    if a == axis {
                        "0".to_owned()
                    } else {
                        (-self.along(i, a)).to_string()
                    }
                })
                .collect();
            let whole = |i: usize| self.vector(i).replace(".0", "");
            // In a corner it comes back the way it went.
            let corner = self.opposite(m);
            writeln!(
                out,
                "    {{\n        let sender = IVec(at) + IVec({});\n        \
                 if inside(sender) {{\n            (*f)[{m}] = {};\n        }} else {{\n            \
                 (*f)[{m}] = {};\n        }}\n    }}",
                from.join(", "),
                self.sent(
                    i,
                    "place_of(sender)",
                    &format!("place_of(sender + I{})", whole(i))
                ),
                self.sent(
                    corner,
                    "place_of(IVec(at))",
                    &format!("place_of(IVec(at) + I{})", whole(corner))
                ),
            )
            .expect("a String takes everything");
        }
        out + "}\n"
    }

    /// A side that air flows through.
    fn open(self, axis: usize, high: bool) -> String {
        let side = 2 * axis + usize::from(high);
        let a = AXIS[axis];
        let way = if high { "" } else { "-" };
        let known = (0..self.count()).filter_map(|i| {
            let out = self.along(i, axis) * if high { 1 } else { -1 };
            (out >= 0).then(|| (1 + out, format!("(*f)[{i}]")))
        });
        let mut out = format!(
            "\nfn open{side}(at: UVec, f: ptr<function, Populations>, keep: bool) {{\n    \
             let known = {};\n    let still = Vec(",
            sum(known)
        );
        for other in 0..self.axes {
            let part = (0..self.count()).filter(|i| self.along(*i, axis) == 0);
            out += &if other == axis {
                "0.0".to_owned()
            } else {
                sum(part.map(|i| (self.along(i, other), format!("(*f)[{i}]"))))
            };
            out += ", ";
        }
        write!(
            out,
            ");\n    let goal = wanted(at, {side}u);\n    \
             let found = through(at, {side}u, known, {way}goal.{a});\n    \
             let rho = 1.0 + found.x;\n    \
             // The share of the momentum along the side that stays in its row of cells.\n    \
             let share = rho * (2.0 / 3.0 - found.y * found.y);\n    \
             var u = goal;\n    if side_kind({side}u) == OPEN {{\n        u = still / share;\n    }}\n    \
             u.{a} = 0.0;\n    let missing = 18.0 * (share * u - still);\n    \
             u.{a} = {way}found.y;\n    \
             if keep {{\n        remember(at, {side}u, found.x, u);\n    }}\n    let calm = steady(found.x, u);\n",
        )
        .expect("a String takes everything");
        for i in self.outwards(axis, high) {
            let o = self.opposite(i);
            writeln!(
                out,
                "    (*f)[{o}] = calm[{o}] + (*f)[{i}] - calm[{i}] + {:?} * dot({}, missing);",
                self.weight(i),
                self.vector(o),
            )
            .expect("a String takes everything");
        }
        out + "}\n"
    }

    /// Density and momentum.
    fn moments(self) -> String {
        let all = 0..self.count();
        let mut out = String::from(
            "\n// The momentum, and how much denser than usual it is.\n\
             fn totals(f: ptr<function, Populations>) -> Totals {\n    return Totals(",
        );
        out += &sum(all.clone().map(|i| (1, format!("(*f)[{i}]"))));
        out += ", Vec(";
        for axis in 0..self.axes {
            out += &sum(all
                .clone()
                .map(|i| (self.along(i, axis), format!("(*f)[{i}]"))));
            out += ", ";
        }
        out + "));\n}\n"
    }

    /// Still or steadily moving air. It is a product with a factor for each axis. What is
    /// returned is the difference from still air, without subtracting numbers that are alike.
    fn equilibrium(self) -> String {
        let mut out = String::from(
            "\n// Air that is `extra` denser than usual and moves with `u`, minus still air.\n\
             fn steady(extra: f32, u: Vec) -> Populations {\n    var f: Populations;\n",
        );
        for a in &AXIS[..self.axes] {
            // The factors of still air are 1/6, 2/3 and 1/6. `d` is the difference from those.
            writeln!(
                out,
                "    let d{a} = vec3(0.5 * u.{a} * (u.{a} - 1.0), -u.{a} * u.{a}, \
                 0.5 * u.{a} * (u.{a} + 1.0));\n    let p{a} = STILL + d{a};"
            )
            .expect("a String takes everything");
        }
        for i in 0..self.count() {
            let part = |axis: usize| ["x", "y", "z"][(self.along(i, axis) + 1) as usize];
            // product(p) - product(still) as a sum of differences.
            let mut product = format!("px.{}", part(0));
            let mut off = format!("dx.{}", part(0));
            let mut still = format!("STILL.{}", part(0));
            for (axis, a) in AXIS.iter().enumerate().take(self.axes).skip(1) {
                let c = part(axis);
                off = format!("({off}) * p{a}.{c} + {still} * d{a}.{c}");
                product = format!("{product} * p{a}.{c}");
                still = format!("{still} * STILL.{c}");
            }
            writeln!(out, "    f[{i}] = {off} + extra * ({product});")
                .expect("a String takes everything");
        }
        out + "    return f;\n}\n"
    }
}

/// Names of moments: how often each axis counts.
fn moment(powers: [usize; 3], axes: usize) -> String {
    let digits: String = powers[..axes].iter().map(usize::to_string).collect();
    format!("k{digits}")
}

impl Lattice {
    /// Every combination of powers 0, 1 and 2, in the order of the directions.
    fn powers(self, i: usize) -> [usize; 3] {
        std::array::from_fn(|axis| {
            if axis < self.axes {
                (self.along(i, axis) + 1) as usize
            } else {
                0
            }
        })
    }

    /// Turn populations into moments seen from the moving air, one axis at a time, or back. The
    /// still part is left out of all of them, which keeps the digits that matter. `K` is what it
    /// adds up to along a line.
    fn transform(self, back: bool) -> String {
        let mut out = String::new();
        let order: Vec<usize> = if back {
            (0..self.axes).collect()
        } else {
            (0..self.axes).rev().collect()
        };
        for axis in order {
            let stride = 3_usize.pow(axis as u32);
            let a = AXIS[axis];
            for i in (0..self.count()).filter(|i| (i / stride).is_multiple_of(3)) {
                let [low, mid, high] = [i, i + stride, i + 2 * stride];
                // Axes after this one hold moments already, the ones before still directions.
                let still: f64 = (0..self.axes)
                    .filter(|other| *other != axis)
                    .map(|other| {
                        let digit = i / 3_usize.pow(other as u32) % 3;
                        if other > axis {
                            [1.0, 0.0, 1.0 / 3.0][digit]
                        } else {
                            [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0][digit]
                        }
                    })
                    .product();
                if back {
                    writeln!(
                        out,
                        "    {{\n        let all = f[{low}] + {still:?};\n        \
                         let one = f[{mid}] + u.{a} * all;\n        \
                         let two = f[{high}] + 2.0 * u.{a} * f[{mid}] + u.{a} * u.{a} * all;\n        \
                         f[{mid}] = f[{low}] - two;\n        \
                         f[{low}] = 0.5 * (two - one);\n        \
                         f[{high}] = 0.5 * (two + one);\n    }}"
                    )
                } else {
                    writeln!(
                        out,
                        "    {{\n        let both = f[{high}] + f[{low}];\n        \
                         let way = f[{high}] - f[{low}];\n        \
                         let sum = both + f[{mid}];\n        \
                         let all = sum + {still:?};\n        \
                         f[{low}] = sum;\n        \
                         f[{mid}] = way - u.{a} * all;\n        \
                         f[{high}] = both - 2.0 * u.{a} * way + u.{a} * u.{a} * all;\n    }}"
                    )
                }
                .expect("a String takes everything");
            }
        }
        out
    }

    /// Let the populations of a cell collide.
    fn collide(self, collision: Collision, eddies: bool) -> String {
        let mut out = String::from(
            "\n// What the collisions in a cell make of `f`. `u` has half of `push` in it.\n\
             fn collide(start: ptr<function, Populations>, extra: f32, u: Vec, push: Vec, rate: f32) -> Populations {\n    \
             var f = *start;\n    let rho = 1.0 + extra;\n    var w = rate;\n",
        );
        match collision {
            Collision::OneRate | Collision::TwoRates => {
                // Without the half of the push that `u` has, which comes back below.
                out += "    let own = u - 0.5 * push;\n    \
                        let calm = steady(extra, own);\n    \
                        let pushed = steady(extra, own + push);\n";
                let middle = self.middle();
                if eddies {
                    out += "    w = slowed(w, rho, stress(start, own, extra));\n";
                }
                if collision == Collision::OneRate {
                    for i in 0..self.count() {
                        writeln!(
                            out,
                            "    f[{i}] += w * (calm[{i}] - f[{i}]) + pushed[{i}] - calm[{i}];"
                        )
                        .expect("a String takes everything");
                    }
                } else {
                    out += "    let v = 1.0 / (0.1875 / (1.0 / w - 0.5) + 0.5);\n";
                    writeln!(
                        out,
                        "    f[{middle}] += w * (calm[{middle}] - f[{middle}]) \
                         + pushed[{middle}] - calm[{middle}];"
                    )
                    .expect("a String takes everything");
                    for (i, o) in self.pairs() {
                        writeln!(
                            out,
                            "    {{\n        let a = calm[{i}] - f[{i}];\n        \
                             let b = calm[{o}] - f[{o}];\n        \
                             let even = 0.5 * w * (a + b);\n        \
                             let odd = 0.5 * v * (a - b);\n        \
                             f[{i}] += even + odd + pushed[{i}] - calm[{i}];\n        \
                             f[{o}] += even - odd + pushed[{o}] - calm[{o}];\n    }}"
                        )
                        .expect("a String takes everything");
                    }
                }
            }
            _ => {
                out += &self.transform(false);
                for i in 0..self.count() {
                    let name = moment(self.powers(i), self.axes);
                    writeln!(out, "    var {name} = f[{i}];").expect("a String takes everything");
                }
                out += &self.relax(collision, eddies);
                for i in 0..self.count() {
                    let name = moment(self.powers(i), self.axes);
                    writeln!(out, "    f[{i}] = {name};").expect("a String takes everything");
                }
                out += &self.transform(true);
            }
        }
        out += "    return f;\n}\n";
        if eddies && matches!(collision, Collision::OneRate | Collision::TwoRates) {
            out += &self.stress();
        }
        out
    }

    /// The part of the second moments that comes from shear, as a length.
    fn stress(self) -> String {
        let mut out = String::from(
            "\nfn stress(f: ptr<function, Populations>, u: Vec, extra: f32) -> f32 {\n    \
             let calm = steady(extra, u);\n    var squares = 0.0;\n",
        );
        for a in 0..self.axes {
            for b in a..self.axes {
                let part = sum((0..self.count()).map(|i| {
                    let sign = self.along(i, a) * self.along(i, b);
                    (sign, format!("((*f)[{i}] - calm[{i}])"))
                }));
                let times = if a == b { "" } else { "2.0 * " };
                writeln!(
                    out,
                    "    {{\n        let p = {part};\n        squares += {times}p * p;\n    }}"
                )
                .expect("a String takes everything");
            }
        }
        out + "    return sqrt(squares);\n}\n"
    }

    /// Relax the central moments, which have the names of [`moment`].
    fn relax(self, collision: Collision, eddies: bool) -> String {
        let flat = include_str!("shaders/collide2.wgsl");
        let deep = include_str!("shaders/collide3.wgsl");
        let body = if self.axes == 2 { flat } else { deep };
        // Blocks for other kinds of collision are left out.
        let mut out = String::new();
        let mut keep = true;
        for line in body.lines() {
            match line.trim().strip_prefix("//# ") {
                Some(name) => {
                    keep = match name {
                        "eddies" => eddies,
                        "central" => collision == Collision::CentralMoments,
                        "regularized" => collision == Collision::Regularized,
                        "cumulants" => {
                            matches!(collision, Collision::Cumulants | Collision::Sharp)
                        }
                        "blunt" => collision != Collision::Sharp,
                        "blunt_cumulants" => collision == Collision::Cumulants,
                        "sharp" => collision == Collision::Sharp,
                        _ => true,
                    }
                }
                None if keep => {
                    out += line;
                    out.push('\n');
                }
                None => {}
            }
        }
        out
    }

    /// Setting up populations from a velocity and how it changes.
    fn shapes(self) -> String {
        let mut out = String::from(
            "\n// Air that also has the stress `shear`, the change of the velocity along each axis.\n\
             fn sheared(extra: f32, u: Vec, shear: array<Vec, DIM>) -> Populations {\n    \
             var f: Populations;\n    let rho = 1.0 + extra;\n    \
             let c = -rho / (3.0 * air.push.w);\n",
        );
        // Moments of still air as seen from the moving air, without the still part.
        for i in 0..self.count() {
            let powers = self.powers(i);
            let ones: Vec<usize> = (0..self.axes).filter(|a| powers[*a] == 1).collect();
            let twos: Vec<usize> = (0..self.axes).filter(|a| powers[*a] == 2).collect();
            let third = libm::pow(3.0, -(twos.len() as f64));
            let value = match (ones.len(), twos.len()) {
                (0, 0) => "extra".to_owned(),
                (0, _) => {
                    let mut terms = format!("extra * {third:?}");
                    for a in &twos {
                        let rest = third * 3.0;
                        write!(terms, " + 2.0 * c * {rest:?} * shear[{a}][{a}]")
                            .expect("a String takes everything");
                    }
                    terms
                }
                (2, _) => {
                    let [a, b] = [ones[0], ones[1]];
                    format!("c * {third:?} * (shear[{a}][{b}] + shear[{b}][{a}])")
                }
                _ => "0.0".to_owned(),
            };
            writeln!(out, "    f[{i}] = {value};").expect("a String takes everything");
        }
        out + &self.transform(true) + "    return f;\n}\n"
    }
}
