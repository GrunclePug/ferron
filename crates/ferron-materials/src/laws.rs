//! How matter answers to being deformed, in `f64`. `laws.wgsl` has the same for the GPU.
//!
//! The state of matter is `strain`: the left Cauchy-Green tensor of its elastic deformation, less
//! the unit matrix. That keeps small strains exact, and no law here needs to know how the matter
//! was turned. The second part of the state is one number, `memory`, whose meaning depends on the
//! law. Stresses are Kirchhoff's: multiplied by the volume at rest they give the forces.

use ferron_core::glam::{DMat3, DVec3};

use crate::material::Record;

/// A material in `f64`.
#[derive(Clone, Copy, Debug)]
pub struct Law {
    pub kind: u32,
    pub mu: f64,
    pub lambda: f64,
    pub extra: [f64; 4],
}

impl From<&Record> for Law {
    fn from(record: &Record) -> Self {
        Self {
            kind: record.kind,
            mu: record.mu.into(),
            lambda: record.lambda.into(),
            extra: record.extra.map(f64::from),
        }
    }
}

/// The strain after moving on with `change`, the velocity gradient times the time step.
pub fn deform(strain: DMat3, change: DMat3) -> DMat3 {
    let turned = change * strain;
    strain
        + change
        + change.transpose()
        + change * change.transpose()
        + turned
        + turned.transpose()
        + turned * change.transpose()
}

/// The determinant of a matrix plus the unit matrix, less 1. For a strain that is the change of
/// the squared volume, and for what [`deform`] gets, the change of the volume.
pub fn grown(e: DMat3) -> f64 {
    let pairs = e.x_axis.x * e.y_axis.y + e.y_axis.y * e.z_axis.z + e.z_axis.z * e.x_axis.x
        - e.x_axis.y * e.y_axis.x
        - e.y_axis.z * e.z_axis.y
        - e.x_axis.z * e.z_axis.x;
    e.x_axis.x + e.y_axis.y + e.z_axis.z + pairs + e.determinant()
}

/// Eigenvalues and eigenvectors of a symmetric matrix, by Jacobi's method.
pub fn eigen(mut a: DMat3) -> (DVec3, DMat3) {
    let mut vectors = DMat3::IDENTITY;
    for _ in 0..8 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let off = a.col(p)[q];
            if off.abs() < 1.0e-300 {
                continue;
            }
            let theta = (a.col(q)[q] - a.col(p)[p]) / (2.0 * off);
            let t = theta.signum() / (theta.abs() + libm::sqrt(theta * theta + 1.0));
            let c = 1.0 / libm::sqrt(t * t + 1.0);
            let s = t * c;
            let mut turn = DMat3::IDENTITY;
            turn.col_mut(p)[p] = c;
            turn.col_mut(q)[q] = c;
            turn.col_mut(p)[q] = -s;
            turn.col_mut(q)[p] = s;
            a = turn.transpose() * a * turn;
            vectors *= turn;
        }
    }
    (DVec3::new(a.x_axis.x, a.y_axis.y, a.z_axis.z), vectors)
}

fn compose(values: DVec3, vectors: DMat3) -> DMat3 {
    vectors * DMat3::from_diagonal(values) * vectors.transpose()
}

/// Half the logarithm of 1 plus each value: strains as Hencky measures them.
fn log_strain(values: DVec3) -> DVec3 {
    values.map_each(|e| 0.5 * libm::log1p(e.max(-0.999)))
}

/// The other way.
fn from_log(values: DVec3) -> DVec3 {
    values.map_each(|e| libm::expm1(2.0 * e))
}

trait MapEach {
    fn map_each(self, f: impl Fn(f64) -> f64) -> Self;
}

impl MapEach for DVec3 {
    fn map_each(self, f: impl Fn(f64) -> f64) -> Self {
        Self::new(f(self.x), f(self.y), f(self.z))
    }
}

/// The largest change of volume, as a logarithm, that sand, liquids and crumbs remember: 20 times
/// as much room as at rest. Matter that was spread out more than that is as good as new when it
/// comes together again. A smaller limit makes everything that splashes take up more and more
/// room, such as 1.2 times its volume for water and a limit of 0.05.
pub const LOOSEST: f64 = 3.0;

/// The sine of the angle of friction of elastic matter that broke: 30 degrees, as for most rubble.
const CRUMBS: f64 = 0.5;

/// What matter does about a strain that is more than it can bear: the elastic strain that is left,
/// and the new memory. `change` is what [`deform`] got.
pub fn settle(
    law: &Law,
    time_step: f64,
    strain: DMat3,
    memory: f64,
    change: DMat3,
) -> (DMat3, f64) {
    match law.kind {
        Record::ELASTIC => {
            if memory == 0.0 && eigen(strain).0.max_element() <= law.extra[0] {
                return (strain, 0.0);
            }
            let (strain, apart) = sand(law, [CRUMBS, 0.0], strain, (memory - 1.0).max(0.0));
            (strain, 1.0 + apart)
        }
        Record::SAND => sand(law, [law.extra[0], law.extra[1]], strain, memory),
        Record::SNOW => {
            let [packs_at, crumbles_at, ..] = law.extra;
            let (values, vectors) = eigen(strain);
            let stretch = values.map_each(|e| libm::sqrt((1.0 + e).max(1.0e-6)));
            let kept = stretch.clamp(
                DVec3::splat(1.0 - packs_at),
                DVec3::splat(1.0 + crumbles_at),
            );
            let lost = (stretch / kept).element_product();
            let squares = kept.map_each(|s| (s - 1.0) * (s + 1.0));
            // Less than 0 for packed snow.
            let memory = (1.0 + memory) * lost - 1.0;
            (compose(squares, vectors), memory.clamp(-0.9, 1.0))
        }
        Record::MUD => mud(law, time_step, strain, memory),
        _ => {
            let volume = memory + libm::log1p(grown(change).max(-0.9));
            (DMat3::ZERO, volume.clamp(-2.0, LOOSEST))
        }
    }
}

/// Mohr and Coulomb: the largest shear stress is at most the pressure on that plane times the
/// friction, whose angle has this sine, and the cohesion. `memory` is how far the grains are apart.
fn sand(law: &Law, [sine, cohesion]: [f64; 2], strain: DMat3, memory: f64) -> (DMat3, f64) {
    let (values, vectors) = eigen(strain);
    let logs = log_strain(values) + memory / 3.0;
    let trace = logs.element_sum();
    let bulk = law.lambda + 2.0 / 3.0 * law.mu;
    // Grains can only be pulled apart as hard as they stick together.
    let loosest = cohesion / (sine * bulk);
    if trace >= loosest {
        let kept = DVec3::splat(loosest / 3.0);
        return (
            compose(from_log(kept), vectors),
            (trace - loosest).min(LOOSEST),
        );
    }
    let shear = logs - trace / 3.0;
    let least = shear.min_element();
    let most = shear.max_element();
    // Pressure is positive here, so the smallest strain is the largest stress.
    let needed = 2.0 * law.mu * ((most - least) + (least + most) * sine);
    let bears = 2.0 * (cohesion - bulk * trace * sine);
    let part = if needed > bears { bears / needed } else { 1.0 };
    let kept = shear * part + trace / 3.0;
    (compose(from_log(kept), vectors), 0.0)
}

/// Von Mises, and flow as Herschel and Bulkley describe it. `memory` is how far the matter has
/// flowed.
fn mud(law: &Law, time_step: f64, strain: DMat3, memory: f64) -> (DMat3, f64) {
    let [yields_at, thickness, exponent, _] = law.extra;
    let (values, vectors) = eigen(strain);
    let logs = log_strain(values);
    let mean = logs.element_sum() / 3.0;
    let shear = logs - mean;
    let length = shear.length();
    // As the shear stress of a simple shear.
    let tried = std::f64::consts::SQRT_2 * law.mu * length;
    let over = tried - yields_at;
    if over <= 0.0 {
        return (strain, memory);
    }
    let rate = flow(over, law.mu * time_step, thickness, exponent);
    let part = 1.0 - law.mu * time_step * rate / tried;
    let kept = shear * part + mean;
    (compose(from_log(kept), vectors), memory + rate * time_step)
}

/// The rate `r` for which `solid * r + thickness * r^exponent` is `over`.
fn flow(over: f64, solid: f64, thickness: f64, exponent: f64) -> f64 {
    if thickness == 0.0 {
        return over / solid;
    }
    // From here Newton's method only ever moves towards the answer.
    let share = if exponent < 1.0 { 0.5 * over } else { over };
    let mut rate = (share / solid).min(libm::pow(share / thickness, 1.0 / exponent));
    for _ in 0..FLOW_ROUNDS {
        let thick = thickness * libm::pow(rate, exponent);
        let off = over - solid * rate - thick;
        rate += off * rate / (solid * rate + exponent * thick);
    }
    rate
}

/// How much fuller than full a place may be before [`crowded`] does anything, as a logarithm.
/// Grains are never spread quite evenly. With 0.05 a thin layer of water comes to rest 6% too high,
/// and with 0.2 a pool loses 6% of its height in 8 s.
const CROWD_SLACK: f64 = 0.1;

/// The memory of a grain of a liquid at a place that is `full` to this part, counting all matter
/// and everything solid there. 1 is matter at rest.
///
/// Every grain adds up on its own how its volume changes, and the errors add up as well. After
/// some seconds many grains believe that they have more room than they do. Nothing pushes them
/// apart, and a pool sinks. So a grain that claims more room than its place has gives it back.
pub fn crowded(law: &Law, time_step: f64, memory: f64, full: f64) -> f64 {
    let most = CROWD_SLACK - libm::log(full);
    memory - (law.extra[2] * time_step).min(1.0) * (memory - most).max(0.0)
}

/// Rounds of Newton's method in [`flow`].
const FLOW_ROUNDS: u32 = 6;

/// The stress of matter that moves with the velocity gradient `rate`.
pub fn stress(law: &Law, strain: DMat3, memory: f64, rate: DMat3) -> DMat3 {
    let trace = |m: DMat3| m.x_axis.x + m.y_axis.y + m.z_axis.z;
    match law.kind {
        Record::ELASTIC if memory == 0.0 => {
            let volume = 0.5 * libm::log1p(grown(strain).max(-0.999));
            strain * law.mu + DMat3::from_diagonal(DVec3::splat(law.lambda * volume))
        }
        // Elastic matter that broke is like sand.
        Record::ELASTIC | Record::SAND | Record::MUD => {
            let (values, vectors) = eigen(strain);
            let logs = log_strain(values);
            let all = logs * 2.0 * law.mu + law.lambda * logs.element_sum();
            compose(all, vectors)
        }
        Record::SNOW => {
            let [.., hardening, hardest] = law.extra;
            let (values, vectors) = eigen(strain);
            // Stretch less 1.
            let over = values.map_each(|e| e / (1.0 + libm::sqrt((1.0 + e).max(0.0))));
            let volume = (over + 1.0).element_product();
            let harder = libm::exp(-hardening * memory).min(hardest);
            let all = over * (over + 1.0) * 2.0 * law.mu + law.lambda * (volume - 1.0) * volume;
            compose(all * harder, vectors)
        }
        _ => {
            // A liquid can't be pulled.
            let mut pressure = -law.lambda * memory.min(0.0);
            if memory < 0.0 {
                // Only for sound: the rest of the flow changes no volume.
                pressure -= law.extra[1] * trace(rate);
            }
            let viscosity = law.extra[0] * libm::exp(memory);
            (rate + rate.transpose()) * viscosity
                - DMat3::from_diagonal(DVec3::splat(pressure + 2.0 / 3.0 * viscosity * trace(rate)))
        }
    }
}

/// The energy in a cubic metre of an elastic solid, in joules.
pub fn energy(law: &Law, strain: DMat3) -> f64 {
    let volume = 0.5 * libm::log1p(grown(strain));
    let trace = strain.x_axis.x + strain.y_axis.y + strain.z_axis.z;
    0.5 * law.mu * trace - law.mu * volume + 0.5 * law.lambda * volume * volume
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Law as Kind, Material};

    fn law(material: Material) -> Law {
        Law::from(&material.record(0.01))
    }

    /// Shears matter that is under pressure until it slides, and returns its principal stresses,
    /// from the most pressed.
    fn sheared(law: &Law, squeeze: f64, axes: [f64; 3]) -> [f64; 3] {
        let mut strain = DMat3::from_diagonal(DVec3::splat(-squeeze));
        let change = DMat3::from_diagonal(DVec3::from_array(axes) * 1.0e-4);
        let mut memory = 0.0;
        for _ in 0..2000 {
            (strain, memory) = settle(law, 1.0e-3, deform(strain, change), memory, change);
        }
        let (values, _) = eigen(stress(law, strain, memory, DMat3::ZERO));
        let mut pressures = values.to_array().map(|value| -value);
        pressures.sort_by(|a, b| b.total_cmp(a));
        pressures
    }

    #[test]
    fn eigenvectors_rebuild_the_matrix() {
        let m = DMat3::from_cols_array(&[2.0, 0.3, -1.0, 0.3, -0.5, 0.7, -1.0, 0.7, 1.1]);
        let (values, vectors) = eigen(m);
        assert!(compose(values, vectors).abs_diff_eq(m, 1.0e-14));
        assert!((vectors * vectors.transpose()).abs_diff_eq(DMat3::IDENTITY, 1.0e-14));
    }

    #[test]
    fn sand_slides_at_its_angle_however_it_is_sheared() {
        for degrees in [20.0_f32, 33.0, 45.0] {
            let sand = law(Material {
                density: 1600.0,
                law: Kind::Sand {
                    stiffness: 1.0e6,
                    squeeze: 0.3,
                    friction: degrees.to_radians(),
                    cohesion: 0.0,
                },
            });
            // Pressed along one axis, along two, and in a plane.
            for axes in [[-2.0, 1.0, 1.0], [-1.0, -1.0, 2.0], [-1.0, 1.0, 0.0]] {
                let [most, _, least] = sheared(&sand, 1.0e-3, axes);
                let angle = libm::asin((most - least) / (most + least)).to_degrees();
                assert!(
                    (angle - f64::from(degrees)).abs() < 1.0e-3,
                    "{degrees} degrees gave {angle} along {axes:?}"
                );
            }
        }
    }

    #[test]
    fn damp_sand_bears_its_cohesion() {
        let sand = law(Material {
            density: 1600.0,
            law: Kind::Sand {
                stiffness: 1.0e6,
                squeeze: 0.3,
                friction: 0.5,
                cohesion: 300.0,
            },
        });
        let [most, _, least] = sheared(&sand, 1.0e-3, [-1.0, 1.0, 0.0]);
        // Coulomb's line touches the largest of Mohr's circles.
        let radius = 0.5 * (most - least);
        let bears = 300.0 * libm::cos(0.5) + 0.5 * (most + least) * libm::sin(0.5);
        assert!((radius / bears - 1.0).abs() < 1.0e-6);
        // Pulled apart in all directions.
        let pull = DMat3::from_diagonal(DVec3::splat(0.01));
        let (strain, memory) = settle(&sand, 1.0e-3, pull, 0.0, pull);
        let tension = stress(&sand, strain, memory, DMat3::ZERO).x_axis.x;
        assert!((tension / (300.0 / libm::tan(0.5)) - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn mud_flows_at_the_rate_of_its_law() {
        for (thickness, exponent) in [(0.0_f32, 1.0_f32), (15.0, 1.0), (15.0, 0.4), (15.0, 1.7)] {
            let mud = law(Material {
                density: 1500.0,
                law: Kind::Mud {
                    stiffness: 1.0e5,
                    squeeze: 0.4,
                    yields_at: 80.0,
                    thickness,
                    exponent,
                },
            });
            // Shear at a steady rate, long enough to forget the start.
            let rate = 5.0;
            let step = 1.0e-4;
            let change = DMat3::from_cols(DVec3::ZERO, DVec3::X * rate * step, DVec3::ZERO);
            let (mut strain, mut memory) = (DMat3::ZERO, 0.0);
            for _ in 0..10_000 {
                (strain, memory) = settle(&mud, step, deform(strain, change), memory, change);
            }
            let shear = stress(&mud, strain, memory, DMat3::ZERO).x_axis.y;
            let known = 80.0 + f64::from(thickness) * libm::pow(rate, f64::from(exponent));
            // The elastic part turns a little with the flow, which log strains make up for only
            // to first order.
            assert!(
                (shear / known - 1.0).abs() < 2.0e-3,
                "{shear} Pa instead of {known} for {thickness} and {exponent}"
            );
        }
    }

    #[test]
    fn stresses_follow_from_the_energy() {
        let jelly = law(Material::JELLY);
        let strain = deform(
            DMat3::ZERO,
            DMat3::from_cols_array(&[0.1, 0.05, 0.0, -0.2, -0.1, 0.3, 0.1, 0.0, 0.2]),
        );
        let tau = stress(&jelly, strain, 0.0, DMat3::ZERO);
        let small = 1.0e-6;
        for (row, column) in [(0, 0), (1, 1), (0, 1), (2, 1)] {
            let mut change = DMat3::ZERO;
            change.col_mut(column)[row] = small;
            let more = energy(&jelly, deform(strain, change));
            let less = energy(&jelly, deform(strain, change * -1.0));
            let work = (more - less) / (2.0 * small);
            assert!((work / tau.col(column)[row] - 1.0).abs() < 1.0e-6);
        }
    }

    #[test]
    fn small_strains_give_hookes_law() {
        let small = 1.0e-7;
        let change = DMat3::from_diagonal(DVec3::new(small, 0.0, 0.0));
        let strain = deform(DMat3::ZERO, change);
        for material in [Material::JELLY, Material::SNOW, Material::MUD] {
            let law = law(material);
            let tau = stress(&law, strain, 0.0, DMat3::ZERO);
            let along = small * (law.lambda + 2.0 * law.mu);
            assert!((tau.x_axis.x / along - 1.0).abs() < 1.0e-5);
            assert!((tau.y_axis.y / (small * law.lambda) - 1.0).abs() < 1.0e-5);
        }
        // A liquid that is pressed together by the same amount.
        let water = law(Material::WATER);
        let press = change * -1.0;
        let (strain, memory) = settle(&water, 1.0e-3, DMat3::ZERO, 0.0, press);
        let tau = stress(&water, strain, memory, DMat3::ZERO);
        assert!((tau.x_axis.x / (-small * water.lambda) - 1.0).abs() < 1.0e-5);
    }

    #[test]
    fn crowded_water_gives_back_the_room_it_claims() {
        let water = law(Material::WATER);
        let step = 1.0e-3;
        // There is room, or it already presses.
        assert_eq!(crowded(&water, step, 0.3, 0.5), 0.3);
        assert_eq!(crowded(&water, step, -0.2, 1.1), -0.2);
        let mut memory = 0.5;
        for _ in 0..50 {
            let less = crowded(&water, step, memory, 1.2);
            assert!(less < memory);
            memory = less;
        }
        // It is pressed together as much as 1.2 times too much water is, but for the slack.
        assert!((memory - (CROWD_SLACK - libm::log(1.2))).abs() < 1.0e-3);
    }

    #[test]
    fn snow_gets_harder_when_it_is_packed() {
        let snow = law(Material::SNOW);
        let press = DMat3::from_diagonal(DVec3::new(0.0, -0.01, 0.0));
        let (mut strain, mut memory) = (DMat3::ZERO, 0.0);
        let mut pressures = vec![];
        for _ in 0..20 {
            (strain, memory) = settle(&snow, 1.0e-3, deform(strain, press), memory, press);
            pressures.push(-stress(&snow, strain, memory, DMat3::ZERO).y_axis.y);
        }
        assert!((-0.17..-0.15).contains(&memory), "packed by {memory}");
        assert!(pressures[19] > 3.0 * pressures[2]);
    }

    #[test]
    fn broken_rubber_only_pushes() {
        let rubber = law(Material {
            density: 1000.0,
            law: Kind::Elastic {
                stiffness: 1.0e5,
                squeeze: 0.3,
                breaks_at: 1.5,
            },
        });
        let stretched = |by: f64| {
            let change = DMat3::from_diagonal(DVec3::new(by, 0.0, 0.0));
            settle(&rubber, 1.0e-3, deform(DMat3::ZERO, change), 0.0, change)
        };
        assert_eq!(stretched(0.49).1, 0.0);
        let (strain, memory) = stretched(0.51);
        assert!((memory - 1.0 - libm::log(1.51)).abs() < 1e-12, "{memory}");
        assert_eq!(stress(&rubber, strain, memory, DMat3::ZERO), DMat3::ZERO);
        // It is half as large again as before, and has to come together before it pushes.
        let pressed = |by: f64| {
            let press = DMat3::from_diagonal(DVec3::splat(-by));
            let (strain, memory) = settle(&rubber, 1.0e-3, deform(strain, press), memory, press);
            stress(&rubber, strain, memory, DMat3::ZERO).x_axis.x
        };
        assert_eq!(pressed(0.1), 0.0);
        assert!(pressed(0.2) < 0.0);
    }
}
