//! One ray through a scene, for pointers, drawings and checks.
//!
//! A [`super::Tracer`] follows light as it is, with all its reflections. This follows only where
//! most of a thin beam goes: through glass, unless it is reflected in total, and off polished
//! metal.

use glam::DVec3;

use super::optics::crystal::{Wave, enter, leave};
use super::optics::{Base, Block, Optic};
use super::scene::{Mass, Matter, Scene, Thing};

/// Steps past surfaces, so that the next one is found.
const NUDGE: f64 = 1e-6;
/// Most steps in bent space between two things.
const MOST_STEPS: usize = 4000;

/// Where a ray went.
#[derive(Debug, Clone, PartialEq)]
pub struct Ray {
    /// The start, and each place where it turned. In bent space there are places in between.
    pub points: Vec<DVec3>,
    /// The direction at the end, as a unit vector.
    pub along: DVec3,
    /// The thing that stopped it, or `None` if it left the scene.
    pub stopped: Option<usize>,
}

/// Follow a ray of one wavelength in nanometres until something that isn't smooth stops it, for
/// at most `most` turns. `along` is a unit vector.
pub fn follow(scene: &Scene, from: DVec3, along: DVec3, nanometres: f64, most: usize) -> Ray {
    follow_as(scene, from, along, nanometres, most, Wave::Ordinary)
}

/// The same for one of the two rays into which crystals split light.
pub fn follow_as(
    scene: &Scene,
    from: DVec3,
    along: DVec3,
    nanometres: f64,
    most: usize,
    wave: Wave,
) -> Ray {
    let mut ray = Ray {
        points: vec![from],
        along,
        stopped: None,
    };
    let mut place = from;
    for _ in 0..most {
        let next = match scene.mass {
            Some(mass) => fall(scene, mass, &mut ray, &mut place),
            None => cross(scene, place, ray.along),
        };
        let Some((at, thing, normal)) = next else {
            break;
        };
        let hit = place + ray.along * at;
        ray.points.push(hit);
        let outward = normal;
        // Against the ray.
        let normal = if normal.dot(ray.along) > 0.0 {
            -normal
        } else {
            normal
        };
        let mirrored = ray.along - 2.0 * ray.along.dot(normal) * normal;
        match scene.things[thing].matter {
            Matter::Metal { roughness, .. } | Matter::Mirror { roughness, .. }
                if roughness == 0.0 =>
            {
                ray.along = mirrored;
            }
            Matter::Optic(Optic::Polariser(_) | Optic::Plate(_) | Optic::Skin(_)) => {}
            Matter::Optic(Optic::Grating(_)) => ray.along = mirrored,
            Matter::Optic(Optic::Coated(Base::Metal { roughness: 0.0, .. }, _)) => {
                ray.along = mirrored;
            }
            Matter::Optic(Optic::Crystal(block)) => {
                ray.along = bent(
                    &scene.things[thing],
                    &block,
                    wave,
                    nanometres,
                    outward,
                    ray.along,
                );
            }
            Matter::Glass { .. }
            | Matter::Stained { .. }
            | Matter::Optic(Optic::Stressed(_) | Optic::Coated(Base::Glass(_), _)) => {
                let front = index_at(scene, hit - NUDGE * ray.along, nanometres);
                let behind = index_at(scene, hit + NUDGE * ray.along, nanometres);
                let ratio = front / behind;
                let cosine = -normal.dot(ray.along);
                let square = 1.0 - ratio * ratio * (1.0 - cosine * cosine);
                ray.along = if square < 0.0 {
                    mirrored
                } else {
                    (ratio * ray.along + (ratio * cosine - libm::sqrt(square)) * normal).normalize()
                };
            }
            _ => {
                ray.stopped = Some(thing);
                return ray;
            }
        }
        place = hit + NUDGE * ray.along;
    }
    ray
}

/// Into a crystal in air or out of it, as one of its two rays. `outward` is the normal of its face.
fn bent(
    thing: &Thing,
    block: &Block,
    wave: Wave,
    nanometres: f64,
    outward: DVec3,
    along: DVec3,
) -> DVec3 {
    let index = block.crystal.index(nanometres);
    let axis = (thing.turn.as_dquat() * block.axis.as_dvec3()).normalize();
    let which = usize::from(wave == Wave::Other);
    if outward.dot(along) < 0.0 {
        return enter(1.0, index, axis, outward, along).ways[which];
    }
    let left = leave(1.0, index, axis, outward, wave, along);
    if left.way == DVec3::ZERO {
        left.ways[which]
    } else {
        left.way
    }
}

/// The next surface that a straight ray crosses. Clouds and gas have none.
fn cross(scene: &Scene, from: DVec3, along: DVec3) -> Option<(f64, usize, DVec3)> {
    let mut best: Option<(f64, usize, DVec3)> = None;
    for (index, thing) in scene.things.iter().enumerate() {
        if matches!(thing.matter, Matter::Cloud(_) | Matter::Gas(_)) {
            continue;
        }
        let inside = thing.is_clear() && thing.contains(from);
        if let Some((at, normal)) = thing.cross(from, along, inside)
            && best.is_none_or(|best| at < best.0)
        {
            best = Some((at, index, normal));
        }
    }
    best
}

/// Index of refraction at a place. Where two things overlap, the first one counts.
fn index_at(scene: &Scene, place: DVec3, nanometres: f64) -> f64 {
    scene
        .things
        .iter()
        .find_map(|thing| match thing.matter {
            Matter::Glass { glass, .. } | Matter::Stained { glass, .. }
                if thing.contains(place) =>
            {
                Some(glass.index(nanometres))
            }
            Matter::Optic(optic) if thing.contains(place) => {
                optic.glass().map(|glass| glass.index(nanometres))
            }
            _ => None,
        })
        .unwrap_or(1.0)
}

/// Go around a mass until a surface is less than a step away, or the ray is out of reach. Leaves
/// the ray at the start of that step.
fn fall(
    scene: &Scene,
    mass: Mass,
    ray: &mut Ray,
    place: &mut DVec3,
) -> Option<(f64, usize, DVec3)> {
    let centre = mass.place.as_dvec3();
    let radius = f64::from(mass.radius);
    let (middle, reach) = scene.bounds();
    let far = (middle.as_dvec3().distance(centre) + f64::from(reach))
        .max(place.distance(centre))
        .max(200.0 * radius);
    // Light in the metric of Schwarzschild moves as in glass with an index that depends on the
    // distance (in isotropic coordinates). With `velocity = index * direction` the equation is
    // `velocity' = index * gradient(index)`.
    let index = |distance: f64| {
        let part = radius / (4.0 * distance);
        let outer = 1.0 + part;
        (
            outer * outer * outer / (1.0 - part),
            // Derivative of the logarithm.
            -part / distance * (3.0 / outer + 1.0 / (1.0 - part)),
        )
    };
    let pull = |place: DVec3| {
        let away = place - centre;
        let distance = away.length().max(0.26 * radius);
        let (index, slope) = index(distance);
        index * index * slope / distance * away
    };
    let mut velocity = index(place.distance(centre).max(0.26 * radius)).0 * ray.along;
    for _ in 0..MOST_STEPS {
        let away = (*place - centre).length();
        let outward = (*place - centre).dot(velocity) > 0.0;
        if away < 0.3 * radius || (outward && away > far) {
            break;
        }
        ray.along = velocity.normalize();
        let step = 0.02 * away / velocity.length();
        let next = cross(scene, *place, ray.along);
        let [k1, l1] = [velocity, pull(*place)];
        let [k2, l2] = [velocity + 0.5 * step * l1, pull(*place + 0.5 * step * k1)];
        let [k3, l3] = [velocity + 0.5 * step * l2, pull(*place + 0.5 * step * k2)];
        let [k4, l4] = [velocity + step * l3, pull(*place + step * k3)];
        let moved = step / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        if let Some(next) = next
            && next.0 < moved.length()
        {
            // The caller goes on from the last point.
            return Some(next);
        }
        *place += moved;
        velocity += step / 6.0 * (l1 + 2.0 * l2 + 2.0 * l3 + l4);
        ray.points.push(*place);
    }
    ray.along = velocity.normalize();
    None
}

#[cfg(test)]
mod tests {
    use glam::{Quat, Vec3};

    use super::*;
    use crate::volume::presets::{
        PresetId, RING, TELESCOPE, clear, einstein_ring, focal_length, least_turn,
    };
    use crate::volume::scene::{Lamp, Thing};
    use crate::volume::shape::Shape;
    use crate::volume::spectrum::Glass;

    fn alone(thing: Thing) -> Scene {
        Scene {
            things: vec![thing],
            ..Default::default()
        }
    }

    #[test]
    fn a_prism_turns_light_as_snell_says() {
        for glass in Glass::ALL {
            let index = glass.index(560.0);
            if index > 1.9 {
                // Light can't go through 60 degrees of it.
                continue;
            }
            let [meet, turn] = least_turn(index as f32);
            let shape = Shape::bar(3, 1.0, 1.0);
            let mut least = f64::INFINITY;
            for step in 0..3600 {
                let scene = alone(
                    Thing::new(shape.clone(), clear(glass), Vec3::new(0.0, 0.0, 0.0))
                        .turned(Quat::from_rotation_y((step as f32 * 0.1).to_radians())),
                );
                for x in [-0.61, -0.32, -0.13, 0.11, 0.33, 0.62] {
                    let from = DVec3::new(x, 0.0, -5.0);
                    let ray = follow(&scene, from, DVec3::Z, 560.0, 2);
                    // Out of the second side, not back from it.
                    let out = |end: &DVec3| !scene.things[0].contains(end + 1e-6 * ray.along);
                    if ray.points.get(2).is_some_and(out) {
                        least = least.min(libm::acos(ray.along.z.clamp(-1.0, 1.0)));
                    }
                }
            }
            println!(
                "{}: turned by {:.4} degrees at least, {:.4} by the formula, met at {:.1}",
                glass.label(),
                least.to_degrees(),
                f64::from(turn).to_degrees(),
                f64::from(meet).to_degrees(),
            );
            assert!((least - f64::from(turn)).abs() < 2e-5);
        }
    }

    #[test]
    fn a_crystal_shows_everything_twice() {
        let scene = PresetId::Calcite.build().scene;
        // Straight down through the block onto the paper.
        let from = DVec3::new(0.0005, 0.1, 0.004);
        let [first, second] = [Wave::Ordinary, Wave::Other]
            .map(|wave| follow_as(&scene, from, DVec3::NEG_Y, 589.3, 8, wave));
        let apart = first.points[3].distance(second.points[3]);
        // The block is 22 mm high, and one ray leans by 6.2 degrees.
        let right = 0.022 * libm::tan(6.24_f64.to_radians());
        println!(
            "pictures {:.4} mm apart, should be {:.4}",
            1e3 * apart,
            1e3 * right
        );
        assert!((apart / right - 1.0).abs() < 2e-3);
        for ray in [first, second] {
            assert!((ray.along - DVec3::NEG_Y).length() < 1e-6);
            assert!(ray.stopped.is_some());
        }
    }

    #[test]
    fn a_ball_and_a_telescope_focus_where_they_should() {
        let glass = Glass::Crown;
        let index = glass.index(560.0);
        let ball = alone(Thing::new(Shape::Ball(0.5), clear(glass), Vec3::ZERO));
        let ray = follow(&ball, DVec3::new(-3.0, 0.002, 0.0), DVec3::X, 560.0, 2);
        let end = ray.points[2];
        let focus = end.x - end.y * ray.along.x / ray.along.y;
        let expected = 0.5 * index / (2.0 * (index - 1.0));
        println!("ball: focus at {focus:.5} m from its middle, {expected:.5} by the formula");
        assert!((focus / expected - 1.0).abs() < 1e-4);

        let scene = PresetId::Telescope.build().scene;
        let [front, back] =
            TELESCOPE.map(|[_, curve, middle]| focal_length(index as f32, curve, curve, middle));
        let first = scene.things[0].place.as_dvec3();
        let angle = 1e-4;
        let along = DVec3::new(libm::cos(angle), 0.0, libm::sin(angle));
        let ray = follow(&scene, first - along, along, 560.0, 4);
        let larger = libm::atan2(-ray.along.z, ray.along.x) / angle;
        println!(
            "telescope: {larger:.4} times larger, {:.4} by the formula",
            front / back
        );
        assert!((larger / f64::from(front / back) - 1.0).abs() < 1e-3);
    }

    /// The angle that a mass turns light by, up to the third power of its radius over the
    /// distance at which the light would pass without it (Keeton and Petters 2005).
    fn series(part: f64) -> f64 {
        let square = 15.0 * std::f64::consts::PI / 16.0 * part * part;
        2.0 * part + square + 16.0 / 3.0 * part * part * part
    }

    #[test]
    fn a_mass_bends_a_ray_as_einstein_says() {
        for radius in [1e-4_f32, 1e-3, 0.09] {
            let scene = Scene {
                mass: Some(Mass {
                    place: Vec3::ZERO,
                    radius,
                }),
                ..Default::default()
            };
            let near = 1.0;
            let from = DVec3::new(near, 0.0, 400.0);
            let ray = follow(&scene, from, DVec3::NEG_Z, 560.0, 1);
            let bent = libm::atan2(-ray.along.x, -ray.along.z);
            let part = f64::from(radius) / near;
            let (simple, better) = (2.0 * part, series(part));
            println!(
                "r = {radius}: bent by {bent:.6e}, Einstein {simple:.6e}, two more terms {better:.6e}"
            );
            // The next term, and what is missing beyond both ends of the path.
            assert!((bent / better - 1.0).abs() < 6.0 * part * part * part + 1e-5);
        }

        // A lamp right behind the mass is seen in a ring.
        let [radius, behind, ahead] = RING;
        let ring = f64::from(einstein_ring(radius, behind, ahead));
        let scene = Scene {
            mass: Some(Mass {
                place: Vec3::ZERO,
                radius,
            }),
            ..Default::default()
        };
        let passes = |angle: f64| {
            let along = DVec3::new(libm::sin(angle), 0.0, -libm::cos(angle));
            let ray = follow(&scene, DVec3::Z * f64::from(ahead), along, 560.0, 1);
            let end = ray
                .points
                .windows(2)
                .find(|pair| pair[1].z < -f64::from(behind))
                .map(|pair| pair[1]);
            end.is_some_and(|end| end.x > 0.0)
        };
        let (mut low, mut high) = (0.5 * ring, 2.0 * ring);
        for _ in 0..30 {
            let middle = 0.5 * (low + high);
            if passes(middle) {
                high = middle;
            } else {
                low = middle;
            }
        }
        let [radius, behind, ahead] = [radius, behind, ahead].map(f64::from);
        let mut passing = ring * ahead;
        for _ in 0..50 {
            let bent = series(radius / passing);
            passing = 0.5 * (passing + bent / (1.0 / ahead + 1.0 / behind));
        }
        let better = passing / ahead;
        println!("ring: {high:.5} radians, {ring:.5} by Einstein, {better:.5} with two more terms");
        assert!((high / better - 1.0).abs() < 0.005);
    }

    #[test]
    fn a_ray_stops_at_what_is_not_smooth() {
        let scene = PresetId::Prism.build().scene;
        let beam = scene
            .things
            .iter()
            .find(|thing| matches!(thing.matter, Matter::Lamp(Lamp { spread, .. }) if spread < 1.0))
            .expect("the scene has a beam");
        let along = (beam.turn * Vec3::Z).as_dvec3();
        let from = beam.place.as_dvec3() + 1e-3 * along;
        let ray = follow(&scene, from, along, 560.0, 8);
        // In, out, and on the wall.
        assert_eq!(ray.points.len(), 4);
        assert_eq!(ray.stopped, Some(3));
    }
}
