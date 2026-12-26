//! What theory says about the scenes that need light to be a wave.

use std::f64::consts::{FRAC_PI_3, PI, TAU};

use ferron_core::glam::{DVec3, Vec3};
use ferron_photons::volume::drops::bow;
use ferron_photons::volume::optics::crystal::{Wave, delay};
use ferron_photons::volume::optics::polar::{Surface, brewster};
use ferron_photons::volume::optics::{Base, Film, Load, Opening, Optic, Polariser, StressMap, ice};
use ferron_photons::volume::presets::{Preset, PresetId};
use ferron_photons::volume::ray::follow_as;
use ferron_photons::volume::scene::{Eye, Matter, Scene, Sun, Thing, Toward};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::spectrum::Glass;

use super::facts::{MIDDLE, Row, degrees};
use super::optics::sent_back;
use super::waves::Waves;

const BLUE: f64 = 450.0;
const RED: f64 = 650.0;

/// What is known about one of them, for an eye and the direction of the pointer.
pub fn of_scene(
    id: PresetId,
    world: &Preset,
    own: &Waves,
    eye: &Eye,
    pointer: Option<DVec3>,
) -> Vec<Row> {
    let scene = &world.scene;
    let mut rows = match id {
        PresetId::Sheets => sheets(scene),
        PresetId::Pond => pond(eye),
        PresetId::Bubble => bubble(own),
        PresetId::Oil => oil(scene),
        PresetId::Newton => newton(scene, own),
        PresetId::Beetle => beetle(scene),
        PresetId::Lenses => lenses(scene),
        PresetId::Stress | PresetId::Ruler => stress(scene, &world.stresses),
        PresetId::Calcite => calcite(scene),
        PresetId::Cross => cross(scene),
        PresetId::Discs => discs(scene),
        PresetId::Fog | PresetId::Corona | PresetId::Rainbow => drops(scene),
        PresetId::Halo => scene.sun.map_or(vec![], halo),
        _ => vec![],
    };
    rows.extend(world.opening.iter().flat_map(|own| star(own, world.laser)));
    let Some(pointer) = pointer else {
        return rows;
    };
    if let Some(thickness) = film_at(world, eye, pointer) {
        rows.push(("Film at the pointer", format!("{thickness:.0} nm")));
    }
    let sun = |sun: Sun| sun.toward.as_dvec3().normalize();
    match (id, scene.sun) {
        (PresetId::Fog, Some(light)) => {
            let angle = pointer.angle_between(-sun(light));
            rows.push(("Pointer from the shadow", degrees(angle)));
        }
        (PresetId::Corona, Some(light)) => {
            let angle = pointer.angle_between(sun(light));
            rows.push(("Pointer from the Moon", degrees(angle)));
        }
        (PresetId::Halo, Some(light)) => {
            let angle = pointer.angle_between(sun(light));
            rows.push(("Pointer from the Sun", degrees(angle)));
        }
        (PresetId::Cross, _) => {
            let angle = pointer.angle_between(DVec3::NEG_Z);
            rows.push(("Pointer from the axis", degrees(angle)));
        }
        _ => {}
    }
    rows
}

/// Nanometres of the film that an eye sees in a direction.
fn film_at(world: &Preset, eye: &Eye, along: DVec3) -> Option<f32> {
    let from = eye.place.as_dvec3();
    let met = world.scene.pick(from, along)?;
    // The gap below a lens is inside of the glass.
    let thing = &world.scene.things[met.thing];
    let film_of = |thing: &Thing| match thing.matter {
        Matter::Optic(Optic::Skin(film) | Optic::Coated(_, film)) => Some(film),
        _ => None,
    };
    let own = film_of(thing)?;
    let mapped = |film: &Film| film.map.and_then(|map| world.films.get(map as usize));
    let all: f32 = own.layers.iter().map(|layer| layer.thickness).sum();
    let factor = mapped(&own).map_or(1.0, |map| map.at(thing, (from + met.at * along).as_vec3()));
    Some(all * own.times.max(1) as f32 * factor)
}

fn percent(part: f64) -> String {
    format!("{:.1}%", 100.0 * part)
}

/// What the opening of the camera makes of a small lamp.
fn star(opening: &Opening, laser: Option<f32>) -> Vec<Row> {
    const GREEN: f64 = 560.0;
    let length = laser.map_or(GREEN, f64::from);
    // Airy's first dark ring.
    let ring = 1.2197 * length * 1e-9 / f64::from(opening.width);
    let ring = format!("{:.2}'", 60.0 * ring.to_degrees());
    let far = opening.beyond(length, 1_f64.to_radians());
    let first = match laser {
        // Goodman 2007: they are alike over the same distance.
        Some(_) => ("Grains are as wide as", ring),
        None if opening.blades == 0 => ("First dark ring", ring),
        None => ("Spikes of a star", opening.spikes().to_string()),
    };
    vec![
        first,
        ("Light beyond 1 degree", format!("{:.2}%", 100.0 * far)),
    ]
}

fn sheets(scene: &Scene) -> Vec<Row> {
    let films: Vec<(Polariser, Vec3)> = scene
        .things
        .iter()
        .filter_map(|thing| match thing.matter {
            Matter::Optic(Optic::Polariser(film)) => Some((film, thing.turn * Vec3::X)),
            _ => None,
        })
        .collect();
    let [(first, along), (_, other), ..] = films[..] else {
        return vec![];
    };
    // Malus, for sheets that let a little of the wrong light through.
    let [a, b] = [first.along, first.across].map(f64::from);
    let both = |angle: f64| {
        let square = libm::cos(angle) * libm::cos(angle);
        0.5 * ((a * a + b * b) * square + 2.0 * a * b * (1.0 - square))
    };
    let angle = f64::from(along.angle_between(other));
    let half = both(0.5 * angle) / (0.5 * (a + b));
    vec![
        ("Two sheets are turned by", degrees(angle)),
        ("Light through both, by Malus", percent(both(angle))),
        (
            "With a third half way between",
            percent(both(0.5 * angle) * half),
        ),
    ]
}

fn pond(eye: &Eye) -> Vec<Row> {
    let index = Glass::Water.index(MIDDLE);
    let cosine = f64::from(-eye.ahead.normalize().y).clamp(0.01, 1.0);
    let surface = Surface::new(1.0, index.into(), cosine);
    vec![
        ("Brewster's angle", degrees(brewster(1.0, index))),
        ("The middle of the picture", degrees(libm::acos(cosine))),
        ("Shine there, level field", percent(surface.rs.square())),
        ("The other half of the light", percent(surface.rp.square())),
    ]
}

fn bubble(own: &Waves) -> Vec<Row> {
    let Some(film) = own.film() else {
        return vec![];
    };
    vec![
        ("Mean thickness", format!("{:.0} nm", film.mean_thickness())),
        ("Fastest flow", format!("{:.2} m/s", film.top_speed())),
        ("It has flowed for", format!("{:.1} s", film.seconds())),
    ]
}

fn oil(scene: &Scene) -> Vec<Row> {
    let film = scene.things.iter().find_map(|thing| match thing.matter {
        Matter::Optic(Optic::Coated(Base::Glass(_), film)) => Some(film),
        _ => None,
    });
    let Some(film) = film else {
        return vec![];
    };
    // Light turns over at the upper side only, so that a film of half a wave sends back the least.
    let half = |length: f64| length / (2.0 * film.layers[0].index.at(length).re);
    vec![
        (
            "Dark for blue every",
            format!("{:.0} nm of oil", half(BLUE)),
        ),
        ("Dark for red every", format!("{:.0} nm of oil", half(RED))),
    ]
}

/// Where the gap sends back the least green light, from the middle outwards, in metres.
fn dark_rings([radius, lift]: [f32; 2]) -> Vec<f64> {
    let glass = Glass::Crown.index(MIDDLE);
    let gap = Film::one(ferron_photons::volume::optics::Index::Even(1.0, 0.0), 1.0);
    let step = 1e-5;
    let light = |place: u32| {
        let away = step * f64::from(place);
        let gap_there = f64::from(lift) + away * away / (2.0 * f64::from(radius)) * 1e9;
        gap.at(MIDDLE, glass, glass.into(), 1.0, gap_there)
            .reflected[0]
            .square()
    };
    let near: Vec<f64> = (0..2400).map(light).collect();
    (1..near.len() - 1)
        .filter(|&i| near[i] < near[i - 1] && near[i] <= near[i + 1])
        .map(|i| step * i as f64)
        .collect()
}

fn newton(scene: &Scene, own: &Waves) -> Vec<Row> {
    if scene.things.len() < 2 {
        return vec![];
    }
    let lens = own.lens();
    let [radius, lift] = lens.map(f64::from);
    // Dark where the way there and back is a number of whole waves.
    let first = (2.0 * lift / MIDDLE).floor() + 1.0;
    let formula: Vec<String> = [0.0, 1.0, 2.0]
        .iter()
        .map(|more| {
            let gap = 0.5 * (first + more) * MIDDLE - lift;
            format!("{:.2}", 1e3 * libm::sqrt(2.0 * radius * gap * 1e-9))
        })
        .collect();
    let found: Vec<String> = dark_rings(lens)
        .iter()
        .take(3)
        .map(|away| format!("{:.2}", 1e3 * away))
        .collect();
    vec![
        ("Dark rings, by Newton", format!("{} mm", formula.join(" "))),
        ("The same in the film", format!("{} mm", found.join(" "))),
    ]
}

/// The wavelength that a stack of layers on something dark reflects best.
fn brightest(film: &Film, index: [f32; 2], cosine: f64) -> f64 {
    let behind = ferron_photons::volume::optics::complex::complex(index[0].into(), index[1].into());
    let light = |length: f64| {
        let coat = film.at(length, 1.0, behind, cosine, 1.0);
        coat.reflected[0].square() + coat.reflected[1].square()
    };
    (0..=170)
        .map(|step| 360.0 + 2.0 * f64::from(step))
        .max_by(|a, b| light(*a).total_cmp(&light(*b)))
        .unwrap_or(MIDDLE)
}

fn beetle(scene: &Scene) -> Vec<Row> {
    let shell = scene.things.iter().find_map(|thing| match thing.matter {
        Matter::Optic(Optic::Coated(Base::Dark { index, .. }, film)) => Some((index, film)),
        _ => None,
    });
    let Some((index, film)) = shell else {
        return vec![];
    };
    // Bragg: both layers together are half a wave.
    let pair: f64 = film
        .layers
        .iter()
        .map(|layer| f64::from(layer.thickness) * layer.index.at(MIDDLE).re)
        .sum();
    let leaning = libm::cos(PI / 4.0);
    vec![
        ("A pair is half a wave of", format!("{:.0} nm", 2.0 * pair)),
        (
            "Brightest from above",
            format!("{:.0} nm", brightest(&film, index, 1.0)),
        ),
        (
            "Brightest at 45°",
            format!("{:.0} nm", brightest(&film, index, leaning)),
        ),
        ("Layers", (2 * film.times).to_string()),
    ]
}

fn lenses(scene: &Scene) -> Vec<Row> {
    let mut rows = vec![];
    for thing in &scene.things {
        match thing.matter {
            Matter::Glass { glass, .. } => rows.push((
                "A bare face sends back",
                sent_back(
                    &Film::one(ferron_photons::volume::optics::Index::Glass(glass), 0.0),
                    |length| glass.index(length),
                ),
            )),
            Matter::Optic(Optic::Coated(Base::Glass(glass), film)) => rows.push((
                "One with a coat",
                sent_back(&film, |length| glass.index(length)),
            )),
            _ => {}
        }
    }
    rows
}

/// Thickness of a plate in metres, for [`Optic::Stressed`].
fn plate(shape: &Shape) -> f64 {
    match shape {
        Shape::Cut(planes) => planes
            .iter()
            .filter(|plane| plane.z.abs() > 0.99)
            .map(|plane| f64::from(plane.w))
            .sum(),
        Shape::Turned(pieces) => {
            let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
            for piece in pieces {
                if let ferron_photons::volume::shape::Piece::Side {
                    low: from,
                    high: to,
                    ..
                } = piece
                {
                    (low, high) = (low.min(*from), high.max(*to));
                }
            }
            f64::from((high - low).max(0.0))
        }
        _ => 0.0,
    }
}

fn stress(scene: &Scene, maps: &[StressMap]) -> Vec<Row> {
    let mut rows = vec![];
    for thing in &scene.things {
        let Matter::Optic(Optic::Stressed(plastic)) = thing.matter else {
            continue;
        };
        // How many waves of green one part of the light falls behind the other.
        let waves = |pascals: f64| {
            f64::from(plastic.coefficient.abs()) * plate(&thing.shape) * pascals / (MIDDLE * 1e-9)
        };
        let [mega, count] =
            [1e-6, 1.0].map(|scale| move |pascals: f64| format!("{:.2}", scale * pascals));
        match plastic.load {
            Load::Disc { radius, force } => {
                // Hertz: 4 P / (π r) between push and pull in the middle.
                let push = 4.0 * f64::from(force) / (PI * f64::from(radius));
                rows.push(("Middle of the disc", format!("{} MPa", mega(push))));
                rows.push(("Fringes from its edge", count(waves(push))));
            }
            Load::Beam { stress, .. } => {
                let push = f64::from(stress.abs());
                rows.push(("Edge of the beam", format!("{} MPa", mega(push))));
                rows.push(("Fringes from its middle", count(waves(push))));
            }
            Load::Map(map, factor) => {
                let Some(map) = maps.get(map as usize) else {
                    continue;
                };
                let most = map
                    .cells
                    .iter()
                    .map(|[x, y, both]| {
                        let (x, y, both) = (f64::from(*x), f64::from(*y), f64::from(*both));
                        libm::hypot(x - y, 2.0 * both)
                    })
                    .fold(0.0, f64::max);
                let most = most * f64::from(factor.abs());
                rows.push((
                    "Most stress, fringes",
                    format!("{} MPa, {}", mega(most), count(waves(most))),
                ));
            }
        }
    }
    rows
}

fn calcite(scene: &Scene) -> Vec<Row> {
    let block = scene.things.iter().find_map(|thing| match thing.matter {
        Matter::Optic(Optic::Crystal(block)) => Some((thing, block)),
        _ => None,
    });
    let Some((thing, block)) = block else {
        return vec![];
    };
    let [ordinary, other] = block.crystal.index(MIDDLE);
    let mut rows = vec![("Its two indices", format!("{ordinary:.4} {other:.4}"))];
    // Straight down through it alone.
    let alone = Scene {
        things: vec![thing.clone()],
        ..Default::default()
    };
    let from = thing.place.as_dvec3() + DVec3::Y * 4.0 * f64::from(thing.shape.reach());
    let [first, second] = [Wave::Ordinary, Wave::Other]
        .map(|wave| follow_as(&alone, from, DVec3::NEG_Y, MIDDLE, 2, wave).points);
    let ([_, into, end], [_, _, shifted]) = (&first[..], &second[..]) else {
        return rows;
    };
    rows.push((
        "Pictures apart, by rays",
        format!("{:.3} mm", 1e3 * end.distance(*shifted)),
    ));
    // The angle between both rays for light straight on, from the angle of the axis (Huygens).
    let axis = (thing.turn * block.axis).normalize();
    let up = f64::from(axis.y.abs()).clamp(1e-6, 1.0);
    let tan = libm::sqrt(1.0 - up * up) / up;
    let [o2, e2] = [ordinary * ordinary, other * other];
    let lean = libm::atan((o2 - e2) * tan / (e2 + o2 * tan * tan));
    rows.push(("Second ray leans by", degrees(lean.abs())));
    rows.push((
        "Pictures apart, by Huygens",
        format!(
            "{:.3} mm",
            1e3 * into.distance(*end) * libm::tan(lean.abs())
        ),
    ));
    rows
}

fn cross(scene: &Scene) -> Vec<Row> {
    let plate = scene.things.iter().find_map(|thing| match thing.matter {
        Matter::Optic(Optic::Plate(plate)) => Some(plate),
        _ => None,
    });
    let Some(plate) = plate else {
        return vec![];
    };
    let axis = plate.axis.normalize();
    if axis.z < 0.999 {
        return vec![];
    }
    let index = plate.crystal.index(MIDDLE);
    let behind = |angle: f64| {
        let cosine = libm::cos(angle);
        delay(
            index,
            plate.thickness.into(),
            MIDDLE * 1e-9,
            cosine,
            [1.0, 0.0],
        )
        .abs()
            / TAU
    };
    let ring = |number: f64| {
        let (mut low, mut high) = (0.0, 1.5);
        if behind(high) < number {
            return "none".to_owned();
        }
        for _ in 0..40 {
            let middle = 0.5 * (low + high);
            if behind(middle) < number {
                low = middle;
            } else {
                high = middle;
            }
        }
        degrees(low)
    };
    vec![
        ("First dark ring, green", ring(1.0)),
        ("Second", ring(2.0)),
        ("Third", ring(3.0)),
    ]
}

fn discs(scene: &Scene) -> Vec<Row> {
    let mut rows = vec![];
    for thing in &scene.things {
        let Matter::Optic(Optic::Grating(grating)) = thing.matter else {
            continue;
        };
        let spacing = f64::from(grating.grooves.spacing);
        let turned = |length: f64| {
            if length < spacing {
                degrees(libm::asin(length / spacing))
            } else {
                "none".to_owned()
            }
        };
        rows.push(("Grooves apart", format!("{spacing:.0} nm")));
        rows.push((
            "Blue and red leave at",
            format!("{} {}", turned(BLUE), turned(RED)),
        ));
    }
    rows
}

/// Angle between the first bow of small drops and the point opposite the Sun (Airy 1838). `radius` is in
/// micrometres.
fn small_bow(radius: f64, nanometres: f64) -> f64 {
    let index = Glass::Water.index(nanometres);
    let square = index * index;
    let bend =
        2.25 * libm::sqrt((4.0 - square) / ((square - 1.0) * (square - 1.0) * (square - 1.0)));
    let size = TAU * radius * 1e3 / nanometres;
    // The first top of Airy's function is 1.0188 steps inside of the bow of rays.
    bow(index, 1) - 1.018_793 * libm::cbrt(bend) / libm::pow(size, 2.0 / 3.0)
}

fn drops(scene: &Scene) -> Vec<Row> {
    let drops = scene.things.iter().find_map(|thing| match thing.matter {
        Matter::Cloud(haze) => match haze.toward {
            Toward::Small(mist) => Some(f64::from(mist.radius)),
            _ => None,
        },
        _ => None,
    });
    let Some(radius) = drops else {
        return vec![];
    };
    // The edge of the shadow of a drop turns light as a round opening does.
    let dark = |length: f64| {
        let sine = 0.61 * length * 1e-3 / radius;
        if sine < 1.0 {
            degrees(libm::asin(sine))
        } else {
            "none".to_owned()
        }
    };
    let bows = [RED, BLUE].map(|length| small_bow(radius, length));
    let bows = if bows[0].min(bows[1]) > 0.2 {
        format!("{} {}", degrees(bows[0]), degrees(bows[1]))
    } else {
        "none".to_owned()
    };
    vec![
        ("Bow, red and blue, by Airy", bows),
        (
            "Dark ring around the light",
            format!("{} {}", dark(RED), dark(BLUE)),
        ),
    ]
}

fn halo(sun: Sun) -> Vec<Row> {
    let height = libm::asin(f64::from(sun.toward.normalize().y));
    let (sine, cosine) = (libm::sin(height), libm::cos(height));
    // The least turn by a prism with an angle.
    let least = |index: f64, edge: f64| {
        let part = index * libm::sin(0.5 * edge);
        (part < 1.0).then(|| 2.0 * libm::asin(part) - edge)
    };
    let both = |edge: f64| {
        let [red, blue] = [RED, BLUE].map(|length| least(ice::index(length), edge).map(degrees));
        format!("{} {}", red.unwrap_or_default(), blue.unwrap_or_default())
    };
    let index = ice::index(MIDDLE);
    // Seen from above, plates are prisms with this index for light that comes down (Bravais 1847).
    let flat = libm::sqrt(index * index - sine * sine) / cosine;
    // That turn is around the vertical.
    let dog = least(flat, FRAC_PI_3).map(|turn| {
        let half = cosine * libm::sin(0.5 * turn);
        degrees(2.0 * libm::asin(half))
    });
    let mut rows = vec![
        ("Halo, red and blue", both(FRAC_PI_3)),
        ("The large one", both(0.5 * PI)),
        ("Sundogs from the Sun", dog.unwrap_or("none".to_owned())),
    ];
    // In through the top of a plate, and out of a side.
    let overhead = index * index - cosine * cosine;
    if overhead < 1.0 {
        let up = libm::asin(libm::sqrt(overhead));
        rows.push(("Arc overhead, from the Sun", degrees(up - height)));
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    fn number(rows: &[Row], name: &str) -> f64 {
        let row = rows.iter().find(|row| row.0 == name).expect("it is there");
        let digits: String = row
            .1
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect();
        digits.parse().expect("it is a number")
    }

    fn rows(id: PresetId) -> Vec<Row> {
        let (world, own) = super::super::waves::build(id);
        let rows = of_scene(id, &world, &own, &world.eye(), None);
        println!("{}: {rows:?}", id.slug());
        rows
    }

    /// What was measured in the library agrees with what the studio shows.
    #[test]
    fn facts_are_known_numbers() {
        let own = rows(PresetId::Halo);
        assert!((number(&own, "Halo, red and blue") - 21.7).abs() < 0.2);
        assert!((number(&own, "The large one") - 45.3).abs() < 0.3);
        // With the Sun at 22 degrees.
        assert!((number(&own, "Sundogs from the Sun") - 23.4).abs() < 0.8);

        let own = rows(PresetId::Calcite);
        let [rays, huygens] = ["Pictures apart, by rays", "Pictures apart, by Huygens"]
            .map(|name| number(&own, name));
        assert!((number(&own, "Second ray leans by") - 6.27).abs() < 0.03);
        assert!(rays > 2.0 && (rays - huygens).abs() < 0.002);

        let own = rows(PresetId::Newton);
        let [newton, film] =
            ["Dark rings, by Newton", "The same in the film"].map(|name| number(&own, name));
        assert!((newton - film).abs() < 0.02, "{newton} {film}");

        let own = rows(PresetId::Beetle);
        let [bragg, found] =
            ["A pair is half a wave of", "Brightest from above"].map(|name| number(&own, name));
        // What the outer face reflects works against the layers in the middle of their band.
        assert!((bragg / found - 1.0).abs() < 0.06, "{bragg} {found}");
        assert!(number(&own, "Brightest at 45°") < found - 20.0);

        let own = rows(PresetId::Pond);
        assert!((number(&own, "Brewster's angle") - 53.1).abs() < 0.1);

        let own = rows(PresetId::Discs);
        assert!((number(&own, "Blue and red leave at") - 16.3).abs() < 0.1);

        let own = rows(PresetId::Corona);
        assert!((number(&own, "Dark ring around the light") - 2.52).abs() < 0.02);

        let own = rows(PresetId::Night);
        assert_eq!(number(&own, "Spikes of a star"), 6.0);
        // Length of the edge over pi, the area, and the phase at this angle.
        assert!((number(&own, "Light beyond 1 degree") - 0.50).abs() < 0.01);

        let own = rows(PresetId::Laser);
        assert!((number(&own, "Grains are as wide as") - 2.03).abs() < 0.01);

        for id in PresetId::ALL {
            let is_new = PresetId::ALL
                .iter()
                .position(|other| *other == id)
                .is_some_and(|at| at > 10);
            assert_eq!(rows(id).is_empty(), !is_new, "{id:?}");
        }
    }
}
