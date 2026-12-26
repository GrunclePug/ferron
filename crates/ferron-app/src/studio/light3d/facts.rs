//! What theory says about a scene, next to what a ray through it does.

use std::f64::consts::PI;

use ferron_core::glam::{DVec3, Vec3};
use ferron_photons::volume::clock::LIGHT_SPEED;
use ferron_photons::volume::drops::bow;
use ferron_photons::volume::optics::Optic;
use ferron_photons::volume::optics::crystal::Wave;
use ferron_photons::volume::presets::{
    LANES, Preset, PresetId, einstein_ring, focal_length, least_turn,
};
use ferron_photons::volume::ray::{follow, follow_as};
use ferron_photons::volume::scene::{Eye, Mass, Matter, Scene, Thing};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::spectrum::{Glass, Metal};

use super::waves::Waves;

pub type Row = (&'static str, String);

/// Yellow light, where eyes see best.
pub const MIDDLE: f64 = 560.0;

/// Most times that a ray may turn.
const TURNS: usize = 40;

/// Wavelengths of the beams that are drawn, and their colours on a screen.
const RAINBOW: [(f64, [u8; 3]); 7] = [
    (660.0, [255, 40, 30]),
    (610.0, [255, 130, 40]),
    (580.0, [255, 230, 60]),
    (540.0, [90, 255, 90]),
    (500.0, [60, 235, 200]),
    (470.0, [70, 130, 255]),
    (430.0, [150, 70, 255]),
];

/// Where a narrow lamp stands and points.
fn beam_of(thing: &Thing) -> Option<(DVec3, DVec3)> {
    let Matter::Lamp(lamp) = thing.matter else {
        return None;
    };
    let along = (thing.turn * Vec3::Z).as_dvec3().normalize();
    (lamp.spread < 5.0).then(|| (thing.place.as_dvec3() + 1e-4 * along, along))
}

/// The light of narrow lamps, and some of the others through a chosen piece of glass.
pub fn beams(scene: &Scene, chosen: Option<usize>) -> Vec<(Vec<Vec3>, [u8; 3])> {
    let mut starts: Vec<(DVec3, DVec3)> = scene.things.iter().filter_map(beam_of).collect();
    if let Some(glass) = chosen
        .map(|chosen| &scene.things[chosen])
        .filter(|t| t.is_clear())
    {
        let to = glass.place.as_dvec3();
        let reach = f64::from(glass.shape.reach());
        // From the Sun, or from the first lamp that isn't narrow.
        let lamp = scene
            .things
            .iter()
            .find(|thing| matches!(thing.matter, Matter::Lamp(_)) && beam_of(thing).is_none());
        let toward = match (scene.sun, lamp) {
            (Some(sun), _) => Some((sun.toward.as_dvec3().normalize(), None)),
            (None, Some(lamp)) => {
                let away = lamp.place.as_dvec3() - to;
                Some((away.normalize(), Some(lamp.place.as_dvec3())))
            }
            (None, None) => None,
        };
        if let Some((toward, place)) = toward {
            let across = toward.any_orthonormal_vector();
            for step in -4..=4 {
                let through = to + across * (f64::from(step) / 4.5 * reach);
                let from = place.unwrap_or(through + toward * 4.0 * reach);
                starts.push((from, (through - from).normalize()));
            }
        }
    }
    // Crystals split light into two rays.
    let splits =
        (scene.things.iter()).any(|thing| matches!(thing.matter, Matter::Optic(Optic::Crystal(_))));
    let waves = if splits {
        &[Wave::Ordinary, Wave::Other][..]
    } else {
        &[Wave::Ordinary]
    };
    waves
        .iter()
        .flat_map(|wave| starts.iter().map(move |start| (*start, *wave)))
        .flat_map(|((from, along), wave)| {
            RAINBOW.map(|(length, colour)| {
                let mut ray = follow_as(scene, from, along, length, TURNS, wave);
                if ray.stopped.is_none() && scene.mass.is_none() {
                    let end = ray.points[ray.points.len() - 1];
                    ray.points.push(end + 20.0 * ray.along);
                }
                let points = ray.points.iter().map(|point| point.as_vec3()).collect();
                (points, colour)
            })
        })
        .collect()
}

pub fn degrees(angle: f64) -> String {
    format!("{:.2}°", angle.to_degrees())
}

/// The angle beyond which no light leaves something.
fn critical(glass: Glass) -> f64 {
    libm::asin(1.0 / glass.index(MIDDLE))
}

/// The part of light that a polished metal sends straight back.
fn sent_back(metal: Metal, nanometres: f64) -> f64 {
    let [n, k] = metal.index().map(|part| part.at(nanometres));
    ((n - 1.0) * (n - 1.0) + k * k) / ((n + 1.0) * (n + 1.0) + k * k)
}

/// How far from the middle of a ball light from far away meets, by a ray and by the formula.
fn focus_of_ball(radius: f32, glass: Glass) -> [f64; 2] {
    let ball = Scene {
        things: vec![Thing::new(
            Shape::Ball(radius),
            ferron_photons::volume::presets::clear(glass),
            Vec3::ZERO,
        )],
        ..Default::default()
    };
    let radius = f64::from(radius);
    let from = DVec3::new(-3.0 * radius, 0.004 * radius, 0.0);
    let ray = follow(&ball, from, DVec3::X, MIDDLE, 2);
    let end = ray.points[ray.points.len() - 1];
    let index = glass.index(MIDDLE);
    [
        end.x - end.y * ray.along.x / ray.along.y,
        radius * index / (2.0 * (index - 1.0)),
    ]
}

/// What is known about one thing.
pub fn of_thing(thing: &Thing) -> Vec<Row> {
    let mut rows = vec![];
    match thing.matter {
        Matter::Glass { glass, .. } | Matter::Stained { glass, .. } => {
            let index = [450.0, MIDDLE, 650.0].map(|length| glass.index(length));
            rows.push((
                "Index, blue to red",
                format!("{:.4} {:.4} {:.4}", index[0], index[1], index[2]),
            ));
            rows.push(("No way out beyond", degrees(critical(glass))));
            if let Shape::Ball(radius) = thing.shape
                && index[1] < 2.0
            {
                let [ray, formula] = focus_of_ball(radius, glass);
                rows.push(("Focus, by a ray", format!("{ray:.4} m")));
                rows.push(("Focus, by the formula", format!("{formula:.4} m")));
            }
        }
        Matter::Metal { metal, .. } => {
            let back = [450.0, MIDDLE, 650.0].map(|length| 100.0 * sent_back(metal, length));
            rows.push((
                "Sent back, blue to red",
                format!("{:.0}% {:.0}% {:.0}%", back[0], back[1], back[2]),
            ));
        }
        Matter::Optic(optic) => rows.extend(super::optics::facts(&optic)),
        _ => {}
    }
    rows
}

/// What is known about a scene, for an eye and the direction of the pointer.
pub fn of_scene(
    id: PresetId,
    world: &Preset,
    own: &Waves,
    eye: &Eye,
    pointer: Option<DVec3>,
) -> Vec<Row> {
    let scene = &world.scene;
    let mut rows = match id {
        PresetId::Prism => prism(scene),
        PresetId::Balls => balls(scene),
        PresetId::Wine => wine(scene),
        PresetId::Diamond => diamond(scene),
        PresetId::Rainbow => rainbow(scene, pointer),
        PresetId::Pool => pool(scene),
        PresetId::Disco => disco(scene),
        PresetId::Telescope => telescope(scene),
        PresetId::Ring => scene
            .mass
            .map_or(vec![], |mass| ring(scene, mass, eye, pointer)),
        PresetId::Room => room(scene),
        PresetId::Metals => metals(),
        PresetId::Bottle => first_glass(scene).map_or(vec![], |(_, glass)| {
            // Its length, along the flash.
            vec![
                (
                    "Light in water",
                    format!("{:.4} c", slowness(glass, MIDDLE)),
                ),
                ("Through the bottle", times(glass, 0.3)),
            ]
        }),
        PresetId::Race => race(),
        _ => vec![],
    };
    rows.extend(super::theory::of_scene(id, world, own, eye, pointer));
    rows
}

/// The first piece of glass, with its number.
fn first_glass(scene: &Scene) -> Option<(usize, Glass)> {
    scene
        .things
        .iter()
        .enumerate()
        .find_map(|(index, thing)| match thing.matter {
            Matter::Glass { glass, .. } => Some((index, glass)),
            _ => None,
        })
}

fn prism(scene: &Scene) -> Vec<Row> {
    let mut rows = vec![];
    let Some((from, along)) = scene.things.iter().find_map(beam_of) else {
        return rows;
    };
    for (name, length) in [
        ("Red turns by", 650.0),
        ("Yellow turns by", MIDDLE),
        ("Blue turns by", 450.0),
    ] {
        let ray = follow(scene, from, along, length, TURNS);
        rows.push((name, degrees(ray.along.angle_between(along))));
    }
    if let Some((_, glass)) = first_glass(scene)
        && glass.index(MIDDLE) < 2.0
    {
        let [_, least] = least_turn(glass.index(MIDDLE) as f32);
        rows.push(("Least for yellow", degrees(f64::from(least))));
    }
    rows
}

fn balls(scene: &Scene) -> Vec<Row> {
    let ball = scene
        .things
        .iter()
        .find_map(|thing| match (&thing.shape, thing.matter) {
            (Shape::Ball(radius), Matter::Glass { glass, .. }) => Some((*radius, glass)),
            _ => None,
        });
    let Some((radius, glass)) = ball else {
        return vec![];
    };
    let [ray, formula] = focus_of_ball(radius, glass);
    vec![
        ("Focus of the ball", format!("{ray:.4} m")),
        ("By the formula", format!("{formula:.4} m")),
    ]
}

fn wine(scene: &Scene) -> Vec<Row> {
    // The wine has a colour, and the glass has none.
    let wine = scene.things.iter().find_map(|thing| match thing.matter {
        Matter::Glass {
            glass, tint, depth, ..
        } if tint != [1.0; 3] => Some((glass, tint, depth)),
        _ => None,
    });
    let Some((glass, tint, depth)) = wine else {
        return vec![];
    };
    // Lambert and Beer: the same part is left after every centimetre.
    let left = tint.map(|part| 100.0 * libm::powf(part, 0.05 / depth.max(1e-6)));
    vec![
        (
            "Red, green, blue left after 5 cm",
            format!("{:.0}% {:.0}% {:.0}%", left[0], left[1], left[2]),
        ),
        ("No way out beyond", degrees(critical(glass))),
    ]
}

fn diamond(scene: &Scene) -> Vec<Row> {
    let Some((gem, glass)) = first_glass(scene) else {
        return vec![];
    };
    // Even light from straight above, on the gem alone.
    let alone = Scene {
        things: vec![scene.things[gem].clone()],
        ..Default::default()
    };
    let thing = &alone.things[0];
    let (place, reach) = (thing.place.as_dvec3(), f64::from(thing.shape.reach()));
    let (mut met, mut back) = (0_u32, 0_u32);
    for x in -20..=20 {
        for z in -20..=20 {
            // A little off, so that no ray meets an edge exactly.
            let off = DVec3::new(f64::from(x) + 0.137, 60.0, f64::from(z) + 0.071) / 20.0;
            let ray = follow(&alone, place + off * reach, DVec3::NEG_Y, MIDDLE, TURNS);
            if ray.points.len() > 1 {
                met += 1;
                back += u32::from(ray.along.y > 0.0);
            }
        }
    }
    vec![
        ("No way out beyond", degrees(critical(glass))),
        (
            "Light from above sent back up",
            format!("{:.0}%", 100.0 * f64::from(back) / f64::from(met.max(1))),
        ),
        (
            "Index, blue less red",
            format!("{:.4}", glass.index(450.0) - glass.index(650.0)),
        ),
    ]
}

fn rainbow(scene: &Scene, pointer: Option<DVec3>) -> Vec<Row> {
    let angles = |inside| {
        let [red, blue] = [650.0, 450.0].map(|length| bow(Glass::Water.index(length), inside));
        format!("{} {}", degrees(red), degrees(blue))
    };
    let mut rows = vec![
        ("First bow, red and blue", angles(1)),
        ("Second bow, red and blue", angles(2)),
    ];
    if let (Some(sun), Some(pointer)) = (scene.sun, pointer) {
        let shadow = -sun.toward.as_dvec3();
        rows.push(("Pointer", degrees(pointer.angle_between(shadow))));
    }
    rows
}

fn pool(scene: &Scene) -> Vec<Row> {
    let (Some(sun), Some((_, glass))) = (scene.sun, first_glass(scene)) else {
        return vec![];
    };
    let toward = sun.toward.as_dvec3().normalize();
    let above = libm::acos(toward.y.clamp(-1.0, 1.0));
    let inside = libm::asin(libm::sin(above) / glass.index(MIDDLE));
    vec![
        ("The Sun from straight up", degrees(above)),
        ("The same in the water", degrees(inside)),
        ("No way out beyond", degrees(critical(glass))),
    ]
}

fn disco(scene: &Scene) -> Vec<Row> {
    let rows = scene.things.iter().find_map(|thing| match thing.shape {
        Shape::Tiled(_, rows) => Some(rows),
        _ => None,
    });
    let Some(rows) = rows else {
        return vec![];
    };
    let mirrors: f64 = (0..rows)
        .map(|row| {
            let across = libm::sin((f64::from(row) + 0.5) / f64::from(rows) * PI);
            (2.0 * f64::from(rows) * across).round().max(3.0)
        })
        .sum();
    vec![
        ("Mirrors", format!("{mirrors:.0}")),
        ("A spot moves", "twice as fast as its mirror".to_owned()),
    ]
}

fn telescope(scene: &Scene) -> Vec<Row> {
    let lenses: Vec<_> = scene
        .things
        .iter()
        .filter(|thing| thing.is_clear())
        .collect();
    let [first, second, ..] = lenses[..] else {
        return vec![];
    };
    let along = (second.place - first.place).as_dvec3().normalize();
    let across = along.any_orthonormal_vector();
    // Two stars close to each other, seen through the middle of the first lens.
    let angle = 1e-4;
    let end = |side: f64| {
        let toward = (along + side * across).normalize();
        let from = first.place.as_dvec3() - toward * 2.0 * f64::from(first.shape.reach());
        follow(scene, from, toward, MIDDLE, 4).along
    };
    let larger = end(0.0).angle_between(end(angle)) / angle;
    let mut rows = vec![("Stars farther apart by", format!("{larger:.3}"))];
    if let (Some(front), Some(back)) = (focus_of_lens(first), focus_of_lens(second)) {
        rows.push(("By the formula", format!("{:.3}", front / back)));
    }
    rows
}

/// Focal length of a lens, from the curves of its two sides.
fn focus_of_lens(thing: &Thing) -> Option<f32> {
    let (Shape::Turned(pieces), Matter::Glass { glass, .. }) = (&thing.shape, thing.matter) else {
        return None;
    };
    // A side with `radius² = a + b y - y²` is a part of a ball around y = b / 2.
    let mut balls = pieces.iter().filter_map(|piece| match *piece {
        ferron_photons::volume::shape::Piece::Side {
            low, high, square, ..
        } if square[2] == -1.0 => {
            let middle = 0.5 * square[1];
            let radius = libm::sqrtf(square[0] + middle * middle);
            Some((low, high, middle, radius))
        }
        _ => None,
    });
    let (a, b) = (balls.next()?, balls.next()?);
    let (lower, upper) = if a.0 < b.0 { (a, b) } else { (b, a) };
    let thickness = (upper.2 + upper.3) - (lower.2 - lower.3);
    let index = glass.index(MIDDLE) as f32;
    Some(focal_length(index, lower.3, upper.3, thickness))
}

fn ring(scene: &Scene, mass: Mass, eye: &Eye, pointer: Option<DVec3>) -> Vec<Row> {
    let toward = (mass.place - eye.place).as_dvec3();
    let ahead = toward.length();
    let axis = toward / ahead;
    // The lamp that is closest to the line behind the mass.
    let lamp = scene
        .things
        .iter()
        .filter(|thing| matches!(thing.matter, Matter::Lamp(_)))
        .map(|thing| (thing.place - mass.place).as_dvec3())
        .filter(|place| place.dot(axis) > 0.0)
        .max_by(|a, b| {
            let [a, b] = [a, b].map(|place| place.normalize().dot(axis));
            a.total_cmp(&b)
        });
    let Some(lamp) = lamp else {
        return vec![];
    };
    let behind = lamp.dot(axis);
    let simple = f64::from(einstein_ring(mass.radius, behind as f32, ahead as f32));
    // The same by rays, for a lamp right behind the mass.
    let empty = Scene {
        mass: Some(mass),
        ..Default::default()
    };
    let across = axis.any_orthonormal_vector();
    let passes = |angle: f64| {
        let along = axis * libm::cos(angle) + across * libm::sin(angle);
        let ray = follow(&empty, eye.place.as_dvec3(), along, MIDDLE, 1);
        let centre = mass.place.as_dvec3();
        ray.points
            .iter()
            .map(|point| *point - centre)
            .find(|point| point.dot(axis) > behind)
            .is_some_and(|point| point.dot(across) > 0.0)
    };
    let (mut low, mut high) = (0.3 * simple, 3.0 * simple);
    for _ in 0..16 {
        let middle = 0.5 * (low + high);
        if passes(middle) {
            high = middle;
        } else {
            low = middle;
        }
    }
    let mut rows = vec![
        ("Ring, by Einstein's formula", degrees(simple)),
        ("Ring, by rays", degrees(high)),
    ];
    if let Some(pointer) = pointer {
        rows.push(("Pointer", degrees(pointer.angle_between(axis))));
    }
    rows
}

fn room(scene: &Scene) -> Vec<Row> {
    // The wall that sends back the most.
    let most = scene
        .things
        .iter()
        .filter_map(|thing| match thing.matter {
            Matter::Matte { colour, .. } => Some(colour.into_iter().fold(0.0, f32::max)),
            _ => None,
        })
        .fold(0.0, f32::max);
    let part = |times: f64| 100.0 * libm::pow(f64::from(most), times);
    vec![
        (
            "Light left after a white wall",
            format!("{:.0}%", part(1.0)),
        ),
        ("After 8 of them", format!("{:.1}%", part(8.0))),
    ]
}

/// How fast a flash is in glass, over the speed in a vacuum.
fn slowness(glass: Glass, nanometres: f64) -> f64 {
    1.0 / glass.group_index(nanometres)
}

/// How long a flash takes in glass, and how much later blue comes than red.
fn times(glass: Glass, metres: f64) -> String {
    let time = |nanometres| metres * glass.group_index(nanometres) / LIGHT_SPEED;
    let late = time(450.0) - time(650.0);
    format!(
        "{}, blue {:.0} ps later",
        super::slow::written(time(MIDDLE)),
        late * 1e12
    )
}

/// How long the way to the end of each lane takes.
fn race() -> Vec<Row> {
    const LONG: f64 = 3.0;
    let mut rows = vec![("Air", super::slow::written(LONG / LIGHT_SPEED))];
    let glasses = LANES.into_iter().flatten();
    rows.extend(glasses.map(|glass| (glass.label(), times(glass, LONG))));
    rows
}

fn metals() -> Vec<Row> {
    // Head-on, by the measured index of refraction.
    let names = ["Silver, blue to red", "Aluminium", "Gold", "Copper"];
    names
        .into_iter()
        .zip(Metal::ALL)
        .map(|(name, metal)| {
            let back = [450.0, MIDDLE, 650.0].map(|length| 100.0 * sent_back(metal, length));
            (
                name,
                format!("{:.0}% {:.0}% {:.0}%", back[0], back[1], back[2]),
            )
        })
        .collect()
}
