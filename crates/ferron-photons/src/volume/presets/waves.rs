//! Scenes that need light to be a wave.

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use glam::{Quat, Vec3, Vec4, vec3};

use super::super::optics::grating::Grating;
use super::super::optics::{
    Base, Block, Bubble, Crystal, Crystals, Film, FilmMap, Filter, FilterKind, Ice, Index, Layer,
    Load, Mist, Opening, Optic, Plate, Polariser, Soap, StressMap, Stressed,
};
use super::super::scene::{Colours, Haze, Matter, Scene, Sky, Sun, Thing, Toward};
use super::super::shape::{Piece, Shape};
use super::super::spectrum::{Glass, Metal};
use super::{DAYLIGHT, Preset, beam, clear, facing, floor, lamp, matte};

/// A panel of white light that faces `z`.
fn panel(half: [f32; 2], place: Vec3, radiance: f32) -> Thing {
    let light = lamp(Colours::Glow(DAYLIGHT), radiance, 90.0);
    Thing::new(Shape::Sheet(half), light, place)
}

/// A floor at another height.
fn floor_at(half: f32, matter: Matter, place: Vec3) -> Thing {
    Thing {
        place,
        ..floor(half, matter)
    }
}

/// A filter in front of the camera that stops light whose field stands level.
const UPRIGHT: Filter = Filter {
    angle: FRAC_PI_2,
    kind: FilterKind::Line,
};

/// Numbers on a grid that change smoothly, from 0 to 1, for thickness and stress that nobody planned.
fn bumps([x, y]: [f32; 2], seed: f32) -> f32 {
    let (mut sum, mut all, mut size, mut part) = (0.0, 0.0, 1.0, 1.0);
    for turn in 0..5 {
        let angle = 1.3 + 2.1 * turn as f32 + seed;
        let (sin, cos) = libm::sincosf(angle);
        let (u, v) = (
            (x * cos + y * sin) * size + seed,
            (y * cos - x * sin) * size - seed,
        );
        let bent = libm::sinf(1.7 * v + 1.9 * libm::sinf(0.8 * u));
        sum += part * libm::sinf(2.3 * u + 1.4 * bent) * libm::cosf(1.9 * v - 0.7 * bent);
        all += part;
        size *= 1.9;
        part *= 0.55;
    }
    0.5 + 0.5 * sum / all
}

pub(super) fn sheets() -> Preset {
    let film = |place: Vec3, angle: f32| {
        Thing::new(
            Shape::Sheet([0.085, 0.085]),
            Matter::Optic(Optic::Polariser(Polariser::FILM)),
            place,
        )
        .turned(Quat::from_rotation_z(angle.to_radians()))
    };
    let things = vec![
        // Two crossed ones, and a third one halfway between them that covers only a part.
        film(vec3(-0.055, 0.02, 0.0), 0.0),
        film(vec3(0.055, 0.02, 0.06), 90.0),
        film(vec3(0.0, -0.045, 0.03), 45.0),
        panel([0.24, 0.15], vec3(0.0, 0.0, -0.12), 1.0),
        floor_at(3.0, matte([0.18, 0.17, 0.16]), vec3(0.0, -0.17, 0.0)),
        Thing::new(
            Shape::Sheet([3.0, 2.0]),
            matte([0.3, 0.32, 0.36]),
            vec3(0.0, 0.0, -1.2),
        ),
        panel([0.5, 0.5], vec3(0.6, 1.4, 1.2), 3.0).turned(facing(vec3(-0.4, -1.0, -0.9))),
    ];
    Preset {
        scene: Scene {
            things,
            ..Default::default()
        },
        distance: 0.75,
        angles: [14.0, 6.0],
        height: 28.0,
        exposure: 0.9,
        radius: 0.003,
        ..Default::default()
    }
}

pub(super) fn pond() -> Preset {
    let stone = |x: f32, z: f32, size: f32, colour| {
        // An ellipsoid, lower than wide.
        let shape = Shape::Turned(vec![Piece::Side {
            low: -0.55 * size,
            high: 0.55 * size,
            square: [size * size, 0.0, -1.0 / (0.55 * 0.55)],
            outer: true,
        }]);
        Thing::new(shape, matte(colour), vec3(x, 0.3 * size - 0.3, z))
    };
    let mut things = vec![
        Thing::new(
            Shape::Water {
                half: vec3(2.6, 0.15, 2.6),
                waves: Shape::waves(0.5, 0.004, 0.3, 0.0),
            },
            Matter::Glass {
                glass: Glass::Water,
                tint: [0.6, 0.85, 0.8],
                depth: 1.2,
                haze: Haze::NONE,
            },
            vec3(0.0, -0.15, 0.0),
        ),
        floor_at(2.6, matte([0.22, 0.17, 0.1]), vec3(0.0, -0.29, 0.0)),
    ];
    for (x, z, size, colour) in [
        (-0.4, 0.15, 0.2, [0.4, 0.36, 0.32]),
        (0.12, 0.3, 0.13, [0.42, 0.14, 0.08]),
        (0.42, -0.1, 0.24, [0.2, 0.22, 0.25]),
        (-0.05, -0.3, 0.17, [0.6, 0.54, 0.44]),
        (-0.62, -0.45, 0.22, [0.25, 0.14, 0.09]),
        (0.3, -0.7, 0.2, [0.5, 0.42, 0.25]),
        (0.05, 0.02, 0.08, [0.12, 0.3, 0.16]),
        (-0.2, 0.5, 0.1, [0.3, 0.32, 0.36]),
        (0.65, 0.42, 0.16, [0.36, 0.22, 0.14]),
        (-0.8, 0.45, 0.14, [0.5, 0.46, 0.4]),
        (0.95, -0.4, 0.2, [0.3, 0.26, 0.22]),
        (-0.25, -1.0, 0.24, [0.34, 0.3, 0.26]),
        (0.75, -1.15, 0.22, [0.22, 0.2, 0.2]),
        (-1.05, -0.95, 0.2, [0.44, 0.3, 0.2]),
    ] {
        things.push(stone(x, z, size, colour));
    }
    things.push(Thing::new(
        Shape::block(vec3(4.0, 0.35, 0.5)),
        matte([0.1, 0.16, 0.05]),
        vec3(0.0, -0.05, -3.1),
    ));
    // A sheet in a ring that stops light whose field stands level, which is most of the shine.
    let target = vec3(0.0, -0.05, 0.0);
    let toward = vec3(0.0, libm::sinf(0.40), libm::cosf(0.40));
    let place = target + 1.0 * toward + vec3(-0.05, 0.0, 0.0);
    let turn = facing(toward) * Quat::from_rotation_z(FRAC_PI_2);
    things.push(
        Thing::new(
            Shape::Disc(0.2, 0.0),
            Matter::Optic(Optic::Polariser(Polariser::FILM)),
            place,
        )
        .turned(turn),
    );
    things.push(
        Thing::new(Shape::pipe(0.212, 0.2, 0.008), matte([0.03; 3]), place)
            .turned(Quat::from_rotation_arc(Vec3::Y, toward)),
    );
    Preset {
        scene: Scene {
            things,
            // High and behind the camera, so that the light of the sky in front stands level.
            sun: Some(Sun {
                toward: vec3(0.25, 1.0, 0.45),
                colours: Colours::Glow(DAYLIGHT),
                strength: 0.55,
                radius: 0.2666,
            }),
            sky: Sky::Clear {
                low: [1.0, 1.05, 1.12],
                high: [0.4, 0.55, 0.85],
                most: 0.75,
            },
            ..Default::default()
        },
        target,
        distance: 1.9,
        angles: [0.0, 22.9],
        height: 34.0,
        exposure: 1.9,
        radius: 0.01,
        ..Default::default()
    }
}

/// A bubble that was just blown, for [`super::PresetId::Bubble`]. Each seed makes another one.
pub fn fresh_bubble(seed: u32) -> Bubble {
    let soap = Soap {
        thinning: 1.0,
        ..Soap::default()
    };
    let mut film = Bubble::new(soap, 128, 700.0, seed);
    // Let it flow for a moment, so that it has whirls.
    for _ in 0..240 {
        film.step(1.0 / 120.0);
    }
    film
}

/// The scene [`super::PresetId::Bubble`] with a film that goes on to flow elsewhere. The bubble is its first
/// thing, and the film is its first map.
pub fn bubble(film: &Bubble) -> Preset {
    let radius = film.soap().radius as f32;
    let things = vec![
        Thing::new(
            Shape::Ball(radius),
            Matter::Optic(Optic::Skin(Film::soap(0))),
            vec3(0.0, 0.004, 0.0),
        ),
        // The ring that it hangs on.
        Thing::new(
            Shape::pipe(0.0125, 0.0112, 0.0012),
            Matter::Metal {
                metal: Metal::Silver,
                roughness: 0.3,
            },
            vec3(0.0, radius + 0.0025, 0.0),
        ),
        Thing::new(
            Shape::cylinder(0.0009, 0.03),
            Matter::Metal {
                metal: Metal::Silver,
                roughness: 0.3,
            },
            vec3(0.013, radius + 0.032, 0.0),
        ),
        // Something dark behind it, and light from all other sides.
        Thing::new(
            Shape::Sheet([0.3, 0.3]),
            matte([0.012; 3]),
            vec3(0.0, 0.0, -0.2),
        ),
        panel([0.16, 0.22], vec3(-0.3, 0.1, 0.12), 2.6).turned(facing(vec3(1.0, -0.2, -0.3))),
        panel([0.16, 0.22], vec3(0.3, 0.12, 0.16), 1.8).turned(facing(vec3(-1.0, -0.2, -0.4))),
        panel([0.3, 0.12], vec3(0.0, 0.32, 0.12), 2.2).turned(facing(vec3(0.0, -1.0, -0.3))),
    ];
    Preset {
        scene: Scene {
            things,
            sky: Sky::Even(0.35),
            ..Default::default()
        },
        films: vec![film.map()],
        distance: 0.17,
        angles: [0.0, 4.0],
        height: 28.0,
        exposure: 3.2,
        radius: 0.0008,
        bounces: 24,
        ..Default::default()
    }
}

pub(super) fn oil() -> Preset {
    const SIZE: u32 = 384;
    let half = 1.3;
    let factors = (0..SIZE * SIZE)
        .map(|cell| {
            let at = [cell % SIZE, cell / SIZE]
                .map(|side| (side as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0);
            let away = libm::hypotf(at[0], at[1]);
            // Thick where the drop fell, and thinner to the edge, which isn't round.
            let ragged = away + 0.3 * (bumps(at.map(|side| 4.4 * side), 0.4) - 0.5);
            let deep = (1.0 - ragged * 1.7).max(0.0);
            deep * (0.55 + 0.9 * bumps(at.map(|side| 6.0 * side), 2.0))
        })
        .collect();
    let film = Film {
        map: Some(0),
        ..Film::one(Index::Even(1.47, 0.0), 900.0)
    };
    let mut things = vec![
        // Rain on a road.
        Thing::new(
            Shape::block(vec3(half, 0.004, half)),
            Matter::Optic(Optic::Coated(Base::Glass(Glass::Water), film)),
            Vec3::ZERO,
        ),
        floor_at(4.0, matte([0.03, 0.03, 0.033]), vec3(0.0, -0.0035, 0.0)),
        // The line at the edge, and the curb behind it.
        Thing::new(
            Shape::block(vec3(1.5, 0.004, 0.06)),
            matte([0.6, 0.6, 0.57]),
            vec3(0.0, 0.0005, -0.62),
        ),
        Thing::new(
            Shape::block(vec3(1.5, 0.07, 0.09)),
            matte([0.3, 0.29, 0.27]),
            vec3(0.0, 0.05, -0.93),
        ),
        Thing::new(
            Shape::block(vec3(1.5, 0.07, 0.6)),
            matte([0.16, 0.15, 0.14]),
            vec3(0.0, 0.045, -1.625),
        ),
    ];
    // Grit of the road that stands out of the water.
    for step in 0..36 {
        let (sin, cos) = libm::sincosf(2.399_963 * step as f32);
        let away = 0.14 * libm::sqrtf(step as f32 + 1.5);
        let size = 0.005 + 0.005 * bumps([step as f32, 0.7 * step as f32], 1.0);
        let (x, z) = (away * cos, away * sin);
        if z > -0.5 {
            let grain = matte([0.05, 0.048, 0.046]);
            things.push(Thing::new(Shape::Ball(size), grain, vec3(x, 0.1 * size, z)));
        }
    }
    Preset {
        scene: Scene {
            things,
            sky: Sky::Day {
                low: [0.9, 0.93, 1.0],
                high: [0.75, 0.8, 0.9],
            },
            ..Default::default()
        },
        films: vec![FilmMap {
            size: [SIZE; 2],
            factors,
        }],
        target: vec3(0.0, 0.0, -0.08),
        distance: 1.3,
        angles: [16.0, 30.0],
        height: 34.0,
        exposure: 5.0,
        radius: 0.004,
        ..Default::default()
    }
}

/// Radius of the curve of the lens in [`super::PresetId::Newton`], in metres.
pub const NEWTON_RADIUS: f32 = 100.0;

/// Radius of the ring of Newton's that is dark for the time `number`, for light of a wavelength in
/// nanometres straight from above.
pub fn dark_ring(number: u32, radius: f32, nanometres: f32) -> f32 {
    libm::sqrtf(number as f32 * nanometres * 1e-9 * radius)
}

/// Radius of the gap below that lens, in metres.
const GAP: f32 = 0.024;

/// The gap in [`super::PresetId::Newton`] for another curve of the lens, and if the lens is lifted by some
/// nanometres.
pub fn newton_gap(radius: f32, lift: f32) -> FilmMap {
    const SIZE: u32 = 512;
    let factors = (0..SIZE * SIZE)
        .map(|cell| {
            let [x, y] = [cell % SIZE, cell / SIZE]
                .map(|side| ((side as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0) * GAP);
            lift + (x * x + y * y) / (2.0 * radius) * 1e9
        })
        .collect();
    FilmMap {
        size: [SIZE; 2],
        factors,
    }
}

pub(super) fn newton() -> Preset {
    let gap = Film {
        map: Some(0),
        ..Film::one(Index::Even(1.0, 0.0), 1.0)
    };
    let things = vec![
        // The lens and the plate, as one piece of glass with a gap of air in it.
        // Its outer faces have a coat, so that they don't outshine the gap.
        Thing::new(
            Shape::cylinder(0.026, 0.006),
            Matter::Optic(Optic::Coated(
                Base::Glass(Glass::Crown),
                Film::clear_coat(550.0),
            )),
            Vec3::ZERO,
        ),
        Thing::new(
            Shape::Disc(GAP, 0.0),
            Matter::Optic(Optic::Skin(gap)),
            Vec3::ZERO,
        )
        .turned(facing(Vec3::Y)),
        Thing::new(
            Shape::pipe(0.030, 0.0263, 0.0065),
            matte([0.05, 0.05, 0.055]),
            Vec3::ZERO,
        ),
        floor_at(1.0, matte([0.02; 3]), vec3(0.0, -0.008, 0.0)),
        panel([0.12, 0.12], vec3(0.0, 0.2, -0.12), 3.0).turned(facing(vec3(0.0, -1.0, 0.6))),
    ];
    Preset {
        scene: Scene {
            things,
            sky: Sky::Even(0.05),
            ..Default::default()
        },
        films: vec![newton_gap(NEWTON_RADIUS, 0.0)],
        distance: 0.16,
        angles: [0.0, 59.0],
        height: 26.0,
        exposure: 1.7,
        radius: 0.0008,
        bounces: 24,
        ..Default::default()
    }
}

/// Thicknesses in nanometres of the two layers of the wing cases in [`super::PresetId::Beetle`], and their
/// indices of refraction.
pub const BEETLE: [[f32; 2]; 2] = [[88.0, 1.56], [82.0, 1.70]];

pub(super) fn beetle() -> Preset {
    let wing = |factor: f32, roughness: f32| {
        let [first, second] = BEETLE.map(|[thickness, index]| Layer {
            index: Index::Even(index, 0.004),
            thickness: thickness * factor,
        });
        Matter::Optic(Optic::Coated(
            Base::Dark {
                index: [1.6, 0.3],
                roughness,
            },
            Film {
                map: Some(0),
                ..Film::pairs(first, second, 10)
            },
        ))
    };
    // An ellipsoid that is long along `x`.
    let egg = |long: f32, wide: f32, matter: Matter, place: Vec3, tilt: f32| {
        let ratio = wide / long;
        let shape = Shape::Turned(vec![Piece::Side {
            low: -long,
            high: long,
            square: [wide * wide, 0.0, -ratio * ratio],
            outer: true,
        }]);
        Thing::new(shape, matter, place).turned(Quat::from_rotation_z(FRAC_PI_2 + tilt))
    };
    let black = matte([0.02, 0.028, 0.02]);
    // Two stripes along the back, where the layers are thicker.
    const SIZE: u32 = 128;
    let stripes = (0..SIZE * SIZE)
        .map(|cell| {
            let across = ((cell / SIZE) as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
            let away = (across.abs() - 0.42) / 0.13;
            1.0 + 0.24 * libm::expf(-away * away)
        })
        .collect();
    let mut things = vec![
        egg(
            0.0100,
            0.0066,
            wing(1.0, 0.22),
            vec3(0.0, 0.0072, 0.0),
            -0.06,
        ),
        egg(
            0.0042,
            0.0054,
            wing(1.12, 0.22),
            vec3(-0.0104, 0.0066, 0.0),
            0.1,
        ),
        egg(
            0.0028,
            0.0034,
            wing(1.2, 0.3),
            vec3(-0.0146, 0.0054, 0.0),
            0.2,
        ),
    ];
    // Legs and feelers.
    let mut stick = |from: Vec3, to: Vec3, radius: f32| {
        let turn = Quat::from_rotation_arc(Vec3::Y, (to - from).normalize());
        let shape = Shape::cylinder(radius, 0.5 * from.distance(to));
        things.push(Thing::new(shape, black, 0.5 * (from + to)).turned(turn));
    };
    for side in [-1.0, 1.0] {
        for (x, reach) in [(-0.010, -0.004), (-0.003, 0.001), (0.004, 0.005)] {
            let knee = vec3(x + 0.6 * reach, 0.0078, side * 0.0088);
            stick(vec3(x, 0.0045, side * 0.004), knee, 0.0007);
            stick(knee, vec3(x + 1.6 * reach, 0.0004, side * 0.0135), 0.0005);
        }
        stick(
            vec3(-0.0165, 0.0062, side * 0.0015),
            vec3(-0.0215, 0.0092, side * 0.0052),
            0.0003,
        );
    }
    things.extend([
        floor(0.6, matte([0.55, 0.5, 0.42])),
        panel([0.09, 0.05], vec3(-0.05, 0.13, 0.06), 6.0).turned(facing(vec3(0.05, -0.13, -0.06))),
        panel([0.05, 0.09], vec3(0.11, 0.08, -0.08), 4.0).turned(facing(vec3(-0.11, -0.08, 0.08))),
    ]);
    Preset {
        scene: Scene {
            things,
            sky: Sky::Day {
                low: [0.5, 0.52, 0.55],
                high: [0.35, 0.42, 0.55],
            },
            ..Default::default()
        },
        films: vec![FilmMap {
            size: [SIZE; 2],
            factors: stripes,
        }],
        target: vec3(-0.003, 0.005, 0.0),
        distance: 0.075,
        angles: [-28.0, 38.0],
        height: 28.0,
        exposure: 1.5,
        radius: 0.0004,
        ..Default::default()
    }
}

pub(super) fn lenses() -> Preset {
    let lens = |coat: bool, place: Vec3| {
        let matter = if coat {
            Matter::Optic(Optic::Coated(
                Base::Glass(Glass::Crown),
                Film::clear_coat(550.0),
            ))
        } else {
            clear(Glass::Crown)
        };
        let barrel = matte([0.05, 0.05, 0.055]);
        [
            Thing::new(Shape::lens(0.024, 0.09, 0.05, 0.012), matter, place),
            Thing::new(
                Shape::pipe(0.0275, 0.0243, 0.009),
                barrel,
                place - 0.003 * Vec3::Y,
            ),
        ]
    };
    let mut things = Vec::new();
    things.extend(lens(false, vec3(-0.034, 0.016, 0.0)));
    things.extend(lens(true, vec3(0.034, 0.016, 0.0)));
    things.extend([
        floor(1.0, matte([0.03, 0.03, 0.034])),
        panel([0.12, 0.05], vec3(0.0, 0.25, -0.16), 4.0).turned(facing(vec3(0.0, -0.25, 0.16))),
    ]);
    Preset {
        scene: Scene {
            things,
            sky: Sky::Even(0.25),
            ..Default::default()
        },
        target: vec3(0.0, 0.012, 0.0),
        distance: 0.24,
        angles: [0.0, 55.0],
        height: 30.0,
        exposure: 2.8,
        radius: 0.001,
        bounces: 24,
        ..Default::default()
    }
}

/// How hard the disc in [`super::PresetId::Stress`] is pressed, in newtons for each metre of its thickness.
pub const PRESS: f32 = 6.0e4;

pub(super) fn stress() -> Preset {
    let radius = 0.03;
    let plastic = |load| {
        Matter::Optic(Optic::Stressed(Stressed {
            glass: Glass::Ideal,
            coefficient: super::super::optics::stress::POLYCARBONATE,
            load,
        }))
    };
    let steel = Matter::Metal {
        metal: Metal::Aluminium,
        roughness: 0.4,
    };
    let disc = vec3(-0.052, 0.0, 0.0);
    let beam = vec3(0.045, 0.0, 0.0);
    let (long, half) = (0.045, 0.011);
    let (inner, outer) = (0.013, 0.036);
    let mut things = vec![
        Thing::new(
            Shape::cylinder(radius, 0.004),
            plastic(Load::Disc {
                radius,
                force: PRESS,
            }),
            disc,
        )
        .turned(Quat::from_rotation_x(FRAC_PI_2)),
        Thing::new(
            Shape::block(vec3(long, half, 0.004)),
            plastic(Load::Beam {
                half,
                stress: -4.0e6,
                inner,
                outer,
            }),
            beam,
        ),
    ];
    for side in [-1.0, 1.0] {
        things.push(Thing::new(
            Shape::block(vec3(0.012, 0.006, 0.008)),
            steel,
            disc + vec3(0.0, side * (radius + 0.0061), 0.0),
        ));
        // The beam is bent by two rollers from above, on two from below.
        for (x, up) in [(inner, 1.0), (outer, -1.0)] {
            things.push(
                Thing::new(
                    Shape::cylinder(0.004, 0.008),
                    steel,
                    beam + vec3(side * x, up * (half + 0.0041), 0.0),
                )
                .turned(Quat::from_rotation_x(FRAC_PI_2)),
            );
        }
    }
    things.extend([
        // Light through a sheet that lets the level part through.
        Thing::new(
            Shape::Sheet([0.16, 0.09]),
            Matter::Optic(Optic::Polariser(Polariser::FILM)),
            vec3(0.0, 0.0, -0.05),
        )
        .turned(Quat::from_rotation_z(FRAC_PI_4)),
        panel([0.3, 0.3], vec3(0.0, 0.0, -0.09), 1.0),
        panel([0.1, 0.1], vec3(0.1, 0.4, 0.4), 4.0).turned(facing(vec3(-0.1, -0.4, -0.4))),
    ]);
    // Large enough to fill the picture although it is turned.
    if let Shape::Sheet(half) = &mut things[8].shape {
        *half = [0.24, 0.24];
    }
    Preset {
        scene: Scene {
            things,
            ..Default::default()
        },
        distance: 0.36,
        angles: [0.0, 0.0],
        height: 20.0,
        exposure: 2.4,
        radius: 0.001,
        filter: Some(Filter {
            angle: 3.0 * FRAC_PI_4,
            kind: FilterKind::Line,
        }),
        ..Default::default()
    }
}

pub(super) fn ruler() -> Preset {
    let plastic = |map| {
        Matter::Optic(Optic::Stressed(Stressed {
            glass: Glass::Ideal,
            coefficient: super::super::optics::stress::POLYCARBONATE,
            load: Load::Map(map, 1.0),
        }))
    };
    let set_square = {
        let (sin, cos) = libm::sincosf(FRAC_PI_4);
        Shape::Cut(vec![
            Vec4::new(-1.0, 0.0, 0.0, 0.030),
            Vec4::new(0.0, -1.0, 0.0, 0.030),
            Vec4::new(sin, cos, 0.0, 0.0212),
            Vec4::new(0.0, 0.0, 1.0, 0.001),
            Vec4::new(0.0, 0.0, -1.0, 0.001),
        ])
    };
    let things = vec![
        Thing::new(
            Shape::block(vec3(0.085, 0.014, 0.0011)),
            plastic(0),
            vec3(0.0, 0.030, 0.002),
        )
        .turned(Quat::from_rotation_z(0.12)),
        Thing::new(set_square, plastic(1), vec3(-0.040, -0.024, 0.0)),
        Thing::new(
            Shape::cylinder(0.027, 0.0009),
            plastic(2),
            vec3(0.040, -0.024, 0.0),
        )
        .turned(Quat::from_rotation_x(FRAC_PI_2)),
        Thing::new(
            Shape::Sheet([0.3, 0.3]),
            Matter::Optic(Optic::Polariser(Polariser::FILM)),
            vec3(0.0, 0.0, -0.05),
        )
        .turned(Quat::from_rotation_z(FRAC_PI_4)),
        panel([0.32, 0.32], vec3(0.0, 0.0, -0.09), 1.0),
        panel([0.1, 0.1], vec3(0.1, 0.4, 0.4), 4.0).turned(facing(vec3(-0.1, -0.4, -0.4))),
    ];
    Preset {
        scene: Scene {
            things,
            ..Default::default()
        },
        stresses: vec![
            StressMap::frozen([0.085, 0.014], [256, 48], 3.0, 1.0e7, 1),
            StressMap::frozen([0.045, 0.045], [128, 128], 2.0, 1.2e7, 2),
            StressMap::frozen([0.027, 0.027], [128, 128], 2.5, 1.3e7, 3),
        ],
        distance: 0.36,
        angles: [0.0, 0.0],
        height: 20.0,
        exposure: 2.4,
        radius: 0.001,
        filter: Some(Filter {
            angle: 3.0 * FRAC_PI_4,
            kind: FilterKind::Line,
        }),
        ..Default::default()
    }
}

/// Angle between the axis of calcite and the normals of its natural faces, in radians.
pub const CALCITE_FACE: f32 = 44.61 * PI / 180.0;

/// The natural block of calcite: three pairs of faces that lean alike around the axis. It lies on one of
/// them. Returns the shape and the axis.
fn rhomb(half: [f32; 3]) -> (Shape, Vec3) {
    let (sin, cos) = libm::sincosf(CALCITE_FACE);
    let normals = [0.0_f32, 1.0, 2.0].map(|turn| {
        let (s, c) = libm::sincosf(turn * 2.0 * PI / 3.0);
        vec3(sin * s, cos, sin * c)
    });
    // Around the axis, up to here. Now lay the first face down.
    let lay = Quat::from_rotation_arc(normals[0], Vec3::Y);
    let planes = normals.iter().zip(half).flat_map(|(normal, half)| {
        let normal = lay * *normal;
        [normal.extend(half), (-normal).extend(half)]
    });
    (Shape::Cut(planes.collect()), lay * Vec3::Y)
}

pub(super) fn calcite() -> Preset {
    let (shape, axis) = rhomb([0.011, 0.02, 0.02]);
    let ink = matte([0.03, 0.03, 0.05]);
    let mut things = vec![
        Thing::new(
            shape,
            // Between parallel faces, colours part by less than can be seen here.
            Matter::Optic(Optic::Crystal(Block {
                even: true,
                ..Block::clear(Crystal::Calcite, axis)
            })),
            vec3(0.0, 0.0113, 0.0),
        )
        .turned(Quat::from_rotation_y(0.5)),
        floor(0.4, matte([0.86, 0.85, 0.8])),
        panel([0.12, 0.12], vec3(-0.2, 0.35, 0.1), 7.0).turned(facing(vec3(0.2, -0.35, -0.1))),
    ];
    // Lines and letters of ink, a little above the paper.
    let mut bar = |x: f32, z: f32, half: [f32; 2], turn: f32| {
        things.push(
            Thing::new(Shape::Sheet(half), ink, vec3(x, 0.0001, z))
                .turned(Quat::from_rotation_y(turn) * facing(Vec3::Y)),
        );
    };
    for row in [-2.0, 2.0] {
        bar(0.0, 0.0125 * row, [0.055, 0.0005], 0.0);
    }
    let (tall, wide, pen) = (0.0075, 0.0042, 0.0009);
    // F, E, R, R, O, N
    for (place, letter) in (0_u8..).zip(*b"FERRON") {
        let x = (f32::from(place) - 2.5) * 0.0145;
        let left = x - wide;
        match letter {
            b'F' | b'E' => {
                bar(left, 0.0, [pen, tall], 0.0);
                bar(x, pen - tall, [wide, pen], 0.0);
                bar(x - 0.0008, 0.0, [wide - 0.0008, pen], 0.0);
                if letter == b'E' {
                    bar(x, tall - pen, [wide, pen], 0.0);
                }
            }
            b'R' => {
                bar(left, 0.0, [pen, tall], 0.0);
                bar(x, pen - tall, [wide, pen], 0.0);
                bar(x, 0.0, [wide, pen], 0.0);
                bar(x + wide, -0.5 * tall, [pen, 0.5 * tall + 0.0004], 0.0);
                bar(x + 0.0012, 0.5 * tall, [pen, 0.56 * tall], 0.62);
            }
            b'O' => {
                for side in [-1.0, 1.0] {
                    bar(x + side * wide, 0.0, [pen, tall], 0.0);
                    bar(x, side * (tall - pen), [wide, pen], 0.0);
                }
            }
            _ => {
                bar(left, 0.0, [pen, tall], 0.0);
                bar(x + wide, 0.0, [pen, tall], 0.0);
                bar(x, 0.0, [pen, 1.08 * tall], 0.5);
            }
        }
    }
    Preset {
        scene: Scene {
            things,
            sky: Sky::Even(0.5),
            ..Default::default()
        },
        target: vec3(0.0, 0.004, 0.0),
        distance: 0.19,
        angles: [0.0, 66.0],
        height: 24.0,
        exposure: 0.9,
        radius: 0.0008,
        ..Default::default()
    }
}

pub(super) fn cross() -> Preset {
    let brass = Matter::Metal {
        metal: Metal::Gold,
        roughness: 0.3,
    };
    let things = vec![
        // The light comes from many sides, and leaves the plate in as many.
        Thing::new(
            Shape::Disc(0.03, 0.0),
            Matter::Optic(Optic::Plate(Plate {
                crystal: Crystal::Calcite,
                thickness: 0.4e-3,
                axis: Vec3::Z,
            })),
            Vec3::ZERO,
        ),
        Thing::new(Shape::pipe(0.036, 0.0298, 0.002), brass, Vec3::ZERO)
            .turned(Quat::from_rotation_x(FRAC_PI_2)),
        Thing::new(
            Shape::Sheet([0.12, 0.12]),
            Matter::Optic(Optic::Polariser(Polariser::FILM)),
            vec3(0.0, 0.0, -0.02),
        ),
        panel([0.2, 0.2], vec3(0.0, 0.0, -0.06), 1.0),
        panel([0.05, 0.05], vec3(-0.15, 0.35, 0.1), 5.0).turned(facing(vec3(0.15, -0.35, -0.1))),
    ];
    Preset {
        scene: Scene {
            things,
            ..Default::default()
        },
        distance: 0.075,
        angles: [0.0, 0.0],
        height: 56.0,
        exposure: 2.4,
        radius: 0.0005,
        filter: Some(UPRIGHT),
        ..Default::default()
    }
}

pub(super) fn discs() -> Preset {
    let disc = |grating, place: Vec3, toward: Vec3| {
        let plastic = clear(Glass::Crown);
        [
            Thing::new(
                Shape::Disc(0.058, 0.0215),
                Matter::Optic(Optic::Grating(grating)),
                place,
            )
            .turned(facing(toward)),
            Thing::new(Shape::pipe(0.0213, 0.0075, 0.0006), plastic, place)
                .turned(Quat::from_rotation_arc(Vec3::Y, toward.normalize())),
        ]
    };
    let mut things = Vec::new();
    let lying = vec3(0.045, 0.0012, 0.07);
    things.extend(disc(Grating::CD, lying, Vec3::Y));
    let lean = vec3(0.12, 0.42, 1.0);
    things.extend(disc(Grating::DVD, vec3(-0.075, 0.0555, 0.0), lean));
    let lamp_place = vec3(0.5, 0.65, 0.4);
    let to = vec3(-0.02, 0.02, 0.02);
    things.extend([
        floor(2.0, matte([0.32, 0.3, 0.28])),
        Thing::new(
            Shape::Sheet([2.0, 1.0]),
            matte([0.62, 0.62, 0.6]),
            vec3(0.0, 0.95, -0.45),
        ),
        beam(
            lamp_place,
            to,
            0.06,
            lamp(Colours::Glow(5200.0), 45.0, 16.0),
        ),
        // A tube behind the discs, whose light the grooves send to the camera. It is short along the light, so
        // that the colours stay apart, and long across it, so that many places show them.
        panel([0.3, 0.018], vec3(0.05, 0.4, -0.2), 14.0).turned(facing(vec3(0.0, -0.4, 0.24))),
    ]);
    Preset {
        scene: Scene {
            things,
            sky: Sky::Even(0.08),
            ..Default::default()
        },
        target: vec3(-0.012, 0.043, 0.0),
        distance: 0.5,
        angles: [-14.0, 24.0],
        height: 30.0,
        exposure: 1.5,
        radius: 0.0015,
        ..Default::default()
    }
}

/// A rough hill: a cap of a paraboloid that is `tall` above its rim.
fn hill(place: Vec3, half: f32, tall: f32, colour: [f32; 3]) -> Thing {
    let slope = half * half / tall;
    Thing::new(
        Shape::Turned(vec![
            Piece::Side {
                low: 0.0,
                high: tall,
                square: [half * half, -slope, 0.0],
                outer: true,
            },
            Piece::Flat {
                at: 0.0,
                from: 0.0,
                to: half,
                up: false,
            },
        ]),
        matte(colour),
        place,
    )
}

/// A tree of a ball on a stick, or a fir.
fn fir(place: Vec3, tall: f32, colour: [f32; 3]) -> Thing {
    let slope = 0.24;
    let wide = slope * tall;
    // A cone: `radius = slope (tall - y)`.
    Thing::new(
        Shape::Turned(vec![
            Piece::Side {
                low: 0.0,
                high: tall,
                square: [wide * wide, -2.0 * slope * wide, slope * slope],
                outer: true,
            },
            Piece::Flat {
                at: 0.0,
                from: 0.0,
                to: wide,
                up: false,
            },
        ]),
        matte(colour),
        place,
    )
}

pub(super) fn fog() -> Preset {
    let height = 16.0_f32.to_radians();
    let mut things = vec![
        // A bank of fog in the valley in front of a ridge that one stands on.
        Thing::new(
            Shape::block(vec3(130.0, 55.0, 40.0)),
            Matter::Cloud(Haze {
                scatter: 0.02,
                toward: Toward::Small(Mist::FOG),
            }),
            vec3(0.0, 5.0, -60.0),
        ),
        floor_at(170.0, matte([0.03, 0.045, 0.02]), vec3(0.0, -40.0, 0.0)),
        hill(
            vec3(-20.0, -41.0, -215.0),
            150.0,
            74.0,
            [0.045, 0.055, 0.04],
        ),
        hill(vec3(170.0, -41.0, -140.0), 120.0, 60.0, [0.04, 0.05, 0.035]),
        hill(
            vec3(-180.0, -41.0, -120.0),
            120.0,
            66.0,
            [0.04, 0.05, 0.035],
        ),
        hill(vec3(0.0, -24.0, 2.0), 30.0, 22.0, [0.09, 0.08, 0.05]),
    ];
    for (x, z, tall) in [(-15.0, -9.0, 9.0), (-19.0, -5.0, 7.0), (14.0, -10.0, 8.0)] {
        things.push(fir(vec3(x, -11.0, z), tall, [0.02, 0.035, 0.015]));
    }
    Preset {
        scene: Scene {
            things,
            sun: Some(Sun {
                toward: vec3(0.0, libm::tanf(height), 1.0),
                colours: Colours::Glow(5200.0),
                strength: 5.0,
                radius: 0.2666,
            }),
            sky: Sky::Day {
                low: [0.12, 0.15, 0.21],
                high: [0.05, 0.08, 0.15],
            },
            ..Default::default()
        },
        target: vec3(0.0, 3.0, -20.0),
        distance: 24.0,
        angles: [0.0, -1.0],
        height: 70.0,
        exposure: 1.9,
        white: Some(5400.0),
        radius: 0.3,
        ..Default::default()
    }
}

pub(super) fn corona() -> Preset {
    let toward = vec3(0.0, libm::tanf(0.42), -1.0);
    let mut things = vec![
        Thing::new(
            Shape::block(vec3(900.0, 20.0, 900.0)),
            Matter::Cloud(Haze {
                scatter: 0.006,
                toward: Toward::Small(Mist {
                    radius: 9.0,
                    spread: 0.012,
                }),
            }),
            vec3(0.0, 500.0, -1100.0),
        ),
        floor(3000.0, matte([0.03, 0.035, 0.03])),
    ];
    for (x, z, tall) in [
        (-9.0, -40.0, 17.0),
        (-13.5, -44.0, 14.0),
        (11.0, -46.0, 19.0),
        (15.5, -42.0, 13.0),
        (5.8, -52.0, 12.0),
    ] {
        things.push(fir(vec3(x, 0.0, z), tall, [0.012, 0.016, 0.012]));
    }
    Preset {
        scene: Scene {
            things,
            // The Moon, which looks as large as the Sun.
            sun: Some(Sun {
                toward,
                colours: Colours::Glow(4600.0),
                strength: 1.0,
                radius: 0.26,
            }),
            sky: Sky::Even(0.004),
            ..Default::default()
        },
        target: vec3(0.0, 1.7, 0.0) + toward.normalize() * 30.0 - vec3(0.0, 1.6, 0.0),
        distance: 30.0,
        angles: [0.0, -21.0],
        height: 26.0,
        exposure: 0.14,
        white: Some(4900.0),
        radius: 0.5,
        ..Default::default()
    }
}

/// The ice in [`super::PresetId::Halo`].
pub const DISPLAY: Ice = Ice {
    kinds: [
        Crystals {
            share: 0.45,
            ..Crystals::PLATES
        },
        Crystals {
            share: 0.35,
            ..Crystals::COLUMNS
        },
        Crystals {
            share: 0.6,
            ..Crystals::TUMBLING
        },
    ],
};

pub(super) fn halo() -> Preset {
    let height = 22.0_f32.to_radians();
    let mut things = vec![
        // Diamond dust: ice that falls out of clear and very cold air, here within a ball around the
        // camera.
        Thing::new(
            Shape::Ball(120.0),
            Matter::Cloud(Haze {
                scatter: 0.0016,
                toward: Toward::Ice(DISPLAY),
            }),
            vec3(0.0, 0.0, 0.0),
        ),
        floor(240.0, matte([0.8, 0.82, 0.86])),
        hill(vec3(-90.0, -1.0, -190.0), 100.0, 16.0, [0.72, 0.75, 0.8]),
        hill(vec3(100.0, -1.0, -210.0), 120.0, 24.0, [0.7, 0.73, 0.79]),
    ];
    for (x, z, tall) in [
        (-1.2, -26.0, 13.6),
        (-14.0, -30.0, 9.0),
        (-19.0, -36.0, 12.0),
        (-24.0, -31.0, 8.0),
        (17.0, -33.0, 10.0),
        (23.0, -38.0, 13.0),
        (30.0, -36.0, 9.0),
        (9.0, -60.0, 9.0),
        (-9.0, -64.0, 10.0),
    ] {
        things.push(fir(vec3(x, 0.0, z), tall, [0.03, 0.045, 0.035]));
    }
    Preset {
        scene: Scene {
            things,
            sun: Some(Sun {
                toward: vec3(0.0, libm::tanf(height), -1.0),
                colours: Colours::Glow(5300.0),
                strength: 3.0,
                radius: 0.2666,
            }),
            sky: Sky::Day {
                low: [0.28, 0.36, 0.5],
                high: [0.05, 0.1, 0.22],
            },
            ..Default::default()
        },
        target: vec3(0.0, 10.0, -20.0),
        distance: 22.0,
        angles: [0.0, -23.0],
        height: 75.0,
        exposure: 1.1,
        white: Some(5600.0),
        radius: 0.3,
        ..Default::default()
    }
}

pub(super) fn night() -> Preset {
    let mut things = vec![
        // A canal between a quay on each side, and a wall far away.
        Thing::new(
            Shape::Water {
                half: vec3(3.0, 0.5, 30.0),
                waves: Shape::waves(0.9, 0.006, 1.0, 0.0),
            },
            Matter::Glass {
                glass: Glass::Water,
                tint: [0.5, 0.75, 0.7],
                depth: 1.0,
                haze: Haze::NONE,
            },
            vec3(0.0, -0.8, -24.0),
        ),
        floor_at(40.0, matte([0.05, 0.05, 0.045]), vec3(0.0, -1.29, -20.0)),
        Thing::new(
            Shape::block(vec3(40.0, 5.0, 0.5)),
            matte([0.16, 0.12, 0.1]),
            vec3(0.0, 1.5, -56.0),
        ),
    ];
    for side in [-1.0_f32, 1.0] {
        things.push(Thing::new(
            Shape::block(vec3(4.0, 0.7, 30.0)),
            matte([0.2, 0.19, 0.18]),
            vec3(7.0 * side, -0.7, -24.0),
        ));
    }
    // Lamps on posts.
    for (at, (x, z, kelvin)) in [
        (-3.6, -3.0, 2600.0),
        (3.6, -8.0, 2600.0),
        (-3.6, -15.0, 2600.0),
        (3.6, -24.0, 2600.0),
        (-3.6, -36.0, 2600.0),
        (3.6, -48.0, 6500.0),
    ]
    .into_iter()
    .enumerate()
    {
        let tall = if at == 0 { 2.3 } else { 2.6 };
        things.push(Thing::new(
            Shape::Ball(0.045),
            lamp(Colours::Glow(kelvin), 2500.0, 90.0),
            vec3(x, tall + 0.05, z),
        ));
        things.push(Thing::new(
            Shape::block(vec3(0.03, 0.5 * tall, 0.03)),
            matte([0.05; 3]),
            vec3(x, 0.5 * tall, z),
        ));
    }
    // Lights for ships, which have one colour each, and a ball of steel on the quay.
    for (x, colour) in [(-1.6, 632.0), (1.6, 530.0)] {
        things.push(Thing::new(
            Shape::Ball(0.05),
            lamp(Colours::Line(colour), 1500.0, 90.0),
            vec3(x, 0.6, -30.0),
        ));
    }
    things.push(Thing::new(
        Shape::Ball(0.35),
        Matter::Metal {
            metal: Metal::Aluminium,
            roughness: 0.0,
        },
        vec3(-3.7, 0.35, -5.2),
    ));
    Preset {
        scene: Scene {
            things,
            sky: Sky::Day {
                low: [0.012, 0.014, 0.022],
                high: [0.003, 0.005, 0.012],
            },
            ..Default::default()
        },
        target: vec3(0.0, 1.2, -8.0),
        distance: 11.0,
        angles: [6.0, 3.0],
        height: 34.0,
        exposure: 1.6,
        white: Some(3400.0),
        radius: 0.05,
        opening: Some(Opening {
            width: 0.0015,
            blades: 6,
            turn: 0.2,
        }),
        ..Default::default()
    }
}

pub(super) fn laser() -> Preset {
    let steel = |roughness| Matter::Metal {
        metal: Metal::Aluminium,
        roughness,
    };
    let things = vec![
        Thing::new(
            Shape::Ball(0.03),
            lamp(Colours::Even, 900.0, 90.0),
            vec3(-1.5, 1.3, 0.2),
        ),
        floor_at(6.0, matte([0.3; 3]), Vec3::ZERO),
        Thing::new(
            Shape::block(vec3(4.0, 2.0, 0.1)),
            matte([0.16; 3]),
            vec3(0.0, 2.0, -1.0),
        ),
        Thing::new(
            Shape::block(vec3(0.16, 0.24, 0.16)),
            matte([0.8; 3]),
            vec3(-0.5, 0.24, -0.35),
        )
        .turned(Quat::from_rotation_y(0.5)),
        Thing::new(Shape::Ball(0.2), clear(Glass::Crown), vec3(0.06, 0.2, 0.12)),
        Thing::new(Shape::Ball(0.2), steel(0.35), vec3(0.55, 0.2, -0.3)),
    ];
    Preset {
        scene: Scene {
            things,
            ..Default::default()
        },
        target: vec3(0.0, 0.26, -0.1),
        distance: 2.6,
        angles: [6.0, 12.0],
        height: 32.0,
        exposure: 1.7,
        radius: 0.006,
        opening: Some(Opening {
            width: 0.0011,
            blades: 0,
            turn: 0.0,
        }),
        laser: Some(532.0),
        ..Default::default()
    }
}
