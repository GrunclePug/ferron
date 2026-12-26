//! Scenes to start from.

pub mod waves;

use std::f32::consts::{FRAC_PI_2, PI};

use glam::{Quat, Vec3};

use super::clock::LIGHT_SPEED;
use super::optics::{FilmMap, Filter, Opening, StressMap};
use super::scene::{
    Colours, Eye, Haze, Lamp, Mass, Matter, Rgb, Scene, SceneError, Sky, Sun, Thing, Toward,
};
use super::shape::{Piece, Shape};
use super::spectrum::{Glass, Metal};
use super::tracer::{TraceSettings, Tracer};

/// A scene to start from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum PresetId {
    /// A prism in haze throws a spectrum on a wall.
    #[default]
    Prism,
    /// Glass balls and a gold ring gather light on a table.
    Balls,
    /// Light through a glass of red wine.
    Wine,
    /// A brilliant splits white light into colours.
    Diamond,
    /// A rainbow in a cloud of drops.
    Rainbow,
    /// Sunlight through waves onto the floor of a pool.
    Pool,
    /// A ball of mirrors in a hazy room.
    Disco,
    /// Two lenses make a telescope.
    Telescope,
    /// A mass bends the light behind it into a ring.
    Ring,
    /// A closed room with one lamp.
    Room,
    /// Metals from polished to dull.
    Metals,
    /// A short pulse of light goes through a bottle of water with a drop of milk.
    Bottle,
    /// White pulses race through air, water, glass and diamond.
    Race,
    /// Sheets that let light through whose field lies one way.
    Sheets,
    /// A filter in front of the camera takes the shine off a pond.
    Pond,
    /// A soap bubble whose film flows.
    Bubble,
    /// A film of oil on a wet road.
    Oil,
    /// Rings of colour in the thin gap below a lens.
    Newton,
    /// A beetle whose colour comes from layers.
    Beetle,
    /// A lens with a coat that takes away its shine, next to a bare one.
    Lenses,
    /// Plastic under load between crossed filters.
    Stress,
    /// Stress that stayed in a ruler and other things from school.
    Ruler,
    /// A crystal that shows everything twice.
    Calcite,
    /// Rings and a cross in a crystal between crossed filters.
    Cross,
    /// A disc with music and one with a film, whose grooves make colours.
    Discs,
    /// A white bow in fog, and rings around the shadow of one's head.
    Fog,
    /// Coloured rings around the Moon behind a thin cloud.
    Corona,
    /// Halos, sundogs and arcs in ice crystals around the Sun.
    Halo,
    /// Lamps at night that the opening of the camera turns into stars.
    Night,
    /// Things in the light of a laser, which has grains.
    Laser,
}

/// A scene, and how to look at it.
#[derive(Debug, Clone, PartialEq)]
pub struct Preset {
    /// Things and light.
    pub scene: Scene,
    /// Point that the camera turns around.
    pub target: Vec3,
    /// Distance of the camera from it.
    pub distance: f32,
    /// Angles of the camera around it, in degrees: around the vertical, and up.
    pub angles: [f32; 2],
    /// Angle from the lower to the upper edge of the picture, in degrees.
    pub height: f32,
    /// Brightness, as a factor.
    pub exposure: f32,
    /// Temperature of the light that looks white, in kelvin.
    pub white: Option<f32>,
    /// Distance at which two paths count as meeting, in the first pass.
    pub radius: f32,
    /// Most straight pieces from a lamp to the eye.
    pub bounces: u32,
    /// How to look at it in slow motion.
    pub slow: Slow,
    /// Maps of films that things name.
    pub films: Vec<FilmMap>,
    /// Maps of stress that things name.
    pub stresses: Vec<StressMap>,
    /// A filter in front of the camera.
    pub filter: Option<Filter>,
    /// The opening of the camera, if light spreads at it.
    pub opening: Option<Opening>,
    /// The wavelength of a laser that all light comes from, in nanometres.
    pub laser: Option<f32>,
}

/// What to show of a scene in slow motion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Slow {
    /// From when to when light moves, in seconds.
    pub time: [f64; 2],
    /// How long the lamps flash, in seconds.
    pub flash: f64,
    /// How much brighter than the still picture to show it. There is less light in a moment.
    pub brighter: f32,
    /// Part of the still picture that is added, so that the things can be seen in the dark.
    pub still: f32,
}

impl Slow {
    /// The same with the way that light goes in a vacuum in these times, in metres.
    pub fn over([from, to]: [f64; 2], flash: f64, brighter: f32) -> Self {
        Self {
            time: [from / LIGHT_SPEED, to / LIGHT_SPEED],
            flash: flash / LIGHT_SPEED,
            brighter,
            still: 0.0,
        }
    }
}

impl Default for Slow {
    fn default() -> Self {
        Self::over([0.0, 12.0], 0.25, 8.0)
    }
}

impl Default for Preset {
    fn default() -> Self {
        Self {
            scene: Scene::default(),
            target: Vec3::ZERO,
            distance: 5.0,
            angles: [0.0, 20.0],
            height: 40.0,
            exposure: 1.0,
            white: Some(DAYLIGHT),
            radius: 0.01,
            bounces: 16,
            slow: Slow::default(),
            films: Vec::new(),
            stresses: Vec::new(),
            filter: None,
            opening: None,
            laser: None,
        }
    }
}

const DAYLIGHT: f32 = 5772.0;
/// A halogen lamp.
const WARM: f32 = 3200.0;

impl PresetId {
    /// Every scene.
    pub const ALL: [Self; 30] = [
        Self::Prism,
        Self::Balls,
        Self::Wine,
        Self::Diamond,
        Self::Rainbow,
        Self::Pool,
        Self::Disco,
        Self::Telescope,
        Self::Ring,
        Self::Room,
        Self::Metals,
        Self::Bottle,
        Self::Race,
        Self::Sheets,
        Self::Pond,
        Self::Bubble,
        Self::Oil,
        Self::Newton,
        Self::Beetle,
        Self::Lenses,
        Self::Stress,
        Self::Ruler,
        Self::Calcite,
        Self::Cross,
        Self::Discs,
        Self::Fog,
        Self::Corona,
        Self::Halo,
        Self::Night,
        Self::Laser,
    ];

    /// Short name, as on the command line.
    pub fn slug(self) -> &'static str {
        match self {
            Self::Prism => "prism",
            Self::Balls => "balls",
            Self::Wine => "wine",
            Self::Diamond => "diamond",
            Self::Rainbow => "rainbow",
            Self::Pool => "pool",
            Self::Disco => "disco",
            Self::Telescope => "telescope",
            Self::Ring => "ring",
            Self::Room => "room",
            Self::Metals => "metals",
            Self::Bottle => "bottle",
            Self::Race => "race",
            Self::Sheets => "sheets",
            Self::Pond => "pond",
            Self::Bubble => "bubble",
            Self::Oil => "oil",
            Self::Newton => "newton",
            Self::Beetle => "beetle",
            Self::Lenses => "lenses",
            Self::Stress => "stress",
            Self::Ruler => "ruler",
            Self::Calcite => "calcite",
            Self::Cross => "cross",
            Self::Discs => "discs",
            Self::Fog => "fog",
            Self::Corona => "corona",
            Self::Halo => "halo",
            Self::Night => "night",
            Self::Laser => "laser",
        }
    }

    /// Build it.
    pub fn build(self) -> Preset {
        match self {
            Self::Prism => prism(),
            Self::Balls => balls(),
            Self::Wine => wine(),
            Self::Diamond => diamond(),
            Self::Rainbow => rainbow(),
            Self::Pool => pool(0.0),
            Self::Disco => disco(),
            Self::Telescope => telescope(),
            Self::Ring => ring(),
            Self::Room => room(),
            Self::Metals => metals(),
            Self::Bottle => bottle(),
            Self::Race => race(),
            Self::Sheets => waves::sheets(),
            Self::Pond => waves::pond(),
            Self::Bubble => waves::bubble(&waves::fresh_bubble(3)),
            Self::Oil => waves::oil(),
            Self::Newton => waves::newton(),
            Self::Beetle => waves::beetle(),
            Self::Lenses => waves::lenses(),
            Self::Stress => waves::stress(),
            Self::Ruler => waves::ruler(),
            Self::Calcite => waves::calcite(),
            Self::Cross => waves::cross(),
            Self::Discs => waves::discs(),
            Self::Fog => waves::fog(),
            Self::Corona => waves::corona(),
            Self::Halo => waves::halo(),
            Self::Night => waves::night(),
            Self::Laser => waves::laser(),
        }
    }
}

impl Preset {
    /// Give a tracer the scene, the maps that its things name, the filter, the opening, the laser, the camera
    /// at its start and the settings.
    ///
    /// # Errors
    ///
    /// If the scene was changed to one that can't be drawn.
    pub fn show(&self, tracer: &mut Tracer) -> Result<(), SceneError> {
        tracer.set_scene(&self.scene)?;
        tracer.set_films(&self.films);
        tracer.set_stresses(&self.stresses);
        tracer.set_filter(self.filter);
        tracer.set_opening(self.opening);
        tracer.set_laser(self.laser);
        tracer.set_eye(self.eye());
        tracer.set_settings(TraceSettings {
            bounces: self.bounces,
            radius: self.radius,
            ..Default::default()
        });
        Ok(())
    }

    /// The camera at its start.
    pub fn eye(&self) -> Eye {
        let [around, up] = self.angles.map(f32::to_radians);
        let (sin, cos) = libm::sincosf(around);
        let (up_sin, up_cos) = libm::sincosf(up);
        let away = Vec3::new(sin * up_cos, up_sin, cos * up_cos);
        Eye::looking(
            self.target + self.distance * away,
            self.target,
            self.height.to_radians(),
        )
    }
}

/// Matter with one colour that scatters evenly.
pub fn matte(colour: Rgb) -> Matter {
    Matter::Matte {
        colour,
        squares: None,
    }
}

/// Glass without colour or haze.
pub fn clear(glass: Glass) -> Matter {
    Matter::Glass {
        glass,
        tint: [1.0; 3],
        depth: 1.0,
        haze: Haze::NONE,
    }
}

/// Turns a flat thing or a lens so that its front, `z`, faces a direction.
pub fn facing(direction: Vec3) -> Quat {
    Quat::from_rotation_arc(Vec3::Z, direction.normalize())
}

fn floor(half: f32, matter: Matter) -> Thing {
    Thing::new(Shape::Sheet([half, half]), matter, Vec3::ZERO).turned(facing(Vec3::Y))
}

fn haze(scatter: f32, ahead: f32) -> Haze {
    Haze {
        scatter,
        toward: Toward::Ahead(ahead),
    }
}

fn lamp(colours: Colours, radiance: f32, spread: f32) -> Matter {
    Matter::Lamp(Lamp {
        colours,
        radiance,
        spread,
    })
}

/// A disc that sends a beam towards a point.
fn beam(from: Vec3, to: Vec3, radius: f32, matter: Matter) -> Thing {
    Thing::new(Shape::Disc(radius, 0.0), matter, from).turned(facing(to - from))
}

/// Angle at which light must meet a prism with three equal sides so that it goes through
/// symmetrically and turns the least, and the angle it turns by, in radians.
pub fn least_turn(index: f32) -> [f32; 2] {
    let meet = libm::asinf(0.5 * index);
    [meet, 2.0 * meet - PI / 3.0]
}

fn prism() -> Preset {
    let glass = Glass::Flint;
    let [_, turn] = least_turn(glass.index(560.0) as f32);
    let (sin, cos) = libm::sincosf(turn);
    let middle = Vec3::new(0.0, 0.5, 0.0);
    // The beam comes along x and is turned around the vertical.
    let out = Vec3::new(cos, 0.0, sin);
    // The way in and the way out are at the same angle to the base, which is on the far side of
    // the turn.
    let base = (out - Vec3::X).normalize();
    let away = libm::atan2f(base.x, base.z);
    // The beam goes through the middle of the sides, half way between tip and base.
    let radius = 0.42;
    let inside = -base * radius * 0.25;
    let source = middle + inside - Vec3::X * 2.6 - base * 0.5 * radius * libm::tanf(0.5 * turn);
    Preset {
        scene: Scene {
            things: vec![
                Thing::new(Shape::bar(3, radius, 0.32), clear(glass), middle)
                    .turned(Quat::from_rotation_y(away)),
                Thing::new(
                    Shape::cylinder(0.4, 0.09),
                    matte([0.05, 0.05, 0.055]),
                    Vec3::new(0.0, 0.09, 0.0),
                ),
                floor(6.0, matte([0.22, 0.21, 0.2])),
                Thing::new(
                    Shape::Sheet([1.3, 0.7]),
                    matte([0.85; 3]),
                    middle + out * 2.6 + Vec3::Y * 0.1,
                )
                .turned(facing(-out)),
                beam(
                    source,
                    source + Vec3::X,
                    0.035,
                    lamp(Colours::Glow(DAYLIGHT), 3.0e6, 0.25),
                ),
                Thing::new(
                    Shape::cylinder(0.07, 0.2),
                    matte([0.06, 0.06, 0.065]),
                    source - Vec3::X * 0.205,
                )
                .turned(Quat::from_rotation_z(FRAC_PI_2)),
            ],
            sky: Sky::Even(0.016),
            air: haze(0.06, 0.3),
            ..Default::default()
        },
        target: Vec3::new(0.1, 0.42, 1.0),
        distance: 5.4,
        angles: [196.0, 27.0],
        height: 36.0,
        exposure: 7.0,
        radius: 0.012,
        ..Default::default()
    }
}

fn balls() -> Preset {
    Preset {
        scene: Scene {
            things: vec![
                Thing::new(
                    Shape::Ball(0.5),
                    clear(Glass::Crown),
                    Vec3::new(0.0, 0.5, 0.0),
                ),
                Thing::new(
                    Shape::Ball(0.28),
                    Matter::Glass {
                        glass: Glass::Crown,
                        tint: [0.15, 0.55, 0.95],
                        depth: 0.5,
                        haze: Haze::NONE,
                    },
                    Vec3::new(-1.0, 0.28, 0.35),
                ),
                Thing::new(
                    Shape::pipe(0.42, 0.39, 0.12),
                    Matter::Metal {
                        metal: Metal::Gold,
                        roughness: 0.0,
                    },
                    Vec3::new(1.05, 0.12, 0.35),
                ),
                floor(5.0, matte([0.75, 0.73, 0.7])),
                Thing::new(
                    Shape::Ball(0.07),
                    lamp(Colours::Glow(WARM), 900.0, 90.0),
                    Vec3::new(-1.3, 2.2, -1.7),
                ),
            ],
            sky: Sky::Even(0.03),
            ..Default::default()
        },
        target: Vec3::new(0.1, 0.25, 0.3),
        distance: 4.2,
        angles: [12.0, 34.0],
        height: 36.0,
        white: Some(WARM + 600.0),
        radius: 0.012,
        ..Default::default()
    }
}

fn wine() -> Preset {
    let height = 2.0;
    let middle = Vec3::new(0.0, 0.5 * height, 0.0);
    Preset {
        scene: Scene {
            things: vec![
                Thing::new(Shape::wine_glass(height), clear(Glass::Crown), middle),
                Thing::new(
                    Shape::wine(height, 0.68),
                    Matter::Glass {
                        glass: Glass::Water,
                        tint: [0.72, 0.04, 0.09],
                        depth: 0.35,
                        haze: Haze::NONE,
                    },
                    middle,
                ),
                floor(30.0, matte([0.82, 0.8, 0.76])),
                Thing::new(
                    Shape::Ball(0.12),
                    lamp(Colours::Glow(WARM), 900.0, 90.0),
                    Vec3::new(-2.5, 3.9, -2.1),
                ),
            ],
            sky: Sky::Day {
                low: [0.11, 0.07, 0.045],
                high: [0.09, 0.075, 0.06],
            },
            ..Default::default()
        },
        target: Vec3::new(0.45, 0.75, 0.3),
        distance: 6.2,
        angles: [24.0, 24.0],
        height: 34.0,
        white: Some(WARM + 600.0),
        radius: 0.02,
        bounces: 20,
        ..Default::default()
    }
}

fn diamond() -> Preset {
    let radius = 0.5;
    // The brilliant lies on its girdle and its tip.
    let depth = radius * libm::tanf(40.75_f32.to_radians()) + 0.02 * radius;
    let lean = libm::atan2f(depth, radius);
    let turn = Quat::from_rotation_y(0.4) * Quat::from_rotation_z(-(FRAC_PI_2 - lean));
    let rests = depth * libm::cosf(FRAC_PI_2 - lean);
    let small = |place: Vec3, radiance: f32| {
        Thing::new(
            Shape::Ball(0.05),
            lamp(Colours::Glow(DAYLIGHT), radiance, 90.0),
            place,
        )
    };
    Preset {
        scene: Scene {
            things: vec![
                Thing::new(
                    Shape::brilliant(radius),
                    clear(Glass::Diamond),
                    Vec3::new(0.0, rests, 0.0),
                )
                .turned(turn),
                floor(12.0, matte([0.3, 0.3, 0.33])),
                small(Vec3::new(-2.6, 2.2, 1.9), 260.0),
                small(Vec3::new(-0.4, 3.4, 2.4), 260.0),
                small(Vec3::new(2.3, 2.9, 1.1), 260.0),
                small(Vec3::new(1.4, 3.0, -2.2), 260.0),
                small(Vec3::new(-2.0, 3.3, -1.4), 260.0),
            ],
            sun: Some(Sun {
                toward: Vec3::new(0.75, 1.0, -0.55),
                colours: Colours::Glow(DAYLIGHT),
                strength: 3.2,
                radius: 0.2666,
            }),
            sky: Sky::Even(0.012),
            ..Default::default()
        },
        target: Vec3::new(-0.12, 0.26, 0.12),
        distance: 3.2,
        angles: [-28.0, 40.0],
        height: 34.0,
        exposure: 1.3,
        radius: 0.012,
        bounces: 28,
        ..Default::default()
    }
}

fn rainbow() -> Preset {
    let height = 17.0_f32.to_radians();
    let mut things = vec![
        Thing::new(
            Shape::block(Vec3::new(400.0, 60.0, 90.0)),
            Matter::Cloud(Haze {
                scatter: 0.004,
                toward: Toward::Drops,
            }),
            Vec3::new(0.0, 50.0, -108.0),
        ),
        floor(4000.0, matte([0.13, 0.2, 0.05])),
    ];
    let hill = |x: f32, z: f32, half: f32, tall: f32| {
        // A cap of a paraboloid.
        let slope = half * half / tall;
        Thing::new(
            Shape::Turned(vec![
                Piece::Side {
                    low: -1.0,
                    high: tall,
                    square: [half * half, -slope, 0.0],
                    outer: true,
                },
                Piece::Flat {
                    at: -1.0,
                    from: 0.0,
                    to: libm::sqrtf(half * half + slope),
                    up: false,
                },
            ]),
            matte([0.07, 0.13, 0.04]),
            Vec3::new(x, 0.0, z),
        )
    };
    things.extend([
        hill(-150.0, -330.0, 190.0, 34.0),
        hill(130.0, -420.0, 260.0, 46.0),
    ]);
    for (x, z, tall) in [(-27.0, -62.0, 7.0), (-19.5, -70.0, 9.0), (36.0, -84.0, 8.0)] {
        things.push(Thing::new(
            Shape::cylinder(0.05 * tall, 0.3 * tall),
            matte([0.1, 0.07, 0.05]),
            Vec3::new(x, 0.3 * tall, z),
        ));
        things.push(Thing::new(
            Shape::Ball(0.36 * tall),
            matte([0.06, 0.13, 0.03]),
            Vec3::new(x, 0.8 * tall, z),
        ));
    }
    Preset {
        scene: Scene {
            things,
            sun: Some(Sun {
                toward: Vec3::new(-0.25, libm::tanf(height), 1.0),
                colours: Colours::Glow(5200.0),
                strength: 4.2,
                radius: 0.2666,
            }),
            sky: Sky::Day {
                low: [0.1, 0.115, 0.15],
                high: [0.045, 0.06, 0.1],
            },
            ..Default::default()
        },
        target: Vec3::new(10.0, 14.0, -40.0),
        distance: 42.0,
        angles: [-8.0, -14.0],
        height: 62.0,
        exposure: 1.5,
        white: Some(5400.0),
        radius: 0.3,
        ..Default::default()
    }
}

/// The pool at a time in seconds, by which the waves move.
pub fn pool(time: f32) -> Preset {
    let (half, depth) = (2.6, 1.5);
    let tiles = Matter::Matte {
        colour: [0.8, 0.86, 0.88],
        squares: Some((0.26, [0.5, 0.72, 0.78])),
    };
    let wall = |towards: Vec3| {
        Thing::new(
            Shape::Sheet([half, 0.5 * depth + 0.04]),
            tiles,
            Vec3::new(0.0, 0.04 - 0.5 * depth, 0.0) - towards * half,
        )
        .turned(facing(towards))
    };
    let edge = |towards: Vec3| {
        let across = if towards.x == 0.0 {
            Vec3::new(half + 0.6, 0.06, 0.3)
        } else {
            Vec3::new(0.3, 0.06, half)
        };
        Thing::new(
            Shape::block(across),
            matte([0.72, 0.68, 0.6]),
            Vec3::new(0.0, 0.14, 0.0) - towards * (half + 0.3),
        )
    };
    let sides = [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z];
    let mut things = vec![
        Thing::new(
            Shape::Water {
                half: Vec3::new(half + 0.05, 0.5 * depth, half + 0.05),
                waves: Shape::waves(1.7, 0.055, depth, time),
            },
            Matter::Glass {
                glass: Glass::Water,
                tint: [0.55, 0.9, 0.95],
                depth: 4.0,
                haze: haze(0.02, 0.6),
            },
            Vec3::new(0.0, -0.5 * depth, 0.0),
        ),
        Thing::new(
            Shape::Sheet([half, half]),
            tiles,
            Vec3::new(0.0, 0.03 - depth, 0.0),
        )
        .turned(facing(Vec3::Y)),
        Thing::new(
            Shape::Ball(0.3),
            matte([0.85, 0.2, 0.08]),
            Vec3::new(0.9, 0.33 - depth, 0.5),
        ),
    ];
    things.extend(sides.map(wall));
    things.extend(sides.map(edge));
    Preset {
        scene: Scene {
            things,
            sun: Some(Sun {
                toward: Vec3::new(0.45, 1.0, -0.35),
                colours: Colours::Glow(DAYLIGHT),
                strength: 3.0,
                radius: 0.2666,
            }),
            sky: Sky::Day {
                low: [0.45, 0.55, 0.7],
                high: [0.12, 0.22, 0.45],
            },
            ..Default::default()
        },
        target: Vec3::new(0.0, -0.75, 0.0),
        distance: 6.4,
        angles: [24.0, 48.0],
        height: 42.0,
        radius: 0.025,
        ..Default::default()
    }
}

fn disco() -> Preset {
    let ball = Vec3::new(0.0, 2.1, 0.0);
    let spot = |from: Vec3, colours, radiance| {
        let to = ball - from;
        beam(
            from,
            from + to,
            0.05,
            lamp(colours, radiance, 6.6 * 2.8 / to.length()),
        )
    };
    let wall = |towards: Vec3, half: [f32; 2], place: Vec3| {
        Thing::new(Shape::Sheet(half), matte([0.5, 0.48, 0.5]), place).turned(facing(towards))
    };
    Preset {
        scene: Scene {
            things: vec![
                Thing::new(
                    Shape::Tiled(0.34, 20),
                    Matter::Metal {
                        metal: Metal::Silver,
                        roughness: 0.0,
                    },
                    ball,
                ),
                Thing::new(
                    Shape::cylinder(0.012, 0.35),
                    matte([0.1; 3]),
                    ball + Vec3::Y * 0.65,
                ),
                floor(3.5, matte([0.3, 0.22, 0.16])),
                wall(Vec3::Z, [3.5, 1.6], Vec3::new(0.0, 1.55, -3.0)),
                wall(Vec3::X, [3.5, 1.6], Vec3::new(-3.4, 1.55, 0.0)),
                wall(Vec3::NEG_X, [3.5, 1.6], Vec3::new(3.4, 1.55, 0.0)),
                wall(Vec3::NEG_Y, [3.5, 3.5], Vec3::new(0.0, 3.1, 0.0)),
                spot(Vec3::new(-2.6, 0.6, 1.6), Colours::Glow(DAYLIGHT), 9000.0),
                spot(Vec3::new(2.4, 0.9, 1.9), Colours::Line(605.0), 5000.0),
                spot(Vec3::new(1.2, 2.9, -2.6), Colours::Line(470.0), 9000.0),
            ],
            sky: Sky::Even(0.0),
            air: haze(0.05, 0.2),
            ..Default::default()
        },
        target: Vec3::new(0.0, 1.6, -0.3),
        distance: 5.0,
        angles: [6.0, -2.0],
        height: 48.0,
        radius: 0.02,
        ..Default::default()
    }
}

/// Focal length of a lens in air for light close to its axis, with the thickness of the glass
/// between its faces (the lensmaker's equation).
pub fn focal_length(index: f32, lower: f32, upper: f32, middle: f32) -> f32 {
    let more = index - 1.0;
    1.0 / (more * (1.0 / lower + 1.0 / upper - more * middle / (index * lower * upper)))
}

/// Radius, curvature and thickness of the two lenses of the telescope, and the middle between
/// their centres.
pub const TELESCOPE: [[f32; 3]; 2] = [[0.42, 2.0, 0.12], [0.2, 0.62, 0.09]];

fn telescope() -> Preset {
    let glass = Glass::Crown;
    let index = glass.index(560.0) as f32;
    let [front, back] = TELESCOPE;
    let lens = |[radius, curve, middle]: [f32; 3]| Shape::lens(radius, curve, curve, middle);
    let focus = |[_, curve, middle]: [f32; 3]| focal_length(index, curve, curve, middle);
    // The focal length counts from a plane inside the lens, not from its middle.
    let inside = |lens: [f32; 3]| {
        let [_, curve, middle] = lens;
        middle * (0.5 - focus(lens) * (index - 1.0) / (index * curve))
    };
    let apart = focus(front) + focus(back) + inside(front) + inside(back);
    let height = 0.75;
    let first = Vec3::new(-1.2, height, 0.0);
    let second = first + Vec3::X * apart;
    let along = Quat::from_rotation_z(-FRAC_PI_2);
    let star = |angle: f32, colours, radiance| {
        // All light of a star comes from the same direction.
        let (sin, cos) = libm::sincosf(angle.to_radians());
        let way = Vec3::new(cos, 0.0, sin);
        beam(
            first - way * 1.5,
            first,
            0.33,
            lamp(colours, radiance, 0.06),
        )
    };
    let mount = |place: Vec3, radius: f32| {
        Thing::new(
            Shape::pipe(radius + 0.05, radius - 0.004, 0.05),
            matte([0.08, 0.08, 0.09]),
            place,
        )
        .turned(along)
    };
    let foot = |place: Vec3, radius: f32| {
        let half = 0.5 * (height - radius - 0.04);
        Thing::new(
            Shape::cylinder(0.03, half),
            matte([0.08, 0.08, 0.09]),
            Vec3::new(place.x, half, place.z),
        )
    };
    Preset {
        scene: Scene {
            things: vec![
                Thing::new(lens(front), clear(glass), first).turned(along),
                Thing::new(lens(back), clear(glass), second).turned(along),
                mount(first, front[0]),
                mount(second, back[0]),
                foot(first, front[0]),
                foot(second, back[0]),
                floor(6.0, matte([0.2, 0.2, 0.21])),
                Thing::new(
                    Shape::Sheet([0.8, 0.6]),
                    matte([0.8; 3]),
                    second + Vec3::new(1.5, 0.0, 0.0),
                )
                .turned(facing(Vec3::NEG_X)),
                star(-0.9, Colours::Line(610.0), 2.2e6),
                star(0.9, Colours::Line(490.0), 2.2e6),
            ],
            sky: Sky::Even(0.016),
            air: haze(0.07, 0.2),
            ..Default::default()
        },
        target: Vec3::new(0.3, 0.6, 0.0),
        distance: 5.4,
        angles: [-24.0, 38.0],
        height: 34.0,
        exposure: 3.0,
        white: None,
        radius: 0.012,
        ..Default::default()
    }
}

/// Schwarzschild radius of the mass, and its distance from the lamps behind it and from the
/// eye.
pub const RING: [f32; 3] = [0.09, 12.0, 11.0];

/// Radius of Einstein's ring in radians, for a lamp right behind a mass, where space is only
/// slightly curved.
pub fn einstein_ring(radius: f32, behind: f32, ahead: f32) -> f32 {
    libm::sqrtf(2.0 * radius * behind / (ahead * (ahead + behind)))
}

fn ring() -> Preset {
    let [radius, behind, ahead] = RING;
    let galaxy = |x: f32, y: f32, size: f32, kelvin: f32, radiance: f32| {
        Thing::new(
            Shape::Ball(size),
            lamp(Colours::Glow(kelvin), radiance, 90.0),
            Vec3::new(x, y, -behind),
        )
    };
    Preset {
        scene: Scene {
            things: vec![
                galaxy(0.12, 0.05, 0.3, 4600.0, 1.6),
                galaxy(1.9, 0.7, 0.16, 9000.0, 1.4),
                galaxy(-1.5, 1.6, 0.13, 3600.0, 1.4),
                galaxy(-2.6, -1.2, 0.2, 6500.0, 1.0),
                galaxy(3.6, -1.9, 0.15, 12_000.0, 1.0),
                galaxy(0.6, -3.1, 0.12, 4000.0, 1.2),
            ],
            sky: Sky::Stars(0.05),
            mass: Some(Mass {
                place: Vec3::ZERO,
                radius,
            }),
            ..Default::default()
        },
        distance: ahead,
        angles: [0.0, 0.0],
        height: 24.0,
        radius: 0.05,
        ..Default::default()
    }
}

fn room() -> Preset {
    let half = 1.5;
    let side = |towards: Vec3, colour| {
        Thing::new(
            Shape::Sheet([half, half]),
            matte(colour),
            Vec3::new(0.0, half, 0.0) - towards * half,
        )
        .turned(facing(towards))
    };
    let white = [0.76; 3];
    Preset {
        scene: Scene {
            things: vec![
                Thing::new(
                    Shape::Ball(0.45),
                    clear(Glass::Flint),
                    Vec3::new(0.55, 0.45, 0.35),
                ),
                side(Vec3::X, [0.65, 0.06, 0.05]),
                side(Vec3::NEG_X, [0.1, 0.42, 0.09]),
                side(Vec3::Y, white),
                side(Vec3::NEG_Y, white),
                side(Vec3::Z, white),
                Thing::new(
                    Shape::Ball(0.45),
                    Matter::Metal {
                        metal: Metal::Silver,
                        roughness: 0.0,
                    },
                    Vec3::new(-0.6, 0.45, -0.5),
                ),
                Thing::new(
                    Shape::Sheet([0.3, 0.3]),
                    lamp(Colours::Glow(WARM), 22.0, 90.0),
                    Vec3::new(0.0, 2.0 * half - 0.01, 0.0),
                )
                .turned(facing(Vec3::NEG_Y)),
            ],
            ..Default::default()
        },
        target: Vec3::new(0.0, 1.5, 0.0),
        distance: 5.6,
        angles: [0.0, 0.0],
        height: 40.0,
        white: Some(WARM + 400.0),
        radius: 0.02,
        ..Default::default()
    }
}

fn metals() -> Preset {
    let mut things = vec![
        Thing {
            shape: Shape::Sheet([7.0, 7.0]),
            matter: Matter::Matte {
                colour: [0.5; 3],
                squares: Some((0.5, [0.28; 3])),
            },
            place: Vec3::ZERO,
            turn: facing(Vec3::Y),
        },
        Thing::new(
            Shape::Sheet([1.6, 0.5]),
            lamp(Colours::Glow(DAYLIGHT), 6.0, 90.0),
            Vec3::new(-1.0, 3.2, 1.6),
        )
        .turned(facing(Vec3::new(1.0, -3.0, -1.6))),
        Thing::new(
            Shape::Ball(0.09),
            lamp(Colours::Glow(DAYLIGHT), 140.0, 90.0),
            Vec3::new(2.6, 2.4, 0.4),
        ),
    ];
    for (row, metal) in [Metal::Gold, Metal::Copper, Metal::Aluminium]
        .into_iter()
        .enumerate()
    {
        for column in 0..5 {
            things.push(Thing::new(
                Shape::Ball(0.28),
                Matter::Metal {
                    metal,
                    roughness: 0.2 * column as f32,
                },
                Vec3::new(
                    0.68 * (column as f32 - 2.0),
                    0.28,
                    0.75 * (row as f32 - 1.0),
                ),
            ));
        }
    }
    Preset {
        scene: Scene {
            things,
            sky: Sky::Day {
                low: [0.32, 0.34, 0.38],
                high: [0.1, 0.13, 0.2],
            },
            ..Default::default()
        },
        target: Vec3::new(0.0, 0.2, 0.0),
        distance: 5.4,
        angles: [-14.0, 32.0],
        height: 32.0,
        ..Default::default()
    }
}

/// The scene of the first film of light on its way, by Velten et al. (2013): a pulse that is shorter
/// than a millimetre there, and a little longer here.
fn bottle() -> Preset {
    let (body, neck) = (0.045_f32, 0.014_f32);
    let (shoulder, rim, half) = (0.04_f32, 0.115_f32, 0.15_f32);
    // r² falls evenly from the body to the neck.
    let slope = (neck * neck - body * body) / (rim - shoulder);
    let side = |low, high, square| Piece::Side {
        low,
        high,
        square,
        outer: true,
    };
    let end = |at, to, up| Piece::Flat {
        at,
        from: 0.0,
        to,
        up,
    };
    let bottle = Shape::Turned(vec![
        end(-half, body, false),
        side(-half, shoulder, [body * body, 0.0, 0.0]),
        side(shoulder, rim, [body * body - slope * shoulder, slope, 0.0]),
        side(rim, half, [neck * neck, 0.0, 0.0]),
        end(half, neck, true),
    ]);
    let along_x = Quat::from_rotation_z(-FRAC_PI_2);
    let axis = Vec3::Y * (body + 0.001);
    Preset {
        scene: Scene {
            things: vec![
                Thing::new(
                    bottle,
                    Matter::Glass {
                        glass: Glass::Water,
                        tint: [0.97, 0.99, 1.0],
                        depth: 1.0,
                        haze: haze(1.6, 0.6),
                    },
                    axis,
                )
                .turned(along_x),
                Thing::new(
                    Shape::cylinder(0.017, 0.012),
                    matte([0.75, 0.1, 0.06]),
                    axis + Vec3::X * (half + 0.0125),
                )
                .turned(along_x),
                Thing::new(
                    Shape::Ball(0.034),
                    matte([0.7, 0.09, 0.04]),
                    Vec3::new(0.21, 0.034, -0.07),
                ),
                floor(0.6, matte([0.45, 0.43, 0.42])),
                Thing::new(
                    Shape::Sheet([0.6, 0.3]),
                    matte([0.4, 0.42, 0.46]),
                    Vec3::new(0.0, 0.3, -0.16),
                ),
                beam(
                    axis - Vec3::X * (half + 0.05),
                    axis,
                    0.004,
                    lamp(Colours::Glow(DAYLIGHT), 2.0e8, 0.2),
                ),
            ],
            ..Default::default()
        },
        target: Vec3::new(0.02, 0.045, 0.0),
        distance: 0.56,
        angles: [0.0, 14.0],
        height: 32.0,
        radius: 0.002,
        bounces: 24,
        slow: Slow {
            still: 0.004,
            ..Slow::over([0.0, 0.8], 0.025, 8.0)
        },
        ..Default::default()
    }
}

/// What the lanes of [`PresetId::Race`] are filled with, from the back to the front. The first is
/// air.
pub const LANES: [Option<Glass>; 5] = [
    None,
    Some(Glass::Water),
    Some(Glass::Crown),
    Some(Glass::Flint),
    Some(Glass::Diamond),
];

fn race() -> Preset {
    let half = Vec3::new(1.5, 0.06, 0.06);
    let dust = haze(0.5, 0.0);
    let mut things = vec![floor(3.0, matte([0.3, 0.3, 0.32]))];
    for (lane, glass) in LANES.into_iter().enumerate() {
        let place = Vec3::new(0.0, 0.16, 0.36 * (lane as f32 - 2.0));
        let matter = match glass {
            None => Matter::Cloud(haze(0.2, 0.0)),
            Some(glass) => Matter::Glass {
                glass,
                tint: [1.0; 3],
                depth: 1.0,
                haze: dust,
            },
        };
        things.push(Thing::new(Shape::block(half), matter, place));
        let start = place - Vec3::X * (half.x + 0.05);
        things.push(beam(
            start,
            place,
            0.03,
            lamp(Colours::Glow(DAYLIGHT), 8.0e6, 0.3),
        ));
        things.push(
            Thing::new(
                Shape::cylinder(0.05, 0.06),
                matte([0.12, 0.12, 0.13]),
                start - Vec3::X * 0.061,
            )
            .turned(Quat::from_rotation_z(FRAC_PI_2)),
        );
        // The finish.
        things.push(Thing::new(
            Shape::block(Vec3::new(0.01, 0.1, 0.1)),
            matte([0.8; 3]),
            place + Vec3::X * (half.x + 0.12),
        ));
    }
    Preset {
        scene: Scene {
            things,
            sky: Sky::Even(0.0),
            ..Default::default()
        },
        target: Vec3::new(0.4, 0.1, 0.0),
        distance: 5.1,
        angles: [0.0, 42.0],
        height: 34.0,
        radius: 0.02,
        slow: Slow {
            still: 0.004,
            ..Slow::over([0.0, 8.0], 0.12, 15.0)
        },
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_scene_can_be_drawn() {
        for id in PresetId::ALL {
            let preset = id.build();
            assert_eq!(preset.scene.check(), Ok(()), "{}", id.slug());
            assert!(preset.eye().place.is_finite());
        }
    }
}
