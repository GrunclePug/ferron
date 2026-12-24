//! What is in the scenes with materials. All of them are in metres, kilograms and seconds.

use ferron_core::Dim;
use ferron_core::glam::{Quat, Vec2, Vec3};
use ferron_materials::{Contact, Law, Material, Obstacle, Shape};
use ferron_view::camera::Camera;
use ferron_view::matter::{Look, own_colour};

use super::{vec, wide};
use crate::studio::simulation::Scene;
use crate::studio::view::View;

/// How many scenes there are, each in 2D and in 3D.
pub const COUNT: usize = 8;

const fn scene(slug: &'static str, label: &'static str, title: &'static str, deep: bool) -> Scene {
    Scene {
        slug,
        tab: "Materials",
        label,
        title,
        badge: if deep { "3D" } else { "2D" },
        keys: &[],
    }
}

pub const FLAT: [Scene; COUNT] = [
    scene("column-2d", "Column 2D", "Sand Column", false),
    scene("hourglass-2d", "Hourglass 2D", "Hourglass", false),
    scene("snowball-2d", "Snowball 2D", "Snowballs", false),
    scene("roller-2d", "Roller 2D", "Ball on Snow", false),
    scene("sandpit-2d", "Sandpit 2D", "Jelly in Sand", false),
    scene("mud-2d", "Mud 2D", "Thrown Mud", false),
    scene("stretch-2d", "Stretch 2D", "Stretched Jelly", false),
    scene("bucket-2d", "Bucket 2D", "Water on Sand", false),
];

pub const DEEP: [Scene; COUNT] = [
    scene("column-3d", "Column 3D", "Sand Column", true),
    scene("hourglass-3d", "Hourglass 3D", "Hourglass", true),
    scene("snowball-3d", "Snowball 3D", "Snowballs", true),
    scene("roller-3d", "Roller 3D", "Ball on Snow", true),
    scene("sandpit-3d", "Sandpit 3D", "Jelly in Sand", true),
    scene("mud-3d", "Mud 3D", "Thrown Mud", true),
    scene("stretch-3d", "Stretch 3D", "Stretched Jelly", true),
    scene("bucket-3d", "Bucket 3D", "Water on Sand", true),
];

/// A material with a name and a look.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stuff {
    pub name: &'static str,
    pub material: Material,
    pub look: Look,
}

/// Sand, softer than the real one, but too stiff for a metre of it to squash itself by more than
/// two in a hundred.
pub const SAND: Stuff = Stuff {
    name: "Sand",
    material: Material {
        density: 1600.0,
        law: Law::Sand {
            stiffness: 1.0e6,
            squeeze: 0.3,
            friction: 0.576,
            cohesion: 0.0,
        },
    },
    look: Look {
        colour: [0.72, 0.50, 0.25],
        grainy: 0.12,
        soft: 4.0,
        gloss: 0.0,
        clear: 0.0,
        milky: 0.0,
    },
};

const SNOW: Stuff = Stuff {
    name: "Snow",
    material: Material::SNOW,
    look: Look {
        colour: [0.80, 0.86, 0.95],
        grainy: 0.05,
        soft: 2.5,
        gloss: 0.1,
        clear: 0.0,
        milky: 0.0,
    },
};

const MUD: Stuff = Stuff {
    name: "Mud",
    material: Material {
        density: 1500.0,
        law: Law::Mud {
            stiffness: 3.0e5,
            squeeze: 0.4,
            yields_at: 700.0,
            thickness: 120.0,
            exponent: 0.6,
        },
    },
    look: Look {
        colour: [0.20, 0.105, 0.05],
        grainy: 0.04,
        soft: 5.0,
        gloss: 0.4,
        clear: 0.0,
        milky: 0.0,
    },
};

const JELLY: Stuff = Stuff {
    name: "Jelly",
    material: Material {
        density: 1000.0,
        law: Law::Elastic {
            stiffness: 1.0e5,
            squeeze: 0.35,
            breaks_at: f32::INFINITY,
        },
    },
    look: Look {
        colour: [0.85, 0.12, 0.10],
        grainy: 0.0,
        soft: 6.0,
        gloss: 0.8,
        clear: 0.12,
        milky: 0.7,
    },
};

const WATER: Stuff = Stuff {
    name: "Water",
    material: Material {
        density: 1000.0,
        law: Law::Liquid {
            stiffness: 3.0e5,
            viscosity: 0.001,
        },
    },
    look: Look {
        colour: [0.12, 0.42, 0.62],
        grainy: 0.0,
        soft: 6.0,
        gloss: 1.0,
        clear: 0.5,
        milky: 0.25,
    },
};

/// Something that a scene does when the user asks for it, or on its own.
#[derive(Debug, Clone, Copy)]
pub struct Act {
    /// What the button says.
    pub name: &'static str,
    /// When it happens for the first time, and how long after that again. Never if infinite.
    pub first: f32,
    pub every: f32,
}

/// Where a scene is in its act.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Progress {
    /// Since the start.
    pub time: f32,
    /// How often the act has happened.
    pub acts: u32,
    /// When the last one began.
    pub began: f32,
}

/// How an obstacle moves on its own.
#[derive(Debug, Clone, Copy)]
pub enum Motion {
    /// Rolls this far to both sides along x, once in a time.
    Roll { way: f32, radius: f32, time: f32 },
    /// Half a turn for each act.
    TurnOver { time: f32 },
    /// Tips over by this angle with one act, and back with the next. The place it turns about is
    /// this far from its middle.
    Tip { angle: f32, about: Vec3, time: f32 },
    /// Moves away with one act, and back with the next.
    Pull { way: Vec3, time: f32 },
}

/// From 0 to 1, without a jerk.
fn ease(part: f32) -> f32 {
    let part = part.clamp(0.0, 1.0);
    part * part * (3.0 - 2.0 * part)
}

impl Motion {
    /// Where something is that rests at `place` and `turn`.
    pub fn pose(&self, place: Vec3, turn: Quat, at: Progress) -> (Vec3, Quat) {
        let since = at.time - at.began;
        // From 0 to 1 with odd acts, and back with even ones.
        let there = |time: f32| {
            let part = ease(since / time);
            match at.acts {
                0 => 0.0,
                acts if acts % 2 == 1 => part,
                _ => 1.0 - part,
            }
        };
        match *self {
            Self::Roll { way, radius, time } => {
                let x = -way * libm::cosf(std::f32::consts::TAU * at.time / time);
                let rolled = Quat::from_rotation_z(-x / radius);
                (place + Vec3::X * x, rolled * turn)
            }
            Self::TurnOver { time } => {
                let part = if at.acts == 0 {
                    1.0
                } else {
                    ease(since / time)
                };
                let halves = at.acts.saturating_sub(1) as f32 + part;
                let halves = if at.acts == 0 { 0.0 } else { halves };
                (
                    place,
                    Quat::from_rotation_z(-std::f32::consts::PI * halves) * turn,
                )
            }
            Self::Tip { angle, about, time } => {
                let tipped = Quat::from_rotation_z(-angle * there(time));
                (place + about - tipped * about, tipped * turn)
            }
            Self::Pull { way, time } => (place + way * there(time), turn),
        }
    }
}

/// Something solid in a scene.
pub struct Thing<D: Dim> {
    pub obstacle: Obstacle<D>,
    pub motion: Option<Motion>,
    pub colour: [f32; 3],
    pub glass: bool,
}

impl<D: Dim> Thing<D> {
    /// The obstacle where it is by then.
    pub fn at(&self, progress: Progress) -> Obstacle<D> {
        let mut obstacle = self.obstacle;
        if let Some(motion) = self.motion {
            let place = wide::<D>(obstacle.place);
            let (place, turn) = motion.pose(place, obstacle.turn, progress);
            obstacle.place = vec::<D>(place);
            obstacle.turn = turn;
        }
        obstacle
    }
}

/// Which places are inside of something.
type Inside = Box<dyn Fn(Vec3) -> bool>;

/// Matter at the start.
pub struct Lump {
    /// Which of the scene's materials it is.
    pub stuff: u32,
    /// A box around it.
    pub lower: Vec3,
    pub upper: Vec3,
    pub inside: Inside,
    pub velocity: Vec3,
    /// The colour of a grain by its place, or 0 for the one of the material.
    pub colour: Box<dyn Fn(Vec3) -> u32>,
}

impl Lump {
    fn new(stuff: u32, lower: Vec3, upper: Vec3, inside: impl Fn(Vec3) -> bool + 'static) -> Self {
        Self {
            stuff,
            lower,
            upper,
            inside: Box::new(inside),
            velocity: Vec3::ZERO,
            colour: Box::new(|_| 0),
        }
    }

    fn block(stuff: u32, lower: Vec3, upper: Vec3) -> Self {
        Self::new(stuff, lower, upper, |_| true)
    }

    /// In 2D everything is at the same place along the third axis.
    fn ball<D: Dim>(stuff: u32, mut middle: Vec3, radius: f32) -> Self {
        if D::AXES == 2 {
            middle.z = 0.0;
        }
        Self::new(stuff, middle - radius, middle + radius, move |at| {
            at.distance(middle) < radius
        })
    }

    fn moving(mut self, velocity: Vec3) -> Self {
        self.velocity = velocity;
        self
    }

    fn coloured(mut self, colour: impl Fn(Vec3) -> [f32; 3] + 'static) -> Self {
        self.colour = Box::new(move |at| own_colour(colour(at)));
        self
    }
}

/// Everything in a scene before it starts.
pub struct Plan<D: Dim> {
    /// The box. It can become a bit larger, so that its cells fit.
    pub lower: Vec3,
    pub upper: Vec3,
    pub floor: Contact,
    pub sides: Contact,
    pub lumps: Vec<Lump>,
    pub things: Vec<Thing<D>>,
}

/// What a scene is like, whatever the user changes.
pub struct Preset<D: Dim> {
    pub stuff: &'static [Stuff],
    /// How many grains there are.
    pub count: u32,
    pub act: Option<Act>,
    /// The number of a thing whose force the panel shows, and what to call it.
    pub measured: Option<(usize, &'static str)>,
    /// How far a hand reaches.
    pub hand: f32,
    /// Whether the pointer can push things around with a ball.
    pub push: bool,
    /// Whether the walls of the box show in 2D, or only its floor.
    pub walls: bool,
    /// Whether it cuts unless the user chooses something else.
    pub cut: bool,
    pub camera: Camera,
    /// The middle of what casts shadows, and how far it reaches.
    pub stage: (Vec3, f32),
    pub plan: fn() -> Plan<D>,
}

impl<D: Dim> Preset<D> {
    pub fn view(&self) -> View {
        match self.camera {
            Camera::Flat { height, .. } => View::new(self.camera, height * 0.02..=height * 4.0),
            Camera::Orbit { distance, .. } => {
                View::new(self.camera, distance * 0.1..=distance * 4.0).above_floor()
            }
        }
    }
}

fn pick<D: Dim, T>([flat, deep]: [T; 2]) -> T {
    if D::AXES == 2 { flat } else { deep }
}

/// A camera that shows what is between two heights in 2D, or a place from a distance in 3D.
fn camera<D: Dim>(
    [low, high]: [f32; 2],
    target: Vec3,
    distance: f32,
    azimuth: f32,
    elevation: f32,
) -> Camera {
    if D::AXES == 2 {
        Camera::Flat {
            centre: Vec2::new(0.0, (low + high) / 2.0),
            height: high - low,
        }
    } else {
        Camera::Orbit {
            target,
            distance,
            azimuth,
            elevation,
            fov: 0.6,
        }
    }
}

const GREY: [f32; 3] = [0.17, 0.19, 0.24];
const BLUE: [f32; 3] = [0.10, 0.25, 0.55];
const GLASS: [f32; 3] = [0.55, 0.68, 0.75];

/// The friction of sand on wood.
const ROUGH: Contact = Contact::Slide { friction: 0.55 };

fn resting<D: Dim>(shape: Shape<D>, place: Vec3, contact: Contact, colour: [f32; 3]) -> Thing<D> {
    Thing {
        obstacle: Obstacle::resting(shape, vec::<D>(place), contact),
        motion: None,
        colour,
        glass: false,
    }
}

/// Everything about one of the [`FLAT`] or [`DEEP`] scenes.
pub fn preset<D: Dim>(scene: usize) -> Preset<D> {
    let plain = Preset {
        stuff: &[SAND],
        count: pick::<D, _>([40_000, 200_000]),
        act: None,
        measured: None,
        hand: 0.18,
        push: true,
        walls: true,
        cut: false,
        camera: camera::<D>([-0.12, 1.55], Vec3::new(0.0, 0.26, 0.0), 4.6, 0.5, 0.35),
        stage: (Vec3::new(0.0, 0.4, 0.0), 2.4),
        plan: column::<D>,
    };
    match scene {
        0 => plain,
        1 => Preset {
            count: pick::<D, _>([30_000, 150_000]),
            act: Some(Act {
                name: "Turn over",
                first: 14.0,
                every: 14.0,
            }),
            hand: 0.12,
            push: false,
            walls: false,
            camera: camera::<D>([-0.1, 1.95], Vec3::new(0.0, 0.86, 0.0), 4.0, 0.5, 0.12),
            stage: (Vec3::new(0.0, 0.8, 0.0), 1.8),
            plan: hourglass::<D>,
            ..plain
        },
        // Snow is stiff when it is packed, and mud is not much softer, so they need short steps.
        2 => Preset {
            stuff: &[SNOW],
            count: pick::<D, _>([15_000, 50_000]),
            camera: camera::<D>([-0.12, 1.75], Vec3::new(-0.35, 0.6, 0.0), 4.6, 0.75, 0.22),
            stage: (Vec3::new(0.0, 0.7, 0.0), 2.6),
            plan: snowball::<D>,
            ..plain
        },
        3 => Preset {
            stuff: &[SNOW],
            count: pick::<D, _>([20_000, 200_000]),
            measured: Some((0, "The ball")),
            push: false,
            camera: camera::<D>([-0.3, 1.7], Vec3::new(0.0, 0.25, 0.0), 4.4, 0.45, 0.4),
            stage: (Vec3::new(0.0, 0.4, 0.0), 2.2),
            plan: roller::<D>,
            ..plain
        },
        4 => Preset {
            stuff: &[SAND, HEAVY],
            camera: camera::<D>([-0.2, 1.9], Vec3::new(0.0, 0.4, 0.0), 4.2, 0.5, 0.4),
            stage: (Vec3::new(0.0, 0.5, 0.0), 2.2),
            plan: sandpit::<D>,
            ..plain
        },
        5 => Preset {
            stuff: &[MUD],
            count: pick::<D, _>([25_000, 120_000]),
            camera: camera::<D>([-0.2, 2.0], Vec3::new(-0.35, 0.6, 0.0), 4.4, 0.7, 0.25),
            stage: (Vec3::new(0.0, 0.6, 0.0), 2.6),
            plan: mud::<D>,
            ..plain
        },
        6 => Preset {
            stuff: &[STRETCHY, TOUGH],
            count: pick::<D, _>([20_000, 120_000]),
            act: Some(Act {
                name: "Pull",
                first: 0.4,
                every: f32::INFINITY,
            }),
            measured: Some((0, "The left end")),
            push: false,
            cut: true,
            camera: camera::<D>([-0.1, 1.5], Vec3::new(0.0, 0.62, 0.0), 3.8, 0.3, 0.15),
            stage: (Vec3::new(0.0, 0.5, 0.0), 2.0),
            plan: stretch::<D>,
            ..plain
        },
        _ => Preset {
            stuff: &[SAND, WATER, FLOATING],
            count: pick::<D, _>([30_000, 200_000]),
            act: Some(Act {
                name: "Tip",
                first: 0.5,
                every: f32::INFINITY,
            }),
            measured: Some((0, "The bucket")),
            camera: camera::<D>([-0.2, 2.3], Vec3::new(0.0, 0.6, 0.0), 5.0, 0.45, 0.3),
            stage: (Vec3::new(0.0, 0.6, 0.0), 2.6),
            plan: bucket::<D>,
            ..plain
        },
    }
}

/// Layers that show how the sand moves.
fn layers(at: Vec3) -> [f32; 3] {
    const LAYERS: [[f32; 3]; 4] = [
        [0.72, 0.50, 0.25],
        [0.50, 0.16, 0.07],
        [0.80, 0.66, 0.44],
        [0.30, 0.13, 0.08],
    ];
    LAYERS[(at.y / 0.1).max(0.0) as usize % LAYERS.len()]
}

/// Layers of snow. The fourth one, as deep as the ball rolls, is white.
fn strata(at: Vec3) -> [f32; 3] {
    const LAYERS: [[f32; 3]; 2] = [[0.42, 0.58, 0.82], [0.80, 0.86, 0.95]];
    LAYERS[(at.y / 0.09).max(0.0) as usize % LAYERS.len()]
}

/// A column three times as high as its radius, or half its width in 2D.
fn column<D: Dim>() -> Plan<D> {
    let (radius, height) = pick::<D, _>([(0.28, 0.84), (0.36, 1.08)]);
    let half = Vec3::new(radius, 0.0, radius);
    Plan {
        lower: pick::<D, _>([Vec3::new(-1.7, 0.0, 0.0), Vec3::new(-1.5, 0.0, -1.5)]),
        upper: pick::<D, _>([Vec3::new(1.7, 1.3, 0.0), Vec3::new(1.5, 1.3, 1.5)]),
        floor: ROUGH,
        sides: Contact::SLIPPERY,
        lumps: vec![
            Lump::new(0, -half, half + Vec3::Y * height, move |at| {
                Vec2::new(at.x, at.z).length() < radius
            })
            .coloured(layers),
        ],
        things: vec![],
    }
}

fn hourglass<D: Dim>() -> Plan<D> {
    let (radius, neck, half_height, slope) = (0.48, pick::<D, _>([0.05, 0.07]), 0.72, 1.5);
    let middle = Vec3::Y * 0.86;
    let wide = move |up: f32| {
        // A bit away from the glass.
        libm::sqrtf(neck * neck + slope * slope * up * up).min(radius) - 0.012
    };
    let half = Vec3::new(radius, half_height, radius);
    Plan {
        lower: pick::<D, _>([Vec3::new(-0.95, 0.0, 0.0), Vec3::new(-0.95, 0.0, -0.6)]),
        upper: pick::<D, _>([Vec3::new(0.95, 1.8, 0.0), Vec3::new(0.95, 1.8, 0.6)]),
        floor: ROUGH,
        sides: Contact::SLIPPERY,
        lumps: vec![
            Lump::new(0, middle - half, middle + half, move |at| {
                let up = at.y - middle.y;
                (0.03..0.5).contains(&up) && Vec2::new(at.x, at.z).length() < wide(up)
            })
            .coloured(layers),
        ],
        things: vec![Thing {
            motion: Some(Motion::TurnOver { time: 1.6 }),
            glass: true,
            ..resting(
                Shape::Hourglass {
                    radius,
                    neck,
                    half_height,
                    slope,
                    wall: 0.08,
                },
                middle,
                Contact::Slide { friction: 0.2 },
                GLASS,
            )
        }],
    }
}

/// Three balls, one after the other, thrown against the side of a wall that is in the light.
fn snowball<D: Dim>() -> Plan<D> {
    let throw = |x: f32, y: f32, z: f32, radius, up| {
        Lump::ball::<D>(0, Vec3::new(x, y, z), radius)
            .moving(Vec3::new(-9.0, up, 0.0))
            .coloured(strata)
    };
    Plan {
        lower: pick::<D, _>([Vec3::new(-1.9, 0.0, 0.0), Vec3::new(-1.7, 0.0, -1.2)]),
        upper: pick::<D, _>([Vec3::new(2.4, 2.4, 0.0), Vec3::new(2.0, 2.2, 1.2)]),
        floor: Contact::Slide { friction: 0.5 },
        sides: Contact::SLIPPERY,
        lumps: vec![
            throw(0.3, 0.75, 0.25, 0.25, 1.0),
            throw(1.05, 1.0, -0.35, 0.2, 2.2),
            throw(1.7, 0.75, 0.0, 0.23, 1.6),
        ],
        things: vec![resting(
            Shape::Block {
                half: vec::<D>(Vec3::new(0.12, 0.8, 0.95)),
            },
            Vec3::new(-1.1, 0.8, 0.0),
            Contact::Slide { friction: 0.5 },
            GREY,
        )],
    }
}

/// A heavy ball that rolls to and fro on a layer of snow, from a step beside it.
fn roller<D: Dim>() -> Plan<D> {
    let radius = 0.38;
    let half = pick::<D, _>([Vec3::new(1.7, 0.0, 0.0), Vec3::new(1.5, 0.0, 0.7)]);
    let (deep, sinks) = (0.34, 0.14);
    let way = pick::<D, _>([1.25, 1.05]);
    // Where the surface of the ball is as high as the snow.
    let first = libm::sqrtf(sinks * (2.0 * radius - sinks)) - way;
    let step = Vec3::new((first + half.x) / 2.0, (deep - sinks) / 2.0, half.z);
    Plan {
        lower: -half,
        upper: half + Vec3::Y * 1.3,
        floor: Contact::Stick,
        sides: Contact::SLIPPERY,
        lumps: vec![
            Lump::block(0, Vec3::new(first, 0.0, -half.z), half + Vec3::Y * deep).coloured(strata),
        ],
        things: vec![
            Thing {
                motion: Some(Motion::Roll {
                    way,
                    radius,
                    time: 8.0,
                }),
                ..resting(
                    Shape::Ball { radius },
                    Vec3::Y * (deep - sinks + radius),
                    Contact::Slide { friction: 0.3 },
                    BLUE,
                )
            },
            resting(
                Shape::Block {
                    half: vec::<D>(step),
                },
                Vec3::new(first - step.x, step.y, 0.0),
                Contact::Stick,
                GREY,
            ),
        ],
    }
}

/// Jelly that falls into a bed of sand.
fn sandpit<D: Dim>() -> Plan<D> {
    let half = pick::<D, _>([Vec3::new(1.6, 0.0, 0.0), Vec3::new(1.1, 0.0, 0.8)]);
    let box_at = Vec3::new(-0.62, 0.95, pick::<D, _>([0.0, 0.15]));
    // A ball weighs less than a rod, and has to be faster to sink in.
    let fast = pick::<D, _>([1.0, 1.7]);
    let ring_at = Vec3::new(0.62, 1.3, 0.0);
    let ring = move |at: Vec3| {
        let away = at - ring_at;
        let out = Vec2::new(away.x, away.y).length() - 0.2;
        if D::AXES == 2 {
            out.abs() < 0.09
        } else {
            Vec2::new(out, away.z).length() < 0.1
        }
    };
    let reach = Vec3::splat(0.31);
    Plan {
        lower: -half,
        upper: half + Vec3::Y * 1.8,
        floor: ROUGH,
        sides: Contact::SLIPPERY,
        lumps: vec![
            Lump::block(0, -half, half + Vec3::Y * 0.36)
                // The light one on top, where dents show best.
                .coloured(|at| layers(at + Vec3::Y * 0.3)),
            Lump::block(1, box_at - 0.2, box_at + 0.2)
                .moving(Vec3::NEG_Y * 3.0 * fast)
                .coloured(|_| [0.85, 0.10, 0.08]),
            Lump::ball::<D>(1, Vec3::new(0.0, 1.3, -0.1), 0.25)
                .moving(Vec3::NEG_Y * 4.5 * fast)
                .coloured(|_| [0.10, 0.55, 0.12]),
            Lump::new(1, ring_at - reach, ring_at + reach, ring)
                .moving(Vec3::NEG_Y * 2.0 * fast)
                .coloured(|_| [0.10, 0.25, 0.80]),
        ],
        things: vec![],
    }
}

/// Lumps of mud that hit a wall with a ledge, stick and creep down.
fn mud<D: Dim>() -> Plan<D> {
    let throw = |x: f32, y: f32, z: f32, radius: f32, speed: f32, up: f32| {
        Lump::ball::<D>(0, Vec3::new(x, y, z), radius).moving(Vec3::new(-speed, up, 0.0))
    };
    Plan {
        lower: pick::<D, _>([Vec3::new(-1.6, 0.0, 0.0), Vec3::new(-1.5, 0.0, -1.1)]),
        upper: pick::<D, _>([Vec3::new(2.4, 2.2, 0.0), Vec3::new(2.0, 2.0, 1.1)]),
        floor: Contact::Stick,
        sides: Contact::SLIPPERY,
        lumps: vec![
            throw(0.4, 1.0, 0.35, 0.2, 5.0, 1.0),
            throw(1.1, 0.95, -0.4, 0.22, 5.0, 2.0),
            throw(1.7, 0.5, 0.1, 0.2, 4.5, 1.8),
        ],
        things: vec![
            resting(
                Shape::Block {
                    half: vec::<D>(Vec3::new(0.12, 0.8, 0.9)),
                },
                Vec3::new(-1.05, 0.8, 0.0),
                Contact::Stick,
                GREY,
            ),
            resting(
                Shape::Block {
                    half: vec::<D>(Vec3::new(0.2, 0.06, 0.9)),
                },
                Vec3::new(-0.75, 0.5, 0.0),
                Contact::Stick,
                GREY,
            ),
            resting(
                Shape::Ball { radius: 0.27 },
                Vec3::new(0.1, 0.27, 0.1),
                Contact::Stick,
                BLUE,
            ),
        ],
    }
}

/// Jelly that breaks when it is half longer than at rest.
const STRETCHY: Stuff = Stuff {
    material: Material {
        density: 1000.0,
        law: Law::Elastic {
            stiffness: 1.5e5,
            squeeze: 0.35,
            breaks_at: 1.5,
        },
    },
    ..JELLY
};

/// Jelly for the ends, where the rods would tear the other one.
const TOUGH: Stuff = Stuff {
    name: "Tough jelly",
    material: Material {
        density: 1000.0,
        law: Law::Elastic {
            stiffness: 3.0e5,
            squeeze: 0.35,
            breaks_at: f32::INFINITY,
        },
    },
    ..JELLY
};

/// A bar that is thinner in the middle, like those that are pulled apart to test a material. It
/// hangs on a rod through either end.
fn stretch<D: Dim>() -> Plan<D> {
    let half = Vec3::new(0.7, 0.24, pick::<D, _>([0.0, 0.18]));
    let middle = Vec3::Y * 0.75;
    let (rod, rod_at, joint) = (0.08, 0.48, 0.3);
    let end = |side: f32| {
        let shape = if D::AXES == 2 {
            Shape::Ball { radius: rod }
        } else {
            Shape::Capsule {
                radius: rod,
                half_length: 0.3,
            }
        };
        let mut thing = resting(
            shape,
            middle + Vec3::X * side * rod_at,
            Contact::Stick,
            GREY,
        );
        if D::AXES == 3 {
            // Along the third axis.
            thing.obstacle.turn = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        }
        thing.motion = Some(Motion::Pull {
            way: Vec3::X * side * 0.7,
            time: 5.0,
        });
        thing
    };
    let inner = Vec3::new(joint, half.y, half.z);
    let part = |stuff, lower, upper| {
        Lump::new(stuff, lower, upper, move |at| {
            let wide = 0.07 + (half.y - 0.07) * ease(at.x.abs() / joint);
            let from_rod = Vec2::new(at.x.abs() - rod_at, at.y - middle.y);
            (at.y - middle.y).abs() < wide && from_rod.length() > rod
        })
    };
    let ends = |_| [0.10, 0.25, 0.80];
    Plan {
        lower: pick::<D, _>([Vec3::new(-1.8, 0.0, 0.0), Vec3::new(-1.6, 0.0, -0.45)]),
        upper: pick::<D, _>([Vec3::new(1.8, 1.4, 0.0), Vec3::new(1.6, 1.4, 0.45)]),
        floor: Contact::Slide { friction: 0.4 },
        sides: Contact::SLIPPERY,
        lumps: vec![
            part(0, middle - inner, middle + inner).coloured(|at| {
                if (at.x / 0.06 + 0.5).rem_euclid(2.0) < 1.0 {
                    [0.85, 0.10, 0.08]
                } else {
                    [0.95, 0.42, 0.05]
                }
            }),
            part(1, middle - half, middle + Vec3::new(-joint, half.y, half.z)).coloured(ends),
            part(1, middle - Vec3::new(-joint, half.y, half.z), middle + half).coloured(ends),
        ],
        things: vec![end(-1.0), end(1.0)],
    }
}

/// Jelly that is firm and heavy enough to leave dents in sand.
const HEAVY: Stuff = Stuff {
    material: Material {
        density: 2500.0,
        law: Law::Elastic {
            stiffness: 4.0e5,
            squeeze: 0.35,
            breaks_at: f32::INFINITY,
        },
    },
    ..JELLY
};

/// Jelly that is lighter than water.
const FLOATING: Stuff = Stuff {
    material: Material {
        density: 500.0,
        law: Law::Elastic {
            stiffness: 6.0e4,
            squeeze: 0.35,
            breaks_at: f32::INFINITY,
        },
    },
    ..JELLY
};

/// A bucket of water that tips over next to a heap of sand.
fn bucket<D: Dim>() -> Plan<D> {
    let half = pick::<D, _>([Vec3::new(1.7, 0.0, 0.0), Vec3::new(1.4, 0.0, 0.75)]);
    let (radius, half_height, wall) = (0.36, 0.42, 0.07);
    let at = Vec3::new(-0.75, 1.22, 0.0);
    let inner = radius - wall - 0.01;
    let low = at.y - half_height + wall + 0.01;
    let heap = Vec3::new(pick::<D, _>([0.75, 0.6]), 0.0, 0.0);
    let high = 0.5;
    let slope = libm::tanf(0.5);
    let wide = high / slope;
    Plan {
        lower: -half,
        upper: half + Vec3::Y * 2.2,
        floor: ROUGH,
        sides: Contact::SLIPPERY,
        lumps: vec![
            Lump::new(
                0,
                heap - Vec3::new(wide, 0.0, wide),
                heap + Vec3::new(wide, high, wide),
                move |at| {
                    let away = Vec2::new(at.x - heap.x, at.z).length();
                    at.y < high - slope * away
                        && at.x.abs() < half.x
                        && (D::AXES == 2 || at.z.abs() < half.z)
                },
            )
            .coloured(layers),
            Lump::new(
                1,
                Vec3::new(at.x - inner, low, -inner),
                Vec3::new(at.x + inner, low + 0.52, inner),
                move |p| Vec2::new(p.x - at.x, p.z).length() < inner,
            ),
            Lump::ball::<D>(2, Vec3::new(at.x, low + 0.64, 0.05), 0.1)
                .coloured(|_| [0.95, 0.35, 0.05]),
        ],
        things: vec![Thing {
            motion: Some(Motion::Tip {
                angle: 2.0,
                about: Vec3::new(0.12, 0.05, 0.0),
                time: 2.5,
            }),
            glass: true,
            ..resting(
                Shape::Cup {
                    radius,
                    half_height,
                    wall,
                },
                at,
                Contact::SLIPPERY,
                GLASS,
            )
        }],
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::{D2, D3};

    use super::*;

    #[test]
    fn motions_start_and_end_where_they_should() {
        let place = Vec3::new(1.0, 2.0, 0.0);
        let turn = Quat::IDENTITY;
        let at = |acts, since: f32| Progress {
            time: 20.0 + since,
            acts,
            began: 20.0,
        };
        let over = Motion::TurnOver { time: 2.0 };
        for (acts, since, halves) in [(0, 5.0, 0.0), (1, 0.0, 0.0), (1, 2.0, 1.0), (2, 1.0, 1.5)] {
            let (moved, turned) = over.pose(place, turn, at(acts, since));
            let expected = Quat::from_rotation_z(-std::f32::consts::PI * halves);
            assert_eq!(moved, place);
            assert!(turned.dot(expected).abs() > 0.9999, "{acts} {since}");
        }
        let about = Vec3::new(0.5, 0.5, 0.0);
        let tip = Motion::Tip {
            angle: 1.5,
            about,
            time: 1.0,
        };
        for (acts, since) in [(0, 1.0), (1, 0.4), (1, 1.0), (2, 0.3)] {
            let (moved, turned) = tip.pose(place, turn, at(acts, since));
            assert!((moved + turned * about).distance(place + about) < 1e-6);
        }
        assert_eq!(tip.pose(place, turn, at(2, 1.0)).0, place);
        let pull = Motion::Pull {
            way: Vec3::X,
            time: 1.0,
        };
        assert_eq!(pull.pose(place, turn, at(1, 3.0)).0, place + Vec3::X);
    }

    fn check<D: Dim>(scenes: &[Scene]) {
        for (i, scene) in scenes.iter().enumerate() {
            let preset = preset::<D>(i);
            let plan = (preset.plan)();
            assert!(!plan.lumps.is_empty(), "{}", scene.slug);
            for (at, lump) in plan.lumps.iter().enumerate() {
                assert!((lump.stuff as usize) < preset.stuff.len(), "{}", scene.slug);
                // In 2D a ball beside the plane would be cut smaller, or be missing.
                let middle = (lump.lower + lump.upper) / 2.0;
                assert!(D::AXES == 3 || middle.z == 0.0, "{} {at}", scene.slug);
            }
            if let Some((thing, _)) = preset.measured {
                assert!(thing < plan.things.len(), "{}", scene.slug);
            }
            for stuff in preset.stuff {
                stuff.material.check().expect("a material that makes sense");
            }
        }
    }

    #[test]
    fn scenes_make_sense() {
        check::<D2>(&FLAT);
        check::<D3>(&DEEP);
    }
}
