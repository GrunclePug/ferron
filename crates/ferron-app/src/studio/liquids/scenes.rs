//! What there is to see of liquids in the Fluids tab.

use std::f32::consts::{PI, TAU};

use ferron_core::glam::{Quat, Vec2, Vec3};
use ferron_core::{D2, D3, Dim};
use ferron_fluids::liquid::{Drain, Fill, LiquidSettings, Motion, PARKED, Solid, Substance, Tap};
use ferron_grid::surface;
use ferron_photons::volume::scene::{Haze, Matter, Toward};
use ferron_photons::volume::spectrum::Glass;
use ferron_view::camera::Camera;
use ferron_view::liquid::LOOKS;
use ferron_view::solids;

use super::Choices;
use crate::studio::lit::{self, Grid, Lit};
use crate::studio::simulation::Scene;
use crate::studio::view::View;

/// Linear sRGB. In 3D it is what is left of white light behind some of the liquid.
pub const WATER: [f32; 3] = [0.13, 0.5, 0.86];
const OIL: [f32; 3] = [0.93, 0.62, 0.08];
const HONEY: [f32; 3] = [0.92, 0.42, 0.03];

const WALL: [f32; 3] = [0.17, 0.18, 0.21];
const FRAME: [f32; 3] = [0.24, 0.27, 0.33];
const STONE: [f32; 3] = [0.62, 0.32, 0.22];
const MACHINE: [f32; 3] = [0.75, 0.55, 0.2];

/// A scene with liquids.
const fn scene(
    slug: &'static str,
    label: &'static str,
    title: &'static str,
    badge: &'static str,
) -> Scene {
    Scene {
        slug,
        tab: "Liquids",
        label,
        title,
        badge,
        keys: &[],
    }
}

/// What keeps a liquid moving.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Drive {
    /// Nothing but its weight.
    Nothing,
    /// A solid that goes back and forth along x, this many times per second.
    Push { solid: usize, rate: f32 },
    /// The first tap.
    Flow,
}

/// Something to draw.
#[derive(Debug, Clone, Copy)]
pub struct Thing {
    /// The solid that it moves along with.
    pub solid: Option<usize>,
    pub look: solids::Solid,
}

/// A slider that changes how strong the [`Drive`] is.
#[derive(Debug, Clone, Copy)]
pub struct Strength {
    pub name: &'static str,
    /// What it starts with.
    pub usual: f32,
    pub most: f32,
}

/// How a scene starts, and what the user can change.
pub struct Preset<D: Dim> {
    /// How many particles there are.
    pub count: u32,
    /// Simulated seconds in a second.
    pub speed: f32,
    pub strength: Option<Strength>,
    /// Whether the user can make the first liquid thicker or thinner.
    pub thickness: bool,
    pub build: fn(&Choices) -> Stage<D>,
}

/// Everything that a scene is made of.
pub struct Stage<D: Dim> {
    pub settings: LiquidSettings<D>,
    pub fill: Fill<D>,
    pub solids: Vec<Solid<D>>,
    pub things: Vec<Thing>,
    /// Size of the tank, without the room to move in.
    pub tank: D::Vec,
    pub drive: Drive,
    /// Of each of the liquids.
    pub colours: [[f32; 3]; LOOKS],
    /// How much light comes back out of the liquids.
    pub haze: f32,
}

impl<D: Dim> Stage<D> {
    /// An empty tank with room for `wet` square or cubic metres of liquid. `size` is without the
    /// room to move in.
    fn new(
        now: &Choices,
        size: [f32; 3],
        wet: [f32; 2],
        liquids: &[(Substance, [f32; 3])],
    ) -> Self {
        Self::with_room(now, size, 0.0, wet, liquids)
    }

    /// The same for a tank that moves by up to `room` along x.
    fn with_room(
        now: &Choices,
        size: [f32; 3],
        room: f32,
        wet: [f32; 2],
        liquids: &[(Substance, [f32; 3])],
    ) -> Self {
        let wet = wet[D::AXES - 2];
        let spacing = libm::powf(wet / now.count as f32, 1.0 / D::AXES as f32);
        let mut colours = [[0.0; 3]; LOOKS];
        for (slot, (_, colour)) in colours.iter_mut().zip(liquids) {
            *slot = *colour;
        }
        let substances = liquids.iter().map(|(substance, _)| *substance).collect();
        let lower = D::vec(|_| 0.0);
        let space = D::vec(|axis| size[axis] + if axis == 0 { room } else { 0.0 });
        let size = D::vec(|axis| size[axis]);
        let mut stage = Self {
            settings: LiquidSettings::new(lower, space, spacing, substances),
            fill: Fill::default(),
            solids: vec![Solid::tank(lower, size, spacing)],
            things: vec![],
            tank: size,
            drive: Drive::Nothing,
            colours,
            haze: 0.35,
        };
        // Liquid that the user can pour comes from a store, which has to have a way in.
        stage.settings.drains.push(Drain {
            lower: D::vec(|axis| {
                if axis == 1 {
                    size[1] - 0.01 * spacing
                } else {
                    0.0
                }
            }),
            size: D::vec(|_| 0.01 * spacing),
        });
        for (middle, half, colour) in frame::<D>(size) {
            stage.draw(Some(0), middle, half, colour);
        }
        stage
    }

    fn draw(&mut self, solid: Option<usize>, position: Vec3, half: Vec3, colour: [f32; 3]) {
        self.things.push(Thing {
            solid,
            look: solids::Solid {
                position: position.to_array(),
                radius: 0.0,
                rotation: Quat::IDENTITY.to_array(),
                half: half.to_array(),
                border: 0.004,
                colour,
                _pad: 0.0,
            },
        });
    }

    fn vec(place: [f32; 3]) -> D::Vec {
        D::vec(|axis| place[axis])
    }

    /// Liquid in a box.
    fn block(&mut self, lower: [f32; 3], size: [f32; 3], kind: u32) {
        let spacing = self.settings.spacing;
        self.fill
            .block(spacing, Self::vec(lower), Self::vec(size), kind);
    }

    /// Liquid in a ball.
    fn ball(&mut self, middle: [f32; 3], radius: f32, kind: u32) {
        let spacing = self.settings.spacing;
        self.fill.ball(spacing, Self::vec(middle), radius, kind);
    }

    /// Liquid that waits for a tap.
    fn store(&mut self, count: u32) {
        for _ in 0..count {
            self.fill.push(D::vec(|_| 0.0), PARKED);
        }
    }

    /// A solid box, turned by `angle` around z. Returns its number.
    fn solid_box(
        &mut self,
        middle: [f32; 3],
        size: [f32; 3],
        angle: f32,
        colour: [f32; 3],
    ) -> usize {
        let motion = Motion {
            place: Self::vec(middle),
            turn: Quat::from_xyzw(0.0, 0.0, libm::sinf(angle / 2.0), libm::cosf(angle / 2.0)),
            ..Motion::default()
        };
        let number = self.solids.len();
        let solid = Solid::block(Self::vec(size), self.settings.spacing);
        self.solids.push(solid.moving(motion));
        self.draw(
            Some(number),
            Vec3::ZERO,
            Vec3::from_array(size) / 2.0,
            colour,
        );
        number
    }

    /// A solid ball.
    fn solid_ball(&mut self, middle: [f32; 3], radius: f32, colour: [f32; 3]) {
        let number = self.solids.len();
        let solid = Solid::ball(radius, self.settings.spacing);
        self.solids.push(solid.at(Self::vec(middle)));
        self.draw(Some(number), Vec3::ZERO, Vec3::ZERO, colour);
        if let Some(thing) = self.things.last_mut() {
            thing.look.radius = radius;
        }
    }
}

/// The grid for the surfaces of a tank's liquids.
pub fn grid<D: Dim>(stage: &Stage<D>) -> Grid {
    let settings = &stage.settings;
    Grid::around(super::corners::<D>(settings), settings.spacing)
}

/// The solid things that a liquid can touch.
pub fn wet<D: Dim>(stage: &Stage<D>, things: &[solids::Solid]) -> Vec<surface::Solid> {
    let both = stage.things.iter().zip(things);
    both.filter(|(thing, _)| thing.solid.is_some_and(|solid| solid > 0))
        .map(|(_, look)| surface::Solid {
            half: look.half,
            rotation: look.rotation,
            ..surface::Solid::ball(look.position, look.radius)
        })
        .collect()
}

/// What light falls on: the liquids and what is around them, where it is now. Also the kinds of
/// particles in each of their surfaces.
pub fn lit<D: Dim>(stage: &Stage<D>, things: &[solids::Solid]) -> (Lit, &'static [u32]) {
    let size = super::wide::<D>(stage.tank);
    let clear = |colour: [f32; 3], glass: Glass, deep: f32| Matter::Glass {
        glass,
        tint: colour,
        depth: deep * size.y,
        haze: Haze {
            scatter: 0.02 / size.y,
            toward: Toward::Ahead(0.6),
        },
    };
    let matter = |colour: [f32; 3]| match colour {
        OIL => clear([0.93, 0.7, 0.2], Glass::Silica, 0.5),
        HONEY => clear([0.93, 0.5, 0.06], Glass::Crown, 0.3),
        _ => clear([0.55, 0.86, 0.94], Glass::Water, 1.0),
    };
    let grid = grid(stage);
    let [first, second, ..] = stage.colours;
    let mut all = vec![];
    // Where both are, the first in the list counts. So there is never any air between them.
    let kinds: &[u32] = if stage.settings.liquids.len() > 1 {
        all.push(grid.thing(matter(second)));
        &[0b10, 0b11]
    } else {
        &[0b1]
    };
    all.push(grid.thing(matter(first)));
    all.extend(things.iter().map(lit::solid));
    let [lower, upper] = super::corners::<D>(&stage.settings);
    let lit = lit::day(all, &grid, (lower + upper) / 2.0, size.max_element(), true);
    (lit, kinds)
}

/// The edges of a tank in 3D, and its walls in 2D: the middle, half of the size and the colour of
/// each. The tank starts at zero.
pub fn frame<D: Dim>(size: D::Vec) -> impl Iterator<Item = (Vec3, Vec3, [f32; 3])> {
    let axes = D::AXES;
    let long = (0..axes).map(|axis| size[axis]).fold(0.0, f32::max);
    let mut parts = vec![];
    if axes == 2 {
        let half = 0.006 * long;
        let [w, h] = [size[0], size[1]];
        let floor = Vec3::new(w / 2.0, -half, 0.0);
        parts.push((floor, Vec3::new(w / 2.0 + 2.0 * half, half, 0.0), WALL));
        for x in [-half, w + half] {
            let middle = Vec3::new(x, h / 2.0, 0.0);
            parts.push((middle, Vec3::new(half, h / 2.0, 0.0), WALL));
        }
        return parts.into_iter();
    }
    let half = 0.0028 * long;
    for axis in 0..3 {
        let [u, v] = [(axis + 1) % 3, (axis + 2) % 3];
        for corner in 0..4 {
            let mut middle = Vec3::ZERO;
            let mut arm = Vec3::splat(half);
            middle[axis] = size[axis] / 2.0;
            arm[axis] = size[axis] / 2.0 + 2.0 * half;
            for (side, bit) in [(u, 1), (v, 2)] {
                middle[side] = if corner & bit == 0 {
                    -half
                } else {
                    size[side] + half
                };
            }
            parts.push((middle, arm, FRAME));
        }
    }
    parts.into_iter()
}

/// A camera that shows a tank from `lower` to `upper`.
pub fn view<D: Dim>(lower: Vec3, upper: Vec3) -> View {
    let size = upper - lower;
    if D::AXES == 2 {
        let height = (size.y * 1.2).max(size.x * 0.8);
        let middle = Vec2::new(lower.x + upper.x, lower.y + upper.y) / 2.0;
        // The panel is on the right.
        let camera = Camera::Flat {
            centre: middle + Vec2::new(0.1 * height, 0.0),
            height,
        };
        View::new(camera, size.y * 0.02..=size.x * 4.0)
    } else {
        let camera = Camera::Orbit {
            target: Vec3::new(
                (lower.x + upper.x) / 2.0,
                lower.y + size.y * 0.4,
                (lower.z + upper.z) / 2.0,
            ),
            distance: size.length() * 1.55,
            azimuth: 0.5,
            elevation: 0.32,
            fov: 0.6,
        };
        View::new(camera, size.length() * 0.3..=size.length() * 8.0).above_floor()
    }
}

impl<D: Dim> Preset<D> {
    /// Nothing but liquid that falls.
    const fn plain(count: u32, build: fn(&Choices) -> Stage<D>) -> Self {
        Self {
            count,
            speed: 1.0,
            strength: None,
            thickness: false,
            build,
        }
    }

    const fn with_strength(mut self, name: &'static str, usual: f32, most: f32) -> Self {
        self.strength = Some(Strength { name, usual, most });
        self
    }

    const fn with_thickness(mut self) -> Self {
        self.thickness = true;
        self
    }

    const fn at_speed(mut self, speed: f32) -> Self {
        self.speed = speed;
        self
    }
}

/// The scenes in 2D and those in 3D.
pub trait Scenes: Dim {
    const SCENES: &'static [Scene];
    const PRESETS: &'static [Preset<Self>];
}

impl Scenes for D2 {
    const SCENES: &'static [Scene] = &[
        scene("dam-2d", "Dam Break 2D", "A Dam Breaks", "2D"),
        scene("drop-2d", "Drop 2D", "A Drop Falls into a Pool", "2D"),
        scene("tap-2d", "Tap", "Water Runs down Shelves", "2D"),
        scene("honey-2d", "Honey 2D", "Water and Honey", "2D"),
        scene("oil-2d", "Oil 2D", "Water Finds Its Way under Oil", "2D"),
        scene("waves-2d", "Waves 2D", "Waves on a Beach", "2D"),
        scene("shake-2d", "Shake 2D", "A Tank That Shakes", "2D"),
        scene("wetting-2d", "Wetting", "Drops on Three Floors", "2D"),
    ];
    const PRESETS: &'static [Preset<Self>] = &[
        Preset::plain(8_000, dam).with_thickness(),
        Preset::plain(10_000, drop).with_thickness(),
        Preset::plain(4_000, tap)
            .with_strength("Flow", 1.0, 2.0)
            .with_thickness(),
        Preset::plain(6_000, honey).at_speed(0.3),
        Preset::plain(12_000, oil),
        Preset::plain(20_000, waves).with_strength("Push", 0.12, 0.2),
        Preset::plain(8_000, shake)
            .with_strength("Shake", 0.04, 0.1)
            .with_thickness(),
        Preset::plain(1_500, wetting).at_speed(0.03),
    ];
}

impl Scenes for D3 {
    const SCENES: &'static [Scene] = &[
        scene("dam-3d", "Dam Break 3D", "A Dam Breaks", "3D"),
        scene("drop-3d", "Drop 3D", "A Drop Falls into a Pool", "3D"),
        scene("fountain-3d", "Fountain", "A Fountain", "3D"),
        scene("honey-3d", "Honey 3D", "Water and Honey", "3D"),
        scene("oil-3d", "Oil 3D", "Water Finds Its Way under Oil", "3D"),
        scene("waves-3d", "Waves 3D", "Waves on a Beach", "3D"),
        scene("shake-3d", "Shake 3D", "A Tank That Shakes", "3D"),
        scene("drops-3d", "Drops", "Drops Meet in Space", "3D"),
    ];
    const PRESETS: &'static [Preset<Self>] = &[
        Preset::plain(60_000, dam).with_thickness(),
        Preset::plain(60_000, drop).with_thickness(),
        Preset::plain(60_000, fountain)
            .with_strength("Flow", 2.8, 3.5)
            .with_thickness(),
        Preset::plain(50_000, honey).at_speed(0.3),
        Preset::plain(60_000, oil),
        Preset::plain(60_000, waves).with_strength("Push", 0.12, 0.2),
        Preset::plain(50_000, shake)
            .with_strength("Shake", 0.04, 0.1)
            .with_thickness(),
        Preset::plain(30_000, meeting).at_speed(0.05),
    ];
}

fn dam<D: Dim>(now: &Choices) -> Stage<D> {
    let (size, column) = ([1.6, 0.9, 0.6], [0.45, 0.65, 0.6]);
    let wet = [column[0] * column[1], column[0] * column[1] * column[2]];
    let mut stage = Stage::new(now, size, wet, &[(Substance::WATER, WATER)]);
    stage.block([0.0; 3], column, 0);
    let post = [0.08, 0.2, 0.16];
    stage.solid_box([1.05, post[1] / 2.0, 0.3], post, 0.0, STONE);
    stage
}

fn drop<D: Dim>(now: &Choices) -> Stage<D> {
    let deep = 0.22;
    let radius = 0.13;
    let size = if D::AXES == 2 {
        [1.5, 0.9, 0.0]
    } else {
        [1.0, 0.8, 1.0]
    };
    let wet = [
        size[0] * deep + PI * radius * radius,
        size[0] * deep * size[2] + 4.0 / 3.0 * PI * radius * radius * radius,
    ];
    let mut stage = Stage::new(now, size, wet, &[(Substance::WATER, WATER)]);
    stage.block([0.0; 3], [size[0], deep, size[2]], 0);
    let first = stage.fill.len();
    stage.ball([size[0] / 2.0, 0.55, size[2] / 2.0], radius, 0);
    stage.fill.moving(first, Stage::<D>::vec([0.0, -1.5, 0.0]));
    stage
}

fn tap(now: &Choices) -> Stage<D2> {
    let size = [1.3, 1.0, 0.0];
    let mut stage = Stage::new(now, size, [0.13, 0.0], &[(Substance::WATER, WATER)]);
    stage.store(now.count);
    for (x, y, angle) in [(0.27, 0.72, -0.18), (1.03, 0.48, 0.18), (0.27, 0.25, -0.16)] {
        stage.solid_box([x, y, 0.0], [0.56, 0.025, 0.0], angle, WALL);
    }
    stage.solid_ball([0.8, 0.1, 0.0], 0.06, STONE);
    stage.solid_box([0.2, 0.97, 0.0], [0.09, 0.05, 0.0], 0.0, MACHINE);
    stage.settings.taps.push(Tap {
        at: Vec2::new(0.2, 0.93),
        velocity: Vec2::new(0.0, -now.strength),
        radius: 0.022,
        kind: 0,
    });
    stage.settings.drains.push(Drain {
        lower: Vec2::new(1.24, 0.0),
        size: Vec2::new(0.06, 0.012),
    });
    stage.drive = Drive::Flow;
    stage
}

fn fountain(now: &Choices) -> Stage<D3> {
    let size = [1.2, 0.85, 1.2];
    let deep = 0.11;
    let wet = size[0] * deep * size[2];
    // A part of it waits at first.
    let mut stage = Stage::new(now, size, [0.0, 1.1 * wet], &[(Substance::WATER, WATER)]);
    let foot = [0.1, 0.18, 0.1];
    let middle = 0.6;
    stage.solid_box([middle, foot[1] / 2.0, middle], foot, 0.0, STONE);
    let spacing = stage.settings.spacing;
    let clear = foot[0] / 2.0 + 0.2 * spacing;
    stage.fill.shape(
        spacing,
        Vec3::ZERO,
        Vec3::new(size[0], deep, size[2]),
        |place: Vec3| {
            let away = (place.x - middle).abs().max((place.z - middle).abs());
            (away > clear).then_some(0)
        },
    );
    let left = now.count.saturating_sub(stage.fill.len() as u32);
    stage.store(left);
    stage.settings.taps.push(Tap {
        at: Vec3::new(middle, foot[1] + spacing, middle),
        velocity: Vec3::new(0.0, now.strength, 0.0),
        radius: 0.028,
        kind: 0,
    });
    // As much goes out as the tap lets in.
    for corner in [0.0, size[0] - 0.05] {
        stage.settings.drains.push(Drain {
            lower: Vec3::new(corner, 0.0, corner),
            size: Vec3::new(0.05, spacing, 0.05),
        });
    }
    stage.drive = Drive::Flow;
    stage
}

fn honey<D: Dim>(now: &Choices) -> Stage<D> {
    // In a tank as large as the others, honey would run like water.
    let size = [0.16, 0.08, 0.05];
    let column = [0.04, 0.032, 0.05];
    let wet = [column[0] * column[1], column[0] * column[1] * column[2]].map(|v| 2.0 * v);
    let liquids = [(Substance::WATER, WATER), (Substance::HONEY, HONEY)];
    let mut stage = Stage::new(now, size, wet, &liquids);
    let (middle, wall) = (0.08, 0.003);
    stage.solid_box(
        [middle, 0.0275, size[2] / 2.0],
        [wall, 0.055, size[2]],
        0.0,
        WALL,
    );
    stage.block([0.0; 3], column, 0);
    stage.block([middle + wall / 2.0, 0.0, 0.0], column, 1);
    stage
}

fn oil<D: Dim>(now: &Choices) -> Stage<D> {
    let size = if D::AXES == 2 {
        [1.4, 0.8, 0.0]
    } else {
        [0.9, 0.55, 0.4]
    };
    // Water on one side, held up by nothing.
    let wide = 0.25 * size[0];
    let [high, deep] = [0.75, 0.32].map(|part| part * size[1]);
    let area = wide * high + (size[0] - wide) * deep;
    let liquids = [(Substance::WATER, WATER), (Substance::OIL, OIL)];
    let mut stage = Stage::new(now, size, [area, area * size[2]], &liquids);
    stage.block([0.0; 3], [wide, high, size[2]], 0);
    stage.block([wide, 0.0, 0.0], [size[0] - wide, deep, size[2]], 1);
    stage
}

fn waves<D: Dim>(now: &Choices) -> Stage<D> {
    let size = [3.6, 0.9, 0.7];
    let (deep, wall, start) = (0.34, 0.05, 0.02);
    // The beach rises from the floor to above the water.
    let (foot, rise, run) = (1.9_f32, 0.6_f32, 1.69_f32);
    let slope = rise / run;
    let first = start + wall;
    let shore = foot + deep / slope;
    let area = (foot - first) * deep + (shore - foot) * deep / 2.0;
    let wet = [area, area * size[2]];
    let mut stage = Stage::new(now, size, wet, &[(Substance::WATER, WATER)]);
    let solid = stage.solid_box(
        [start + wall / 2.0, size[1] / 2.0, size[2] / 2.0],
        [wall, size[1], size[2]],
        0.0,
        MACHINE,
    );
    let angle = libm::atan2f(rise, run);
    let (sin, cos) = libm::sincosf(angle);
    let (long, thick) = (libm::hypotf(rise, run), 0.05);
    let middle = [
        foot + run / 2.0 + sin * thick / 2.0,
        rise / 2.0 - cos * thick / 2.0,
        size[2] / 2.0,
    ];
    stage.solid_box(middle, [long, thick, size[2]], angle, [0.55, 0.46, 0.32]);
    let spacing = stage.settings.spacing;
    stage.fill.shape(
        spacing,
        Stage::<D>::vec([first, 0.0, 0.0]),
        Stage::<D>::vec([shore - first, deep, size[2]]),
        |place: D::Vec| (place[1] > (place[0] - foot) * slope + 0.5 * spacing).then_some(0),
    );
    stage.drive = Drive::Push { solid, rate: 0.7 };
    stage
}

fn shake<D: Dim>(now: &Choices) -> Stage<D> {
    let size = [1.0, 0.65, 0.5];
    let deep = 0.24;
    let wet = [size[0] * deep, size[0] * deep * size[2]];
    let mut stage = Stage::with_room(now, size, 0.2, wet, &[(Substance::WATER, WATER)]);
    stage.block([0.0; 3], [size[0], deep, size[2]], 0);
    // As fast as water sloshes back and forth by itself.
    let k = PI / size[0];
    let rate = libm::sqrtf(9.81 * k * libm::tanhf(k * deep)) / TAU;
    stage.drive = Drive::Push { solid: 0, rate };
    stage
}

fn wetting(now: &Choices) -> Stage<D2> {
    let radius = 0.0019;
    let size = [0.042, 0.015, 0.0];
    let wet = 3.0 * PI * radius * radius;
    // Thick enough that they don't tear when they spread.
    let syrup = Substance {
        viscosity: 0.02,
        ..Substance::WATER
    };
    let mut stage = Stage::new(now, size, [wet, 0.0], &[(syrup, WATER)]);
    stage.solids[0].contact_angle = 2.5;
    // Glass, plastic and wax.
    let floors = [
        (0.5, [0.3, 0.5, 0.62]),
        (1.6, [0.62, 0.32, 0.22]),
        (2.6, [0.8, 0.7, 0.45]),
    ];
    for (i, (angle, colour)) in floors.into_iter().enumerate() {
        let x = size[0] / 3.0 * (i as f32 + 0.5);
        let slab = [0.0115, 0.0012, 0.0];
        let number = stage.solid_box([x, slab[1] / 2.0, 0.0], slab, 0.0, colour);
        stage.solids[number].contact_angle = angle;
        stage.ball([x, slab[1] + 1.35 * radius, 0.0], radius, 0);
    }
    stage
}

fn meeting(now: &Choices) -> Stage<D3> {
    let radius = 0.005;
    let size = [0.045, 0.024, 0.024];
    let wet = 2.0 * 4.0 / 3.0 * PI * radius * radius * radius;
    let mut stage = Stage::new(now, size, [0.0, wet], &[(Substance::WATER, WATER)]);
    stage.settings.gravity = Vec3::ZERO;
    for side in [-1.0, 1.0] {
        let first = stage.fill.len();
        let middle = [
            size[0] / 2.0 + side * 1.9 * radius,
            size[1] / 2.0 + side * 0.45 * radius,
            size[2] / 2.0,
        ];
        stage.ball(middle, radius, 0);
        stage.fill.moving(first, Vec3::new(-0.35 * side, 0.0, 0.0));
    }
    stage
}
