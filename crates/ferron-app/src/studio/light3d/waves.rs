//! What can be changed in scenes that need light to be a wave, apart from the things in them: the film
//! of a bubble, the gap below a lens, drops and ice in the air, a filter in front of the camera, and its opening.

use std::fmt::Write as _;

use ferron_core::glam::Vec3;
use ferron_photons::volume::optics::ice::Fall;
use ferron_photons::volume::optics::{Bubble, Filter, FilterKind, Ice, Mist, Opening};
use ferron_photons::volume::presets::{Preset, PresetId, waves};
use ferron_photons::volume::scene::{Haze, Matter, Toward};
use ferron_photons::volume::shape::Shape;

use super::edit::small_chips;
use crate::studio::clock::Clock;
use crate::studio::widgets::{checkbox, chip, exact_slider, section_label, short};

/// Seconds of a step of a flowing film.
const STEP: f32 = 1.0 / 60.0;
/// Most steps for one frame. Each takes a few milliseconds.
const MOST_STEPS: u32 = 2;
/// A pointer that moves over a bubble pushes its film by this many metres a second for each metre of its
/// way, within a patch of this size in metres.
const STIR: f32 = 5.0;
const FINGER: f64 = 0.008;

/// The seed of the first bubble. Others follow.
const FIRST: u32 = 3;

/// What such a scene has besides its things.
#[derive(Debug)]
pub struct Waves {
    film: Option<Bubble>,
    /// The number of the bubble.
    seed: u32,
    clock: Clock,
    /// Radius of the curve of Newton's lens in metres, and by how many nanometres it is lifted.
    lens: [f32; 2],
    /// Drops as they are on the sliders. Finding out what they do to light takes a moment, so that waits
    /// until the pointer lets go.
    drops: Option<Mist>,
}

/// Build a scene.
pub fn build(id: PresetId) -> (Preset, Waves) {
    let film = (id == PresetId::Bubble).then(|| waves::fresh_bubble(FIRST));
    let world = film.as_ref().map_or_else(|| id.build(), waves::bubble);
    let own = Waves {
        film,
        seed: FIRST,
        clock: Clock::new(MOST_STEPS),
        lens: [waves::NEWTON_RADIUS, 0.0],
        drops: None,
    };
    (world, own)
}

/// The cloud of a scene, if it is made of drops or ice.
fn cloud(world: &mut Preset) -> Option<&mut Haze> {
    world
        .scene
        .things
        .iter_mut()
        .find_map(|thing| match &mut thing.matter {
            Matter::Cloud(haze) if !matches!(haze.toward, Toward::Ahead(_)) => Some(haze),
            _ => None,
        })
}

impl Waves {
    /// The film that flows.
    pub fn film(&self) -> Option<&Bubble> {
        self.film.as_ref()
    }

    /// Radius of the curve of the lens, and its lift.
    pub fn lens(&self) -> [f32; 2] {
        self.lens
    }

    /// Whether dragging over a thing stirs its film.
    pub fn is_stirred(&self, world: &Preset, thing: usize) -> bool {
        self.film.is_some() && thing == 0 && matches!(world.scene.things[0].shape, Shape::Ball(_))
    }

    /// Let the film flow. Returns whether it did.
    pub fn flow(&mut self, world: &mut Preset, dt: f32) -> bool {
        let Some(film) = &mut self.film else {
            return false;
        };
        let steps = self.clock.pass(dt, 1.0, STEP);
        for _ in 0..steps {
            film.step(STEP.into());
        }
        if steps > 0 {
            world.films = vec![film.map()];
        }
        steps > 0
    }

    /// Push the film along with a pointer that went from one direction, seen from the middle of the bubble,
    /// to another.
    pub fn stir(&mut self, world: &Preset, from: Vec3, to: Vec3) {
        let (Some(film), Some(ball)) = (&mut self.film, world.scene.things.first()) else {
            return;
        };
        let back = ball.turn.inverse();
        let velocity = STIR * ball.shape.reach() * (back * (to - from));
        film.push(back * to, velocity, FINGER);
    }

    /// Everything that can be changed. Returns whether something was.
    pub fn controls(&mut self, ui: &mut egui::Ui, id: PresetId, world: &mut Preset) -> bool {
        let mut changed = false;
        if self.film.is_some() {
            section_label(ui, "THE FILM");
            changed |= self.film_controls(ui, world);
        }
        if id == PresetId::Newton {
            section_label(ui, "THE LENS");
            let [radius, lift] = &mut self.lens;
            let mut moved =
                exact_slider(ui, "Radius of its curve", radius, 20.0..=500.0, true, short);
            moved |= exact_slider(ui, "Lifted by, nm", lift, 0.0..=2000.0, false, short);
            if moved {
                world.films = vec![waves::newton_gap(*radius, *lift)];
                changed = true;
            }
        }
        if let Some(haze) = cloud(world) {
            section_label(ui, "THE CLOUD");
            changed |= exact_slider(ui, "Density", &mut haze.scatter, 1e-4..=0.2, true, short);
            changed |= match &mut haze.toward {
                Toward::Ice(ice) => ice_controls(ui, ice),
                toward => self.drop_controls(ui, toward),
            };
        }
        changed
    }

    fn film_controls(&mut self, ui: &mut egui::Ui, world: &mut Preset) -> bool {
        let Some(film) = &mut self.film else {
            return false;
        };
        let mut soap = film.soap();
        let mut moved = exact_slider(ui, "Gravity", &mut soap.gravity, 0.0..=20.0, false, short);
        moved |= exact_slider(
            ui,
            "Thinned at the drop",
            &mut soap.thinning,
            0.0..=5.0,
            false,
            short,
        );
        moved |= exact_slider(
            ui,
            "Dries by, nm/s",
            &mut soap.evaporation,
            0.0..=50.0,
            false,
            short,
        );
        if moved {
            film.set_soap(soap);
        }
        let mut fresh = false;
        small_chips(ui, |ui| fresh = chip(ui, "Blow a new one", false));
        if fresh {
            self.seed += 1;
            *film = waves::fresh_bubble(self.seed);
            film.set_soap(soap);
            world.films = vec![film.map()];
        }
        fresh
    }

    fn drop_controls(&mut self, ui: &mut egui::Ui, toward: &mut Toward) -> bool {
        let own = match toward {
            Toward::Small(mist) => Some(*mist),
            _ => None,
        };
        let mut wanted = own;
        small_chips(ui, |ui| {
            if chip(ui, "Drops as waves see them", own.is_some()) && own.is_none() {
                wanted = Some(Mist {
                    radius: 100.0,
                    spread: 0.05,
                });
            }
            if chip(ui, "Large ones, by rays", own.is_none()) && own.is_some() {
                *toward = Toward::Drops;
                self.drops = None;
                wanted = None;
            }
        });
        if let Some(mist) = wanted {
            let drops = self.drops.get_or_insert(mist);
            if own.is_some() {
                exact_slider(
                    ui,
                    "Radius, micrometres",
                    &mut drops.radius,
                    1.0..=300.0,
                    true,
                    short,
                );
                exact_slider(
                    ui,
                    "Spread of sizes",
                    &mut drops.spread,
                    0.005..=0.3,
                    true,
                    short,
                );
            }
            if own != Some(*drops) && !ui.input(|input| input.pointer.any_down()) {
                *toward = Toward::Small(*drops);
            }
        }
        let now = match toward {
            Toward::Small(mist) => Some(*mist),
            _ => None,
        };
        now != own
    }

    /// Write what isn't as in the other scenes.
    pub fn dump(&self, world: &Preset, out: &mut String) {
        // Writing to a String cannot fail.
        if let Some(film) = &self.film {
            let _ = writeln!(
                out,
                "film: {:.4} s, {:.4} nm, {:.6} m/s, bubble {}, gravity {}",
                film.seconds(),
                film.mean_thickness(),
                film.top_speed(),
                self.seed,
                film.soap().gravity
            );
        }
        if self.lens != [waves::NEWTON_RADIUS, 0.0] {
            let _ = writeln!(out, "lens: {:?}", self.lens);
        }
        for thing in &world.scene.things {
            match thing.matter {
                Matter::Optic(optic) => {
                    let _ = writeln!(out, "optic: {optic:?}");
                }
                Matter::Cloud(Haze {
                    toward: toward @ (Toward::Small(_) | Toward::Ice(_)),
                    ..
                }) => {
                    let _ = writeln!(out, "cloud: {toward:?}");
                }
                _ => {}
            }
        }
        if let Some(filter) = world.filter {
            let _ = writeln!(out, "filter: {filter:?}");
        }
        if let Some(opening) = world.opening {
            let _ = writeln!(out, "opening: {opening:?}");
        }
        if let Some(length) = world.laser {
            let _ = writeln!(out, "laser: {length} nm");
        }
    }
}

fn ice_controls(ui: &mut egui::Ui, ice: &mut Ice) -> bool {
    let mut changed = false;
    for kind in &mut ice.kinds {
        let label = match kind.fall {
            Fall::Tumbling => "Small, tumbling",
            Fall::Upright => "Plates",
            Fall::Level | Fall::LevelSides => "Columns",
        };
        changed |= exact_slider(ui, label, &mut kind.share, 0.0..=1.0, false, short);
    }
    for kind in &mut ice.kinds {
        match kind.fall {
            Fall::Tumbling => {}
            Fall::Upright => {
                changed |= exact_slider(
                    ui,
                    "Plates swing by",
                    &mut kind.swing,
                    0.0..=20.0,
                    false,
                    short,
                );
            }
            Fall::Level | Fall::LevelSides => {
                let mut level = kind.fall == Fall::LevelSides;
                if checkbox(ui, &mut level, "Columns don't roll").changed() {
                    kind.fall = if level { Fall::LevelSides } else { Fall::Level };
                    changed = true;
                }
            }
        }
    }
    changed
}

/// The filter in front of the camera.
pub fn filter(ui: &mut egui::Ui, filter: &mut Option<Filter>) {
    let mut on = filter.is_some();
    if checkbox(ui, &mut on, "Polarising filter on the camera").changed() {
        // Against the shine of water and roads.
        *filter = on.then_some(Filter {
            angle: std::f32::consts::FRAC_PI_2,
            kind: FilterKind::Line,
        });
    }
    let Some(filter) = filter else {
        return;
    };
    small_chips(ui, |ui| {
        for (label, kind) in [
            ("One line", FilterKind::Line),
            ("Right hand", FilterKind::RightHand),
            ("Left hand", FilterKind::LeftHand),
        ] {
            if chip(ui, label, filter.kind == kind) {
                filter.kind = kind;
            }
        }
    });
    if filter.kind == FilterKind::Line {
        let mut degrees = filter.angle.to_degrees();
        if exact_slider(ui, "Its angle", &mut degrees, 0.0..=180.0, false, short) {
            filter.angle = degrees.to_radians();
        }
    }
}

/// The opening of the camera, at which light spreads.
pub fn opening(ui: &mut egui::Ui, opening: &mut Option<Opening>) {
    let mut on = opening.is_some();
    if checkbox(ui, &mut on, "Light spreads at the camera's opening").changed() {
        *opening = on.then(Opening::default);
    }
    let Some(opening) = opening else {
        return;
    };
    let mut wide = 1000.0 * opening.width;
    if exact_slider(ui, "Its width, mm", &mut wide, 0.05..=10.0, true, short) {
        opening.width = 0.001 * wide;
    }
    small_chips(ui, |ui| {
        if chip(ui, "Round", opening.blades == 0) {
            opening.blades = 0;
        }
        for blades in [4, 5, 6, 7, 8] {
            if chip(ui, &format!("{blades} blades"), opening.blades == blades) {
                opening.blades = blades;
            }
        }
    });
    if opening.blades > 0 {
        let mut degrees = opening.turn.to_degrees();
        if exact_slider(ui, "Turned by", &mut degrees, 0.0..=90.0, false, short) {
            opening.turn = degrees.to_radians();
        }
    }
}

/// A laser in the place of all lamps.
pub fn laser(ui: &mut egui::Ui, laser: &mut Option<f32>) {
    let mut on = laser.is_some();
    if checkbox(ui, &mut on, "All light comes from a laser").changed() {
        *laser = on.then_some(532.0);
    }
    if let Some(length) = laser {
        exact_slider(
            ui,
            "Its wavelength, nm",
            length,
            420.0..=680.0,
            false,
            short,
        );
    }
}
