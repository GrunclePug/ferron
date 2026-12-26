//! Changing the things in a scene.

use std::f32::consts::{FRAC_PI_2, PI};

use egui::{Color32, RichText};
use ferron_core::glam::{Quat, Vec3};
use ferron_photons::volume::presets::{clear, facing, matte};
use ferron_photons::volume::scene::{Colours, Haze, Lamp, Matter, Scene, Thing};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::spectrum::{Glass, Metal};

use super::{facts, optics};
use crate::studio::widgets::{chip, exact_slider, short};

/// Whether a thing stays where it is when the pointer drags over it: floors, walls and water.
pub fn is_ground(thing: &Thing) -> bool {
    let flat =
        matches!(thing.shape, Shape::Sheet(_)) && matches!(thing.matter, Matter::Matte { .. });
    flat || matches!(thing.shape, Shape::Water { .. })
}

/// What a thing is, in a few words.
pub fn name(thing: &Thing) -> String {
    let shape = match &thing.shape {
        Shape::Ball(_) => "Ball",
        Shape::Cut(planes) => match planes.len() {
            5 => "Prism",
            6 => "Block",
            _ => "Gem",
        },
        Shape::Turned(_) => "Turned piece",
        Shape::Water { .. } => "Basin",
        Shape::Sheet(_) => "Sheet",
        Shape::Disc(..) => "Disc",
        Shape::Tiled(..) => "Ball of mirrors",
        Shape::Level(_) => "Surface",
    };
    let matter = match thing.matter {
        Matter::Matte { .. } | Matter::Painted => "matte".to_owned(),
        Matter::Metal { metal, .. } => metal.label().to_lowercase(),
        Matter::Mirror { .. } => "perfect mirror".to_owned(),
        Matter::Glass { glass, .. } | Matter::Stained { glass, .. } => {
            let label = glass.label();
            // BK7 and SF11 keep their capitals.
            let mut letters = label.chars();
            letters.next().map_or(String::new(), |first| {
                first.to_lowercase().chain(letters).collect()
            })
        }
        Matter::Cloud(_) => "cloud".to_owned(),
        Matter::Gas(_) => "gas".to_owned(),
        Matter::Lamp(_) => "lamp".to_owned(),
        Matter::Optic(ref optic) => optics::matter(optic),
    };
    format!("{shape}, {matter}")
}

/// Names and values below each other.
pub fn rows(ui: &mut egui::Ui, rows: &[(&'static str, String)]) {
    for (name, value) in rows {
        ui.horizontal(|ui| {
            let grey = Color32::from_rgb(146, 158, 178);
            ui.label(RichText::new(*name).size(10.0).color(grey));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(value).monospace().size(10.0));
            });
        });
    }
}

/// The things that can be added.
const NEW: [&str; 13] = [
    "Ball",
    "Prism",
    "Cube",
    "Lens",
    "Diamond",
    "Ring",
    "Mirror",
    "Lamp",
    "Beam",
    "Bubble",
    "Crystal",
    "Polariser",
    "Disc",
];

/// Buttons for new things. Returns the one that was chosen, near the middle of the picture.
pub fn add(
    ui: &mut egui::Ui,
    scene: &Scene,
    middle: Vec3,
    distance: f32,
    exposure: f32,
) -> Option<Thing> {
    let mut chosen = None;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::Vec2::splat(2.5);
        ui.spacing_mut().button_padding = egui::Vec2::new(5.0, 2.2);
        for name in NEW {
            if chip(ui, name, false) {
                chosen = Some(name);
            }
        }
    });
    // A tenth of the picture, more or less.
    let size = 0.07 * distance;
    let gold = Matter::Metal {
        metal: Metal::Gold,
        roughness: 0.0,
    };
    let silver = Matter::Metal {
        metal: Metal::Silver,
        roughness: 0.0,
    };
    let (shape, matter, turn) = match chosen? {
        "Prism" => (
            Shape::bar(3, size, size),
            clear(Glass::Flint),
            Quat::IDENTITY,
        ),
        "Cube" => (
            Shape::block(Vec3::splat(0.7 * size)),
            clear(Glass::Crown),
            Quat::from_rotation_y(0.4),
        ),
        "Lens" => (
            Shape::lens(size, 2.0 * size, 2.0 * size, 0.6 * size),
            clear(Glass::Crown),
            Quat::from_rotation_z(FRAC_PI_2),
        ),
        "Diamond" => (
            Shape::brilliant(size),
            clear(Glass::Diamond),
            Quat::IDENTITY,
        ),
        "Ring" => (
            Shape::pipe(size, 0.93 * size, 0.3 * size),
            gold,
            Quat::IDENTITY,
        ),
        "Mirror" => (Shape::Sheet([size; 2]), silver, Quat::from_rotation_y(0.4)),
        "Lamp" => (
            Shape::Ball(0.2 * size),
            bulb(0.2 * size, 90.0, exposure),
            Quat::IDENTITY,
        ),
        "Beam" => (
            Shape::Disc(0.12 * size, 0.0),
            bulb(0.12 * size, 0.3, exposure),
            facing(Vec3::X),
        ),
        "Bubble" => (
            Shape::Ball(size),
            Matter::Optic(optics::new("Bubble")),
            Quat::IDENTITY,
        ),
        "Crystal" => (
            Shape::block(Vec3::splat(0.7 * size)),
            Matter::Optic(optics::new("Crystal")),
            Quat::from_rotation_y(0.4),
        ),
        "Polariser" => (
            Shape::Sheet([size; 2]),
            Matter::Optic(optics::new("Polariser")),
            Quat::IDENTITY,
        ),
        "Disc" => (
            Shape::Disc(size, 0.37 * size),
            Matter::Optic(optics::new("Grooves")),
            facing(Vec3::new(0.2, 0.6, 1.0)),
        ),
        _ => (Shape::Ball(size), clear(Glass::Crown), Quat::IDENTITY),
    };
    let mut place = middle;
    if middle.y >= 0.0 {
        // On the floor, or above it.
        place.y = place.y.max(shape.reach());
    }
    let place = free_place(scene, place, shape.reach());
    Some(Thing::new(shape, matter, place).turned(turn))
}

/// The nearest place around another one, on the same level, where nothing is within `reach`.
fn free_place(scene: &Scene, middle: Vec3, reach: f32) -> Vec3 {
    let is_free = |place: &Vec3| {
        scene.things.iter().all(|thing| {
            is_ground(thing) || thing.place.distance(*place) > thing.shape.reach() + reach
        })
    };
    (0..200)
        .map(|step| {
            // A spiral with even gaps, by the golden angle.
            let away = 0.5 * reach * libm::sqrtf(step as f32);
            let (sin, cos) = libm::sincosf(step as f32 * 2.399_963);
            middle + Vec3::new(away * sin, 0.0, away * cos)
        })
        .find(is_free)
        .unwrap_or(middle)
}

/// A lamp that is as bright on things around it as the ones that are there already.
fn bulb(radius: f32, spread: f32, exposure: f32) -> Matter {
    let area = PI * radius * radius;
    // Light within a narrow cone is stronger by as much as the cone is narrower.
    let sine = libm::sinf(spread.to_radians());
    let light = if spread < 90.0 { 0.2 } else { 14.0 };
    Matter::Lamp(Lamp {
        colours: Colours::Glow(5772.0),
        radiance: light / (area * sine * sine * exposure),
        spread,
    })
}

/// The kinds of matter that a shape can have.
fn kinds(thing: &Thing) -> &'static [&'static str] {
    match thing.shape {
        Shape::Water { .. } => &["Glass"],
        Shape::Sheet(_) | Shape::Disc(..) => {
            &["Matte", "Metal", "Mirror", "Lamp", "Polariser", "Grooves"]
        }
        Shape::Tiled(..) => &["Matte", "Metal", "Mirror"],
        Shape::Ball(_) => &[
            "Matte", "Metal", "Mirror", "Glass", "Lamp", "Bubble", "Crystal",
        ],
        _ => &["Matte", "Metal", "Mirror", "Glass", "Crystal"],
    }
}

fn kind(matter: &Matter) -> &'static str {
    match matter {
        Matter::Matte { .. } | Matter::Painted => "Matte",
        Matter::Metal { .. } => "Metal",
        Matter::Mirror { .. } => "Mirror",
        Matter::Glass { .. } | Matter::Stained { .. } | Matter::Cloud(_) | Matter::Gas(_) => {
            "Glass"
        }
        Matter::Lamp(_) => "Lamp",
        Matter::Optic(optic) => optics::kind(optic),
    }
}

pub fn small_chips(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::Vec2::splat(2.5);
        ui.spacing_mut().button_padding = egui::Vec2::new(5.0, 2.2);
        add(ui);
    });
}

fn colour(ui: &mut egui::Ui, label: &str, value: &mut [f32; 3]) -> bool {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(11.5));
        ui.color_edit_button_rgb(value).changed()
    })
    .inner
}

/// Everything about one thing. Returns whether it was changed and whether it has to go.
pub fn thing(ui: &mut egui::Ui, thing: &mut Thing, exposure: f32) -> (bool, bool) {
    let mut changed = false;
    let mut delete = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new(name(thing)).size(11.5).strong());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            delete = chip(ui, "Delete", false);
        });
    });
    let before = kind(&thing.matter);
    small_chips(ui, |ui| {
        let kinds = kinds(thing);
        // Some kinds need more than a button to make.
        if !kinds.contains(&before) {
            chip(ui, before, true);
        }
        for &name in kinds {
            if chip(ui, name, name == before) && name != before {
                thing.matter = match name {
                    "Metal" => Matter::Metal {
                        metal: Metal::Silver,
                        roughness: 0.0,
                    },
                    "Mirror" => Matter::Mirror {
                        colour: [0.95; 3],
                        roughness: 0.0,
                    },
                    "Glass" => clear(Glass::Crown),
                    "Lamp" => bulb(thing.shape.reach(), 90.0, exposure),
                    "Bubble" | "Crystal" | "Polariser" | "Grooves" => {
                        Matter::Optic(optics::new(name))
                    }
                    _ => matte([0.7; 3]),
                };
                changed = true;
            }
        }
    });
    let reach = thing.shape.reach();
    match &mut thing.matter {
        Matter::Matte { colour: own, .. } => changed |= colour(ui, "Colour", own),
        Matter::Metal { metal, roughness } => {
            small_chips(ui, |ui| {
                for other in Metal::ALL {
                    if chip(ui, other.label(), other == *metal) {
                        *metal = other;
                        changed = true;
                    }
                }
            });
            changed |= exact_slider(ui, "Roughness", roughness, 0.0..=1.0, false, short);
        }
        Matter::Mirror {
            colour: own,
            roughness,
        } => {
            changed |= colour(ui, "Colour", own);
            changed |= exact_slider(ui, "Roughness", roughness, 0.0..=1.0, false, short);
        }
        Matter::Glass {
            glass, tint, haze, ..
        } => {
            small_chips(ui, |ui| {
                for other in Glass::ALL {
                    if chip(ui, other.label(), other == *glass) {
                        *glass = other;
                        changed = true;
                    }
                }
            });
            changed |= colour(ui, "Colour", tint);
            changed |= milk(ui, haze, reach);
        }
        Matter::Lamp(lamp) => {
            let mut glow = matches!(lamp.colours, Colours::Glow(_));
            small_chips(ui, |ui| {
                if chip(ui, "Glowing", glow) && !glow {
                    lamp.colours = Colours::Glow(5772.0);
                    (glow, changed) = (true, true);
                }
                if chip(ui, "One colour", !glow) && glow {
                    lamp.colours = Colours::Line(532.0);
                    changed = true;
                }
            });
            match &mut lamp.colours {
                Colours::Glow(kelvin) => {
                    changed |= exact_slider(ui, "Kelvin", kelvin, 1500.0..=12_000.0, true, short);
                }
                Colours::Line(length) => {
                    changed |= exact_slider(ui, "Nanometres", length, 400.0..=700.0, false, short);
                }
                Colours::Even => {}
            }
            changed |= exact_slider(ui, "Strength", &mut lamp.radiance, 0.1..=1e8, true, short);
            changed |= exact_slider(ui, "Spread", &mut lamp.spread, 0.1..=90.0, true, short);
        }
        Matter::Optic(optic) => changed |= optics::edit(ui, optic, &mut thing.turn),
        Matter::Painted | Matter::Stained { .. } | Matter::Cloud(_) | Matter::Gas(_) => {}
    }
    rows(ui, &facts::of_thing(thing));
    (changed, delete)
}

/// Fine dust in glass.
fn milk(ui: &mut egui::Ui, haze: &mut Haze, reach: f32) -> bool {
    let mut paths = haze.scatter * reach;
    let changed = exact_slider(ui, "Milkiness", &mut paths, 0.0..=5.0, true, short);
    if changed {
        haze.scatter = paths / reach.max(1e-6);
    }
    changed
}
