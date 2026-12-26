//! Changing things whose effect comes from light being a wave, and what is known about them.

use std::f64::consts::TAU;

use ferron_core::glam::{Quat, Vec3};
use ferron_photons::volume::optics::crystal::{Crystal, delay};
use ferron_photons::volume::optics::{
    Base, Block, Film, Grating, Index, Load, Optic, Polariser, Stressed,
};
use ferron_photons::volume::spectrum::Glass;

use super::edit::small_chips;
use super::facts::{MIDDLE, Row};
use crate::studio::widgets::{checkbox, chip, exact_slider, labeled_slider, short};

/// What is left of the light of both waves after a centimetre of green tourmaline. It takes away most of
/// the ordinary one. No measured numbers, but about what such stones look like.
const TOURMALINE: [[f32; 3]; 2] = [[0.03, 0.12, 0.06], [0.5, 0.85, 0.6]];

/// What something is, in a word or two, as on its button.
pub fn kind(optic: &Optic) -> &'static str {
    match optic {
        Optic::Polariser(_) => "Polariser",
        Optic::Plate(_) => "Plate",
        Optic::Skin(_) => "Bubble",
        Optic::Coated(..) => "Coated",
        Optic::Stressed(_) => "Plastic",
        Optic::Crystal(_) => "Crystal",
        Optic::Grating(_) => "Grooves",
    }
}

/// What a button makes of a thing.
pub fn new(kind: &str) -> Optic {
    match kind {
        "Bubble" => Optic::Skin(Film::one(Index::Glass(Glass::Water), 450.0)),
        "Crystal" => Optic::Crystal(Block {
            even: true,
            ..Block::clear(Crystal::Calcite, Vec3::new(0.6, 0.7, 0.4).normalize())
        }),
        "Grooves" => Optic::Grating(Grating::CD),
        _ => Optic::Polariser(Polariser::FILM),
    }
}

/// What it is made of.
pub fn matter(optic: &Optic) -> String {
    match optic {
        Optic::Polariser(_) => "polarising film".to_owned(),
        Optic::Plate(plate) => format!("thin {}", plate.crystal.label().to_lowercase()),
        Optic::Skin(_) => "thin film".to_owned(),
        Optic::Coated(base, _) => {
            let base = match base {
                Base::Glass(glass) if *glass == Glass::Water => "water",
                Base::Glass(_) => "glass",
                Base::Metal { .. } => "metal",
                Base::Dark { .. } => "shell",
            };
            format!("coated {base}")
        }
        Optic::Stressed(_) => "plastic".to_owned(),
        Optic::Crystal(block) => block.crystal.label().to_lowercase(),
        Optic::Grating(_) => "metal with grooves".to_owned(),
    }
}

/// Angle between the `x` of a flat thing and the level direction in it, in degrees from 0 to 180.
fn field_angle(turn: Quat) -> f32 {
    let front = turn * Vec3::Z;
    let level = Vec3::Y.cross(front).normalize_or(Vec3::X);
    let along = turn * Vec3::X;
    let angle = libm::atan2f(along.dot(front.cross(level)), along.dot(level));
    angle.to_degrees().rem_euclid(180.0)
}

/// Turn a flat thing within its plane.
fn field(ui: &mut egui::Ui, label: &str, turn: &mut Quat) -> bool {
    let before = field_angle(*turn);
    let mut angle = before;
    let changed = exact_slider(ui, label, &mut angle, 0.0..=180.0, false, short);
    if changed {
        let more = Quat::from_rotation_z((angle - before).to_radians());
        *turn = (*turn * more).normalize();
    }
    changed
}

fn crystals(ui: &mut egui::Ui, own: &mut Crystal) -> bool {
    let mut changed = false;
    small_chips(ui, |ui| {
        for other in Crystal::ALL {
            if chip(ui, other.label(), other == *own) {
                *own = other;
                changed = true;
            }
        }
    });
    changed
}

fn film(ui: &mut egui::Ui, film: &mut Film) -> bool {
    let mut changed = false;
    let first = film.layers[0].thickness;
    // The map of the film has its thickness in nanometres.
    let is_mapped = film.map.is_some() && first == 1.0;
    if !is_mapped {
        let mut thickness = first;
        if exact_slider(ui, "Nanometres", &mut thickness, 1.0..=2000.0, false, short) {
            for layer in &mut film.layers {
                layer.thickness *= thickness / first;
            }
            changed = true;
        }
    }
    if let Index::Even(index, _) = &mut film.layers[0].index {
        changed |= exact_slider(ui, "Index", index, 1.0..=2.5, false, |n| format!("{n:.3}"));
    }
    if film.layers[1].thickness > 0.0 {
        changed |= labeled_slider(ui, "Pairs of layers", &mut film.times, 1..=40, false);
    }
    changed
}

/// Everything about one of them. Returns whether it was changed.
pub fn edit(ui: &mut egui::Ui, optic: &mut Optic, turn: &mut Quat) -> bool {
    let mut changed = false;
    match optic {
        Optic::Polariser(_) => changed |= field(ui, "Field lets through at", turn),
        Optic::Plate(plate) => {
            changed |= crystals(ui, &mut plate.crystal);
            let mut micrometres = 1e6 * plate.thickness;
            if exact_slider(
                ui,
                "Micrometres",
                &mut micrometres,
                1.0..=3000.0,
                true,
                short,
            ) {
                plate.thickness = 1e-6 * micrometres;
                changed = true;
            }
            changed |= field(ui, "Turned by", turn);
        }
        Optic::Skin(own) | Optic::Coated(_, own) => changed |= film(ui, own),
        Optic::Stressed(Stressed { load, .. }) => match load {
            Load::Disc { force, .. } => {
                let mut kilonewtons = 1e-3 * *force;
                if exact_slider(
                    ui,
                    "Force, kN/m",
                    &mut kilonewtons,
                    0.0..=200.0,
                    false,
                    short,
                ) {
                    *force = 1e3 * kilonewtons;
                    changed = true;
                }
            }
            Load::Beam { stress, .. } => {
                let mut mega = -1e-6 * *stress;
                if exact_slider(ui, "Bent, MPa", &mut mega, -20.0..=20.0, false, short) {
                    *stress = -1e6 * mega;
                    changed = true;
                }
            }
            Load::Map(_, factor) => {
                changed |= exact_slider(ui, "Stress", factor, 0.0..=4.0, false, short);
            }
        },
        Optic::Crystal(block) => {
            if crystals(ui, &mut block.crystal) {
                let clear = Block::clear(block.crystal, block.axis);
                *block = Block {
                    even: block.even,
                    ..clear
                };
                if block.crystal == Crystal::Tourmaline {
                    (block.tints, block.depth) = (TOURMALINE, 0.01);
                }
                changed = true;
            }
            let mut parts = !block.even;
            if checkbox(ui, &mut parts, "Colours part").changed() {
                block.even = !parts;
                changed = true;
            }
        }
        Optic::Grating(grating) => {
            small_chips(ui, |ui| {
                for (label, other) in [("CD", Grating::CD), ("DVD", Grating::DVD)] {
                    if chip(ui, label, other.grooves == grating.grooves) {
                        grating.grooves = other.grooves;
                        changed = true;
                    }
                }
            });
        }
    }
    changed
}

/// Percent of the light that a film reflects straight back, from blue to red. `behind` is what is below it.
pub fn sent_back(film: &Film, behind: impl Fn(f64) -> f64) -> String {
    let parts = [450.0, MIDDLE, 650.0].map(|length| {
        let coat = film.at(length, 1.0, behind(length).into(), 1.0, 1.0);
        100.0 * coat.reflected[0].square()
    });
    format!("{:.2}% {:.2}% {:.2}%", parts[0], parts[1], parts[2])
}

/// What is known about one of them.
pub fn facts(optic: &Optic) -> Vec<Row> {
    let mut rows = vec![];
    let indices = |crystal: Crystal| {
        let [ordinary, other] = crystal.index(MIDDLE);
        ("Its two indices", format!("{ordinary:.4} {other:.4}"))
    };
    match optic {
        Optic::Polariser(Polariser { along, across, .. }) => rows.push((
            "Lets through, along and across",
            format!("{:.0}% {:.2}%", 100.0 * along, 100.0 * across),
        )),
        Optic::Plate(plate) => {
            rows.push(indices(plate.crystal));
            let behind = delay(
                plate.crystal.index(MIDDLE),
                plate.thickness.into(),
                MIDDLE * 1e-9,
                1.0,
                [plate.axis.normalize().z.into(), 0.0],
            );
            rows.push((
                "One falls behind by",
                format!("{:.2} waves", behind.abs() / TAU),
            ));
        }
        Optic::Skin(film) if film.map.is_none() => {
            rows.push(("Sent back, blue to red", sent_back(film, |_| 1.0)));
        }
        Optic::Coated(Base::Glass(glass), film) if film.map.is_none() => rows.push((
            "Sent back, blue to red",
            sent_back(film, |length| glass.index(length)),
        )),
        Optic::Skin(_) | Optic::Coated(..) => {}
        Optic::Stressed(plastic) => rows.push((
            "Lag for each MPa and mm",
            format!("{:.0} nm", 1e12 * f64::from(plastic.coefficient.abs())),
        )),
        Optic::Crystal(block) => rows.push(indices(block.crystal)),
        Optic::Grating(grating) => rows.push((
            "Grooves on a millimetre",
            format!("{:.0}", 1e6 / grating.grooves.spacing),
        )),
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferron_photons::volume::presets::facing;

    #[test]
    fn a_flat_thing_turns_by_its_angle() {
        for front in [Vec3::Z, Vec3::new(0.3, 0.8, -0.5), Vec3::Y] {
            let mut turn = facing(front);
            for more in [10.0_f32, 45.0, 100.0] {
                let before = field_angle(turn);
                turn *= Quat::from_rotation_z(more.to_radians());
                let after = field_angle(turn);
                let turned = (after - before).rem_euclid(180.0);
                assert!((turned - more).abs() < 0.01, "{front}: {before} {after}");
            }
        }
        // Level, and 30 degrees up from there.
        assert!(field_angle(Quat::IDENTITY) < 1e-3);
        let up = Quat::from_rotation_z(30.0_f32.to_radians());
        assert!((field_angle(up) - 30.0).abs() < 1e-3);
    }
}
