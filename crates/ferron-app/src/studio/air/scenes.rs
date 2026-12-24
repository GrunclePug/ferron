//! What there is to see of airflow, smoke and fire in the Fluids tab.

use anyhow::Result;
use ferron_core::glam::{Vec2, Vec3};
use ferron_fluids::{D2, D3};
use ferron_gpu::GpuContext;
use ferron_view::camera::Camera;

use super::plume::{self, Drift};
use super::wind::{self, Deep, Flat};
use super::{Choices, Look, Obstacle, Pointer, Stage, World, choose, streaks_and_dust};
use crate::studio::simulation::Scene;
use crate::studio::view::View;
use crate::studio::widgets::{labeled_slider, section_label};

/// Linear sRGB colour behind everything.
pub const BACKGROUND: [f32; 3] = [0.006, 0.0075, 0.011];

/// A scene in the Fluids tab.
const fn scene(
    slug: &'static str,
    label: &'static str,
    title: &'static str,
    badge: &'static str,
) -> Scene {
    Scene {
        slug,
        tab: "Air",
        label,
        title,
        badge,
        keys: &[],
    }
}

const LATTICE: &str = "LATTICE BOLTZMANN";
const GRID: &str = "SMOKE ON A GRID";

pub static SCENES: [Scene; 14] = [
    scene(
        "wind-tunnel",
        "Wind Tunnel",
        "A Wind Tunnel to Draw In",
        LATTICE,
    ),
    scene(
        "vortex-street",
        "Vortex Street",
        "Eddies behind a Cylinder",
        LATTICE,
    ),
    scene("wing", "Wing", "A Wing in the Wind", LATTICE),
    scene("cavity", "Cavity", "A Box with a Moving Lid", LATTICE),
    scene("wind-3d", "Wind 3D", "A Ball in the Wind", LATTICE),
    scene("wing-tips", "Wing Tips", "Eddies from Wing Tips", LATTICE),
    scene("waves", "Shear Waves", "Kelvin-Helmholtz Waves", GRID),
    scene("convection", "Convection", "Air over a Hot Floor", GRID),
    scene("smoke-2d", "Smoke 2D", "Smoke around a Disc", GRID),
    scene("fire-2d", "Fire 2D", "A Flat Fire", GRID),
    scene("rings", "Leaping Rings", "Leaping Rings", GRID),
    scene("smoke-3d", "Smoke 3D", "Smoke around a Ball", GRID),
    scene("campfire", "Campfire", "A Campfire", GRID),
    scene(
        "convection-3d",
        "Convection 3D",
        "Air over a Hot Floor in 3D",
        GRID,
    ),
];

/// What a scene starts with.
pub struct Preset {
    pub build: fn(&GpuContext, &mut wgpu::CommandEncoder, &World) -> Result<Box<dyn Stage>>,
    pub view: fn() -> View,
    pub start: Choices,
    pub controls: fn(&mut Choices, &mut egui::Ui),
    /// The most cells along the longest side that the user can choose.
    pub most_cells: u32,
    /// Whether it is in 3D.
    pub deep: bool,
    pub hint: &'static str,
}

const PLAIN: Choices = Choices {
    seed: 1,
    cells: 768,
    speed: 3.0,
    reynolds: 1000.0,
    rayleigh: 1e7,
    obstacle: Obstacle::Round,
    angle: 0.0,
    strength: 1.0,
    look: Look::Speed,
    streaks: false,
    dust: false,
    pointer: Pointer::Blow,
};

const FLAT_HINT: &str =
    "Drag Pan · Scroll Zoom · Right-Drag Blow · Space Pause · C Start Over · H Hide UI";
const TUNNEL_HINT: &str =
    "Drag Pan · Scroll Zoom · Right-Drag Draw · Space Pause · C Start Over · H Hide UI";
const DEEP_HINT: &str =
    "Drag Orbit · Scroll Zoom · Right-Drag Blow · Space Pause · C Start Over · H Hide UI";
const FLAT_BALL_HINT: &str = "Drag Pan · Scroll Zoom · Right-Drag Move the Thing or Blow · Space Pause · C Start Over · H Hide UI";
const BALL_HINT: &str = "Drag Orbit · Scroll Zoom · Right-Drag Move the Thing or Blow · Space Pause · C Start Over · H Hide UI";

const TUNNEL: Vec2 = Vec2::new(12.0, 5.0);
const STREET: Vec2 = Vec2::new(20.0, 9.0);
const WIND: Vec3 = Vec3::new(8.0, 4.0, 4.0);
const WINGS: Vec3 = Vec3::new(8.0, 4.0, 4.0);

/// Look at a flat box so that it fits to the left of the panel and below the tabs, in a picture
/// that is 16 to 9.
fn flat(size: Vec2) -> View {
    let height = (size.y * 1.22).max(size.x * 0.76);
    let camera = Camera::Flat {
        centre: 0.5 * size + Vec2::new(0.19, 0.03) * height,
        height,
    };
    View::new(camera, 0.02 * size.y..=4.0 * size.y)
}

/// Look at a place in a deep box, a bit to the left of the panel.
fn deep(target: Vec3, distance: f32, azimuth: f32, elevation: f32) -> View {
    let (sin, cos) = libm::sincosf(azimuth);
    let camera = Camera::Orbit {
        target: target + Vec3::new(cos, 0.0, -sin) * 0.1 * distance,
        distance,
        azimuth,
        elevation,
        fov: 0.7,
    };
    View::new(camera, 0.2 * distance..=4.0 * distance).above_floor()
}

/// Where the camera is when a scene starts. Smoke ends at the edges of its box. When light is followed,
/// no lines show those, so the camera is close enough not to see the upper ones.
pub fn view(scene: usize, quick: bool) -> View {
    if SCENES[scene].slug == "smoke-3d" && !quick {
        return deep(Vec3::new(0.8, 1.12, 0.8), 3.7, 0.5, 0.25);
    }
    (PRESETS[scene].view)()
}

fn drift2(
    plan: plume::Plan,
    gpu: &GpuContext,
    encoder: &mut wgpu::CommandEncoder,
    world: &World,
) -> Result<Box<dyn Stage>> {
    Ok(Box::new(Drift::<D2>::build(gpu, encoder, world, plan)?))
}

fn drift3(
    plan: plume::Plan,
    gpu: &GpuContext,
    encoder: &mut wgpu::CommandEncoder,
    world: &World,
) -> Result<Box<dyn Stage>> {
    Ok(Box::new(Drift::<D3>::build(gpu, encoder, world, plan)?))
}

pub static PRESETS: [Preset; 14] = [
    Preset {
        build: |gpu, encoder, world| Flat::build(gpu, encoder, world, wind::Plan::Tunnel(TUNNEL)),
        view: || flat(TUNNEL),
        start: Choices {
            reynolds: 20_000.0,
            obstacle: Obstacle::Car,
            dust: true,
            pointer: Pointer::Draw,
            ..PLAIN
        },
        controls: |now, ui| {
            section_label(ui, "IN THE WIND");
            let all = [
                ("Nothing", Obstacle::Nothing),
                ("Round", Obstacle::Round),
                ("Square", Obstacle::Square),
                ("Plate", Obstacle::Plate),
                ("Wing", Obstacle::Wing),
                ("Car", Obstacle::Car),
            ];
            choose(ui, &mut now.obstacle, &all);
            labeled_slider(ui, "Angle", &mut now.angle, -90.0..=90.0, false);
            labeled_slider(ui, "Reynolds", &mut now.reynolds, 20.0..=100_000.0, true);
            section_label(ui, "RIGHT BUTTON");
            let all = [
                ("Draw", Pointer::Draw),
                ("Erase", Pointer::Erase),
                ("Blow", Pointer::Blow),
            ];
            choose(ui, &mut now.pointer, &all);
            show_air(now, ui);
        },
        most_cells: 1536,
        deep: false,
        hint: TUNNEL_HINT,
    },
    Preset {
        build: |gpu, encoder, world| Flat::build(gpu, encoder, world, wind::Plan::Tunnel(STREET)),
        view: || flat(STREET),
        start: Choices {
            reynolds: 120.0,
            look: Look::Swirls,
            speed: 5.0,
            ..PLAIN
        },
        controls: |now, ui| {
            labeled_slider(ui, "Reynolds", &mut now.reynolds, 10.0..=1000.0, true);
            show_air(now, ui);
        },
        most_cells: 1536,
        deep: false,
        hint: FLAT_HINT,
    },
    Preset {
        build: |gpu, encoder, world| {
            Flat::build(gpu, encoder, world, wind::Plan::Tunnel(Vec2::new(5.0, 2.5)))
        },
        view: || flat(Vec2::new(5.0, 2.5)),
        start: Choices {
            reynolds: 10_000.0,
            obstacle: Obstacle::Wing,
            angle: 6.0,
            speed: 1.5,
            dust: true,
            look: Look::Pressure,
            ..PLAIN
        },
        controls: |now, ui| {
            labeled_slider(ui, "Angle", &mut now.angle, -10.0..=30.0, false);
            labeled_slider(ui, "Reynolds", &mut now.reynolds, 100.0..=100_000.0, true);
            show_air(now, ui);
        },
        most_cells: 1536,
        deep: false,
        hint: FLAT_HINT,
    },
    Preset {
        build: |gpu, encoder, world| Flat::build(gpu, encoder, world, wind::Plan::Lid),
        view: || flat(Vec2::ONE),
        start: Choices {
            cells: 192,
            speed: 4.0,
            streaks: true,
            obstacle: Obstacle::Nothing,
            ..PLAIN
        },
        controls: |now, ui| {
            section_label(ui, "REYNOLDS NUMBER");
            let all = [
                ("100", 100.0),
                ("400", 400.0),
                ("1000", 1000.0),
                ("5000", 5000.0),
                ("20000", 20_000.0),
            ];
            choose(ui, &mut now.reynolds, &all);
            show_air(now, ui);
        },
        most_cells: 512,
        deep: false,
        hint: FLAT_HINT,
    },
    Preset {
        build: |gpu, encoder, world| Deep::build(gpu, encoder, world, WIND),
        view: || deep(Vec3::new(3.4, 1.8, 2.0), 8.6, 0.42, 0.28),
        start: Choices {
            cells: 192,
            reynolds: 4000.0,
            speed: 1.5,
            ..PLAIN
        },
        controls: |now, ui| {
            section_label(ui, "IN THE WIND");
            let all = [
                ("Ball", Obstacle::Round),
                ("Cube", Obstacle::Square),
                ("Plate", Obstacle::Plate),
                ("Wing", Obstacle::Wing),
            ];
            choose(ui, &mut now.obstacle, &all);
            labeled_slider(ui, "Angle", &mut now.angle, -90.0..=90.0, false);
            labeled_slider(ui, "Reynolds", &mut now.reynolds, 50.0..=100_000.0, true);
        },
        most_cells: 384,
        deep: true,
        hint: BALL_HINT,
    },
    Preset {
        build: |gpu, encoder, world| Deep::build(gpu, encoder, world, WINGS),
        view: || deep(Vec3::new(3.6, 1.6, 2.0), 9.0, 0.95, 0.35),
        start: Choices {
            cells: 192,
            reynolds: 5000.0,
            speed: 1.5,
            obstacle: Obstacle::Wing,
            angle: 14.0,
            ..PLAIN
        },
        controls: |now, ui| {
            labeled_slider(ui, "Angle", &mut now.angle, -30.0..=30.0, false);
            labeled_slider(ui, "Reynolds", &mut now.reynolds, 50.0..=100_000.0, true);
        },
        most_cells: 384,
        deep: true,
        hint: BALL_HINT,
    },
    Preset {
        build: |gpu, encoder, world| drift2(plume::Plan::Waves, gpu, encoder, world),
        view: || flat(Vec2::new(2.0, 1.0)),
        start: Choices {
            speed: 0.9,
            look: Look::Smoke,
            ..PLAIN
        },
        controls: |now, ui| show_dye(now, ui, "Dye", false),
        most_cells: 1536,
        deep: false,
        hint: FLAT_HINT,
    },
    Preset {
        build: |gpu, encoder, world| drift2(plume::Plan::Convection, gpu, encoder, world),
        view: || flat(Vec2::new(3.0, 1.0)),
        start: Choices {
            cells: 576,
            speed: 1.5,
            look: Look::Heat,
            ..PLAIN
        },
        controls: |now, ui| {
            labeled_slider(ui, "Rayleigh", &mut now.rayleigh, 1000.0..=1e9, true);
            show_dye(now, ui, "", true);
        },
        most_cells: 1152,
        deep: false,
        hint: FLAT_HINT,
    },
    Preset {
        build: |gpu, encoder, world| drift2(plume::Plan::Plume, gpu, encoder, world),
        view: || flat(Vec2::new(2.0, 3.0)),
        start: Choices {
            cells: 384,
            speed: 1.0,
            look: Look::Smoke,
            ..PLAIN
        },
        controls: |now, ui| {
            smoke_controls(now, ui);
            show_dye(now, ui, "Smoke", true);
        },
        most_cells: 768,
        deep: false,
        hint: FLAT_BALL_HINT,
    },
    Preset {
        build: |gpu, encoder, world| drift2(plume::Plan::Fire, gpu, encoder, world),
        view: || flat(Vec2::new(2.0, 3.0)),
        start: Choices {
            cells: 384,
            speed: 0.7,
            look: Look::Smoke,
            ..PLAIN
        },
        controls: |now, ui| {
            labeled_slider(ui, "Fuel", &mut now.strength, 0.0..=2.0, false);
            show_dye(now, ui, "Fire", true);
        },
        most_cells: 768,
        deep: false,
        hint: FLAT_HINT,
    },
    Preset {
        build: |gpu, encoder, world| drift3(plume::Plan::Rings, gpu, encoder, world),
        view: || deep(Vec3::new(1.5, 0.7, 0.75), 3.9, 0.5, 0.25),
        start: Choices {
            cells: 192,
            speed: 0.4,
            look: Look::Smoke,
            ..PLAIN
        },
        controls: |now, ui| show_deep(now, ui, "Smoke", Look::Smoke),
        most_cells: 384,
        deep: true,
        hint: DEEP_HINT,
    },
    Preset {
        build: |gpu, encoder, world| drift3(plume::Plan::Plume, gpu, encoder, world),
        view: || deep(Vec3::new(0.8, 1.25, 0.8), 4.6, 0.5, 0.14),
        start: Choices {
            cells: 144,
            speed: 1.0,
            look: Look::Smoke,
            ..PLAIN
        },
        controls: |now, ui| {
            smoke_controls(now, ui);
            show_deep(now, ui, "Smoke", Look::Smoke);
        },
        most_cells: 288,
        deep: true,
        hint: BALL_HINT,
    },
    Preset {
        build: |gpu, encoder, world| drift3(plume::Plan::Fire, gpu, encoder, world),
        view: || deep(Vec3::new(0.8, 0.8, 0.8), 3.0, 0.5, 0.2),
        start: Choices {
            cells: 144,
            speed: 0.7,
            look: Look::Smoke,
            ..PLAIN
        },
        controls: |now, ui| {
            labeled_slider(ui, "Fuel", &mut now.strength, 0.0..=2.0, false);
            show_deep(now, ui, "Fire", Look::Smoke);
        },
        most_cells: 288,
        deep: true,
        hint: DEEP_HINT,
    },
    Preset {
        build: |gpu, encoder, world| drift3(plume::Plan::Convection, gpu, encoder, world),
        view: || deep(Vec3::new(1.0, 0.42, 1.0), 4.0, 0.6, 0.3),
        start: Choices {
            cells: 128,
            speed: 1.5,
            rayleigh: 1e6,
            look: Look::Heat,
            ..PLAIN
        },
        controls: |now, ui| {
            labeled_slider(ui, "Rayleigh", &mut now.rayleigh, 1000.0..=1e8, true);
            show_deep(now, ui, "Heat", Look::Heat);
        },
        most_cells: 256,
        deep: true,
        hint: DEEP_HINT,
    },
];

fn show_air(now: &mut Choices, ui: &mut egui::Ui) {
    section_label(ui, "SHOW");
    let all = [
        ("Speed", Look::Speed),
        ("Swirls", Look::Swirls),
        ("Pressure", Look::Pressure),
    ];
    choose(ui, &mut now.look, &all);
    streaks_and_dust(now, ui);
}

/// The same for a deep box, where speeds can't be seen.
fn show_deep(now: &mut Choices, ui: &mut egui::Ui, name: &str, look: Look) {
    section_label(ui, "SHOW");
    choose(ui, &mut now.look, &[(name, look), ("Swirls", Look::Swirls)]);
}

fn smoke_controls(now: &mut Choices, ui: &mut egui::Ui) {
    labeled_slider(ui, "Heat", &mut now.strength, 0.0..=3.0, false);
    let all = [("Ball", Obstacle::Round), ("No ball", Obstacle::Nothing)];
    choose(ui, &mut now.obstacle, &all);
}

/// `dye` is what the scene calls its smoke, or empty if it has none.
fn show_dye(now: &mut Choices, ui: &mut egui::Ui, dye: &str, heat: bool) {
    section_label(ui, "SHOW");
    let all = [
        (dye, Look::Smoke),
        ("Heat", Look::Heat),
        ("Speed", Look::Speed),
        ("Swirls", Look::Swirls),
    ];
    let there: Vec<_> = all
        .into_iter()
        .filter(|(name, look)| !name.is_empty() && (heat || *look != Look::Heat))
        .collect();
    choose(ui, &mut now.look, &there);
    if matches!(now.look, Look::Speed | Look::Swirls | Look::Heat) {
        crate::studio::widgets::checkbox(ui, &mut now.streaks, "Streaks");
    }
}

/// How far a place is from a straight line between two others.
pub fn distance_to_line(at: Vec2, a: Vec2, b: Vec2) -> f32 {
    let (along, off) = (b - a, at - a);
    let part = (off.dot(along) / along.length_squared().max(1e-12)).clamp(0.0, 1.0);
    (off - along * part).length()
}
