//! A camera that the mouse moves, for flat worlds and for space.

use std::f32::consts::TAU;
use std::ops::RangeInclusive;

use egui::Pos2;
use ferron_core::glam::{DVec2, Vec2, Vec3, Vec4Swizzles as _};
use ferron_view::camera::Camera;
use winit::event::MouseButton;

use super::simulation::{Canvas, Input};

/// A camera, and the button that moves it.
#[derive(Debug, Clone)]
pub struct View {
    start: Camera,
    pub camera: Camera,
    /// The button that holds the canvas.
    drag: Option<MouseButton>,
    /// The heights a flat camera can show, or how far away one in space can be.
    zoom: RangeInclusive<f32>,
    /// The lowest one in space can be, as an angle above the horizon.
    lowest: f32,
}

/// Where on the canvas a hand grabs something, and how fast it moves there per second.
#[derive(Debug, Clone, Copy)]
pub struct Grab {
    pub at: DVec2,
    pub velocity: DVec2,
}

/// The same in the scene: a line through it, or a point in 2D, where `along` is zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hand {
    pub at: Vec3,
    pub along: Vec3,
    pub velocity: Vec3,
}

impl Grab {
    /// A hand that doesn't move.
    pub fn still(at: DVec2) -> Self {
        Self {
            at,
            velocity: DVec2::ZERO,
        }
    }
}

impl View {
    pub fn new(camera: Camera, zoom: RangeInclusive<f32>) -> Self {
        Self {
            start: camera,
            camera,
            drag: None,
            zoom,
            lowest: -1.5,
        }
    }

    /// Never look up from below a floor.
    pub fn above_floor(mut self) -> Self {
        self.lowest = 0.02;
        self
    }

    /// Fit a scene that is `by` times as large as before, around the origin.
    pub fn scale(&mut self, by: f32) {
        for camera in [&mut self.start, &mut self.camera] {
            match camera {
                Camera::Flat { centre, height } => {
                    *centre *= by;
                    *height *= by;
                }
                Camera::Orbit {
                    target, distance, ..
                } => {
                    *target *= by;
                    *distance *= by;
                }
            }
        }
        self.zoom = *self.zoom.start()..=self.zoom.end() * by;
    }

    /// Look from where it started.
    pub fn reset(&mut self) {
        self.camera = self.start;
    }

    /// Let go of the canvas.
    pub fn release(&mut self) {
        self.drag = None;
    }

    /// Drag to move, scroll to zoom.
    pub fn input(&mut self, input: Input, canvas: &Canvas) {
        let height = canvas.height as f32;
        match input {
            Input::Button { pressed: false, .. } => self.drag = None,
            Input::Button { button, .. } => self.drag = Some(button),
            Input::Cursor(x, y) => {
                let (Some(_), Some((px, py))) = (self.drag, canvas.cursor) else {
                    return;
                };
                let moved = Vec2::new((x - px) as f32, (y - py) as f32);
                match &mut self.camera {
                    Camera::Flat {
                        centre,
                        height: shown,
                    } => {
                        let scale = *shown / height;
                        *centre += Vec2::new(-moved.x, moved.y) * scale;
                    }
                    Camera::Orbit {
                        azimuth, elevation, ..
                    } => {
                        *azimuth = (*azimuth - moved.x * 0.006).rem_euclid(TAU);
                        *elevation = (*elevation + moved.y * 0.006).clamp(self.lowest, 1.5);
                    }
                }
            }
            Input::Scroll(lines) => {
                let factor = libm::expf(-lines * 0.1);
                let [closest, furthest] = [*self.zoom.start(), *self.zoom.end()];
                match &mut self.camera {
                    Camera::Flat {
                        centre,
                        height: shown,
                    } => {
                        let zoomed = (*shown * factor).clamp(closest, furthest);
                        // Keep what is under the pointer there.
                        if let Some((x, y)) = canvas.cursor {
                            let from_middle = Vec2::new(
                                x as f32 - canvas.width as f32 / 2.0,
                                height / 2.0 - y as f32,
                            );
                            *centre += from_middle * (*shown - zoomed) / height;
                        }
                        *shown = zoomed;
                    }
                    Camera::Orbit { distance, .. } => {
                        *distance = (*distance * factor).clamp(closest, furthest);
                    }
                }
            }
            _ => {}
        }
    }

    /// What is under a place on the canvas.
    pub fn under(&self, canvas: &Canvas, grab: Grab) -> Hand {
        // In half heights of the canvas from its middle, with y up.
        let unit = f64::from(canvas.height) / 2.0;
        let middle = DVec2::new(f64::from(canvas.width), f64::from(canvas.height)) / 2.0;
        let flip = DVec2::new(1.0, -1.0);
        let at = ((grab.at - middle) * flip / unit).as_vec2();
        let velocity = (grab.velocity * flip / unit).as_vec2();
        match self.camera {
            Camera::Flat { centre, height } => Hand {
                at: (centre + at * height / 2.0).extend(0.0),
                along: Vec3::ZERO,
                velocity: (velocity * height / 2.0).extend(0.0),
            },
            Camera::Orbit { fov, distance, .. } => {
                let back = self.camera.view().inverse();
                let half = libm::tanf(fov / 2.0);
                let ahead = (at * half).extend(-1.0).normalize();
                Hand {
                    at: back.transform_point3(Vec3::ZERO),
                    along: back.transform_vector3(ahead).normalize(),
                    // Right for things as far away as the target of the camera.
                    velocity: back.transform_vector3((velocity * half * distance).extend(0.0)),
                }
            }
        }
    }

    /// The place under a point on the canvas that is as deep in the picture as `near`.
    pub fn beside(&self, canvas: &Canvas, at: DVec2, near: Vec3) -> Vec3 {
        let Hand { at, along, .. } = self.under(canvas, Grab::still(at));
        let ahead = -self.camera.view().row(2).truncate();
        let slope = along.dot(ahead);
        if slope > 0.0 {
            at + along * (near - at).dot(ahead) / slope
        } else {
            at
        }
    }

    /// The place on the canvas of a point in the world, unless it is behind the camera.
    pub fn on_canvas(&self, canvas: &Canvas, point: Vec3) -> Option<Pos2> {
        let to_picture = self.camera.projection(canvas.aspect() as f32) * self.camera.view();
        let clip = to_picture * point.extend(1.0);
        (clip.w > 1e-3).then(|| {
            let at = clip.xy() / clip.w;
            Pos2::new(
                (at.x * 0.5 + 0.5) * canvas.width as f32,
                (0.5 - at.y * 0.5) * canvas.height as f32,
            )
        })
    }
}
