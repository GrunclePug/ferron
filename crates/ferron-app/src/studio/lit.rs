//! What light falls on around matter that is made of particles: its surface, solid things, and a
//! floor in the Sun.

use anyhow::Result;
use ferron_core::D3;
use ferron_core::glam::{Quat, UVec3, Vec3};
use ferron_gpu::GpuContext;
use ferron_grid::surface::{self, Particles, Room, Surface, SurfaceError, SurfaceSettings};
use ferron_photons::volume::presets::{facing, matte};
use ferron_photons::volume::scene::{Colours, Eye, Matter, Scene, Sky, Sun, Thing};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::tracer::{Joints, Look, Method, TraceSettings};
use ferron_photons::volume::{Grids, Level, LevelBuffers, MOST_NODES};
use ferron_view::camera::Camera;
use ferron_view::solids::Solid;

use super::follow::{Follower, Shown};
use super::simulation::{Canvas, Target};

/// Distance between the nodes of a grid, in particle spacings.
const STEP: f32 = 0.5;

/// Most nodes of a grid, about. More of them take longer than the detail is worth.
const MOST: f32 = 8e6;

/// Nodes beyond the walls on each side.
const BEYOND: u32 = 3;

/// Half of the side of the floor, in sizes of the tank. From there its edge looks like the horizon.
const FAR: f32 = 1000.0;

/// Where the Sun is, seen from where the camera starts.
const BEHIND: Vec3 = Vec3::new(-0.4, 0.75, -0.55);
const BEFORE: Vec3 = Vec3::new(0.6, 0.75, 0.35);

/// How far the floor reaches into the matter on it, in steps of the grid. The matter ends half a
/// step below it, so there is no air between them.
const SUNK: f32 = 0.25;

/// A scene for light, and how to look at it.
pub struct Lit {
    pub scene: Scene,
    pub settings: TraceSettings,
    pub look: Look,
}

/// A grid around all places where matter can be.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grid {
    lower: Vec3,
    step: f32,
    nodes: UVec3,
}

impl Grid {
    /// For particles that are `spacing` apart, between two corners.
    pub fn around([lower, upper]: [Vec3; 2], spacing: f32) -> Self {
        let size = upper - lower;
        let most = (MOST_NODES - 2 - 2 * BEYOND) as f32;
        let step = (STEP * spacing)
            .max(size.max_element() / most)
            .max(libm::cbrtf(size.element_product() / MOST));
        Self {
            lower: lower - BEYOND as f32 * step,
            step,
            nodes: (size / step).ceil().as_uvec3() + 2 * BEYOND + 1,
        }
    }

    /// Something with its surface on this grid.
    pub fn thing(&self, matter: Matter) -> Thing {
        let half = 0.5 * self.step * (self.nodes - 1).as_vec3();
        let level = Level {
            half,
            nodes: self.nodes.to_array(),
        };
        Thing::new(Shape::Level(level), matter, self.lower + half)
    }
}

/// What the matter in a picture is, and what it lies against.
pub struct Matters<'a> {
    pub grid: Grid,
    pub spacing: f32,
    /// Corners of the room between the walls.
    pub walls: [Vec3; 2],
    pub solids: &'a [surface::Solid],
    pub particles: Particles<'a>,
    /// How much smoother its surface is than that of a liquid.
    pub calm: f32,
    /// Seconds from the particles to the picture.
    pub ahead: f32,
    /// Which bits of a label say what kind of particle it is.
    pub kind_bits: u32,
    /// Which kinds are in each of the surfaces, as bits.
    pub kinds: &'a [u32],
    /// Linear sRGB colour of each kind, for matter that is painted or stained.
    pub colours: Option<&'a [[f32; 3]]>,
    /// Whether light goes through matter with these colours.
    pub stained: bool,
}

/// The surfaces of matter, for the things from [`Grid::thing`].
struct Skins {
    grid: Grid,
    particles: u32,
    painted: bool,
    surfaces: Vec<Surface<D3>>,
    passed: f32,
}

impl Skins {
    /// Room for surfaces like these.
    fn new(gpu: &GpuContext, matters: &Matters<'_>) -> Result<Self, SurfaceError> {
        let mut skins = Self {
            grid: matters.grid,
            particles: matters.particles.count,
            painted: matters.colours.is_some(),
            surfaces: vec![],
            passed: 0.0,
        };
        let room = Room {
            colours: skins.painted,
            velocities: true,
            ..Room::new(skins.grid.nodes.to_array(), skins.particles)
        };
        for _ in matters.kinds {
            skins.surfaces.push(Surface::new(gpu, room)?);
        }
        Ok(skins)
    }

    /// Whether there is room for these.
    fn fit(&self, matters: &Matters<'_>) -> bool {
        self.grid == matters.grid
            && self.particles == matters.particles.count
            && self.painted == matters.colours.is_some()
            && self.surfaces.len() == matters.kinds.len()
    }

    /// Find where the surfaces are now.
    fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        matters: &Matters<'_>,
        passed: f32,
    ) -> Result<(), SurfaceError> {
        let Grid { lower, step, nodes } = matters.grid;
        let [low, high] = matters.walls;
        let mut settings = SurfaceSettings::<D3> {
            kind_bits: matters.kind_bits,
            ahead: matters.ahead,
            calm: matters.calm,
            walls: std::array::from_fn(|axis| [Some(low[axis]), Some(high[axis])]),
            solids: matters.solids.to_vec(),
            colours: matters.colours.map(<[_]>::to_vec),
            velocities: true,
            inside: matters.stained,
            ..SurfaceSettings::new(lower, step, nodes.to_array(), matters.spacing)
        };
        for (surface, kinds) in self.surfaces.iter_mut().zip(matters.kinds) {
            settings.kinds = *kinds;
            surface.encode(gpu, encoder, &settings, &matters.particles)?;
        }
        self.passed = passed;
        Ok(())
    }

    /// The numbers for [`ferron_photons::volume::tracer::Tracer::set_levels`].
    fn levels(&self) -> Vec<LevelBuffers<'_>> {
        let levels = self.surfaces.iter().map(|surface| LevelBuffers {
            distances: surface.distances(),
            colours: surface.colours(),
            velocities: surface.velocities().map(|buffer| (buffer, self.passed)),
        });
        levels.collect()
    }
}

/// Follows light through scenes with matter, for a tab.
pub struct Light {
    pub follower: Follower,
    /// Created by the first draw that needs them.
    skins: Option<Skins>,
    /// The time in the last picture. None if the next one shows something else.
    seen: Option<f64>,
}

impl Light {
    /// `raw` to show light as it comes, without ray reconstruction.
    pub fn new(raw: bool) -> Self {
        Self {
            follower: Follower::with_grids(raw, Grids::Surfaces),
            skins: None,
            seen: None,
        }
    }

    /// The next picture shows something else than the one before.
    pub fn cut(&mut self) {
        self.seen = None;
    }

    /// Follow light through matter as it is at a time, and draw that.
    pub fn draw(
        &mut self,
        target: &mut Target<'_>,
        canvas: &Canvas,
        camera: &Camera,
        lit: &Lit,
        matters: &Matters<'_>,
        time: f64,
    ) -> Result<()> {
        let Camera::Orbit { fov, .. } = *camera else {
            return Ok(());
        };
        // All scenes would take longer with what only one needs.
        let grids = if matters.stained {
            Grids::Stains
        } else {
            Grids::Surfaces
        };
        if self.follower.grids != grids {
            self.follower = Follower::with_grids(self.follower.raw, grids);
        }
        if self.seen.is_none() {
            self.follower.cut();
        }
        let moved = self.seen != Some(time);
        let passed = self.seen.map_or(0.0, |seen| (time - seen) as f32);
        self.seen = Some(time);
        if self.skins.as_ref().is_none_or(|skins| !skins.fit(matters)) {
            self.skins = Some(Skins::new(target.gpu, matters)?);
        }
        let Some(skins) = &mut self.skins else {
            return Ok(());
        };
        if moved {
            skins.encode(target.gpu, target.encoder, matters, passed)?;
        }
        let shown = Shown {
            scene: &lit.scene,
            hand_over: &|gpu, tracer| Ok(tracer.set_levels(gpu, &skins.levels())?),
            eye: Eye::from_view(camera.view(), fov),
            settings: lit.settings,
            look: lit.look,
            moved,
        };
        self.follower
            .draw(target, [canvas.width, canvas.height], &shown)
    }
}

/// A solid thing.
pub fn solid(solid: &Solid) -> Thing {
    let half = Vec3::from_array(solid.half);
    let shape = if half == Vec3::ZERO {
        Shape::Ball(solid.radius)
    } else {
        Shape::block(half + solid.radius)
    };
    Thing::new(shape, matte(solid.colour), Vec3::from_array(solid.position))
        .turned(Quat::from_array(solid.rotation))
}

/// Things on a floor in the Sun, around a tank of this size with its middle here. The Sun is behind
/// something `clear`, which then shines, and in front of anything else.
pub fn day(things: Vec<Thing>, grid: &Grid, middle: Vec3, size: f32, clear: bool) -> Lit {
    let light = [0.4, 0.35, 0.3];
    let tiles = Matter::Matte {
        colour: light,
        squares: Some((size / 10.0, light.map(|part| 0.72 * part))),
    };
    let floor = Thing::new(
        Shape::Sheet([FAR * size; 2]),
        tiles,
        Vec3::new(middle.x, -SUNK * grid.step, middle.z),
    )
    .turned(facing(Vec3::Y));
    let mut things = things;
    things.push(floor);
    Lit {
        scene: Scene {
            things,
            sun: Some(Sun {
                toward: if clear { BEHIND } else { BEFORE },
                colours: Colours::Glow(5772.0),
                strength: 7.0,
                radius: 0.2666,
            }),
            sky: Sky::Day {
                low: [0.2, 0.25, 0.32],
                high: [0.06, 0.1, 0.2],
            },
            ..Scene::default()
        },
        settings: TraceSettings {
            radius: 0.008 * size,
            bounces: 12,
            // Joining paths in other ways as well takes up to twice as long, and shows no more.
            method: Method::Joined(Joints {
                aim_eye: false,
                connect: false,
                merge: true,
            }),
            ..TraceSettings::default()
        },
        look: Look {
            exposure: 1.5,
            white: Some(5772.0),
            chosen: None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grid has room past the walls, and never too many nodes.
    #[test]
    fn grids_reach_past_the_walls() {
        for (size, spacing) in [
            (Vec3::new(1.0, 0.5, 0.4), 0.02),
            (Vec3::new(3.0, 1.2, 3.0), 0.05),
            // Far finer than there is room for, and long in one direction.
            (Vec3::new(2.0, 2.0, 2.0), 0.001),
            (Vec3::new(20.0, 0.1, 0.1), 0.01),
        ] {
            let lower = Vec3::new(-0.3, 0.0, 0.7);
            let grid = Grid::around([lower, lower + size], spacing);
            let thing = grid.thing(Matter::Painted);
            let Shape::Level(level) = thing.shape else {
                panic!("a surface on a grid");
            };
            let nodes = level.nodes.map(|nodes| nodes as f32);
            println!("{size}: {:?} nodes, {} apart", level.nodes, grid.step);
            assert!(level.nodes.iter().all(|nodes| *nodes <= MOST_NODES));
            assert!(nodes.iter().product::<f32>() < 1.3 * MOST, "{size}");
            assert!(grid.step >= STEP * spacing);
            let past = 0.99 * BEYOND as f32 * grid.step;
            let (low, high) = (thing.place - level.half, thing.place + level.half);
            assert!((lower - low).min_element() > past, "{size}");
            assert!((high - (lower + size)).min_element() > past, "{size}");
        }
    }
}
