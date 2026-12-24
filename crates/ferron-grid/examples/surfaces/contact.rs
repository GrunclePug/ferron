//! Whether matter touches the walls and solids that it lies against, and has no air in it.

use ferron_core::glam::{IVec3, Vec3};
use ferron_gpu::{GpuContext, read_buffer};
use ferron_grid::D3;
use ferron_grid::surface::{Particles, Room, Solid, Surface, SurfaceSettings};

use crate::measure::Field;
use crate::methods::Nodes;
use crate::scenes::{Filled, SPACING};

/// What there is to say about matter in a tank.
pub struct Contact {
    /// Places on walls and solids that should be wet, and how many of them aren't.
    pub wet: usize,
    pub gaps: usize,
    /// Nodes in the air that can't be reached from above.
    pub hidden: usize,
    /// How much higher the surface is along the walls than in the open, in spacings.
    pub climbs: f32,
    /// How rough it is in the open and along the walls, in spacings.
    pub rough: [f32; 2],
}

fn surface(gpu: &GpuContext, filled: &Filled, step: f32) -> Field {
    let step = step * SPACING;
    let lower = Vec3::splat(-3.2 * step);
    let nodes = Nodes {
        lower,
        step,
        counts: ((filled.size - 2.0 * lower) / step)
            .ceil()
            .to_array()
            .map(|n| n as u32 + 1),
    };
    let settings = SurfaceSettings::<D3> {
        walls: filled.size.to_array().map(|size| [Some(0.0), Some(size)]),
        solids: filled
            .ball
            .iter()
            .map(|(middle, radius)| Solid::ball(middle.to_array(), *radius))
            .collect(),
        ..SurfaceSettings::new(lower, step, nodes.counts, SPACING)
    };
    let count = filled.places.len() as u32;
    let surface =
        Surface::new(gpu, Room::new(nodes.counts, count)).expect("the device can hold it");
    let [positions, velocities] = [3, 3].map(|n| gpu.storage_buffer("vectors", n * count));
    gpu.queue
        .write_buffer(&positions, 0, bytemuck::cast_slice(&filled.places));
    let particles = Particles {
        positions: &positions,
        velocities: &velocities,
        labels: &gpu.storage_buffer("labels", count),
        colours: None,
        count,
    };
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    surface
        .encode(gpu, &mut encoder, &settings, &particles)
        .expect("the settings are right");
    gpu.queue.submit(Some(encoder.finish()));
    let values = read_buffer(gpu, surface.distances(), nodes.len() as usize);
    Field {
        nodes,
        values: values.expect("read the surface"),
    }
}

impl Filled {
    fn in_ball(&self, place: Vec3) -> bool {
        self.ball
            .is_some_and(|(middle, radius)| place.distance(middle) < radius)
    }
}

/// How high the surface is above a place on the floor, on average and around that.
fn heights(field: &Field, filled: &Filled, places: &[[f32; 2]]) -> [f32; 2] {
    let heights: Vec<f32> = places
        .iter()
        .filter_map(|[x, z]| {
            let value = |i: i32| field.value(Vec3::new(*x, i as f32 * 0.1 * SPACING, *z));
            let last = (filled.size.y / (0.1 * SPACING)) as i32;
            let below = (0..last).rev().find(|i| value(*i) < 0.0)?;
            let (inside, outside) = (value(below), value(below + 1));
            Some(0.1 * (below as f32 + inside / (inside - outside)))
        })
        .collect();
    let count = heights.len() as f32;
    let mean = heights.iter().sum::<f32>() / count;
    let squares: f32 = heights.iter().map(|h| (h - mean) * (h - mean)).sum();
    [mean, libm::sqrtf(squares / count)]
}

/// Nodes in the air with matter all around.
fn hidden(field: &Field, filled: &Filled) -> usize {
    let [x, y, z] = field.nodes.counts.map(|n| n as i32);
    let index = |at: IVec3| (at.x + x * (at.y + y * at.z)) as usize;
    let mut air: Vec<bool> = (0..x * y * z)
        .map(|i| {
            let at = IVec3::new(i % x, i / x % y, i / (x * y));
            let place = field.nodes.lower + at.as_vec3() * field.nodes.step;
            let inside = place.cmpge(Vec3::ZERO).all() && place.cmple(filled.size).all();
            inside && !filled.in_ball(place) && field.values[index(at)] >= 0.0
        })
        .collect();
    let top = ((filled.size.y - field.nodes.lower.y) / field.nodes.step) as i32;
    let mut open: Vec<IVec3> = (0..x * z).map(|i| IVec3::new(i % x, top, i / x)).collect();
    while let Some(at) = open.pop() {
        let outside = at.cmplt(IVec3::ZERO).any() || at.cmpge(IVec3::new(x, y, z)).any();
        if outside || !air[index(at)] {
            continue;
        }
        air[index(at)] = false;
        open.extend(IVec3::AXES.iter().flat_map(|to| [at + to, at - to]));
    }
    air.iter().filter(|air| **air).count()
}

/// Looks at matter in a tank, with nodes this many spacings apart.
pub fn contact(gpu: &GpuContext, filled: &Filled, step: f32) -> Contact {
    let field = surface(gpu, filled, step);
    let part = |i: usize, of: usize| (i as f32 + 0.5) / of as f32;
    let mut on_solids = vec![];
    // Everything from 1.5 spacings below the surface on should be wet.
    let deep = filled.height - 1.5 * SPACING;
    for i in 0..60 * 40 {
        let (along, up) = (part(i % 60, 60), part(i / 60, 40) * deep);
        let size = filled.size;
        on_solids.push(Vec3::new(0.0, up, along * size.z));
        on_solids.push(Vec3::new(size.x, up, along * size.z));
        on_solids.push(Vec3::new(along * size.x, up, 0.0));
        on_solids.push(Vec3::new(along * size.x, up, size.z));
        on_solids.push(Vec3::new(along * size.x, 0.0, part(i / 60, 40) * size.z));
        if let Some((middle, radius)) = filled.ball {
            let y = 1.0 - 2.0 * part(i, 2400);
            let across = libm::sqrtf(1.0 - y * y);
            let (sin, cos) = libm::sincosf(i as f32 * 2.399_963);
            on_solids.push(middle + radius * Vec3::new(across * cos, y, across * sin));
        }
    }
    on_solids.retain(|place| place.y < deep);
    let gaps = on_solids.iter().filter(|place| field.value(**place) >= 0.0);

    let far = 3.0 * SPACING;
    let [wide, long] = [filled.size.x, filled.size.z];
    let open: Vec<[f32; 2]> = (0..1600)
        .map(|i| [part(i % 40, 40), part(i / 40, 40)])
        .map(|[x, z]| [far + x * (wide - 2.0 * far), far + z * (long - 2.0 * far)])
        .filter(|[x, z]| {
            filled.ball.is_none_or(|(middle, radius)| {
                (Vec3::new(*x, middle.y, *z)).distance(middle) > radius + far
            })
        })
        .collect();
    let along: Vec<[f32; 2]> = (0..400)
        .map(|i| far + part(i, 400) * (wide.min(long) - 2.0 * far))
        .flat_map(|at| [[0.0, at], [wide, at], [at, 0.0], [at, long]])
        .collect();
    let [open, walls] = [open, along].map(|places| heights(&field, filled, &places));
    Contact {
        wet: on_solids.len(),
        gaps: gaps.count(),
        hidden: hidden(&field, filled),
        climbs: walls[0] - open[0],
        rough: [open[1], walls[1]],
    }
}
