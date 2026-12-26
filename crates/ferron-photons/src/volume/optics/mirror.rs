//! Tables of what rough surfaces reflect whose film has another thickness at each place.
//!
//! The marks around a place ask a rough surface for its reflection hundreds of times, and adding up what
//! twenty layers reflect takes too long for that. So a small shader does it once a pass, for all angles
//! and all thicknesses that the map of the film has.

use ferron_gpu::{GpuContext, RANDOM};

use super::super::tracer::Grids;
use super::{Film, FilmMap, MIRROR_STEPS, Needs, Row};

/// Steps of the thickness: how much light in the film may fall behind from one to the next, in radians,
/// and the most.
const TURN: f32 = 0.25;
const MOST_STEPS: u32 = 512;

/// The table for one thing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(in super::super) struct Mirror {
    /// Which thing.
    pub(in super::super) thing: usize,
    /// Lowest and highest factor of its map.
    range: [f32; 2],
    /// Steps between them.
    steps: u32,
}

impl Mirror {
    pub(in super::super) fn new(thing: usize, film: &Film, map: &FilmMap) -> Self {
        let mut range = [f32::INFINITY, f32::NEG_INFINITY];
        for factor in &map.factors {
            range = [range[0].min(*factor), range[1].max(*factor)];
        }
        if range[0] > range[1] {
            range = [0.0; 2];
        }
        // How far blue light falls behind on its way down and up.
        let depth: f64 = (film.used())
            .map(|layer| f64::from(layer.thickness) * layer.index.at(400.0).re)
            .sum();
        let turns = depth as f32 * film.times.max(1) as f32 * 4.0 * std::f32::consts::PI / 400.0;
        // A power of two, so that a map that changes a little keeps its place in the tables.
        let steps = ((range[1] - range[0]) * turns / TURN).ceil() as u32;
        Self {
            thing,
            range,
            steps: (steps + 1).clamp(4, MOST_STEPS).next_power_of_two(),
        }
    }

    /// Rows of four numbers that it takes.
    pub(in super::super) fn rows(&self) -> usize {
        4 * (self.steps * MIRROR_STEPS) as usize
    }

    /// The row after those of the film: the lowest factor, steps for each unit of it, and their number.
    pub(super) fn row(&self) -> Row {
        let wide = (self.range[1] - self.range[0]).max(1e-6);
        let steps = self.steps as f32;
        [self.range[0], (steps - 1.0) / wide, steps, 0.0]
    }
}

/// The shader that fills them.
pub(in super::super) struct MirrorFill(wgpu::ComputePipeline);

impl MirrorFill {
    /// `rows` is the first row of the optics.
    pub(in super::super) fn new(gpu: &GpuContext, rows: usize) -> Self {
        let needs = Needs {
            polar: true,
            films: true,
            ..Needs::default()
        };
        // The tables are only read everywhere else.
        let scene = include_str!("../../shaders/volume_scene.wgsl").replacen(
            "var<storage, read> tables",
            "var<storage, read_write> tables",
            1,
        );
        let source = [
            Grids::None.first_line(),
            &needs.first_lines(rows),
            &scene,
            RANDOM,
            include_str!("../../shaders/volume_matter.wgsl"),
            Grids::None.stain(),
            &needs.shader(),
            include_str!("../../shaders/volume_films_fill.wgsl"),
        ];
        Self(gpu.compute_pipeline(&source.concat(), "fill_mirrors"))
    }

    /// Fill the tables of all of them, after the scene and the rows of its optics were written.
    pub(in super::super) fn encode(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        mirrors: &[Mirror],
        [scene, tables]: [&wgpu::Buffer; 2],
    ) {
        let things = mirrors.iter().map(|mirror| mirror.thing + 1).max();
        let steps = mirrors.iter().map(|mirror| mirror.steps).max();
        let (Some(things), Some(steps)) = (things, steps) else {
            return;
        };
        let group = gpu.bind_group(&self.0, &[(1, scene), (2, tables)]);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("volume-mirrors"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.0);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(MIRROR_STEPS.div_ceil(8), steps.div_ceil(8), things as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Index, Layer};
    use super::*;

    #[test]
    fn steps_follow_the_film_and_its_map() {
        let map = |factors: &[f32]| FilmMap {
            size: [factors.len() as u32, 1],
            factors: factors.to_vec(),
        };
        let layer = |index, thickness| Layer {
            index: Index::Even(index, 0.0),
            thickness,
        };
        let thin = Film::one(Index::Even(1.5, 0.0), 100.0);
        let thick = Film::pairs(layer(1.6, 100.0), layer(1.7, 100.0), 10);
        // (film, factors, steps): 100 nm of 1.5 are 4.7 radians there and back.
        for (film, factors, steps) in [
            (thin, &[1.0, 1.0][..], 4),
            (thin, &[0.0, 1.0], 32),
            (thick, &[1.0, 1.2], 128),
            (thick, &[0.0, 3.0], MOST_STEPS),
            (thick, &[], 4),
        ] {
            let mirror = Mirror::new(0, &film, &map(factors));
            println!("{film:?} times {factors:?}: {} steps", mirror.steps);
            assert_eq!(mirror.steps, steps);
        }
    }
}
