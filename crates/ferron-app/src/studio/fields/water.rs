//! Water in canals, seen from the side, and in seas.

use anyhow::Result;
use ferron_core::glam::{Vec2, Vec3};
use ferron_fields::{Deep, Shallow};
use ferron_gpu::{GpuContext, Later};
use ferron_view::camera::{Camera, Picture};
use ferron_view::ramps::{self, Ramp};
use ferron_view::water::{
    CanalBuffers, CanalRenderer, CanalStyle, Facet, WaterBuffers, WaterRenderer, WaterStyle,
};

use super::{Choices, Fact, KNOWN, Mark, Plot, Stage, Tool, Touch};
use crate::studio::simulation::{Canvas, Target};
use crate::studio::view::Hand;

/// Grids with more cells than this are only copied back every few frames.
const SMALL: usize = 1 << 14;
const RARELY: u64 = 4;

/// Water that is either less or more deep than its waves are long.
pub enum Water {
    Shallow(Shallow),
    Deep(Deep),
}

impl Water {
    pub fn size(&self) -> [u32; 2] {
        match self {
            Self::Shallow(water) => water.floor().size(),
            Self::Deep(water) => water.settings().size,
        }
    }

    pub fn spacing(&self) -> f32 {
        match self {
            Self::Shallow(water) => water.floor().spacing(),
            Self::Deep(water) => water.settings().spacing,
        }
    }

    /// How long and how wide it is.
    pub fn upper(&self) -> Vec2 {
        Vec2::from_array(self.size().map(|cells| cells as f32)) * self.spacing()
    }

    pub fn steps(&self) -> u64 {
        match self {
            Self::Shallow(water) => water.steps(),
            Self::Deep(water) => water.steps(),
        }
    }

    pub fn time(&self) -> f64 {
        match self {
            Self::Shallow(water) => water.time(),
            Self::Deep(water) => water.time(),
        }
    }

    fn step_time(&self) -> f64 {
        f64::from(match self {
            Self::Shallow(water) => water.settings().time_step,
            Self::Deep(water) => water.settings().time_step,
        })
    }

    /// How high the surface is, and in shallow water then how much flows along x.
    fn levels(&self) -> &wgpu::Buffer {
        match self {
            Self::Shallow(water) => water.values(),
            Self::Deep(water) => water.levels(),
        }
    }

    fn encode(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        match self {
            Self::Shallow(water) => water.encode(gpu, encoder, steps),
            Self::Deep(water) => water.encode(gpu, encoder, steps),
        }
    }
}

/// How water looks.
#[derive(Debug, Clone, Copy)]
pub enum Look {
    /// From the side.
    Canal {
        /// Linear sRGB.
        colour: [f32; 3],
        /// How many times as tall as it is everything is drawn.
        tall: f32,
        /// How fast it flows where its colour gets strong, if that is shown.
        fast: f32,
    },
    Sea(WaterStyle),
}

impl Look {
    /// How many times as tall as they are things are drawn.
    pub fn tall(&self) -> f32 {
        match self {
            Self::Canal { tall, .. } | Self::Sea(WaterStyle { tall, .. }) => *tall,
        }
    }

    /// The same, but as the user wants it.
    fn stretched(self, now: &Choices) -> Self {
        match self {
            Self::Canal { colour, tall, fast } => Self::Canal {
                colour,
                tall: tall * now.bright,
                fast: if now.mean { fast } else { 0.0 },
            },
            Self::Sea(style) => Self::Sea(WaterStyle {
                tall: style.tall * now.bright,
                ..style
            }),
        }
    }
}

/// The water at one time.
#[derive(Debug, Default)]
pub struct Shot {
    pub time: f64,
    /// How high its surface is in each cell, or the ground where it is dry.
    pub levels: Vec<f32>,
    /// How much flows along x, in canals with shallow water.
    pub flows: Vec<f32>,
}

/// What is special about a scene.
pub trait Plan {
    /// Follow the choices that don't need a new start.
    fn tune(&mut self, _water: &mut Water, _now: &Choices) -> Result<()> {
        Ok(())
    }

    /// Do what has to happen before the next step, and say after how many steps to ask again.
    /// It may also be asked earlier.
    fn act(&mut self, _water: &mut Water) -> Result<u32> {
        Ok(u32::MAX)
    }

    /// Measure what came back from the GPU.
    fn see(&mut self, water: &Water, shot: &Shot);

    fn facts(&self, now: &Choices) -> Vec<Fact>;

    /// `tall` is how many times as tall as they are things are drawn.
    fn marks(&self, _water: &Water, _tall: f32) -> Vec<Mark> {
        vec![]
    }

    fn plot(&self) -> Option<Plot> {
        None
    }

    /// What floats on the water.
    fn facets(&self, _water: &Water, _tall: f32) -> Vec<Facet> {
        vec![]
    }
}

/// How a scene starts.
pub struct Start {
    pub water: Water,
    pub plan: Box<dyn Plan>,
    pub look: Look,
    /// How far the pointer reaches.
    pub brush: f32,
    /// How high a wave is that it makes.
    pub push: f32,
    /// How high the ground gets where it draws in a sea, and where it digs.
    pub land: [f32; 2],
}

enum Renderer {
    Canal(CanalRenderer),
    Sea(Box<WaterRenderer>),
}

/// A scene with water.
pub struct Pool {
    start: Start,
    /// The lowest ground there was at first. Waves in deeper water could be too fast for the
    /// steps.
    lowest: f32,
    later: Later<f32>,
    /// When the copy was made that is on its way.
    copied: f64,
    frames: u64,
    /// Whether the user moved the ground, so that formulas for the scene don't hold any more.
    changed: bool,
    /// Ground for canals with deep water.
    bed: Option<wgpu::Buffer>,
    ramp: Ramp,
    /// Created by the first draw.
    renderer: Option<Renderer>,
}

impl Pool {
    pub fn stage(start: Start) -> Box<dyn Stage> {
        let lowest = match &start.water {
            Water::Shallow(water) => {
                let heights = water.floor().heights();
                heights.iter().copied().fold(f32::INFINITY, f32::min)
            }
            Water::Deep(water) => -water.settings().depth,
        };
        Box::new(Self {
            start,
            lowest,
            later: Later::new(),
            copied: 0.0,
            frames: 0,
            changed: false,
            bed: None,
            ramp: ramps::sound(),
            renderer: None,
        })
    }

    /// Which numbers to copy back.
    fn wanted(&self) -> usize {
        let count = self.start.water.size().iter().product::<u32>() as usize;
        match (&self.start.water, self.start.look) {
            (Water::Shallow(_), Look::Canal { .. }) => 2 * count,
            _ => count,
        }
    }

    /// Where a hand touches the water or the ground, and how high that is.
    fn touched(&self, hand: Hand, now: &Choices) -> Option<(Vec2, f32)> {
        let water = &self.start.water;
        let tall = self.start.look.stretched(now).tall();
        let upper = water.upper();
        if let Look::Canal { .. } = self.start.look {
            let at = Vec2::new(hand.at.x, 0.5 * water.spacing());
            let inside = (0.0..upper.x).contains(&at.x);
            return inside.then_some((at, hand.at.y / tall));
        }
        // How far along the hand it is as high as this.
        let far = |height: f32| (height * tall - hand.at.y) / hand.along.y;
        let inside = |at: Vec2| at.cmpge(Vec2::ZERO).all() && at.cmplt(upper).all();
        let flat = |place: Vec3| Vec2::new(place.x, place.z);
        if hand.along.y >= 0.0 {
            return None;
        }
        if let Water::Shallow(water) = water {
            // The first land that it meets on its way down to the water.
            let floor = water.floor();
            let highest = floor.heights().iter().copied().fold(0.0, f32::max);
            let ends = [far(highest).max(0.0), far(0.0)];
            for i in 0..1024 {
                let part = i as f32 / 1024.0;
                let place = hand.at + hand.along * (ends[0] + (ends[1] - ends[0]) * part);
                let at = flat(place);
                if !inside(at) {
                    continue;
                }
                let cell = (at / floor.spacing()).as_uvec2();
                let ground = floor.heights()[(cell.x + floor.size()[0] * cell.y) as usize];
                if ground * tall >= place.y {
                    return Some((at, ground));
                }
            }
        }
        let at = flat(hand.at + hand.along * far(0.0));
        inside(at).then_some((at, 0.0))
    }

    /// Raise the ground between two places, or dig there.
    fn dig(&mut self, ends: [(Vec2, f32); 2], up: bool, time: f32) -> Result<()> {
        let Water::Shallow(water) = &mut self.start.water else {
            return Ok(());
        };
        let [(from, _), (to, _)] = ends;
        let (brush, lowest) = (self.start.brush, self.lowest);
        let along = to - from;
        // From the side the ground goes up or down to the pointer, and in a sea towards a height
        // that makes a difference.
        let from_side = matches!(self.start.look, Look::Canal { .. });
        let (heights, soon) = if from_side {
            ([ends[0].1, ends[1].1], 1.0)
        } else {
            let height = self.start.land[usize::from(!up)];
            ([height; 2], 1.0 - libm::expf(-12.0 * time))
        };
        let mut floor = water.floor().clone();
        floor.reshape(|at, height| {
            let part = (at - from).dot(along) / along.length_squared().max(1e-12);
            let part = part.clamp(0.0, 1.0);
            let far = (at - from - along * part).length() / brush;
            if far >= 1.0 {
                return height;
            }
            let round = (1.0 - far * far) * (1.0 - far * far);
            let goal = heights[0] + (heights[1] - heights[0]) * part;
            let there = height + (goal - height) * round * soon;
            if up {
                height.max(there)
            } else {
                height.min(there).max(lowest)
            }
        });
        water.set_floor(floor)?;
        self.changed = true;
        Ok(())
    }
}

impl Stage for Pool {
    fn step_time(&self) -> f64 {
        self.start.water.step_time()
    }

    fn time(&self) -> f64 {
        self.start.water.time()
    }

    fn steps(&self) -> u64 {
        self.start.water.steps()
    }

    fn tune(&mut self, _gpu: &GpuContext, now: &Choices) -> Result<()> {
        self.start.plan.tune(&mut self.start.water, now)
    }

    fn touch(&mut self, touch: Touch, tool: Tool, now: &Choices) -> Result<()> {
        let places = [touch.from, touch.to].map(|hand| self.touched(hand, now));
        let [Some(from), Some(to)] = places else {
            return Ok(());
        };
        let (brush, push) = (self.start.brush, self.start.push);
        match (tool, &mut self.start.water) {
            (Tool::Push | Tool::Pull, _) if !touch.tap => {}
            (Tool::Push, Water::Shallow(water)) => water.splash(to.0, brush, push),
            (Tool::Pull, Water::Shallow(water)) => water.splash(to.0, brush, -push),
            // What falls in pushes the surface down first.
            (Tool::Push, Water::Deep(water)) => water.drop(to.0, brush, -push),
            (Tool::Pull, Water::Deep(water)) => water.drop(to.0, brush, push),
            (Tool::Draw, _) => self.dig([from, to], true, touch.time)?,
            (Tool::Erase, _) => self.dig([from, to], false, touch.time)?,
        }
        Ok(())
    }

    fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
    ) -> Result<()> {
        let Start { water, plan, .. } = &mut self.start;
        let mut left = steps;
        loop {
            let some = left.min(plan.act(water)?.max(1));
            // Also without any steps, for new ground.
            water.encode(gpu, encoder, some);
            left -= some;
            if left == 0 {
                return Ok(());
            }
        }
    }

    fn listen(&mut self, gpu: &GpuContext, patient: bool) -> Result<()> {
        if let Some(mut levels) = self.later.take(gpu, patient)? {
            let count = self.start.water.size().iter().product::<u32>() as usize;
            let flows = levels.split_off(count);
            let time = self.copied;
            let shot = Shot {
                time,
                levels,
                flows,
            };
            self.start.plan.see(&self.start.water, &shot);
        }
        Ok(())
    }

    fn watch(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        let wanted = self.wanted();
        let water = &self.start.water;
        if (wanted <= SMALL || self.frames.is_multiple_of(RARELY))
            && self.later.encode(gpu, encoder, water.levels(), 0, wanted)
        {
            self.copied = water.time();
        }
        self.frames += 1;
    }

    fn draw(&mut self, target: Target<'_>, canvas: &Canvas, camera: &Camera, now: &Choices) {
        let Target {
            gpu,
            encoder,
            view,
            format,
            ..
        } = target;
        let picture = Picture {
            view,
            width: canvas.width,
            height: canvas.height,
        };
        let look = self.start.look.stretched(now);
        let water = &self.start.water;
        let (size, spacing) = (water.size(), water.spacing());
        let (ground, dry) = match water {
            Water::Shallow(water) => (Some(water.ground()), water.settings().dry),
            Water::Deep(_) => (None, 0.0),
        };
        let renderer = self.renderer.get_or_insert_with(|| match look {
            Look::Canal { .. } => Renderer::Canal(CanalRenderer::new(gpu, format)),
            Look::Sea(_) => Renderer::Sea(Box::new(WaterRenderer::new(gpu, format))),
        });
        match (renderer, look) {
            (Renderer::Canal(renderer), Look::Canal { colour, tall, fast }) => {
                let ground = ground.unwrap_or_else(|| {
                    self.bed.get_or_insert_with(|| {
                        let bed = gpu.storage_buffer("bed", size[0]);
                        let flat = vec![self.lowest.max(-1e6); size[0] as usize];
                        gpu.record_write(encoder, &bed, &flat);
                        bed
                    })
                });
                let style = CanalStyle {
                    water: colour,
                    tall,
                    fast,
                    ramp: &self.ramp,
                };
                let canal = CanalBuffers {
                    levels: water.levels(),
                    ground,
                    cells: size[0],
                    spacing,
                    dry,
                };
                renderer.encode(gpu, encoder, picture, camera, &style, canal);
            }
            (Renderer::Sea(renderer), Look::Sea(style)) => {
                let facets = self.start.plan.facets(water, style.tall);
                let buffers = WaterBuffers {
                    levels: water.levels(),
                    ground,
                    size,
                    spacing,
                    dry,
                };
                renderer.encode(gpu, encoder, picture, camera, &style, buffers, &facets);
            }
            _ => unreachable!("a scene never changes how it is looked at"),
        }
    }

    fn facts(&self, now: &Choices) -> Vec<Fact> {
        let mut facts = self.start.plan.facts(now);
        if self.changed {
            for fact in &mut facts {
                fact.known = None;
            }
        }
        facts
    }

    fn marks(&self, now: &Choices) -> Vec<Mark> {
        let tall = self.start.look.stretched(now).tall();
        let mut marks = self.start.plan.marks(&self.start.water, tall);
        if self.changed {
            marks.retain(|mark| !matches!(mark, Mark::Line(_, KNOWN)));
        }
        marks
    }

    fn plot(&self, _now: &Choices) -> Option<Plot> {
        self.start.plan.plot()
    }
}
