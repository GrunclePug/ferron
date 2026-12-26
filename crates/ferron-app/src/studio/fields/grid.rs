//! Light, sound and heat between the things on a map.

use std::ops::Range;

use anyhow::Result;
use egui::Color32;
use ferron_core::glam::{Vec2, Vec3};
use ferron_core::{D2, D3, Dim};
use ferron_fields::{Heat, Map, Maxwell, Shape, Sound};
use ferron_gpu::{GpuContext, Later};
use ferron_view::camera::{Camera, Picture};
use ferron_view::fields::{FieldBuffers, FieldRenderer, FieldStyle, Look, Scale};
use ferron_view::ramps::{self, Ramp};
use ferron_view::tones::{Tone, ToneBuffers, ToneRenderer, ToneStyle};
use ferron_view::volumes::{VolumeBuffers, VolumeRenderer, VolumeStyle};

use super::{Choices, Fact, Mark, Plot, Stage, Tool, Touch};
use crate::studio::simulation::{Canvas, Target};
use crate::studio::view::Hand;

/// Frames between two copies of something large.
const RARELY: u64 = 6;

/// What happens on the map.
pub enum Field<D: Dim> {
    Light(Maxwell<D>),
    Sound(Sound<D>),
    Heat(Heat<D>),
}

impl<D: Dim> Field<D> {
    pub fn map(&self) -> &Map<D> {
        match self {
            Self::Light(light) => light.map(),
            Self::Sound(sound) => sound.map(),
            Self::Heat(heat) => heat.map(),
        }
    }

    fn set_map(&mut self, map: Map<D>) -> Result<()> {
        match self {
            Self::Light(light) => light.set_map(map)?,
            Self::Sound(sound) => sound.set_map(map)?,
            Self::Heat(heat) => heat.set_map(map)?,
        }
        Ok(())
    }

    pub fn step_time(&self) -> f64 {
        f64::from(match self {
            Self::Light(light) => light.settings().time_step,
            Self::Sound(sound) => sound.settings().time_step,
            Self::Heat(heat) => heat.settings().time_step,
        })
    }

    pub fn steps(&self) -> u64 {
        match self {
            Self::Light(light) => light.steps(),
            Self::Sound(sound) => sound.steps(),
            Self::Heat(heat) => heat.steps(),
        }
    }

    pub fn time(&self) -> f64 {
        match self {
            Self::Light(light) => light.time(),
            Self::Sound(sound) => sound.time(),
            Self::Heat(heat) => heat.time(),
        }
    }

    fn values(&self) -> &wgpu::Buffer {
        match self {
            Self::Light(light) => light.values(),
            Self::Sound(sound) => sound.values(),
            Self::Heat(heat) => heat.values(),
        }
    }

    /// The mean square, or for heat the temperature itself.
    fn average(&self) -> &wgpu::Buffer {
        match self {
            Self::Light(light) => light.average(),
            Self::Sound(sound) => sound.average(),
            Self::Heat(heat) => heat.values(),
        }
    }

    fn encode(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        match self {
            Self::Light(light) => light.encode(gpu, encoder, steps),
            Self::Sound(sound) => sound.encode(gpu, encoder, steps),
            Self::Heat(heat) => heat.encode(gpu, encoder, steps),
        }
    }

    /// Record adding up what there is, and return where it goes.
    fn encode_totals(&self, encoder: &mut wgpu::CommandEncoder) -> &wgpu::Buffer {
        match self {
            Self::Light(light) => {
                light.encode_totals(encoder);
                light.totals()
            }
            Self::Sound(sound) => {
                sound.encode_totals(encoder);
                sound.totals()
            }
            Self::Heat(heat) => {
                heat.encode_totals(encoder);
                heat.totals()
            }
        }
    }
}

/// How a scene looks.
#[derive(Debug, Clone)]
pub struct Style {
    /// What the numbers mean.
    pub scale: Scale,
    /// A mean strength that looks strong.
    pub strong: f32,
    /// Which part of the field to show, in the order of the solver.
    pub part: u32,
    /// How much light from one side shows the shape of the waves, in 2D.
    pub relief: f32,
    /// How far apart lines of equal values are, or 0 for none, in 2D.
    pub lines: f32,
    /// How much fog there is, in 3D.
    pub density: f32,
    /// The axis that the sheet lies across, in 3D. The pointer works on it.
    pub sheet: usize,
    /// Whether things have the colour of what is in them, in 3D.
    pub by_value: bool,
    /// How the materials look, by their numbers.
    pub looks: Vec<Look>,
    /// How strong a wave is that the pointer makes, or by how much it warms things in a second.
    pub push: f32,
    /// How far the pointer reaches.
    pub brush: f32,
    /// The material that it draws.
    pub draws: u8,
    /// Colours of light to show instead of the field, in the plane.
    pub colours: Vec<Colour>,
    /// How much their crests show.
    pub crests: f32,
    /// How many times as slow as they are the crests move in the picture, so that eyes can follow
    /// them.
    pub slowed: f64,
}

/// A frequency that shows with a colour of its own.
#[derive(Debug, Clone, Copy)]
pub struct Colour {
    pub frequency: f32,
    /// Linear sRGB.
    pub colour: [f32; 3],
    /// An amplitude that looks strong.
    pub strong: f32,
}

impl Default for Style {
    fn default() -> Self {
        Self {
            scale: Scale::Swing(1.0),
            strong: 1.0,
            part: 0,
            relief: 0.0,
            lines: 0.0,
            density: 0.0,
            sheet: 2,
            by_value: false,
            looks: vec![AIR, METAL],
            push: 1.0,
            brush: 1.0,
            draws: 1,
            colours: vec![],
            crests: 1.0,
            slowed: 1.0,
        }
    }
}

/// Things that don't show.
pub const AIR: Look = Look {
    colour: [0.0; 3],
    cover: 0.0,
};

pub const METAL: Look = Look {
    colour: [0.32, 0.35, 0.4],
    cover: 1.0,
};

/// Something to see through.
pub const GLASS: Look = Look {
    colour: [0.35, 0.6, 0.85],
    cover: 0.3,
};

/// What to copy back from the GPU, and how much of it there is.
#[derive(Debug, Clone, Default)]
pub struct Reads {
    /// How many steps are kept of what microphones or antennas get, and how many of those there
    /// are.
    pub ears: [u32; 2],
    /// The same for gates that energy goes through.
    pub gates: [u32; 2],
    /// These cells: the mean square, or for heat the temperature.
    pub cells: Range<usize>,
    /// Whether to add everything up.
    pub totals: bool,
    /// How many of the numbers of [`Maxwell::tones`].
    pub tones: usize,
    /// How many steps are kept of the forces on boxes, and how many of those there are.
    pub cages: [u32; 2],
}

/// The last steps of what some microphones, antennas or gates got.
#[derive(Debug, Default)]
pub struct Record {
    /// Steps so far when it was copied.
    steps: u64,
    step_time: f64,
    /// How many there are.
    wide: usize,
    /// A row for each step, the first one again after the last.
    rows: Vec<f32>,
}

impl Record {
    pub fn step_time(&self) -> f64 {
        self.step_time
    }

    /// How many steps it has.
    pub fn kept(&self) -> u32 {
        (self.rows.len() / self.wide.max(1)) as u32
    }

    /// What number `ear` got: times and values, the oldest first.
    pub fn of(&self, ear: usize) -> Vec<[f32; 2]> {
        let kept = (self.rows.len() / self.wide.max(1)) as u64;
        let first = self.steps.saturating_sub(kept);
        (first..self.steps)
            .map(|step| {
                let value = self.rows[(step % kept) as usize * self.wide + ear];
                [((step + 1) as f64 * self.step_time) as f32, value]
            })
            .collect()
    }
}

/// What has come back from the GPU. All of it is empty at first.
#[derive(Debug, Default)]
pub struct Seen {
    pub heard: Record,
    pub flows: Record,
    pub forces: Record,
    pub cells: Vec<f32>,
    /// The time for which they are.
    pub cells_at: f64,
    pub tones: Vec<f32>,
    pub totals: Option<[f32; 4]>,
    /// The time and the energy of all totals so far, or for heat the highest temperature.
    pub history: Vec<[f64; 2]>,
    /// Whether the user moved things, so that formulas for the scene don't hold any more.
    pub changed: bool,
}

/// What is special about a scene.
pub trait Plan<D: Dim> {
    /// Follow the choices that don't need a new start.
    fn tune(&mut self, _gpu: &GpuContext, _field: &mut Field<D>, _now: &Choices) -> Result<()> {
        Ok(())
    }

    /// Before each picture: use what came back, and move things if they have to. Returns whether the
    /// map is another one now.
    fn before(
        &mut self,
        _gpu: &GpuContext,
        _field: &mut Field<D>,
        _seen: &Seen,
        _now: &Choices,
    ) -> Result<bool> {
        Ok(false)
    }

    /// What the pointer does, if that isn't what it does elsewhere. Returns whether that was all.
    fn touch(&mut self, _at: D::Vec, _tool: Tool) -> bool {
        false
    }

    fn facts(&self, field: &Field<D>, seen: &Seen, now: &Choices) -> Vec<Fact>;

    fn marks(&self, _field: &Field<D>, _seen: &Seen, _now: &Choices) -> Vec<Mark> {
        vec![]
    }

    fn plot(&self, _seen: &Seen, _now: &Choices) -> Option<Plot> {
        None
    }
}

/// How a scene starts.
pub struct Start<D: Dim> {
    pub field: Field<D>,
    pub plan: Box<dyn Plan<D>>,
    pub style: Style,
    pub reads: Reads,
}

/// A copy that is on its way, and the steps and the time when it was made.
#[derive(Default)]
struct Reading {
    later: Later<f32>,
    steps: u64,
}

impl Reading {
    fn watch(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        buffer: &wgpu::Buffer,
        cells: Range<usize>,
        steps: u64,
    ) {
        if self
            .later
            .encode(gpu, encoder, buffer, cells.start, cells.len())
        {
            self.steps = steps;
        }
    }
}

/// A scene on a map.
pub struct Grid<D: Space> {
    start: Start<D>,
    seen: Seen,
    /// Of ears, gates, cells and totals.
    readings: [Reading; 4],
    /// Of tones and forces.
    more: [Reading; 2],
    /// The choices of the last [`Stage::tune`].
    now: Option<Choices>,
    frames: u64,
    /// The map for the picture.
    cells: wgpu::Buffer,
    /// Whether the user changed it since it was copied to the GPU.
    stale: bool,
    ramps: [Ramp; 2],
    /// Created by the first draw.
    renderer: Option<D::Renderer>,
}

impl<D: Space> Grid<D> {
    pub fn stage(gpu: &GpuContext, start: Start<D>) -> Box<dyn Stage> {
        let ramp = match start.field {
            Field::Light(_) => ramps::light(),
            Field::Sound(_) => ramps::sound(),
            Field::Heat(_) => ramps::heat(),
        };
        let count = start.field.map().cells().len() as u32;
        Box::new(Self {
            start,
            seen: Seen::default(),
            readings: Default::default(),
            more: Default::default(),
            now: None,
            frames: 0,
            cells: gpu.storage_buffer("map", count),
            stale: true,
            ramps: [ramp, ramps::heat()],
            renderer: None,
        })
    }
}

impl<D: Space> Stage for Grid<D> {
    fn step_time(&self) -> f64 {
        self.start.field.step_time()
    }

    fn time(&self) -> f64 {
        self.start.field.time()
    }

    fn steps(&self) -> u64 {
        self.start.field.steps()
    }

    fn tune(&mut self, gpu: &GpuContext, now: &Choices) -> Result<()> {
        self.now = Some(*now);
        self.start.plan.tune(gpu, &mut self.start.field, now)
    }

    fn touch(&mut self, touch: Touch, tool: Tool, now: &Choices) -> Result<()> {
        let style = &self.start.style;
        let upper = self.start.field.map().upper();
        let on_grid =
            |hand| D::touched(hand, style.sheet, now.sheet * upper[style.sheet % D::AXES]);
        let (Some(from), Some(to)) = (on_grid(touch.from), on_grid(touch.to)) else {
            return Ok(());
        };
        if self.start.plan.touch(to, tool) {
            return Ok(());
        }
        let (radius, push) = (style.brush, style.push);
        match (tool, &mut self.start.field) {
            (Tool::Push | Tool::Pull, Field::Heat(heat)) => {
                let way = if tool == Tool::Push { 1.0 } else { -1.0 };
                heat.warm(to, radius, way * push * touch.time);
            }
            (Tool::Push | Tool::Pull, _) if !touch.tap => {}
            (Tool::Push | Tool::Pull, Field::Light(light)) => light.poke(to, radius, push),
            (Tool::Push | Tool::Pull, Field::Sound(sound)) => sound.poke(to, radius, push),
            (Tool::Draw | Tool::Erase, field) => {
                let mut shapes = vec![Shape::Ball { centre: to, radius }];
                if from != to {
                    shapes.push(Shape::Rod { from, to, radius });
                }
                let material = if tool == Tool::Draw { style.draws } else { 0 };
                let mut map = field.map().clone();
                map.fill(material, &Shape::Any(shapes));
                field.set_map(map)?;
                self.stale = true;
                self.seen.changed = true;
            }
        }
        Ok(())
    }

    fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
    ) -> Result<()> {
        if let Some(now) = &self.now {
            let Start { field, plan, .. } = &mut self.start;
            self.stale |= plan.before(gpu, field, &self.seen, now)?;
        }
        self.start.field.encode(gpu, encoder, steps);
        Ok(())
    }

    fn listen(&mut self, gpu: &GpuContext, patient: bool) -> Result<()> {
        let step_time = self.start.field.step_time();
        let [ears, gates, cells, totals] = &mut self.readings;
        let [tones, cages] = &mut self.more;
        let reads = &self.start.reads;
        for (reading, wide, record) in [
            (ears, reads.ears[1], &mut self.seen.heard),
            (gates, reads.gates[1], &mut self.seen.flows),
            (cages, 4 * reads.cages[1], &mut self.seen.forces),
        ] {
            if let Some(rows) = reading.later.take(gpu, patient)? {
                *record = Record {
                    steps: reading.steps,
                    step_time,
                    wide: wide as usize,
                    rows,
                };
            }
        }
        if let Some(values) = cells.later.take(gpu, patient)? {
            self.seen.cells = values;
            self.seen.cells_at = cells.steps as f64 * step_time;
        }
        if let Some(values) = tones.later.take(gpu, patient)? {
            self.seen.tones = values;
        }
        if let Some(values) = totals.later.take(gpu, patient)? {
            let raw = std::array::from_fn(|i| values[i]);
            let time = totals.steps as f64 * step_time;
            let value = match &self.start.field {
                Field::Light(light) => light.energy_from(raw).iter().sum(),
                Field::Sound(sound) => sound.energy_from(raw),
                Field::Heat(heat) => heat.totals_from(raw).hottest,
            };
            self.seen.totals = Some(raw);
            // Nobody watches a scene for so long without starting over.
            if self.seen.history.len() < 100_000 {
                self.seen.history.push([time, value]);
            }
        }
        Ok(())
    }

    fn watch(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        let (field, reads) = (&self.start.field, &self.start.reads);
        let steps = field.steps();
        let [ears, gates, cells, totals] = &mut self.readings;
        let all = |[kept, wide]: [u32; 2]| 0..(kept * wide) as usize;
        let [heard, flows] = match field {
            Field::Light(light) => [Some(light.heard()), Some(light.flows())],
            Field::Sound(sound) => [Some(sound.heard()), Some(sound.flows())],
            Field::Heat(_) => [None; 2],
        };
        if let Some(heard) = heard {
            ears.watch(gpu, encoder, heard, all(reads.ears), steps);
        }
        if let Some(flows) = flows {
            gates.watch(gpu, encoder, flows, all(reads.gates), steps);
        }
        if self.frames.is_multiple_of(RARELY) {
            cells.watch(gpu, encoder, field.average(), reads.cells.clone(), steps);
        }
        let [tones, cages] = &mut self.more;
        if let Field::Light(light) = field {
            if self.frames.is_multiple_of(RARELY) {
                tones.watch(gpu, encoder, light.tones(), 0..reads.tones, steps);
            }
            let [kept, wide] = reads.cages;
            cages.watch(gpu, encoder, light.forces(), all([kept, 4 * wide]), steps);
        }
        if reads.totals {
            let buffer = field.encode_totals(encoder);
            totals.watch(gpu, encoder, buffer, 0..4, steps);
        }
        self.frames += 1;
    }

    fn draw(&mut self, target: Target<'_>, canvas: &Canvas, camera: &Camera, now: &Choices) {
        let map = self.start.field.map();
        if self.stale {
            let cells = map.cells();
            target.gpu.record_write(target.encoder, &self.cells, cells);
            self.stale = false;
        }
        let style = &self.start.style;
        let (values, first, scale, ramp) = if now.mean {
            let strong = style.strong / now.bright;
            let scale = Scale::Power(strong * strong);
            (self.start.field.average(), 0, scale, &self.ramps[1])
        } else {
            let scale = match style.scale {
                Scale::Swing(high) => Scale::Swing(high / now.bright),
                Scale::Between(low, high) => Scale::Between(low, low + (high - low) / now.bright),
                Scale::Power(high) => Scale::Power(high / now.bright),
            };
            let first = style.part * map.cells().len() as u32;
            (self.start.field.values(), first, scale, &self.ramps[0])
        };
        let renderer = self
            .renderer
            .get_or_insert_with(|| D::renderer(target.gpu, target.format));
        let sheet = now.sheet * map.upper()[style.sheet % D::AXES];
        let field = Drawn::<D> {
            values,
            first,
            cells: &self.cells,
            size: map.size(),
            spacing: map.spacing(),
            tones: match &self.start.field {
                Field::Light(light) if !style.colours.is_empty() && !now.mean => {
                    Some((light.tones(), light.electric_parts(), light.time()))
                }
                _ => None,
            },
            bright: now.bright,
        };
        D::draw(
            renderer, target, canvas, camera, field, style, scale, ramp, sheet,
        );
    }

    fn facts(&self, now: &Choices) -> Vec<Fact> {
        let mut facts = self.start.plan.facts(&self.start.field, &self.seen, now);
        if self.seen.changed {
            // The formulas are for the scene as it was.
            for fact in &mut facts {
                fact.known = None;
            }
        }
        facts
    }

    fn marks(&self, now: &Choices) -> Vec<Mark> {
        let mut marks = D::outline(self.start.field.map().upper());
        marks.extend(self.start.plan.marks(&self.start.field, &self.seen, now));
        marks
    }

    fn plot(&self, now: &Choices) -> Option<Plot> {
        self.start.plan.plot(&self.seen, now)
    }
}

/// What a picture needs from the solver.
pub struct Drawn<'a, D: Dim> {
    values: &'a wgpu::Buffer,
    first: u32,
    cells: &'a wgpu::Buffer,
    size: D::PerAxis<u32>,
    spacing: f32,
    /// Colours of light, how many parts each has, and the time.
    tones: Option<(&'a wgpu::Buffer, u32, f64)>,
    /// How bright they are.
    bright: f32,
}

/// Both ways to draw something flat.
pub struct Flat {
    field: FieldRenderer,
    /// Created when a scene has colours.
    tones: Option<ToneRenderer>,
    format: wgpu::TextureFormat,
}

/// The plane or space, with a way to draw it.
pub trait Space: Dim {
    type Renderer;

    fn renderer(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self::Renderer;

    #[expect(
        clippy::too_many_arguments,
        reason = "both renderers take these apart again"
    )]
    fn draw(
        renderer: &mut Self::Renderer,
        target: Target<'_>,
        canvas: &Canvas,
        camera: &Camera,
        field: Drawn<'_, Self>,
        style: &Style,
        scale: Scale,
        ramp: &Ramp,
        sheet: f32,
    );

    /// Where a hand is on the plane, or on the sheet across `axis` that is at `at`.
    fn touched(hand: Hand, axis: usize, at: f32) -> Option<Self::Vec>;

    /// The edges of the box, where they help.
    fn outline(upper: Self::Vec) -> Vec<Mark>;
}

/// Behind everything.
const BACKGROUND: [f32; 3] = [0.002, 0.0025, 0.004];

impl Space for D2 {
    type Renderer = Flat;

    fn renderer(gpu: &GpuContext, format: wgpu::TextureFormat) -> Flat {
        Flat {
            field: FieldRenderer::new(gpu, format),
            tones: None,
            format,
        }
    }

    fn draw(
        renderer: &mut Flat,
        target: Target<'_>,
        canvas: &Canvas,
        camera: &Camera,
        field: Drawn<'_, D2>,
        style: &Style,
        scale: Scale,
        ramp: &Ramp,
        _sheet: f32,
    ) {
        let picture = Picture {
            view: target.view,
            width: canvas.width,
            height: canvas.height,
        };
        if let Some((values, parts, time)) = field.tones {
            let tones: Vec<Tone> = style
                .colours
                .iter()
                .map(|own| Tone {
                    colour: own.colour,
                    strong: own.strong / field.bright,
                    turns: f64::from(own.frequency) * time / style.slowed,
                })
                .collect();
            renderer
                .tones
                .get_or_insert_with(|| ToneRenderer::new(target.gpu, renderer.format))
                .encode(
                    target.gpu,
                    target.encoder,
                    picture,
                    camera,
                    &ToneStyle {
                        tones: &tones,
                        crests: style.crests,
                        looks: &style.looks,
                        background: BACKGROUND,
                    },
                    ToneBuffers {
                        values,
                        parts,
                        cells: field.cells,
                        size: field.size,
                        spacing: field.spacing,
                    },
                );
            return;
        }
        renderer.field.encode(
            target.gpu,
            target.encoder,
            picture,
            camera,
            &FieldStyle {
                scale,
                ramp,
                relief: style.relief,
                lines: style.lines,
                looks: &style.looks,
                background: BACKGROUND,
            },
            FieldBuffers {
                values: field.values,
                first: field.first,
                cells: field.cells,
                size: field.size,
                spacing: field.spacing,
            },
        );
    }

    fn touched(hand: Hand, _axis: usize, _at: f32) -> Option<Vec2> {
        Some(hand.at.truncate())
    }

    fn outline(_upper: Vec2) -> Vec<Mark> {
        vec![]
    }
}

impl Space for D3 {
    type Renderer = VolumeRenderer;

    fn renderer(gpu: &GpuContext, format: wgpu::TextureFormat) -> VolumeRenderer {
        VolumeRenderer::new(gpu, format)
    }

    fn draw(
        renderer: &mut VolumeRenderer,
        target: Target<'_>,
        canvas: &Canvas,
        camera: &Camera,
        field: Drawn<'_, D3>,
        style: &Style,
        scale: Scale,
        ramp: &Ramp,
        sheet: f32,
    ) {
        renderer.encode(
            target.gpu,
            target.encoder,
            Picture {
                view: target.view,
                width: canvas.width,
                height: canvas.height,
            },
            camera,
            &VolumeStyle {
                scale,
                ramp,
                density: style.density,
                sheets: std::array::from_fn(|axis| (axis == style.sheet).then_some(sheet)),
                looks: &style.looks,
                by_value: style.by_value,
                background: BACKGROUND,
            },
            VolumeBuffers {
                values: field.values,
                first: field.first,
                cells: field.cells,
                size: field.size,
                spacing: field.spacing,
            },
        );
    }

    fn touched(hand: Hand, axis: usize, at: f32) -> Option<Vec3> {
        let far = (at - hand.at[axis]) / hand.along[axis];
        (far.is_finite() && far > 0.0).then(|| hand.at + hand.along * far)
    }

    fn outline(upper: Vec3) -> Vec<Mark> {
        let faint = Color32::from_rgba_unmultiplied(150, 170, 205, 46);
        let corner = |bits: usize| {
            Vec3::from_array(std::array::from_fn(|axis| {
                upper[axis] * (bits >> axis & 1) as f32
            }))
        };
        (0..8_usize)
            .flat_map(|from| (0..3).map(move |axis| (from, from | 1 << axis)))
            .filter(|(from, to)| from != to)
            .map(|(from, to)| Mark::Line(vec![corner(from), corner(to)], faint))
            .collect()
    }
}
