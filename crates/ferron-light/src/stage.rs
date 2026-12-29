//! A world on the graphics card.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{Form, GpuContext, GpuError, Placed, Rays, Way};
use glam::Vec3;

use crate::air::{Fixed, HeavenRow, Tables, plains, square};
use crate::bands::{TO_XYZ, hues, unseen};
use crate::cloudscape::{Cloudscape, LightMap, deep};
use crate::crowd::{
    CALM, Crowd, LAMP_GONE, LAMPS_CHANGED, Level, News, Part, SKY_CHANGED, ShinerRow, Shines,
    alias_table,
};
use crate::haze::{HazeRow, Kept};
use crate::matter::{Matter, MatterPictures, MatterRow, Special, tables};
use crate::mesh::Mesh;
use crate::mist::{Far, Mist};
use crate::picture::{Layers, STACKS};
use crate::smoke::{self, COLOURS, Cells, Grid, Smoke, SmokeRow, colours};
use crate::world::{CornerRow, Sky, World};
use crate::{Bands, LightError, daylight};

/// `World` in `world.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Pod, Zeroable)]
struct WorldRow {
    hues: [f32; 64],
    parts: [[f32; 4]; 64],
    sun: Bands,
    sun_towards: Vec3,
    sun_radius: f32,
    depths: u32,
    sky_side: u32,
    sheets: u32,
    shiners: u32,
    haze: HazeRow,
    smoke: SmokeRow,
    fire: [Bands; COLOURS],
}

const _: () = assert!(size_of::<WorldRow>() == 2224);

/// How shaders find the world.
#[derive(Clone)]
pub(crate) struct WorldLayouts {
    world: wgpu::BindGroupLayout,
    rays: wgpu::BindGroupLayout,
    /// Whether [`Stage::source`] knows haze.
    pub haze: bool,
}

impl WorldLayouts {
    /// Pipelines for shaders that begin with [`Stage::source`]. Their own bindings are in group 2:
    /// a pass that changes them keeps the ones before. wgpu looks at every thing of the world each time that a
    /// pass binds what rays meet, which took 1.1 ms of the processor for the street when that was group 2.
    pub fn pipeline(
        &self,
        gpu: &GpuContext,
        own: &wgpu::BindGroupLayout,
        module: &wgpu::ShaderModule,
        entry: &str,
    ) -> wgpu::ComputePipeline {
        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[Some(&self.rays), Some(&self.world), Some(own)],
                immediate_size: 0,
            });
        gpu.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
    }
}

/// Buffers and textures of a [`World`], for the shaders of this crate.
///
/// It holds shapes and pictures once, however many things use them. [`Stage::update`] brings over what
/// has changed. That is cheap for places, materials and lamps, also among many thousands of things. New
/// shapes and pictures may come at any time, too, and cost as much as they are large.
pub struct Stage {
    way: Way,
    rays: Rays,
    parts: Vec<Part>,
    /// How many corners, and numbers of corners in triangles, there are.
    used: [usize; 2],
    layers: Layers,
    /// Where the pictures of each material are.
    pictures: Vec<MatterPictures>,
    special: Special,
    crowd: Crowd,
    buffers: Buffers,
    views: [wgpu::TextureView; STACKS],
    shine: wgpu::TextureView,
    samplers: [wgpu::Sampler; 2],
    layouts: WorldLayouts,
    group: wgpu::BindGroup,
    rays_group: wgpu::BindGroup,
    /// Grows whenever bind groups are new.
    version: u32,
    /// Grows with each update.
    updates: u64,
    row: WorldRow,
    sun_shines: Shines,
    /// What has changed since the last picture, as `cut` in `live.wgsl`.
    changed: u32,
    /// Whether something else than a lamp moves.
    moving: bool,
    /// How often anything else than the light of lamps has changed.
    turns: u64,
    /// The sky without the Sun as of the last update, and how bright it is.
    sky: Vec<Bands>,
    level: Level,
    /// Tables of the sky that the graphics card has, where each of them begins, and how many rows they are.
    sky_tables: Option<(Arc<Fixed>, Tables, usize)>,
    /// Clouds with a depth, if there are any, and the light of the sky with them.
    clouds: Option<(Cloudscape, Option<LightMap>)>,
    /// The light of haze far away, if there is some, with its lowest and highest place.
    mist: Option<(Mist, f32, f32)>,
    /// That light for both ends, while the sky goes over from one to another.
    ends: Vec<(Arc<Sky>, Far)>,
    /// How bright the ground at the horizon is under it, over how bright the sky shows it.
    ground: Bands,
    /// What the haze and the smoke are like.
    kinds: [Kept; 2],
    /// The cells of the smoke, if there is some.
    smoke: Option<Grid>,
    /// A ball around it.
    smoke_ball: Option<(Vec3, f32)>,
    /// Whether it is hot.
    fire: Fire,
    /// What shaders find where there is none.
    no_smoke: wgpu::TextureView,
}

/// What the light needs to know about a fire besides its cells, which only the graphics card has.
#[derive(Clone, Copy, Default)]
pub(crate) struct Fire {
    /// Whether there is one, and whether there was one in the picture before.
    burns: bool,
    pub had: bool,
    /// Updates since it changed, and whether it was quick in the picture before.
    since: u32,
    was_quick: bool,
}

impl Fire {
    /// One more picture.
    fn next(&mut self) {
        self.was_quick = self.is_quick();
        self.had = self.burns;
        self.since = self.since.saturating_add(1);
    }

    fn kindle(&mut self) {
        self.burns = true;
        self.since = 0;
    }

    fn is_quick(self) -> bool {
        self.burns && self.since < CALM
    }

    /// The same as `quick` of `Shiner` in `lamps.wgsl`.
    pub fn quick(self) -> u32 {
        u32::from(self.is_quick()) | u32::from(self.was_quick) << 1
    }
}

struct Buffers {
    world: wgpu::Buffer,
    things: wgpu::Buffer,
    corners: wgpu::Buffer,
    faces: wgpu::Buffer,
    matters: wgpu::Buffer,
    lamps: wgpu::Buffer,
    heavens: wgpu::Buffer,
    shiners: wgpu::Buffer,
    /// What the shaders find where there are no clouds with a depth, and no fire: only zeros.
    no_clouds: wgpu::Buffer,
}

/// Corners for the rays.
fn points(mesh: &Mesh) -> &[[f32; 3]] {
    bytemuck::cast_slice(&mesh.points)
}

fn form<'a>(mesh: &'a Mesh) -> Form<'a> {
    Form::Triangles {
        corners: points(mesh),
        faces: &mesh.faces,
    }
}

impl Stage {
    /// What a device needs at least. Worlds with more than four million corners need a larger
    /// `max_storage_buffer_binding_size` and `max_buffer_size`: 32 bytes for each corner, and twelve
    /// for each triangle.
    pub fn required_limits() -> wgpu::Limits {
        wgpu::Limits {
            max_storage_buffers_per_shader_stage: 25,
            max_sampled_textures_per_shader_stage: 25,
            ..wgpu::Limits::default()
        }
    }

    /// Bring a world to the graphics card. `way` says how rays find things: [`Way::best`] takes the ray
    /// tracing hardware if the device was made with it.
    ///
    /// # Errors
    ///
    /// If the device has lower limits than [`Stage::required_limits`], there are no shapes in the world,
    /// or it has more of something than the device takes.
    pub fn new(gpu: &GpuContext, world: &mut World, way: Way) -> Result<Self, LightError> {
        gpu.require_limits(&Self::required_limits())?;
        if world.meshes.is_empty() {
            return Err(LightError::Mesh("the world has no shapes".to_owned()));
        }
        // Everything begins empty, and the first update fills it.
        let room = world.things.len().next_power_of_two().max(16);
        let forms: Vec<Form<'_>> = world.meshes.iter().map(form).collect();
        let rays = Rays::new(gpu, way, &forms, &vec![Placed::NOWHERE; room])?;
        let device = &gpu.device;
        let buffer = |label, size: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: usage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let storage = |label| buffer(label, 256, wgpu::BufferUsages::STORAGE);
        let buffers = Buffers {
            world: buffer(
                "light-world",
                size_of::<WorldRow>(),
                wgpu::BufferUsages::UNIFORM,
            ),
            things: storage("light-things"),
            corners: storage("light-corners"),
            faces: storage("light-faces"),
            matters: storage("light-matters"),
            lamps: storage("light-lamps"),
            heavens: storage("light-heavens"),
            shiners: storage("light-shiners"),
            no_clouds: buffer("light-no-clouds", 512, wgpu::BufferUsages::STORAGE),
        };
        let sampler = |label, address, mipmap_filter| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                address_mode_u: address,
                address_mode_v: address,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter,
                ..Default::default()
            })
        };
        let samplers = [
            sampler(
                "light-pictures",
                wgpu::AddressMode::Repeat,
                wgpu::MipmapFilterMode::Linear,
            ),
            sampler(
                "light-table",
                wgpu::AddressMode::ClampToEdge,
                wgpu::MipmapFilterMode::Nearest,
            ),
        ];
        let layers = Layers::new(gpu);
        let views = layers.views();
        let shine = tables::tables(gpu);
        let layout = layout(gpu);
        let no_smoke = smoke::nothing(gpu);
        let group = group(
            gpu,
            &layout,
            &buffers,
            (&views, &shine),
            &samplers,
            &buffers.no_clouds,
            (&no_smoke, &buffers.no_clouds),
        );
        let rays_layout = rays.layout(gpu);
        let rays_group = rays.group(gpu, &rays_layout);
        let (parts, at) = hues();
        let mut crowd = Crowd::default();
        // Things that are there from the beginning have no motion, whatever has happened to them.
        for number in 0..world.things.len() as u32 {
            world.changes.things.add(number, true);
        }
        world.changes.sky = true;
        world.changes.smoke = true;
        let sun_shines = crowd.shine_sun(world, 0.0);
        let mut stage = Self {
            way,
            rays,
            parts: vec![],
            used: [0; 2],
            layers,
            pictures: vec![],
            special: Special::default(),
            crowd,
            buffers,
            views,
            shine,
            samplers,
            layouts: WorldLayouts {
                world: layout,
                rays: rays_layout,
                haze: false,
            },
            group,
            rays_group,
            version: 0,
            updates: 0,
            row: WorldRow {
                hues: at.map(|at| 1.0 / (at * at) - 1.0 / (0.5876 * 0.5876)),
                parts,
                fire: colours(),
                ..Zeroable::zeroed()
            },
            sun_shines,
            changed: 0,
            moving: false,
            turns: 0,
            sky: vec![],
            level: Level::NONE,
            sky_tables: None,
            clouds: None,
            mist: None,
            ends: vec![],
            ground: Bands::ALL,
            kinds: Default::default(),
            smoke: None,
            smoke_ball: None,
            fire: Fire::default(),
            no_smoke,
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        stage.update(gpu, &mut encoder, world)?;
        gpu.queue.submit(Some(encoder.finish()));
        Ok(stage)
    }

    /// Record what has changed in the world. Call it once for each picture, before anything that uses
    /// this, also if nothing has changed: things that came to rest have no motion from then on.
    ///
    /// # Errors
    ///
    /// If there is more of something than the device takes. The stage can't be used after that.
    pub fn update(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        world: &mut World,
    ) -> Result<(), LightError> {
        let mut changes = std::mem::take(&mut world.changes);
        self.updates += 1;
        let mut is_calm = changes.meshes.is_empty()
            && changes.things.list.is_empty()
            && !(changes.haze || changes.smoke)
            && changes
                .matters
                .iter()
                .all(|number| world.matters[*number as usize].glow != Bands::NONE);
        let mut anew = self.bring_pictures(gpu, encoder, world, &changes.matters)?;
        if (world.haze.is_some() || world.smoke.is_some()) && !self.special.haze {
            self.special.haze = true;
            self.layouts.haze = true;
            anew = true;
        }
        self.fire.next();
        if changes.smoke {
            anew |= self.bring_smoke(gpu, encoder, world.smoke.as_ref())?;
        }
        // Shapes that bend, and then the new ones.
        let had = self.parts.len();
        changes.meshes.retain(|number| (*number as usize) < had);
        let bent: Vec<(usize, Form<'_>)> = changes
            .meshes
            .iter()
            .map(|number| (*number as usize, form(&world.meshes[*number as usize])))
            .collect();
        for (number, _) in &bent {
            anew |= self.bend(gpu, encoder, *number, &world.meshes[*number])?;
        }
        let mut new_rays = false;
        if self.rays.forms() < world.meshes.len() {
            let forms: Vec<Form<'_>> = world.meshes[self.rays.forms()..].iter().map(form).collect();
            new_rays |= self.rays.add(gpu, encoder, &forms)?;
        }
        anew |= self.add_shapes(gpu, encoder, &world.meshes[had..])?;

        if !(changes.matters.is_empty() && changes.meshes.is_empty()) {
            for (number, thing) in (0..).zip(&world.things) {
                if thing.is_some_and(|thing| {
                    changes.matters.contains(&thing.matter.0)
                        || changes.meshes.contains(&thing.mesh.0)
                }) {
                    changes.things.add(number, false);
                }
            }
        }
        let news = self.crowd.follow(world, &self.parts, &changes.things);
        self.moving = !(bent.is_empty() && news.placed.is_empty());
        if world.things.len() > self.rays.copies() {
            let room = world.things.len().next_power_of_two();
            self.rays.grow(gpu, encoder, room)?;
            new_rays = true;
        }
        if !(bent.is_empty() && news.placed.is_empty()) {
            self.rays.update(gpu, encoder, &bent, &news.placed)?;
        }
        anew |= self.write_crowd(gpu, encoder, news)?;

        let sky = std::f32::consts::PI * self.level.sky;
        self.sun_shines = self.crowd.shine_sun(world, sky);
        self.changed = self.crowd.changed;
        let mist = self.follow_haze(world);
        if mist {
            self.ends.clear();
        }
        if changes.sky || mist {
            anew |= self.bring_sky(gpu, encoder, world)?;
            if !self.sky_is_close(world) {
                self.changed |= SKY_CHANGED;
            }
            is_calm &= self.changed & SKY_CHANGED == 0 && self.sun_is_close(world);
        }
        self.level.sunnier = self.crowd.sunnier;
        self.turns += u64::from(!is_calm);
        if self.fire.had && !self.fire.burns {
            self.changed |= LAMP_GONE;
        }
        if changes.haze {
            // It changes how much light there is everywhere.
            self.changed |= SKY_CHANGED | LAMP_GONE;
        }
        let [fog, kind] = &mut self.kinds;
        let mut haze = (world.haze.as_ref()).map_or(HazeRow::default(), |haze| fog.row(haze));
        let smoke = (world.smoke.as_ref()).map_or(SmokeRow::default(), |smoke| {
            smoke.row(kind.row(&smoke.kind))
        });
        haze.everywhere = haze.on;
        haze.ground = self.ground;
        haze.on |= u32::from(smoke.most > 0.0);
        let sun = world.sky.sun;
        let row = WorldRow {
            haze,
            smoke,
            sun: sun.map_or(Bands::NONE, |sun| sun.light),
            sun_towards: sun.map_or(Vec3::Y, |sun| sun.towards.normalize_or(Vec3::Y)),
            sun_radius: sun.map_or(0.0, |sun| sun.radius.clamp(1e-3, 1.0)),
            shiners: self.crowd.shiners.len() as u32,
            sky_side: world.sky.side,
            sheets: self.crowd.sheets.into(),
            depths: self.crowd.depths.into(),
            ..self.row
        };
        if row != self.row {
            self.row = row;
            gpu.record_write(encoder, &self.buffers.world, &[row]);
        }
        let clouds = deep(world.sky.fine.as_ref());
        let had = self.clouds.as_ref().map(|(clouds, _)| clouds.map_side());
        if clouds.map(|_| world.sky.side) != had {
            self.clouds = clouds.map(|(fine, _)| {
                let scape = Cloudscape::new(gpu, &fine.fixed.bends, world.sky.side);
                (scape, None)
            });
            anew = true;
        }
        if anew {
            let clouds = self.clouds.as_ref();
            self.group = group(
                gpu,
                &self.layouts.world,
                &self.buffers,
                (&self.views, &self.shine),
                &self.samplers,
                clouds.map_or(&self.buffers.no_clouds, |(clouds, _)| clouds.buffer()),
                self.smoke
                    .as_ref()
                    .map_or((&self.no_smoke, &self.buffers.no_clouds), Grid::bound),
            );
        }
        if new_rays {
            self.rays_group = self.rays.group(gpu, &self.layouts.rays);
        }
        if let Some((fine, layer)) = clouds
            && let Some((mut scape, map)) = self.clouds.take()
        {
            let peak = fine.fixed.slab.peak();
            let first = map.is_none();
            let map = map.unwrap_or_else(|| LightMap::new(gpu, self, world.sky.side));
            if scape.follow(gpu, encoder, layer, peak, changes.sky) || first {
                map.run(encoder, self, &scape);
            }
            self.clouds = Some((scape, Some(map)));
        }
        self.version += u32::from(anew || new_rays);
        Ok(())
    }

    /// Get ready for the light of haze that is far away. Returns whether its light has to be worked out again.
    fn follow_haze(&mut self, world: &World) -> bool {
        let fog = &mut self.kinds[0];
        let Some(haze) = world.haze.as_ref().filter(|haze| fog.row(haze).on != 0) else {
            self.mist = None;
            self.ground = Bands::ALL;
            return false;
        };
        let (middle, radius) = self.ball();
        let radius = radius.max(0.01);
        let (low, high) = (middle.y - radius, middle.y + radius);
        match &mut self.mist {
            Some((mist, had_low, had_high)) if mist.is_for(haze) => {
                // Where things move, the edge of the world does so, too.
                let is_close = (*had_low - low).abs().max((*had_high - high).abs()) < 0.1 * radius;
                if !is_close {
                    (*had_low, *had_high) = (low, high);
                }
                !is_close
            }
            _ => {
                self.mist = Some((Mist::new(haze), low, high));
                true
            }
        }
    }

    /// Bring new smoke. Returns whether the bind group has to be made again.
    fn bring_smoke(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        smoke: Option<&Smoke>,
    ) -> Result<bool, LightError> {
        self.smoke_ball = smoke.map(Smoke::ball);
        let Some(smoke) = smoke else {
            self.fire.burns = false;
            return Ok(self.smoke.take().is_some());
        };
        let anew = self
            .smoke
            .as_ref()
            .is_none_or(|grid| grid.cells() != smoke.cells);
        if anew {
            self.smoke = Some(Grid::new(gpu, smoke)?);
        }
        if let Some(grid) = &mut self.smoke {
            grid.bring(gpu, encoder, smoke)?;
        }
        let mut is_known = std::mem::replace(&mut self.special.smoke, true);
        if !smoke.heat.is_empty() {
            self.fire.kindle();
            is_known &= std::mem::replace(&mut self.special.fire, true);
        } else if anew || !smoke.much.is_empty() {
            self.fire.burns = false;
        }
        Ok(anew || !is_known)
    }

    /// Fill the smoke of the world from a buffer on the graphics card, such as that of a simulation, in the order
    /// of [`Smoke::much`]. `cells` says what is in it. The world needs smoke with as many cells, whose `much` is
    /// empty. Call this after [`Stage::update`].
    ///
    /// # Errors
    ///
    /// If there is no smoke, or the buffer is too small.
    pub fn pour_smoke(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        from: &wgpu::Buffer,
        cells: Cells,
    ) -> Result<(), LightError> {
        let Some(grid) = &self.smoke else {
            return Err(LightError::Smoke("the world has none".to_owned()));
        };
        if cells.heat.is_some_and(|number| number >= cells.stride) {
            return Err(LightError::Smoke(format!("{cells:?} has no heat")));
        }
        let count: u64 = grid.cells().iter().map(|n| u64::from(*n)).product();
        let bytes = 4 * count * u64::from(cells.stride);
        if cells.stride == 0 || from.size() < bytes {
            return Err(LightError::Smoke(format!(
                "a buffer with {} bytes doesn't have {count} cells",
                from.size()
            )));
        }
        grid.pour(gpu, encoder, from, cells);
        self.turns += 1;
        if cells.heat.is_some() {
            self.fire.kindle();
            if !std::mem::replace(&mut self.special.fire, true) {
                // The shaders didn't know any yet.
                self.version += 1;
            }
        }
        Ok(())
    }

    /// Write the sky: `Heavens` in `sky.wgsl`, then tables that stay the same, the map, and tables for this
    /// moment.
    fn bring_sky(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        world: &World,
    ) -> Result<bool, LightError> {
        const HEAD: usize = size_of::<HeavenRow>() / 16;
        let fine = world.sky.fine.as_ref();
        let mut fixed_rows = None;
        match (fine, &self.sky_tables) {
            (Some(fine), Some((old, ..))) if Arc::ptr_eq(old, &fine.fixed) => {}
            (Some(fine), _) => {
                let (tables, rows) = fine.fixed.tables();
                self.sky_tables = Some((fine.fixed.clone(), tables, rows.len()));
                fixed_rows = Some(rows);
            }
            (None, _) => {}
        }
        // A sky without tables leaves those of another one where they are.
        let (tables, first) = (self.sky_tables.as_ref())
            .map_or_else(Default::default, |(_, tables, count)| (*tables, *count));
        let mut rows = map_rows(world);
        let mut head = HeavenRow::default();
        if let Some(fine) = fine {
            let aureole = world.sky.aureole.zip(world.sky.sun);
            let aureole = aureole.map(|(aureole, sun)| (aureole, sun.light));
            let (row, more) = fine.rows(tables, first + rows.len(), aureole);
            head = row;
            rows.extend(more);
        }
        head.map = first as u32;
        if let Some((mist, low, high)) = &self.mist {
            head.mist = (first + rows.len()) as u32;
            head.mist_span = mist.span(*low, *high);
            let heights = head.mist_span.all();
            let far = if let Some((ends, share)) = &world.between {
                let is_end = |sky: &Arc<Sky>| ends.iter().any(|end| Arc::ptr_eq(end, sky));
                self.ends.retain(|(sky, _)| is_end(sky));
                let [from, to] = ends.each_ref().map(|end| {
                    let at = self.ends.iter().position(|(sky, _)| Arc::ptr_eq(end, sky));
                    at.unwrap_or_else(|| {
                        self.ends.push((end.clone(), Far::new(mist, end, &heights)));
                        self.ends.len() - 1
                    })
                });
                self.ends[from].1.mix(&self.ends[to].1, *share)
            } else {
                self.ends.clear();
                Far::new(mist, &world.sky, &heights)
            };
            rows.extend(&far.rows);
            self.ground = far.ground;
            self.level.sunny = far.sunny();
        }
        let bytes = ((HEAD + first + rows.len()) * 16) as u64;
        let anew = gpu.make_room(encoder, &mut self.buffers.heavens, bytes)?;
        gpu.record_write(encoder, &self.buffers.heavens, &[head]);
        if let Some(fixed) = fixed_rows {
            gpu.record_write_at(encoder, &self.buffers.heavens, HEAD, &fixed);
        }
        gpu.record_write_at(encoder, &self.buffers.heavens, HEAD + first, &rows);
        Ok(anew)
    }

    /// Bring new and changed materials with their pictures. Like the ones below, this returns whether
    /// the bind group has to be made again.
    fn bring_pictures(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        world: &World,
        changed: &std::collections::BTreeSet<u32>,
    ) -> Result<bool, LightError> {
        let had = self.pictures.len();
        if world.matters.len() == had && changed.is_empty() {
            return Ok(false);
        }
        self.pictures
            .resize(world.matters.len(), MatterPictures::NONE);
        let mut numbers: Vec<u32> = changed.iter().copied().collect();
        numbers.extend(had as u32..world.matters.len() as u32);
        for number in &numbers {
            let matter = &world.matters[*number as usize];
            self.pictures[*number as usize] = self.layers.of(matter, &world.pictures);
        }
        let special = numbers.iter().fold(self.special, |special, number| {
            special.and(&world.matters[*number as usize])
        });
        let new_kind = special != self.special;
        self.special = special;
        let mut anew = self.layers.bring(gpu, encoder, &world.pictures)? || new_kind;
        if anew {
            self.views = self.layers.views();
        }
        let rows: Vec<MatterRow> = world
            .matters
            .iter()
            .zip(&self.pictures)
            .map(|(matter, pictures): (&Matter, _)| MatterRow::new(matter, *pictures))
            .collect();
        let bytes = size_of_val(rows.as_slice()) as u64;
        anew |= gpu.make_room(encoder, &mut self.buffers.matters, bytes)?;
        gpu.record_write_some(encoder, &self.buffers.matters, &rows, &mut numbers);
        Ok(anew)
    }

    fn add_shapes(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        meshes: &[Mesh],
    ) -> Result<bool, LightError> {
        let [first_corner, first_face] = self.used;
        let (mut corners, mut faces) = (vec![], vec![]);
        for mesh in meshes {
            self.parts.push(Part {
                first_corner: (first_corner + corners.len()) as u32,
                other_corner: None,
                first_face: (first_face + faces.len()) as u32,
                closed: mesh.is_closed(),
                middle: mesh.middle(),
                radius: mesh.radius(),
            });
            corners.extend(CornerRow::of(mesh));
            faces.extend(mesh.faces.iter().flatten().copied());
        }
        self.used = [first_corner + corners.len(), first_face + faces.len()];
        let bytes = (self.used[0] * size_of::<CornerRow>()) as u64;
        let mut anew = gpu.make_room(encoder, &mut self.buffers.corners, bytes)?;
        let bytes = (self.used[1] * size_of::<u32>()) as u64;
        anew |= gpu.make_room(encoder, &mut self.buffers.faces, bytes)?;
        gpu.record_write_at(encoder, &self.buffers.corners, first_corner, &corners);
        gpu.record_write_at(encoder, &self.buffers.faces, first_face, &faces);
        Ok(anew)
    }

    /// Write the new corners of a shape next to the old ones, which say how it moves.
    fn bend(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        number: usize,
        mesh: &Mesh,
    ) -> Result<bool, LightError> {
        let part = &mut self.parts[number];
        let mut anew = false;
        let next = match part.other_corner {
            Some(next) => next,
            None => {
                let next = self.used[0] as u32;
                self.used[0] += mesh.points.len();
                let bytes = (self.used[0] * size_of::<CornerRow>()) as u64;
                anew = gpu.make_room(encoder, &mut self.buffers.corners, bytes)?;
                next
            }
        };
        let rows: Vec<CornerRow> = CornerRow::of(mesh).collect();
        gpu.record_write_at(encoder, &self.buffers.corners, next as usize, &rows);
        part.other_corner = Some(std::mem::replace(&mut part.first_corner, next));
        (part.middle, part.radius) = (mesh.middle(), mesh.radius());
        Ok(anew)
    }

    fn write_crowd(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        mut news: News,
    ) -> Result<bool, LightError> {
        let Self { crowd, buffers, .. } = self;
        let mut anew = false;
        anew |= gpu.make_room(
            encoder,
            &mut buffers.things,
            size_of_val(crowd.things.as_slice()) as u64,
        )?;
        gpu.record_write_some(encoder, &buffers.things, &crowd.things, &mut news.things);
        anew |= gpu.make_room(
            encoder,
            &mut buffers.lamps,
            size_of_val(crowd.lamps.as_slice()) as u64,
        )?;
        gpu.record_write_some(encoder, &buffers.lamps, &crowd.lamps, &mut news.lamps);
        if news.shiners {
            anew |= gpu.make_room(
                encoder,
                &mut buffers.shiners,
                size_of_val(crowd.shiners.as_slice()) as u64,
            )?;
            gpu.record_write(encoder, &buffers.shiners, &crowd.shiners);
        }
        Ok(anew)
    }

    /// WGSL to put in front of a shader that uses the world.
    pub(crate) fn source(&self) -> String {
        let row = |name: &str, row: [f64; 4]| {
            let [a, b, c, d] = row.map(|v| format!("{:?}", v as f32));
            format!("const {name} = vec4<f32>({a}, {b}, {c}, {d});\n")
        };
        // From X, Y and Z to linear Rec. 709.
        let colour = |[x, y, z]: [f64; 3]| {
            std::array::from_fn(|i| x * TO_XYZ[0][i] + y * TO_XYZ[1][i] + z * TO_XYZ[2][i])
        };
        self.rays.source(0)
            + Rays::NO_SHAPES
            + &row("SEEN_X", TO_XYZ[0])
            + &row("SEEN_Y", TO_XYZ[1])
            + &row("SEEN_Z", TO_XYZ[2])
            + &row("DAYLIGHT", Bands::of_light(daylight).0.map(f64::from))
            + &row("UNSEEN", unseen())
            + &plains_source()
            + &row("SEEN_RED", colour([3.2404542, -1.5371385, -0.4985314]))
            + &row("SEEN_GREEN", colour([-0.969266, 1.8760108, 0.041556]))
            + &row("SEEN_BLUE", colour([0.0556434, -0.2040259, 1.0572252]))
            + &tables::source()
            + &self.special.source()
            + include_str!("shaders/common.wgsl")
            + include_str!("shaders/velvet.wgsl")
            + include_str!("shaders/world.wgsl")
            + include_str!("shaders/matter.wgsl")
            + include_str!("shaders/haze.wgsl")
            + include_str!("shaders/under.wgsl")
            + include_str!("shaders/lamps.wgsl")
            + include_str!("shaders/fire.wgsl")
            + include_str!("shaders/lumps.wgsl")
            + include_str!("shaders/scape.wgsl")
            + include_str!("shaders/sky.wgsl")
    }

    /// How shaders that begin with [`Stage::source`] find the world.
    pub(crate) fn layouts(&self) -> &WorldLayouts {
        &self.layouts
    }

    /// Bind the world for such a pipeline.
    pub(crate) fn bind(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_bind_group(0, &self.rays_group, &[]);
        pass.set_bind_group(1, &self.group, &[]);
    }

    /// How many bytes all pictures take on the graphics card.
    pub fn picture_bytes(&self) -> u64 {
        self.layers.bytes()
    }

    /// How rays find things.
    pub fn way(&self) -> Way {
        self.way
    }

    /// Triangles that shine.
    pub fn lamps(&self) -> usize {
        self.crowd.triangles()
    }

    /// Things that shine.
    pub(crate) fn shiners(&self) -> &[ShinerRow] {
        &self.crowd.shiners
    }

    /// See how bright the sky is. Returns whether it is about the same as when this was asked before.
    fn sky_is_close(&mut self, world: &World) -> bool {
        let sky = &world.sky;
        let of = |pixels: &[Bands]| pixels.iter().map(|p| p.luminance()).sum::<f32>();
        let mean = of(&sky.pixels) / sky.pixels.len() as f32;
        let sun = sky.sunlight().map_or(0.0, |sun| sun.light.luminance());
        let mut whole = mean;
        if let Some(sun) = sky.sunlight().filter(|_| self.mist.is_some()) {
            // Far haze sends it to all sides.
            whole += sun.light.luminance() * sun.towards.normalize_or_zero().y.max(0.0)
                / std::f32::consts::PI;
        }
        let old = self.level;
        let shifted = if self.sky.len() == sky.pixels.len() && mean > 0.0 && old.sky > 0.0 {
            // Half of it, because what is gone from one place is at another one.
            let of_old = mean / old.sky;
            let gone = |(old, new): (&Bands, &Bands)| {
                f64::from((new.luminance() - of_old * old.luminance()).abs())
            };
            self.sky.iter().zip(&sky.pixels).map(gone).sum::<f64>()
                / (2.0 * f64::from(mean) * sky.pixels.len() as f64)
        } else {
            f64::from(u8::from(mean > 0.0 || old.sky > 0.0))
        };
        let is_first = self.sky.is_empty();
        self.sky.clone_from(&sky.pixels);
        self.level = Level {
            sky: mean,
            sun,
            whole,
            shifted: old.shifted + shifted,
            ..old
        };
        is_first || (shifted < 0.1 && (old.whole - whole).abs() <= 0.25 * old.whole.max(whole))
    }

    /// Whether the Sun moved no further since the last update than it does in four seconds, and is about as bright.
    fn sun_is_close(&self, world: &World) -> bool {
        let old = self.row.sun.luminance();
        let Some(sun) = world.sky.sun else {
            return old == 0.0;
        };
        let new = sun.light.luminance();
        let towards = sun.towards.normalize_or(Vec3::Y);
        (old - new).abs() <= 0.1 * old.max(new) && towards.distance(self.row.sun_towards) < 3e-4
    }

    /// What has changed since the last picture, as `cut` in `live.wgsl`.
    pub(crate) fn changed(&self) -> u32 {
        let flares = self
            .fire()
            .is_some_and(|fire| fire.had && fire.quick() == 1);
        self.changed | if flares { LAMPS_CHANGED } else { 0 }
    }

    /// Whether some lamps move or flicker (1), and whether other things move (2).
    pub(crate) fn any_quick(&self) -> u32 {
        u32::from(self.sun_shines.quick != 0 || self.crowd.any_quick() || self.fire.quick() != 0)
            | u32::from(self.moving) << 1
    }

    /// How often anything else than the light of lamps has changed.
    pub(crate) fn turns(&self) -> u64 {
        self.turns
    }

    /// The light of the Sun now and in the picture before.
    pub(crate) fn sun_shines(&self) -> &Shines {
        &self.sun_shines
    }

    /// The Sun, if there is one.
    pub(crate) fn sun(&self) -> Option<Vec3> {
        (self.row.sun_radius > 0.0 && self.sun_shines.most.luminance() > 0.0)
            .then_some(self.row.sun_towards)
    }

    /// The mean luminance of the sky, with what far haze sends on of the Sun's light.
    pub(crate) fn sky_light(&self) -> f32 {
        self.level.whole
    }

    /// How bright the sky and the Sun are.
    pub(crate) fn level(&self) -> Level {
        self.level
    }

    /// Whether anything bends or mirrors light, so that it can come together.
    pub(crate) fn bends(&self) -> bool {
        self.crowd.bends
    }

    /// Whether there is fog or smoke.
    pub(crate) fn hazy(&self) -> bool {
        self.row.haze.on != 0
    }

    /// The middle and the radius of a ball around everything.
    pub(crate) fn ball(&self) -> (Vec3, f32) {
        let (middle, radius) = self.crowd.ball;
        let Some((other, wide)) = self.smoke_ball else {
            return self.crowd.ball;
        };
        // Around both.
        let way = other - middle;
        let far = way.length();
        if far + wide <= radius {
            return (middle, radius);
        }
        if far + radius <= wide {
            return (other, wide);
        }
        let whole = 0.5 * (radius + far + wide);
        (middle + way * ((whole - radius) / far), whole)
    }

    /// The fire, if there is one that can be seen.
    pub(crate) fn fire(&self) -> Option<Fire> {
        Some(self.fire).filter(|fire| fire.burns && self.hazy())
    }

    /// How often it was updated.
    pub(crate) fn updates(&self) -> u64 {
        self.updates
    }

    /// Changes whenever pipelines and bind groups of others have to be made again.
    pub(crate) fn version(&self) -> u32 {
        self.version
    }
}

/// The map of the sky in two rows for each pixel: its light, and then the chance to choose it over its part of the
/// sky, with an alias table for that.
fn map_rows(world: &World) -> Vec<[f32; 4]> {
    let sky = &world.sky;
    // Every direction has some chance, because the light between two pixels isn't that of either.
    let mut bright: Vec<f64> = sky
        .pixels
        .iter()
        .map(|p| f64::from(p.luminance().max(0.0)))
        .collect();
    let mean = bright.iter().sum::<f64>() / bright.len() as f64;
    let solid = 4.0 * std::f64::consts::PI / bright.len() as f64;
    // Those who choose directions from the map find light right around the Sun there, too.
    if let Some((aureole, sun)) = sky.aureole.zip(sky.sun) {
        let towards = sun.towards.normalize_or(Vec3::Y);
        let looks: Vec<Vec3> = aureole.looks(towards).collect();
        let more = f64::from(aureole.light.luminance()) / looks.len() as f64 / solid;
        for look in looks {
            let [x, y] = square(look).map(|at| (at * sky.side as f32) as u32);
            let last = sky.side - 1;
            bright[(y.min(last) * sky.side + x.min(last)) as usize] += more;
        }
    }
    let weights: Vec<f64> = bright.iter().map(|b| b + 0.1 * mean).collect();
    let sum: f64 = weights.iter().sum();
    sky.pixels
        .iter()
        .zip(&weights)
        .zip(alias_table(&weights))
        .flat_map(|((light, weight), (keep, alias_to))| {
            let chance = if sum > 0.0 {
                (weight / sum / solid) as f32
            } else {
                0.0
            };
            [light.0, [chance, keep, f32::from_bits(alias_to), 0.0]]
        })
        .collect()
}

/// The dark plains of the Moon for `face_at` in `sky.wgsl`.
fn plains_source() -> String {
    let rows: Vec<String> = plains()
        .iter()
        .map(|[x, y, z, radius]| format!("vec4<f32>({x:?}, {y:?}, {z:?}, {radius:?})"))
        .collect();
    format!("const PLAINS = array({});\n", rows.join(", "))
}

fn layout(gpu: &GpuContext) -> wgpu::BindGroupLayout {
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    };
    let buffer = |ty| wgpu::BindingType::Buffer {
        ty,
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let texture = |view_dimension| wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: true },
        view_dimension,
        multisampled: false,
    };
    let smooth = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
    let mut entries = vec![entry(0, buffer(wgpu::BufferBindingType::Uniform))];
    entries.extend((1..=6).map(|binding| {
        entry(
            binding,
            buffer(wgpu::BufferBindingType::Storage { read_only: true }),
        )
    }));
    entries.push(entry(7, smooth));
    entries.extend(
        (8..8 + STACKS as u32)
            .map(|binding| entry(binding, texture(wgpu::TextureViewDimension::D2Array))),
    );
    entries.push(entry(23, texture(wgpu::TextureViewDimension::D2)));
    entries.push(entry(24, smooth));
    entries.extend((25..=26).map(|binding| {
        entry(
            binding,
            buffer(wgpu::BufferBindingType::Storage { read_only: true }),
        )
    }));
    entries.push(entry(27, texture(wgpu::TextureViewDimension::D3)));
    entries.push(entry(
        28,
        buffer(wgpu::BufferBindingType::Storage { read_only: true }),
    ));
    gpu.device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("light-world"),
            entries: &entries,
        })
}

fn group(
    gpu: &GpuContext,
    layout: &wgpu::BindGroupLayout,
    buffers: &Buffers,
    (views, shine): (&[wgpu::TextureView], &wgpu::TextureView),
    samplers: &[wgpu::Sampler; 2],
    clouds: &wgpu::Buffer,
    (smoke, fire): (&wgpu::TextureView, &wgpu::Buffer),
) -> wgpu::BindGroup {
    let all = [
        &buffers.world,
        &buffers.things,
        &buffers.corners,
        &buffers.faces,
        &buffers.matters,
        &buffers.lamps,
        &buffers.heavens,
    ];
    let mut resources: Vec<_> = all.iter().map(|b| b.as_entire_binding()).collect();
    resources.push(wgpu::BindingResource::Sampler(&samplers[0]));
    resources.extend(views.iter().map(wgpu::BindingResource::TextureView));
    resources.push(wgpu::BindingResource::TextureView(shine));
    resources.push(wgpu::BindingResource::Sampler(&samplers[1]));
    resources.push(buffers.shiners.as_entire_binding());
    resources.push(clouds.as_entire_binding());
    resources.push(wgpu::BindingResource::TextureView(smoke));
    resources.push(fire.as_entire_binding());
    let entries: Vec<_> = (0..)
        .zip(resources)
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
        .collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("light-world"),
        layout,
        entries: &entries,
    })
}

impl From<GpuError> for LightError {
    fn from(error: GpuError) -> Self {
        Self::Gpu(error)
    }
}

#[cfg(test)]
mod tests {
    use glam::Affine3A;

    use super::*;
    use crate::{Sky, Sun, Way};

    /// Cells may remember more while the lamps flicker and the Sun goes its way, but not when something moves.
    #[test]
    fn it_knows_what_changes_the_light() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let mut world = World::new();
        let sky = |turn: f32, light: f32| {
            let mut sky = Sky::even(Bands::ALL);
            sky.sun = Some(Sun {
                towards: Vec3::new(turn, 1.0, 0.0),
                light: Bands([light; 4]),
                radius: 0.005,
            });
            sky
        };
        world.set_sky(sky(0.0, 100.0));
        let glow = |light: f32| Matter {
            glow: Bands([light; 4]),
            ..Matter::matte(Bands::NONE)
        };
        let ball = |world: &mut World, matter| {
            world
                .add(Mesh::ball(0.1, 8), matter, Affine3A::IDENTITY)
                .expect("a ball is fine")
        };
        let lamp = ball(&mut world, glow(1.0));
        let lamp = world.thing(lamp).expect("it is there").matter;
        let other = ball(&mut world, Matter::matte(Bands::ALL));
        let mut stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
        let mut counts = |world: &mut World| {
            let before = stage.turns();
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            stage.update(&gpu, &mut encoder, world).expect("it fits");
            gpu.queue.submit(Some(encoder.finish()));
            stage.turns() - before
        };
        counts(&mut world);
        assert_eq!(counts(&mut world), 0, "nothing");
        world.set_matter(lamp, glow(0.5));
        assert_eq!(counts(&mut world), 0, "a lamp");
        world.set_sky(sky(2e-4, 99.0));
        assert_eq!(counts(&mut world), 0, "the Sun, a little");
        world.set_sky(sky(2e-3, 99.0));
        assert_eq!(counts(&mut world), 1, "the Sun, further");
        world.set_sky(sky(2e-3, 50.0));
        assert_eq!(counts(&mut world), 1, "a darker Sun");
        world.move_thing(other, Affine3A::from_translation(Vec3::X));
        assert_eq!(counts(&mut world), 1, "a thing");
    }
}
