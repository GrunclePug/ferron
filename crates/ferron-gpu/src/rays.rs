//! Finding what a ray meets, among very many things.
//!
//! [`Rays`] holds things as boxes around shapes that a shader has formulas for, or as triangles, and
//! many copies of either. There are three [`Way`]s to search them, which give the same answers: with
//! the ray tracing hardware of a graphics card, with a tree of boxes in a buffer, and by trying
//! everything.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt as _;

use crate::{GpuContext, GpuError};

/// How to search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    /// Try everything. The reference for the others, and fast enough for a few things.
    Plain,
    /// Walk down a tree of boxes that was built on the processor.
    Tree,
    /// Use the ray tracing hardware, through the ray queries of `wgpu`. The device needs
    /// [`Rays::FEATURES`].
    Hardware,
}

impl Way {
    /// The hardware if the device was made with it, and the tree otherwise.
    pub fn best(gpu: &GpuContext) -> Self {
        if gpu.device.features().contains(Rays::FEATURES) {
            Self::Hardware
        } else {
            Self::Tree
        }
    }
}

/// A box whose sides are along the axes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Bounds {
    pub low: [f32; 3],
    pub high: [f32; 3],
}

const _: () = assert!(size_of::<Bounds>() == 24);

impl Bounds {
    /// Holds nothing. Everything that is added makes it larger.
    pub const NOTHING: Self = Self {
        low: [f32::INFINITY; 3],
        high: [f32::NEG_INFINITY; 3],
    };

    /// The smallest box around both.
    pub fn with(self, other: Self) -> Self {
        Self {
            low: std::array::from_fn(|i| self.low[i].min(other.low[i])),
            high: std::array::from_fn(|i| self.high[i].max(other.high[i])),
        }
    }

    /// The smallest box around some points.
    pub fn around(points: impl IntoIterator<Item = [f32; 3]>) -> Self {
        points.into_iter().fold(Self::NOTHING, |all, point| {
            all.with(Self {
                low: point,
                high: point,
            })
        })
    }

    /// A bit larger on each side, so that rounding never makes a ray miss what is in it.
    fn padded(self) -> Self {
        let reach = |i: usize| self.low[i].abs().max(self.high[i].abs());
        let pad = (0..3).map(reach).fold(0.0, f32::max) * 1e-6;
        Self {
            low: self.low.map(|v| v - pad),
            high: self.high.map(|v| v + pad),
        }
    }

    /// A number that grows with the chance that a ray meets it.
    fn surface(&self) -> f32 {
        let [x, y, z]: [f32; 3] = std::array::from_fn(|i| (self.high[i] - self.low[i]).max(0.0));
        x * y + y * z + z * x
    }

    fn middle(&self, axis: usize) -> f32 {
        0.5 * (self.low[axis] + self.high[axis])
    }
}

/// Something that [`Rays`] can have many copies of.
#[derive(Clone, Copy, Debug)]
pub enum Form<'a> {
    /// Boxes around shapes. The shader says where a ray meets the shape in each of them.
    Boxes(&'a [Bounds]),
    /// Triangles, each by the numbers of its three corners.
    Triangles {
        corners: &'a [[f32; 3]],
        faces: &'a [[u32; 3]],
    },
}

/// A copy of a [`Form`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed {
    /// Which form.
    pub form: u32,
    /// Three rows of a matrix that turns, stretches and moves the form to its place in the world.
    pub place: [f32; 12],
    /// A bit for each kind of thing that this is. A ray can look for some kinds only.
    pub kinds: u8,
}

impl Placed {
    /// No copy at all. It keeps a number for one that may come later.
    pub const NOWHERE: Self = Self {
        form: 0,
        place: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        kinds: 0,
    };

    /// A form that stays where it is, of all kinds.
    pub fn still(form: u32) -> Self {
        Self {
            form,
            kinds: u8::MAX,
            ..Self::NOWHERE
        }
    }

    /// Where a point of the form is in the world.
    fn point(&self, [x, y, z]: [f32; 3]) -> [f32; 3] {
        let row = |r: usize| &self.place[4 * r..4 * r + 4];
        std::array::from_fn(|r| row(r)[0] * x + row(r)[1] * y + row(r)[2] * z + row(r)[3])
    }

    /// A box in the world around the copy of a form with these bounds.
    fn bounds(&self, form: &Bounds) -> Bounds {
        let corner = |i: usize| {
            std::array::from_fn(|axis| {
                if i >> axis & 1 == 1 {
                    form.high[axis]
                } else {
                    form.low[axis]
                }
            })
        };
        Bounds::around((0..8).map(|i| self.point(corner(i)))).padded()
    }

    /// The matrix that takes the world to the form, by rows.
    fn inverse(&self) -> [[f32; 4]; 3] {
        let m = |r: usize, c: usize| f64::from(self.place[4 * r + c]);
        let minor = |r: usize, c: usize| {
            let (r1, r2, c1, c2) = ((r + 1) % 3, (r + 2) % 3, (c + 1) % 3, (c + 2) % 3);
            m(r1, c1) * m(r2, c2) - m(r1, c2) * m(r2, c1)
        };
        let whole: f64 = (0..3).map(|c| m(0, c) * minor(0, c)).sum();
        std::array::from_fn(|r| {
            let part: [f64; 3] = std::array::from_fn(|c| minor(c, r) / whole);
            let back: f64 = (0..3).map(|c| part[c] * m(c, 3)).sum();
            [part[0], part[1], part[2], -back].map(|v| v as f32)
        })
    }
}

/// `Branch` in `rays.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct Branch {
    low: [f32; 3],
    /// The first of two branches next to each other, or the first part of a leaf.
    first: u32,
    high: [f32; 3],
    /// Parts in a leaf. 0 for a branch.
    count: u32,
}

const _: () = assert!(size_of::<Branch>() == 32);

/// `Placing` in `rays.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Placing {
    to_form: [[f32; 4]; 3],
    /// Where the tree of the form begins.
    root: u32,
    /// Where its parts are in the order.
    parts: u32,
    count: u32,
    /// The first bit is set for triangles. The kinds of the copy come from bit 8 on.
    flags: u32,
}

const _: () = assert!(size_of::<Placing>() == 64);

/// `Face` in `rays.wgsl`: a triangle in the order of the tree.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Face {
    corner: [f32; 3],
    number: u32,
    side: [f32; 3],
    _pad: f32,
    other_side: [f32; 3],
    _pad2: f32,
}

const _: () = assert!(size_of::<Face>() == 48);

/// Deepest tree that the shader can walk.
const DEEPEST: usize = 40;
/// Boxes that are compared for each cut.
const BINS: usize = 16;
/// Most parts in a leaf.
const LEAF: usize = 2;

/// A tree of boxes over some parts, with the order that its leaves have them in.
#[derive(Clone, Debug, Default)]
struct Tree {
    branches: Vec<Branch>,
    order: Vec<u32>,
}

impl Tree {
    /// Cut the parts in two where that makes the smallest boxes, over and over (the surface area
    /// heuristic with bins, Wald 2007).
    fn new(parts: &[Bounds]) -> Self {
        let mut tree = Self {
            branches: vec![Branch::zeroed()],
            order: (0..parts.len() as u32).collect(),
        };
        let mut open = vec![(0_usize, 0_usize, parts.len(), 1_usize)];
        while let Some((branch, from, to, depth)) = open.pop() {
            let whole = tree.order[from..to]
                .iter()
                .fold(Bounds::NOTHING, |all, &part| all.with(parts[part as usize]));
            let cut = if to - from <= LEAF || depth >= DEEPEST {
                None
            } else {
                Some(tree.cut(parts, from, to))
            };
            let [first, count] = match cut {
                None => [from, to - from],
                Some(middle) => {
                    let next = tree.branches.len();
                    tree.branches.extend([Branch::zeroed(); 2]);
                    open.push((next + 1, middle, to, depth + 1));
                    open.push((next, from, middle, depth + 1));
                    [next, 0]
                }
            };
            tree.branches[branch] = Branch {
                low: whole.low,
                first: first as u32,
                high: whole.high,
                count: count as u32,
            };
        }
        tree
    }

    /// One leaf with everything.
    fn flat(parts: &[Bounds]) -> Self {
        let whole = parts
            .iter()
            .fold(Bounds::NOTHING, |all, &part| all.with(part));
        Self {
            branches: vec![Branch {
                low: whole.low,
                first: 0,
                high: whole.high,
                count: parts.len() as u32,
            }],
            order: (0..parts.len() as u32).collect(),
        }
    }

    /// Over the copies that are somewhere. The order is as long as `placed`, however many there are.
    fn over(placed: &[Placed], forms: &[Bounds]) -> Self {
        let mut there: Vec<u32> = (0..placed.len() as u32)
            .filter(|&i| placed[i as usize].kinds != 0)
            .collect();
        let mut bounds: Vec<Bounds> = there
            .iter()
            .map(|&i| placed[i as usize].bounds(&forms[placed[i as usize].form as usize]))
            .collect();
        if there.is_empty() {
            // A tree can't be empty, but this one is out of reach, and its copy is of no kind.
            there.push(0);
            bounds.push(Bounds {
                low: [1e30; 3],
                high: [1e30; 3],
            });
        }
        let mut tree = Self::new(&bounds);
        for number in &mut tree.order {
            *number = there[*number as usize];
        }
        tree.order.resize(placed.len(), 0);
        tree
    }

    /// Sort the parts into two sides, and say where the second one starts.
    fn cut(&mut self, parts: &[Bounds], from: usize, to: usize) -> usize {
        let order = &mut self.order[from..to];
        let middles = Bounds::around(
            order
                .iter()
                .map(|&part| std::array::from_fn(|axis| parts[part as usize].middle(axis))),
        );
        let bin = |axis: usize, part: u32| {
            let (low, high) = (middles.low[axis], middles.high[axis]);
            let along = (parts[part as usize].middle(axis) - low) / (high - low);
            ((along * BINS as f32) as usize).min(BINS - 1)
        };
        let mut best: Option<(f32, usize, usize)> = None;
        for axis in (0..3).filter(|&axis| middles.high[axis] > middles.low[axis]) {
            let mut bins = [(Bounds::NOTHING, 0_u32); BINS];
            for &part in order.iter() {
                let (all, count) = &mut bins[bin(axis, part)];
                *all = all.with(parts[part as usize]);
                *count += 1;
            }
            // What the second side costs for each place of the cut.
            let mut above = [0.0; BINS];
            let (mut all, mut count) = (Bounds::NOTHING, 0);
            for i in (1..BINS).rev() {
                all = all.with(bins[i].0);
                count += bins[i].1;
                above[i] = all.surface() * count as f32;
            }
            let (mut all, mut count) = (Bounds::NOTHING, 0);
            for i in 1..BINS {
                all = all.with(bins[i - 1].0);
                count += bins[i - 1].1;
                let cost = all.surface() * count as f32 + above[i];
                if count > 0
                    && (count as usize) < order.len()
                    && best.is_none_or(|(least, ..)| cost < least)
                {
                    best = Some((cost, axis, i));
                }
            }
        }
        let Some((_, axis, at)) = best else {
            // All of them have the same middle.
            return from + order.len() / 2;
        };
        // Both sides keep their order, so that the tree doesn't depend on the sort.
        let (below, above): (Vec<u32>, Vec<u32>) =
            order.iter().partition(|&&part| bin(axis, part) < at);
        order[..below.len()].copy_from_slice(&below);
        order[below.len()..].copy_from_slice(&above);
        from + below.len()
    }

    /// Fit the boxes to parts that have moved, and keep who is next to whom.
    fn refit(&mut self, parts: &[Bounds]) {
        // Branches come after the one that they belong to.
        for i in (0..self.branches.len()).rev() {
            let Branch { first, count, .. } = self.branches[i];
            let (first, count) = (first as usize, count as usize);
            let whole = if count == 0 {
                let [a, b] = [first, first + 1].map(|j| Bounds {
                    low: self.branches[j].low,
                    high: self.branches[j].high,
                });
                a.with(b)
            } else {
                self.order[first..first + count]
                    .iter()
                    .fold(Bounds::NOTHING, |all, &part| all.with(parts[part as usize]))
            };
            self.branches[i].low = whole.low;
            self.branches[i].high = whole.high;
        }
    }
}

/// A form with its tree, on the processor.
struct Grown {
    triangles: Option<Vec<[u32; 3]>>,
    tree: Tree,
    /// Where its branches and parts are among those of all forms.
    root: usize,
    parts: usize,
}

/// What the hardware needs.
struct Hardware {
    top: wgpu::Tlas,
    forms: Vec<Bottom>,
}

/// One form for the hardware.
struct Bottom {
    blas: wgpu::Blas,
    corners: wgpu::Buffer,
    faces: Option<wgpu::Buffer>,
    /// Parts and corners.
    sizes: [u32; 2],
}

/// Things for rays to meet.
///
/// The shader gets two functions from [`Rays::source`], and [`Rays::bind_group`] has their buffers:
///
/// ```wgsl
/// // What a ray meets first between two distances. `distance` is -1 if there is nothing.
/// fn first_met(start: vec3<f32>, along: vec3<f32>, nearest: f32, furthest: f32) -> Met
/// // Whether there is anything at all.
/// fn anything_met(start: vec3<f32>, along: vec3<f32>, nearest: f32, furthest: f32) -> bool
/// // The same among copies that have at least one of some `kinds`.
/// fn first_met_of(kinds: u32, start: vec3<f32>, along: vec3<f32>, nearest: f32, furthest: f32) -> Met
/// fn anything_met_of(kinds: u32, start: vec3<f32>, along: vec3<f32>, nearest: f32, furthest: f32) -> bool
///
/// struct Met { distance: f32, placed: u32, part: u32, across: vec2<f32> }
/// ```
///
/// `placed` is the number of the copy, `part` that of the box or triangle in its form, and `across`
/// says where in a triangle: how much the second and third corner count. `along` can have any length,
/// and distances are counted in it. For boxes, the shader has to have a function that says where a ray
/// meets the shape in one of them, in the coordinates of the form, or returns -1:
///
/// ```wgsl
/// fn meet(placed: u32, part: u32, start: vec3<f32>, along: vec3<f32>, nearest: f32, furthest: f32) -> f32
/// ```
///
/// If two are equally far away, the one with the lower numbers counts, however the search is done.
///
/// The shader has up to four storage buffers from this. A single form that stays where it is needs only
/// two for boxes, or three for triangles.
pub struct Rays {
    way: Way,
    /// One form that stays where it is, which needs no copies.
    single: bool,
    forms: Vec<Grown>,
    placed: Vec<Placed>,
    /// Of each form in its own coordinates.
    bounds: Vec<Bounds>,
    /// The tree over the copies, which comes first in the buffer.
    top: Tree,
    branches: wgpu::Buffer,
    order: wgpu::Buffer,
    faces: wgpu::Buffer,
    placings: wgpu::Buffer,
    hardware: Option<Hardware>,
}

impl Rays {
    /// What a device needs for [`Way::Hardware`]. `wgpu` counts it as an experiment, so a program
    /// can only ask for it with `unsafe` code, or through a library that does.
    pub const FEATURES: wgpu::Features = wgpu::Features::EXPERIMENTAL_RAY_QUERY;

    /// For shaders whose things are all triangles.
    pub const NO_SHAPES: &str = "fn meet(placed: u32, part: u32, start: vec3<f32>, \
         along: vec3<f32>, nearest: f32, furthest: f32) -> f32 { return -1.0; }\n";

    /// Add what [`Way::Hardware`] needs to the limits of a device.
    pub fn hardware_limits(limits: wgpu::Limits) -> wgpu::Limits {
        limits.using_minimum_supported_acceleration_structure_values()
    }

    /// Prepare to search `placed` copies of `forms`.
    ///
    /// With [`Way::Hardware`], this submits work to build what the hardware walks through.
    ///
    /// # Errors
    ///
    /// If there is nothing to meet, a copy or a face names something that isn't there, a number isn't
    /// finite, or the device can't search in this way.
    pub fn new(
        gpu: &GpuContext,
        way: Way,
        forms: &[Form<'_>],
        placed: &[Placed],
    ) -> Result<Self, GpuError> {
        if way == Way::Hardware && !gpu.device.features().contains(Self::FEATURES) {
            return Err(GpuError::Unsupported(
                "it was made without ray queries".to_owned(),
            ));
        }
        let mut grown = vec![];
        let (mut branches, mut order, mut faces) = (vec![], vec![], vec![]);
        let mut bounds = vec![];
        for form in forms {
            let parts = parts_of(form)?;
            let tree = if way == Way::Hardware {
                // It makes a tree of its own.
                Tree::flat(&parts)
            } else {
                Tree::new(&parts)
            };
            bounds.push(Bounds {
                low: tree.branches[0].low,
                high: tree.branches[0].high,
            });
            grown.push(Grown {
                triangles: match form {
                    Form::Boxes(_) => None,
                    Form::Triangles { faces, .. } => Some(faces.to_vec()),
                },
                root: branches.len(),
                parts: order.len(),
                tree,
            });
            let tree = &grown[grown.len() - 1].tree;
            branches.extend_from_slice(&tree.branches);
            order.extend_from_slice(&tree.order);
            faces.resize(order.len(), Face::zeroed());
            if let Form::Triangles { corners, faces: by } = form {
                let first = order.len() - by.len();
                fill_faces(&mut faces[first..], corners, by, &tree.order);
            }
        }
        check_placed(placed, grown.len())?;
        let top = Tree::over(placed, &bounds);
        // The tree over the copies can have another number of branches after they moved.
        let room = 2 * placed.len();
        for form in &mut grown {
            form.root += room;
        }
        let mut all = vec![Branch::zeroed(); room];
        all[..top.branches.len()].copy_from_slice(&top.branches);
        all.extend(branches);
        let mut all_order = top.order.clone();
        all_order.extend(order);
        let buffer = |label, contents: &[u8]| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                })
        };
        let placings = placings_of(placed, &grown);
        let mut rays = Self {
            way,
            single: placed == [Placed::still(0)],
            branches: buffer("rays-branches", bytemuck::cast_slice(&all)),
            order: buffer("rays-order", bytemuck::cast_slice(&all_order)),
            faces: buffer("rays-faces", bytemuck::cast_slice(&faces)),
            placings: buffer("rays-placings", bytemuck::cast_slice(&placings)),
            forms: grown,
            placed: placed.to_vec(),
            bounds,
            top,
            hardware: None,
        };
        if way == Way::Hardware {
            let hardware = Hardware::new(gpu, forms, placed)?;
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let all: Vec<usize> = (0..forms.len()).collect();
            hardware.build(&mut encoder, &all);
            gpu.queue.submit(Some(encoder.finish()));
            rays.hardware = Some(hardware);
        }
        Ok(rays)
    }

    /// How it searches.
    pub fn way(&self) -> Way {
        self.way
    }

    fn has_triangles(&self) -> bool {
        self.forms.iter().any(|form| form.triangles.is_some())
    }

    /// WGSL to put in front of a shader, whose buffers are in bind group `group`. A shader for the
    /// hardware has to begin with this.
    pub fn source(&self, group: u32) -> String {
        // What a scene doesn't have needn't be in its shader.
        let boxes = self.forms.iter().any(|form| form.triangles.is_none());
        let triangles = self.has_triangles();
        let mut source = String::new();
        if self.way == Way::Hardware {
            source += "enable wgpu_ray_query;\n";
        }
        source += &format!(
            "const RAYS_SINGLE = {};\nconst RAYS_BOXES = {boxes};\n\
             const RAYS_TRIANGLES = {triangles};\nconst RAYS_DEEPEST = {DEEPEST}u;\n\
             const RAYS_COUNT = {}u;\n",
            self.single,
            self.forms[0].tree.order.len()
        );
        source += include_str!("shaders/rays.wgsl");
        source += if self.single {
            include_str!("shaders/rays_single.wgsl")
        } else {
            include_str!("shaders/rays_copies.wgsl")
        };
        if self.way != Way::Hardware {
            source += if triangles {
                include_str!("shaders/rays_faces.wgsl")
            } else {
                "fn rays_triangle(found: ptr<function, Met>, face: u32, ray: RayInForm, \
                 nearest: f32, reach: f32) {}\n"
            };
            source += include_str!("shaders/rays_part.wgsl");
        }
        source += match self.way {
            Way::Plain => include_str!("shaders/rays_plain.wgsl"),
            Way::Tree => include_str!("shaders/rays_tree.wgsl"),
            Way::Hardware => include_str!("shaders/rays_hardware.wgsl"),
        };
        source += include_str!("shaders/rays_ends.wgsl");
        source.replace("RAYS_GROUP", &group.to_string())
    }

    /// The bindings that [`Rays::source`] uses, for programs that describe the layout of their pipelines.
    pub fn layout(&self, gpu: &GpuContext) -> wgpu::BindGroupLayout {
        let mut entries: Vec<_> = self
            .buffers()
            .map(|(binding, _)| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        if self.hardware.is_some() {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::AccelerationStructure {
                    vertex_return: false,
                },
                count: None,
            });
        }
        gpu.device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("rays"),
                entries: &entries,
            })
    }

    /// The buffers that the shader sees, with their numbers.
    fn buffers(&self) -> impl Iterator<Item = (u32, &wgpu::Buffer)> {
        let all = [&self.placings, &self.branches, &self.order, &self.faces];
        (0..).zip(all).filter(|(binding, _)| match binding {
            0 => !self.single,
            1 => self.way == Way::Tree,
            // The hardware has its own tree.
            2 => self.way != Way::Hardware,
            _ => self.way != Way::Hardware && self.has_triangles(),
        })
    }

    /// The buffers of [`Rays::source`] for a pipeline whose shader has one of the two functions.
    pub fn bind_group(
        &self,
        gpu: &GpuContext,
        pipeline: &wgpu::ComputePipeline,
        group: u32,
    ) -> wgpu::BindGroup {
        self.group(gpu, &pipeline.get_bind_group_layout(group))
    }

    /// The same for a layout from [`Rays::layout`].
    pub fn group(&self, gpu: &GpuContext, layout: &wgpu::BindGroupLayout) -> wgpu::BindGroup {
        let mut entries: Vec<_> = self
            .buffers()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        if let Some(hardware) = &self.hardware {
            entries.push(wgpu::BindGroupEntry {
                binding: 4,
                resource: hardware.top.as_binding(),
            });
        }
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rays"),
            layout,
            entries: &entries,
        })
    }

    /// Record that a form has changed its shape. It must have as many parts as before, and triangles
    /// have to have the same corners. Searching gets slower if parts move far from their neighbours,
    /// because those stay together. Bind groups stay valid.
    ///
    /// # Errors
    ///
    /// If the form isn't there or has changed too much, or a number isn't finite.
    pub fn refit(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        number: usize,
        form: &Form<'_>,
    ) -> Result<(), GpuError> {
        let parts = parts_of(form)?;
        let wrong = |what: &str| Err(GpuError::Unsupported(what.to_owned()));
        let Some(grown) = self.forms.get_mut(number) else {
            return wrong("there is no such form");
        };
        if grown.tree.order.len() != parts.len() {
            return wrong("a form can't get more or fewer parts");
        }
        match (form, &grown.triangles) {
            (Form::Boxes(_), None) => {}
            (Form::Triangles { faces, corners }, Some(old)) if *faces == old.as_slice() => {
                let mut changed = vec![Face::zeroed(); faces.len()];
                fill_faces(&mut changed, corners, faces, &grown.tree.order);
                gpu.record_write_at(encoder, &self.faces, grown.parts, &changed);
            }
            _ => return wrong("a form has to keep its triangles"),
        }
        grown.tree.refit(&parts);
        gpu.record_write_at(encoder, &self.branches, grown.root, &grown.tree.branches);
        self.bounds[number] = Bounds {
            low: grown.tree.branches[0].low,
            high: grown.tree.branches[0].high,
        };
        self.write_top(gpu, encoder);
        if let Some(hardware) = &self.hardware {
            hardware.write(gpu, encoder, number, form);
            hardware.build(encoder, &[number]);
        }
        Ok(())
    }

    /// Record that the copies are somewhere else now. There must be as many as before. Bind groups
    /// stay valid.
    ///
    /// # Errors
    ///
    /// If there are more or fewer, or one names a form that isn't there. A single form that began as
    /// [`Placed::still`] has to stay, because the shader doesn't look where it is.
    pub fn place(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        placed: &[Placed],
    ) -> Result<(), GpuError> {
        check_placed(placed, self.forms.len())?;
        if placed.len() != self.placed.len() {
            return Err(GpuError::Unsupported(
                "the number of copies can't change".to_owned(),
            ));
        }
        if self.single && placed != self.placed.as_slice() {
            return Err(GpuError::Unsupported(
                "a single form that began at its own place stays there".to_owned(),
            ));
        }
        self.placed.copy_from_slice(placed);
        gpu.record_write(encoder, &self.placings, &placings_of(placed, &self.forms));
        self.write_top(gpu, encoder);
        if let Some(hardware) = &mut self.hardware {
            hardware.place(placed);
            hardware.build(encoder, &[]);
        }
        Ok(())
    }

    /// Make the tree over the copies again.
    fn write_top(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        self.top = Tree::over(&self.placed, &self.bounds);
        gpu.record_write(encoder, &self.branches, &self.top.branches);
        gpu.record_write(encoder, &self.order, &self.top.order);
    }
}

/// A box around each part of a form.
fn parts_of(form: &Form<'_>) -> Result<Vec<Bounds>, GpuError> {
    let parts: Vec<Bounds> = match form {
        Form::Boxes(boxes) => boxes.iter().map(|part| part.padded()).collect(),
        Form::Triangles { corners, faces } => faces
            .iter()
            .map(|face| {
                let corner = |&i: &u32| corners.get(i as usize).copied();
                let three: Option<Vec<_>> = face.iter().map(corner).collect();
                three.map(|three| Bounds::around(three).padded())
            })
            .collect::<Option<_>>()
            .ok_or_else(|| {
                GpuError::Unsupported("a triangle has a corner that isn't there".to_owned())
            })?,
    };
    let good = |part: &Bounds| {
        (0..3).all(|i| {
            part.low[i].is_finite() && part.high[i].is_finite() && part.low[i] <= part.high[i]
        })
    };
    if parts.is_empty() || !parts.iter().all(good) {
        return Err(GpuError::Unsupported(
            "a form needs parts with finite sizes".to_owned(),
        ));
    }
    Ok(parts)
}

fn check_placed(placed: &[Placed], forms: usize) -> Result<(), GpuError> {
    let good = |copy: &Placed| {
        if copy.kinds == 0 {
            return true;
        }
        (copy.form as usize) < forms
            && copy.inverse().iter().flatten().all(|v| v.is_finite())
            && copy.place.iter().all(|v| v.is_finite())
    };
    if placed.is_empty() || !placed.iter().all(good) {
        return Err(GpuError::Unsupported(
            "there have to be copies of forms that exist, with a size".to_owned(),
        ));
    }
    Ok(())
}

fn placings_of(placed: &[Placed], forms: &[Grown]) -> Vec<Placing> {
    placed
        .iter()
        .map(|copy| {
            let form = &forms[copy.form as usize];
            Placing {
                to_form: copy.inverse(),
                root: form.root as u32,
                parts: form.parts as u32,
                count: form.tree.order.len() as u32,
                flags: u32::from(form.triangles.is_some()) | u32::from(copy.kinds) << 8,
            }
        })
        .collect()
}

/// Write triangles in the order of a tree.
fn fill_faces(faces: &mut [Face], corners: &[[f32; 3]], by: &[[u32; 3]], order: &[u32]) {
    for (face, &number) in faces.iter_mut().zip(order) {
        let [a, b, c] = by[number as usize].map(|i| corners[i as usize]);
        *face = Face {
            corner: a,
            number,
            side: std::array::from_fn(|i| b[i] - a[i]),
            _pad: 0.0,
            other_side: std::array::from_fn(|i| c[i] - a[i]),
            _pad2: 0.0,
        };
    }
}

impl Hardware {
    fn new(gpu: &GpuContext, forms: &[Form<'_>], placed: &[Placed]) -> Result<Self, GpuError> {
        let limits = gpu.device.limits();
        /// A copy has 24 bits for its number.
        const NUMBERS: u32 = 1 << 24;
        let most = forms
            .iter()
            .map(|form| match form {
                Form::Boxes(boxes) => boxes.len(),
                Form::Triangles { faces, .. } => faces.len(),
            })
            .max()
            .unwrap_or(0);
        if most > limits.max_blas_primitive_count as usize
            || placed.len() > limits.max_tlas_instance_count.min(NUMBERS) as usize
        {
            return Err(GpuError::Unsupported(format!(
                "its hardware takes up to {} parts in a form and {} copies",
                limits.max_blas_primitive_count,
                limits.max_tlas_instance_count.min(NUMBERS)
            )));
        }
        let forms: Vec<Bottom> = forms.iter().map(|form| Bottom::new(gpu, form)).collect();
        let top = gpu.device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("rays"),
            max_instances: placed.len() as u32,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        let mut hardware = Self { top, forms };
        hardware.place(placed);
        Ok(hardware)
    }

    fn place(&mut self, placed: &[Placed]) {
        for (i, copy) in placed.iter().enumerate() {
            self.top[i] = (copy.kinds != 0).then(|| {
                let form = &self.forms[copy.form as usize].blas;
                wgpu::TlasInstance::new(form, copy.place, i as u32, copy.kinds)
            });
        }
    }

    /// New places for the parts of a form.
    fn write(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        number: usize,
        form: &Form<'_>,
    ) {
        let corners = &self.forms[number].corners;
        match form {
            Form::Boxes(boxes) => {
                let boxes: Vec<Bounds> = boxes.iter().map(|part| part.padded()).collect();
                gpu.record_write(encoder, corners, &boxes);
            }
            Form::Triangles { corners: moved, .. } => gpu.record_write(encoder, corners, moved),
        }
    }

    /// Build some of the forms and then the tree over all copies.
    fn build(&self, encoder: &mut wgpu::CommandEncoder, forms: &[usize]) {
        let sizes: Vec<_> = forms.iter().map(|&i| self.forms[i].size()).collect();
        let entries: Vec<_> = forms
            .iter()
            .zip(&sizes)
            .map(|(&i, size)| wgpu::BlasBuildEntry {
                blas: &self.forms[i].blas,
                geometry: self.forms[i].geometry(size),
            })
            .collect();
        encoder.build_acceleration_structures(&entries, [&self.top]);
    }
}

/// How large a [`Bottom`] is, for `wgpu`.
enum Size {
    Boxes(wgpu::BlasAABBGeometrySizeDescriptor),
    Triangles(wgpu::BlasTriangleGeometrySizeDescriptor),
}

impl Bottom {
    fn new(gpu: &GpuContext, form: &Form<'_>) -> Self {
        let buffer = |label, contents: &[u8]| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage: wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_DST,
                })
        };
        let (corners, faces, sizes) = match form {
            Form::Boxes(boxes) => {
                let boxes: Vec<Bounds> = boxes.iter().map(|part| part.padded()).collect();
                let count = boxes.len() as u32;
                let boxes = buffer("rays-boxes", bytemuck::cast_slice(&boxes));
                (boxes, None, [count, 0])
            }
            Form::Triangles { corners, faces } => (
                buffer("rays-corners", bytemuck::cast_slice(corners)),
                Some(buffer("rays-triangles", bytemuck::cast_slice(faces))),
                [faces.len() as u32, corners.len() as u32],
            ),
        };
        let size = size_of_form(sizes);
        let descriptors = match size {
            Size::Boxes(size) => wgpu::BlasGeometrySizeDescriptors::AABBs {
                descriptors: vec![size],
            },
            Size::Triangles(size) => wgpu::BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![size],
            },
        };
        let blas = gpu.device.create_blas(
            &wgpu::CreateBlasDescriptor {
                label: Some("rays"),
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
                    | wgpu::AccelerationStructureFlags::ALLOW_UPDATE,
                update_mode: wgpu::AccelerationStructureUpdateMode::PreferUpdate,
            },
            descriptors,
        );
        Self {
            blas,
            corners,
            faces,
            sizes,
        }
    }

    fn size(&self) -> Size {
        size_of_form(self.sizes)
    }

    fn geometry<'a>(&'a self, size: &'a Size) -> wgpu::BlasGeometries<'a> {
        match size {
            Size::Boxes(size) => {
                wgpu::BlasGeometries::AabbGeometries(vec![wgpu::BlasAabbGeometry {
                    size,
                    stride: size_of::<Bounds>() as u64,
                    aabb_buffer: &self.corners,
                    primitive_offset: 0,
                }])
            }
            Size::Triangles(size) => {
                wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                    size,
                    vertex_buffer: &self.corners,
                    first_vertex: 0,
                    vertex_stride: 12,
                    index_buffer: self.faces.as_ref(),
                    first_index: Some(0),
                    transform_buffer: None,
                    transform_buffer_offset: None,
                }])
            }
        }
    }
}

/// From the numbers of parts and corners. Boxes have no corners.
fn size_of_form([parts, corners]: [u32; 2]) -> Size {
    if corners == 0 {
        Size::Boxes(wgpu::BlasAABBGeometrySizeDescriptor {
            primitive_count: parts,
            flags: wgpu::AccelerationStructureGeometryFlags::empty(),
        })
    } else {
        Size::Triangles(wgpu::BlasTriangleGeometrySizeDescriptor {
            vertex_format: wgpu::VertexFormat::Float32x3,
            vertex_count: corners,
            index_format: Some(wgpu::IndexFormat::Uint32),
            index_count: Some(3 * parts),
            // Nothing in a shader decides about a triangle, so the hardware needn't ask.
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        })
    }
}
