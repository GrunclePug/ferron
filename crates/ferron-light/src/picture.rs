//! Pictures on surfaces, and how the graphics card gets them.
//!
//! Shaders can only choose among the layers of one texture, and all layers have the same size and format.
//! So there are five stacks of square pictures with sizes from 256 to 4096, for colours, for pairs of
//! numbers and for single ones, and each picture goes to the stacks that fit.

use std::sync::Arc;

use ferron_gpu::GpuContext;

use crate::LightError;
use crate::matter::{Matter, MatterPictures, Pictures};
use pack::{Kind, Packer, Target, can_pack};

mod pack;
#[cfg(test)]
mod tests;

/// A picture for a surface, with rows from the top.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    /// Pixels in a row, and rows.
    pub size: [u32; 2],
    /// Red, green, blue and one more number for each pixel. What they mean depends on where the
    /// picture is used: see [`Pictures`].
    pub pixels: Vec<[u8; 4]>,
}

impl Picture {
    /// One that comes from a formula: `pixel` gets the middle of each pixel, from 0 to 1.
    pub fn from_fn(size: [u32; 2], pixel: impl Fn(f32, f32) -> [u8; 4]) -> Self {
        let [wide, high] = size;
        let pixels = (0..high)
            .flat_map(|y| (0..wide).map(move |x| (x, y)))
            .map(|(x, y)| {
                pixel(
                    (x as f32 + 0.5) / wide as f32,
                    (y as f32 + 0.5) / high as f32,
                )
            })
            .collect();
        Self { size, pixels }
    }

    /// Small bumps from heights in parts of the width of the picture, which is repeated.
    pub fn bumps(size: u32, height: impl Fn(f32, f32) -> f32) -> Self {
        let step = 1.0 / size as f32;
        Self::from_fn([size; 2], |x, y| {
            let right = height(x + step, y) - height(x - step, y);
            let down = height(x, y + step) - height(x, y - step);
            let normal = glam::Vec3::new(-right, down, 2.0 * step).normalize();
            let byte = |v: f32| (v * 127.5 + 128.0).clamp(0.0, 255.0) as u8;
            [byte(normal.x), byte(normal.y), byte(normal.z), 255]
        })
    }

    pub(crate) fn check(&self) -> Result<(), LightError> {
        let [wide, high] = self.size;
        if wide == 0 || high == 0 || self.pixels.len() != wide as usize * high as usize {
            return Err(LightError::Picture(format!(
                "{wide}x{high} pixels, but {} colours",
                self.pixels.len()
            )));
        }
        Ok(())
    }
}

/// A picture of a world, and what is in it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Shown {
    /// Without pixels when the world has forgotten them.
    pub picture: Arc<Picture>,
    /// Whether some pixels have less than all of the third or fourth number.
    less: [bool; 2],
}

impl Shown {
    pub fn new(picture: Arc<Picture>) -> Result<Self, LightError> {
        picture.check()?;
        let less = [2, 3].map(|i| picture.pixels.iter().any(|p| p[i] < 255));
        Ok(Self { picture, less })
    }

    /// Keep only its size.
    pub fn forget(&mut self) {
        self.picture = Arc::new(Picture {
            size: self.picture.size,
            pixels: vec![],
        });
    }
}

/// Sizes of the stacks.
pub(crate) const SIZES: [u32; 5] = [256, 512, 1024, 2048, 4096];
/// All of them, for each kind of numbers.
pub(crate) const STACKS: usize = Kind::ALL.len() * SIZES.len();
/// No picture.
pub(crate) const NONE: u32 = u32::MAX;

/// What layers are made from a picture. The numbers are those in `pack.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Recipe {
    /// A colour, or light that is given off, in bands.
    Colour,
    /// How rough it is, and how much metal.
    Surface,
    /// Only how rough it is.
    Rough,
    /// How solid it is.
    Solid,
    /// How thick a film is.
    Film,
    /// Which way the surface looks, and how much rougher its bumps make it when they are too small to see.
    Bumps,
    /// Which way it is brushed, and how much.
    Brush,
}

impl Recipe {
    /// As in `pack.wgsl`.
    fn number(self) -> u32 {
        match self {
            Self::Colour => 0,
            Self::Surface | Self::Rough => 1,
            Self::Solid => 2,
            Self::Film => 3,
            Self::Bumps => 4,
            Self::Brush => 5,
        }
    }

    fn kinds(self) -> &'static [Kind] {
        match self {
            Self::Colour => &[Kind::Colours],
            Self::Surface | Self::Brush => &[Kind::Pairs],
            Self::Rough | Self::Solid | Self::Film => &[Kind::Singles],
            Self::Bumps => &[Kind::Pairs, Kind::Singles],
        }
    }
}

/// A picture that the card gets.
struct Order {
    picture: usize,
    recipe: Recipe,
    /// Which of [`SIZES`] it has.
    size: usize,
    /// Its place for each of its kinds: a layer below the bits for [`SIZES`] and those for the kind.
    places: [u32; 2],
}

/// Which layers the materials need, and the textures with them.
pub(crate) struct Layers {
    orders: Vec<Order>,
    /// Layers in each stack, as in `textures`.
    counts: [u32; STACKS],
    /// How many of the orders are in the textures.
    done: usize,
    /// All sizes for colours, then for pairs of numbers, then for single ones.
    textures: [wgpu::Texture; STACKS],
}

impl Layers {
    pub fn new(gpu: &GpuContext) -> Self {
        Self {
            orders: vec![],
            counts: [0; STACKS],
            done: 0,
            // A stack without pictures is as small as it can be.
            textures: std::array::from_fn(|i| stack(gpu, i, 4, 1)),
        }
    }

    /// Where the pictures of a material are.
    pub fn of(&mut self, matter: &Matter, pictures: &[Shown]) -> MatterPictures {
        let Pictures {
            colour,
            surface,
            bumps,
            glow,
            brush,
        } = matter.pictures;
        let number = |id: crate::PictureId| id.0 as usize;
        let mut made = MatterPictures::NONE;
        let mut place = |picture, recipe| self.place(picture, recipe, pictures);
        if let Some(i) = colour.map(number) {
            made.colour = place(i, Recipe::Colour)[0];
            if (matter.cut > 0.0 || matter.sheer.is_some()) && pictures[i].less[1] {
                made.solid = place(i, Recipe::Solid)[0];
            }
        }
        if let Some(i) = surface.map(number) {
            // Without any metal, a number for it changes nothing.
            let has_metal = matter.metal > 0.0 && pictures[i].less[0];
            let recipe = if has_metal {
                Recipe::Surface
            } else {
                Recipe::Rough
            };
            made.surface = place(i, recipe)[0];
            if matter.film.is_some() && pictures[i].less[1] {
                made.film = place(i, Recipe::Film)[0];
            }
        }
        if let Some(i) = bumps.map(number) {
            [made.bumps, made.spread] = place(i, Recipe::Bumps);
        }
        if let Some(i) = glow.map(number) {
            made.glow = place(i, Recipe::Colour)[0];
        }
        if let Some(i) = brush.map(number) {
            made.brush = place(i, Recipe::Brush)[0];
        }
        made
    }

    fn place(&mut self, picture: usize, recipe: Recipe, pictures: &[Shown]) -> [u32; 2] {
        let same = |order: &&Order| order.picture == picture && order.recipe == recipe;
        if let Some(order) = self.orders.iter().find(same) {
            return order.places;
        }
        let largest = pictures[picture].picture.size.into_iter().max();
        let size = SIZES
            .iter()
            .position(|side| Some(*side) >= largest)
            .unwrap_or(SIZES.len() - 1);
        let mut places = [NONE; 2];
        for (i, kind) in recipe.kinds().iter().enumerate() {
            // The second one is only for pictures from afar, so half the size is enough.
            let size = size.saturating_sub(i);
            let count = &mut self.counts[*kind as usize * SIZES.len() + size];
            places[i] = (*kind as u32) << 20 | (size as u32) << 16 | *count;
            *count += 1;
        }
        self.orders.push(Order {
            picture,
            recipe,
            size,
            places,
        });
        places
    }

    /// Bring new pictures to the textures. Returns whether some textures are new, and need other views.
    pub fn bring(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        pictures: &[Shown],
    ) -> Result<bool, LightError> {
        let orders = &self.orders[self.done..];
        if orders.is_empty() {
            return Ok(false);
        }
        let most = gpu
            .device
            .limits()
            .max_texture_array_layers
            .min(u32::from(u16::MAX));
        if let Some(count) = self.counts.iter().find(|count| **count > most) {
            return Err(LightError::Picture(format!(
                "{count} pictures of one size, but the device takes {most}"
            )));
        }
        let gone = |order: &&Order| pictures[order.picture].picture.pixels.is_empty();
        if let Some(order) = orders.iter().find(gone) {
            return Err(LightError::Picture(format!(
                "the world has forgotten the pixels of picture {}",
                order.picture
            )));
        }
        let mut anew = false;
        for (i, texture) in self.textures.iter_mut().enumerate() {
            let count = self.counts[i];
            let side = SIZES[i % SIZES.len()];
            let had = if texture.width() == side {
                texture.depth_or_array_layers()
            } else {
                0
            };
            if count <= had {
                continue;
            }
            // Some more if there have been some already, so that this doesn't happen again soon.
            let new = stack(gpu, i, side, (count + had / 4).min(most));
            let block = new.format().block_dimensions().0;
            for level in 0..if had > 0 { new.mip_level_count() } else { 0 } {
                let part = |texture| wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: level,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                };
                encoder.copy_texture_to_texture(
                    part(texture),
                    part(&new),
                    wgpu::Extent3d {
                        width: (side >> level).next_multiple_of(block),
                        height: (side >> level).next_multiple_of(block),
                        depth_or_array_layers: had,
                    },
                );
            }
            *texture = new;
            anew = true;
        }

        let mut packer = Packer::new(gpu, can_pack(gpu));
        for order in orders {
            let mut targets = Vec::with_capacity(2);
            for (kind, place) in order.recipe.kinds().iter().zip(order.places) {
                let size = (place >> 16 & 15) as usize;
                targets.push(Target {
                    texture: &self.textures[*kind as usize * SIZES.len() + size],
                    layer: place & 0xffff,
                    kind: *kind,
                    skip: (order.size - size) as u32,
                });
            }
            let picture = &pictures[order.picture].picture;
            packer.bring(gpu, order.recipe, picture, SIZES[order.size], &targets)?;
        }
        self.done = self.orders.len();
        Ok(anew)
    }

    /// Bytes on the graphics card.
    pub fn bytes(&self) -> u64 {
        self.textures.iter().map(bytes).sum()
    }

    pub fn views(&self) -> [wgpu::TextureView; STACKS] {
        self.textures.each_ref().map(|texture| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        })
    }
}

/// Bytes of a texture with all of its sizes.
fn bytes(texture: &wgpu::Texture) -> u64 {
    let format = texture.format();
    let block = format.block_dimensions().0;
    let each = u64::from(format.block_copy_size(None).unwrap_or(0));
    (0..texture.mip_level_count())
        .map(|level| u64::from((texture.width() >> level).div_ceil(block)).pow(2) * each)
        .sum::<u64>()
        * u64::from(texture.depth_or_array_layers())
}

/// An empty stack of pictures.
fn stack(gpu: &GpuContext, number: usize, side: u32, layers: u32) -> wgpu::Texture {
    let kind = Kind::ALL[number / SIZES.len()];
    texture(gpu, kind, can_pack(gpu), side, layers)
}

fn texture(gpu: &GpuContext, kind: Kind, packed: bool, side: u32, layers: u32) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("light-pictures"),
        size: wgpu::Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: layers,
        },
        mip_level_count: side.ilog2() + 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: kind.format(packed),
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}
