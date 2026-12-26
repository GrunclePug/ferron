//! Pictures on surfaces, and how the graphics card gets them.
//!
//! Shaders can only choose among the layers of one texture, and all layers have the same size. So
//! there are five stacks of square pictures with sizes from 256 to 4096, once for colours and once for
//! numbers, and each picture goes to the stack that fits.

use ferron_gpu::GpuContext;

use crate::LightError;
use crate::bands::{Bands, from_srgb, to_srgb};
use crate::matter::{Matter, Pictures};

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

/// Sizes of the stacks.
pub(crate) const SIZES: [u32; 5] = [256, 512, 1024, 2048, 4096];
/// No picture.
pub(crate) const NONE: u32 = u32::MAX;

/// A square picture made of floating point numbers.
struct Square {
    side: u32,
    pixels: Vec<[f32; 4]>,
}

impl Square {
    /// Sample a function of the place from 0 to 1.
    fn new(side: u32, at: impl Fn(f32, f32) -> [f32; 4]) -> Self {
        let place = |i: u32| (i as f32 + 0.5) / side as f32;
        Self {
            side,
            pixels: (0..side)
                .flat_map(|y| (0..side).map(move |x| (x, y)))
                .map(|(x, y)| at(place(x), place(y)))
                .collect(),
        }
    }

    /// Averages of 2x2 pixels.
    fn half(&self) -> Self {
        let side = self.side / 2;
        let old = |x: u32, y: u32| self.pixels[(y * self.side + x) as usize];
        let pixels = (0..side)
            .flat_map(|y| (0..side).map(move |x| (2 * x, 2 * y)))
            .map(|(x, y)| {
                let four = [old(x, y), old(x + 1, y), old(x, y + 1), old(x + 1, y + 1)];
                std::array::from_fn(|i| four.iter().map(|p| p[i]).sum::<f32>() / 4.0)
            })
            .collect();
        Self { side, pixels }
    }
}

/// A pixel of a picture that is repeated, between its neighbours.
fn sample<const N: usize>(
    picture: &Picture,
    [u, v]: [f32; 2],
    of: impl Fn([u8; 4]) -> [f32; N],
) -> [f32; N] {
    let [wide, high] = picture.size.map(|s| s as i64);
    let (x, y) = (u * wide as f32 - 0.5, v * high as f32 - 0.5);
    let (left, top) = (libm::floorf(x), libm::floorf(y));
    let (dx, dy) = (x - left, y - top);
    let mut sum = [0.0; N];
    for (i, j, share) in [
        (0, 0, (1.0 - dx) * (1.0 - dy)),
        (1, 0, dx * (1.0 - dy)),
        (0, 1, (1.0 - dx) * dy),
        (1, 1, dx * dy),
    ] {
        if share > 0.0 {
            let column = (left as i64 + i).rem_euclid(wide);
            let row = (top as i64 + j).rem_euclid(high);
            let pixel = of(picture.pixels[(row * wide + column) as usize]);
            for (sum, part) in sum.iter_mut().zip(pixel) {
                *sum += part * share;
            }
        }
    }
    sum
}

/// What a layer is made from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Recipe {
    /// Bands of a colour.
    Colour(usize),
    /// Light that is given off, in bands.
    Glow(usize),
    /// How solid it is from one picture, how rough and how much metal from another.
    Surface {
        solid: Option<usize>,
        surface: Option<usize>,
    },
    Bumps(usize),
    /// Which way it is brushed, and how much.
    Brush(usize),
}

impl Recipe {
    /// Whether it goes to the stacks for colours.
    fn is_colour(self) -> bool {
        matches!(self, Self::Colour(_) | Self::Glow(_))
    }

    fn sources(self) -> [Option<usize>; 2] {
        match self {
            Self::Colour(i) | Self::Glow(i) | Self::Bumps(i) | Self::Brush(i) => [Some(i), None],
            Self::Surface { solid, surface } => [solid, surface],
        }
    }
}

/// Which layers the materials need, and the textures with them.
pub(crate) struct Layers {
    recipes: Vec<(Recipe, u32)>,
    /// Layers in each stack, first for colours.
    counts: [[u32; SIZES.len()]; 2],
    /// How many of the recipes are in the textures.
    done: usize,
    /// The first five are for colours, the others for numbers.
    textures: [wgpu::Texture; 2 * SIZES.len()],
}

impl Layers {
    pub fn new(gpu: &GpuContext) -> Self {
        Self {
            recipes: vec![],
            counts: [[0; SIZES.len()]; 2],
            done: 0,
            // A stack without pictures is as small as it can be.
            textures: std::array::from_fn(|i| stack(gpu, i, 1, 1)),
        }
    }

    /// Where the pictures of a material are: colour, surface, bumps, glow and brushing.
    pub fn of(&mut self, matter: &Matter, pictures: &[Picture]) -> [u32; 5] {
        let Pictures {
            colour,
            surface,
            bumps,
            glow,
            brush,
        } = matter.pictures;
        let number = |id: crate::PictureId| id.0 as usize;
        let solid = colour.map(number).filter(|i| {
            (matter.cut > 0.0 || matter.sheer.is_some())
                && pictures[*i].pixels.iter().any(|p| p[3] < 255)
        });
        let surface = surface.map(number);
        [
            colour.map(|id| Recipe::Colour(number(id))),
            (solid.is_some() || surface.is_some()).then_some(Recipe::Surface { solid, surface }),
            bumps.map(|id| Recipe::Bumps(number(id))),
            glow.map(|id| Recipe::Glow(number(id))),
            brush.map(|id| Recipe::Brush(number(id))),
        ]
        .map(|recipe| recipe.map_or(NONE, |recipe| self.place(recipe, pictures)))
    }

    fn place(&mut self, recipe: Recipe, pictures: &[Picture]) -> u32 {
        if let Some((_, place)) = self.recipes.iter().find(|(old, _)| *old == recipe) {
            return *place;
        }
        let largest = recipe
            .sources()
            .iter()
            .flatten()
            .flat_map(|i| pictures[*i].size)
            .max()
            .unwrap_or(1);
        let stack = SIZES
            .iter()
            .position(|side| *side >= largest)
            .unwrap_or(SIZES.len() - 1);
        let count = &mut self.counts[usize::from(!recipe.is_colour())][stack];
        let place = (stack as u32) << 16 | *count;
        *count += 1;
        self.recipes.push((recipe, place));
        place
    }

    /// Bring new pictures to the textures. Returns whether some textures are new, and need other views.
    pub fn bring(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        pictures: &[Picture],
    ) -> Result<bool, LightError> {
        let most = gpu.device.limits().max_texture_array_layers;
        if let Some(count) = self.counts.iter().flatten().find(|count| **count > most) {
            return Err(LightError::Picture(format!(
                "{count} pictures of one size, but the device takes {most}"
            )));
        }
        let mut anew = false;
        for (i, texture) in self.textures.iter_mut().enumerate() {
            let count = self.counts[i / SIZES.len()][i % SIZES.len()];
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
                        width: side >> level,
                        height: side >> level,
                        depth_or_array_layers: had,
                    },
                );
            }
            *texture = new;
            anew = true;
        }

        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        for some in self.recipes[self.done..].chunks(threads) {
            let made: Vec<Vec<Vec<[u8; 4]>>> = std::thread::scope(|scope| {
                let workers: Vec<_> = some
                    .iter()
                    .map(|(recipe, place)| {
                        let side = SIZES[(place >> 16) as usize];
                        scope.spawn(move || levels(*recipe, side, pictures))
                    })
                    .collect();
                workers
                    .into_iter()
                    .map(|worker| worker.join().expect("it only counts"))
                    .collect()
            });
            for ((recipe, place), levels) in some.iter().zip(made) {
                let kind = usize::from(!recipe.is_colour());
                let texture = &self.textures[kind * SIZES.len() + (place >> 16) as usize];
                for (level, bytes) in (0..).zip(levels) {
                    let side = texture.width() >> level;
                    gpu.queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture,
                            mip_level: level,
                            origin: wgpu::Origin3d {
                                x: 0,
                                y: 0,
                                z: place & 0xffff,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        bytemuck::cast_slice(&bytes),
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(4 * side),
                            rows_per_image: Some(side),
                        },
                        wgpu::Extent3d {
                            width: side,
                            height: side,
                            depth_or_array_layers: 1,
                        },
                    );
                }
            }
        }
        self.done = self.recipes.len();
        Ok(anew)
    }

    pub fn views(&self) -> [wgpu::TextureView; 2 * SIZES.len()] {
        self.textures.each_ref().map(|texture| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        })
    }
}

/// An empty stack of pictures. The first five are for colours, the others for numbers.
fn stack(gpu: &GpuContext, number: usize, side: u32, layers: u32) -> wgpu::Texture {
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
        format: if number < SIZES.len() {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        },
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

/// A layer in full size, then in half of that, and so on.
fn levels(recipe: Recipe, side: u32, pictures: &[Picture]) -> Vec<Vec<[u8; 4]>> {
    let mut square = square(recipe, side, pictures);
    let mut levels = vec![bytes(recipe, &square)];
    while square.side > 1 {
        square = square.half();
        levels.push(bytes(recipe, &square));
    }
    levels
}

/// The numbers of a layer in full size.
fn square(recipe: Recipe, side: u32, pictures: &[Picture]) -> Square {
    let linear: Vec<f32> = (0..=255).map(from_srgb).collect();
    let light = |p: [u8; 4]| [p[0], p[1], p[2]].map(|v| linear[v as usize]);
    let part = |v: u8| f32::from(v) / 255.0;
    let signed = |v: u8| (f32::from(v) - 128.0) / 127.0;
    match recipe {
        Recipe::Colour(i) => Square::new(side, |x, y| {
            Bands::of_colour(sample(&pictures[i], [x, y], light)).0
        }),
        Recipe::Glow(i) => Square::new(side, |x, y| {
            // The colour of white light belongs to the material, so this is a part of it.
            Bands::of_colour(sample(&pictures[i], [x, y], light)).0
        }),
        Recipe::Surface { solid, surface } => Square::new(side, |x, y| {
            let solid = solid.map_or([1.0], |i| sample(&pictures[i], [x, y], |p| [part(p[3])]));
            let [rough, metal, film] = surface.map_or([1.0; 3], |i| {
                sample(&pictures[i], [x, y], |p| [p[1], p[2], p[3]].map(part))
            });
            // Averages of the square say how wide the light spreads.
            [solid[0], rough * rough, metal, film]
        }),
        Recipe::Bumps(i) => Square::new(side, |x, y| {
            let n = sample(&pictures[i], [x, y], |p| [p[0], p[1], p[2]].map(signed));
            let n = glam::Vec3::from(n).normalize_or(glam::Vec3::Z);
            [n.x, n.y, n.z, 1.0]
        }),
        Recipe::Brush(i) => Square::new(side, |x, y| {
            // As long as it is strong, so that a mean of many directions is weak.
            let [x, y, much] = sample(&pictures[i], [x, y], |p| {
                [signed(p[0]), signed(p[1]), part(p[2])]
            });
            let along = glam::Vec2::new(x, y).normalize_or_zero() * much;
            [along.x, along.y, 0.0, 1.0]
        }),
    }
}

/// How the texture stores them.
fn bytes(recipe: Recipe, square: &Square) -> Vec<[u8; 4]> {
    let byte = |v: f32| (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
    square
        .pixels
        .iter()
        .map(|p| match recipe {
            // The card turns three of the channels into light by itself. The last one stays as it is.
            // It gets the band that the eye sees least.
            Recipe::Colour(_) | Recipe::Glow(_) => {
                [to_srgb(p[1]), to_srgb(p[2]), to_srgb(p[3]), byte(p[0])]
            }
            Recipe::Surface { .. } => [byte(p[0]), byte(libm::sqrtf(p[1])), byte(p[2]), byte(p[3])],
            Recipe::Brush(_) => {
                let along = glam::Vec2::new(p[0], p[1]);
                let way = along.normalize_or_zero() * 0.5 + 0.5;
                [byte(way.x), byte(way.y), byte(along.length()), 255]
            }
            Recipe::Bumps(_) => {
                // Normals that point in many directions have a short average. From far away, that is a
                // rougher surface (Toksvig 2005): this is how much is added to the square of its
                // roughness, as the root.
                let n = glam::Vec3::new(p[0], p[1], p[2]);
                let length = n.length().clamp(1e-3, 1.0);
                let n = n / length;
                let spread = (1.0 - length) / length;
                [
                    byte(n.x * 0.5 + 0.5),
                    byte(n.y * 0.5 + 0.5),
                    byte(n.z * 0.5 + 0.5),
                    byte(libm::sqrtf(spread.min(1.0))),
                ]
            }
        })
        .collect()
}
