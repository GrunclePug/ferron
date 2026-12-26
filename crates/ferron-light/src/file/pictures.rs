//! Pictures in a glTF file, and new ones for what our surfaces can't do by themselves: textures that are moved,
//! turned, mirrored or stretched against each other, and bumps with another height.

use std::io::Cursor;
use std::rc::Rc;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use glam::{Affine2, Mat2, Vec2, Vec3};
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use super::data::Data;
use super::json::{Material, Root, TextureOf};
use super::{FileError, Found, Notes, broken, ktx};
use crate::Picture;
use crate::bands::{from_srgb, to_srgb};

/// The most pixels on a side of a picture in a file.
const MOST_SIDE: u32 = 16_384;
/// The most pixels of all pictures together, as they are and as they get.
const MOST_PIXELS: u64 = 1 << 30;
/// The most pixels of all pictures that are made anew. The more there are, the coarser new ones get.
const MOST_BAKED: u64 = 1 << 28;

/// How a texture goes on beyond its edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wrap {
    Repeat,
    Mirror,
    Clamp,
}

impl Wrap {
    fn of(code: Option<u32>) -> Self {
        match code {
            Some(33_071) => Self::Clamp,
            Some(33_648) => Self::Mirror,
            _ => Self::Repeat,
        }
    }

    /// The pixel that one beyond the edges shows, and whether it is in a mirrored copy.
    fn pixel(self, at: i64, count: i64) -> (i64, bool) {
        match self {
            Self::Repeat => (at.rem_euclid(count), false),
            Self::Clamp => (at.clamp(0, count - 1), false),
            Self::Mirror => {
                let at = at.rem_euclid(2 * count);
                if at < count {
                    (at, false)
                } else {
                    (2 * count - 1 - at, true)
                }
            }
        }
    }
}

/// A texture as a material uses it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Texture {
    pub image: usize,
    /// The list of places that it uses.
    pub set: usize,
    /// From those places to those in the texture.
    pub place: Affine2,
    pub wrap: [Wrap; 2],
}

impl Texture {
    /// Whether it looks the same if it is repeated instead, for places in a box.
    pub fn repeats(&self, low: Vec2, high: Vec2) -> bool {
        let corners = [
            low,
            high,
            Vec2::new(low.x, high.y),
            Vec2::new(high.x, low.y),
        ]
        .map(|p| self.place.transform_point2(p));
        (0..2).all(|axis| {
            self.wrap[axis] == Wrap::Repeat
                || corners.iter().all(|p| (-0.001..=1.001).contains(&p[axis]))
        })
    }
}

/// What the numbers in a picture mean.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Use {
    /// Red, green and blue as on a screen.
    Colour,
    /// Just numbers.
    Numbers,
    /// Directions, with their height over that in the file.
    Bumps(f32),
    /// Directions on the surface in red and green, and a number in blue.
    Brush,
}

/// A part of the surface from which a new picture is made.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bake {
    pub low: Vec2,
    pub size: Vec2,
    pub texture: Texture,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Key {
    image: usize,
    kind: Use,
    bake: Option<Bake>,
}

/// All pictures of a file.
pub struct Gallery<'a> {
    root: &'a Root,
    data: Data,
    /// What was read. `None` for a kind of picture that can't be.
    read: Vec<Option<Option<Rc<Picture>>>>,
    made: Vec<Key>,
    pub pictures: Vec<Picture>,
    /// The most pixels on a side that the surfaces get.
    most: u32,
    pixels_left: AtomicU64,
    baked_left: u64,
}

impl<'a> Gallery<'a> {
    pub fn new(root: &'a Root, data: Data, most: u32) -> Self {
        Self {
            root,
            data,
            read: vec![None; root.images.len()],
            made: Vec::new(),
            pictures: Vec::new(),
            most: most.clamp(1, 4096),
            pixels_left: AtomicU64::new(MOST_PIXELS),
            baked_left: MOST_BAKED,
        }
    }

    /// Read the pictures of some materials with many threads, which takes most of the time that a file needs. What
    /// can't be read is left for [`Gallery::get`], which says why.
    pub fn read_ahead<'m>(&mut self, materials: impl Iterator<Item = &'m Material>) {
        let mut images: Vec<usize> = materials
            .flat_map(|material| {
                let metallic = &material.pbr_metallic_roughness;
                let clear = material.extensions.transmission.as_ref();
                let film = material.extensions.film.as_ref();
                let brush = material.extensions.brush.as_ref();
                [
                    metallic.base_color_texture.as_ref(),
                    metallic.metallic_roughness_texture.as_ref(),
                    material.normal_texture.as_ref(),
                    material.emissive_texture.as_ref(),
                    clear.and_then(|clear| clear.transmission_texture.as_ref()),
                    film.and_then(|film| film.iridescence_texture.as_ref()),
                    film.and_then(|film| film.iridescence_thickness_texture.as_ref()),
                    brush.and_then(|brush| brush.anisotropy_texture.as_ref()),
                ]
            })
            .flatten()
            .filter_map(|used| self.root.textures.get(used.index)?.picture())
            .filter(|image| self.read.get(*image).is_some_and(Option::is_none))
            .collect();
        images.sort_unstable();
        images.dedup();
        let mut fetched = Vec::new();
        for image in &images {
            let uri = self.root.images[*image].uri.as_ref();
            fetched.push(uri.and_then(|uri| self.data.fetch(uri, "").ok()));
        }
        let work: Vec<(usize, &[u8])> = images
            .iter()
            .zip(&fetched)
            .filter_map(|(image, fetched)| {
                let bytes = match (fetched, self.root.images[*image].buffer_view) {
                    (Some(bytes), _) => bytes,
                    (None, view) => self.data.view(self.root, view?, "").ok()?,
                };
                Some((*image, bytes))
            })
            .collect();
        let (next, left) = (AtomicUsize::new(0), &self.pixels_left);
        let reader = || {
            let mut found = Vec::new();
            while let Some((image, bytes)) = work.get(next.fetch_add(1, Ordering::Relaxed)) {
                if let Ok(Some(picture)) = decode(bytes, left, "") {
                    found.push((*image, picture));
                }
            }
            found
        };
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
        let found: Vec<(usize, Picture)> = std::thread::scope(|scope| {
            let readers: Vec<_> = (0..threads.min(work.len()))
                .map(|_| scope.spawn(reader))
                .collect();
            readers
                .into_iter()
                .flat_map(|reader| reader.join().expect("nothing in it panics"))
                .collect()
        });
        for (image, picture) in found {
            self.read[image] = Some(Some(Rc::new(picture)));
        }
    }

    /// The texture that a material names, or `None` if it is of a kind that can't be read.
    pub fn texture(
        &mut self,
        used: Option<&TextureOf>,
        place: &str,
        notes: &mut Notes,
    ) -> Found<Option<Texture>> {
        let Some(used) = used else {
            return Ok(None);
        };
        let Some(texture) = self.root.textures.get(used.index) else {
            return broken(place, format!("there is no texture {}", used.index));
        };
        let Some(image) = texture.picture() else {
            notes.add(format!(
                "{place}: a texture has no picture as PNG, JPEG or KTX2, so it is left out"
            ));
            return Ok(None);
        };
        let wrap = match texture.sampler {
            None => [Wrap::Repeat; 2],
            Some(i) => match self.root.samplers.get(i) {
                Some(sampler) => [Wrap::of(sampler.wrap_s), Wrap::of(sampler.wrap_t)],
                None => return broken(place, format!("there is no sampler {i}")),
            },
        };
        let mut found = Texture {
            image,
            set: used.tex_coord,
            place: Affine2::IDENTITY,
            wrap,
        };
        if let Some(transform) = &used.extensions.transform {
            let (sin, cos) = libm::sincosf(transform.rotation);
            // The formula in the standard turns the other way, but its words, its test model and
            // its viewer turn like this.
            let turn = Mat2::from_cols(Vec2::new(cos, -sin), Vec2::new(sin, cos));
            found.place = Affine2::from_mat2_translation(
                turn * Mat2::from_diagonal(Vec2::from(transform.scale)),
                Vec2::from(transform.offset),
            );
            if !found.place.is_finite() {
                return broken(place, "a texture is moved to nowhere");
            }
            found.set = transform.tex_coord.unwrap_or(found.set);
        }
        if self.get(image, notes)?.is_none() {
            return Ok(None);
        }
        Ok(Some(found))
    }

    /// A picture of the file.
    pub fn get(&mut self, image: usize, notes: &mut Notes) -> Found<Option<Rc<Picture>>> {
        let place = format!("picture {image}");
        let Some(old) = self.read.get(image) else {
            return broken(&place, "it isn't there");
        };
        if let Some(old) = old {
            return Ok(old.clone());
        }
        let source = &self.root.images[image];
        let fetched;
        let bytes = match (&source.uri, source.buffer_view) {
            (Some(uri), _) => {
                fetched = self.data.fetch(uri, &place)?;
                &fetched[..]
            }
            (None, Some(view)) => self.data.view(self.root, view, &place)?,
            (None, None) => return broken(&place, "it has neither a link nor bytes"),
        };
        let found = decode(bytes, &self.pixels_left, &place)?.map(Rc::new);
        if found.is_none() {
            notes.add(format!(
                "{place}: it is neither PNG nor JPEG nor KTX2, so it is left out"
            ));
        }
        self.read[image] = Some(found.clone());
        Ok(found)
    }

    /// The mean of a picture. Colours are in light, not as on a screen.
    pub fn mean(&mut self, image: usize, kind: Use, notes: &mut Notes) -> Found<[f32; 4]> {
        let Some(picture) = self.get(image, notes)? else {
            return Ok([1.0; 4]);
        };
        let mut sum = [0.0_f64; 4];
        for pixel in &picture.pixels {
            for (sum, part) in sum.iter_mut().zip(as_numbers(*pixel, kind)) {
                *sum += f64::from(part);
            }
        }
        Ok(sum.map(|sum| (sum / picture.pixels.len() as f64) as f32))
    }

    /// Put a picture into the world, and make it anew if it isn't right as it is. Returns its number.
    pub fn make(
        &mut self,
        image: usize,
        kind: Use,
        bake: Option<Bake>,
        notes: &mut Notes,
    ) -> Found<Option<usize>> {
        // The same height is the same picture.
        let kind = if kind == Use::Bumps(1.0) && bake.is_none() {
            Use::Numbers
        } else {
            kind
        };
        let key = Key { image, kind, bake };
        if let Some(old) = self.made.iter().position(|old| *old == key) {
            return Ok(Some(old));
        }
        let Some(source) = self.get(image, notes)? else {
            return Ok(None);
        };
        let fits = source.size.iter().all(|side| *side <= self.most);
        let mut size = match bake {
            None if fits && !matches!(kind, Use::Bumps(_)) => {
                take(&self.pixels_left, source.pixels.len() as u64)?;
                self.made.push(key);
                self.pictures.push((*source).clone());
                return Ok(Some(self.pictures.len() - 1));
            }
            None => source.size.map(|side| side.min(self.most)),
            Some(bake) => {
                // As many pixels as the picture has over this part, if there is room for them.
                let m = bake.texture.place.matrix2 * Mat2::from_diagonal(bake.size);
                [m.x_axis, m.y_axis].map(|side| {
                    let pixels = side * Vec2::new(source.size[0] as f32, source.size[1] as f32);
                    let wanted = libm::ceilf(pixels.length() - 0.01).max(1.0);
                    if wanted > 1.5 * self.most as f32 {
                        notes.add(format!(
                            "picture {image}: it is repeated many times in another way than others on the \
                             same surface, so it gets coarser"
                        ));
                    }
                    // Of hundreds of copies, only the mean is left.
                    if wanted > 16.0 * self.most as f32 {
                        1
                    } else {
                        wanted.min(self.most as f32) as u32
                    }
                })
            }
        };
        while u64::from(size[0]) * u64::from(size[1]) > self.baked_left / 8 && size != [1; 2] {
            size = size.map(|side| (side / 2).max(1));
        }
        let pixels = u64::from(size[0]) * u64::from(size[1]);
        self.baked_left = self.baked_left.saturating_sub(pixels);
        take(&self.pixels_left, pixels)?;
        self.made.push(key);
        self.pictures
            .push(paint(&source, size, kind, bake.as_ref()));
        Ok(Some(self.pictures.len() - 1))
    }
}

impl Gallery<'_> {
    /// Put how thick a film is into the last channel of a picture of how rough the surface is.
    pub fn with_film(&mut self, rough: Option<usize>, film: FilmPictures) -> Found<usize> {
        let [rough, thick, there] =
            [rough, film.thick, film.there].map(|i| i.map(|i| &self.pictures[i]));
        let size = std::array::from_fn(|i| {
            let sides = [rough, thick, there].map(|p| p.map_or(1, |picture| picture.size[i]));
            sides[0].max(sides[1]).max(sides[2])
        });
        take(&self.pixels_left, u64::from(size[0]) * u64::from(size[1]))?;
        let at = |picture, x, y| look(picture, [Wrap::Repeat; 2], Vec2::new(x, y), Use::Numbers);
        let made = Picture::from_fn(size, |x, y| {
            let [black, white] = film.parts;
            let is_there = there.is_none_or(|there| film.much * at(there, x, y)[0] >= 0.5);
            let part = match thick {
                _ if !is_there => 0.0,
                Some(thick) => black + (white - black) * at(thick, x, y)[1],
                None => white,
            };
            let [_, green, blue, _] = rough.map_or([1.0; 4], |rough| at(rough, x, y));
            [1.0, green, blue, part].map(|v| (v * 255.0 + 0.5) as u8)
        });
        // Nothing else asks for this one.
        self.made.push(Key {
            image: usize::MAX,
            kind: Use::Numbers,
            bake: None,
        });
        self.pictures.push(made);
        Ok(self.pictures.len() - 1)
    }
}

/// Where a thin film is, and how thick. All pictures are at the same places as that of how rough the surface is.
#[derive(Clone, Copy, Debug)]
pub struct FilmPictures {
    /// How much of the film there is, and a picture that has more of this in red. It is there from a half on.
    pub much: f32,
    pub there: Option<usize>,
    /// Which part of the most it has where this one is black in green, and where it is white.
    pub thick: Option<usize>,
    pub parts: [f32; 2],
}

/// Take pixels from those that are left.
fn take(left: &AtomicU64, pixels: u64) -> Found<()> {
    let less = |left: u64| left.checked_sub(pixels);
    match left.try_update(Ordering::Relaxed, Ordering::Relaxed, less) {
        Ok(_) => Ok(()),
        Err(_) => too_many(),
    }
}

fn too_many<T>() -> Found<T> {
    Err(FileError::TooLarge(format!(
        "its pictures have more than {MOST_PIXELS} pixels"
    )))
}

fn as_numbers(pixel: [u8; 4], kind: Use) -> [f32; 4] {
    static LIGHT: LazyLock<[f32; 256]> =
        LazyLock::new(|| std::array::from_fn(|i| from_srgb(i as u8)));
    let plain = |v: u8| f32::from(v) / 255.0;
    let light = |v: u8| LIGHT[usize::from(v)];
    let [r, g, b, a] = pixel;
    match kind {
        Use::Colour => [light(r), light(g), light(b), plain(a)],
        Use::Numbers => pixel.map(plain),
        Use::Bumps(_) => [r, g, b, a].map(|v| 2.0 * plain(v) - 1.0),
        Use::Brush => [
            2.0 * plain(r) - 1.0,
            2.0 * plain(g) - 1.0,
            plain(b),
            plain(a),
        ],
    }
}

/// Read a pixel, wherever it is.
fn pixel(source: &Picture, wrap: [Wrap; 2], x: i64, y: i64, kind: Use) -> [f32; 4] {
    let [wide, high] = source.size.map(i64::from);
    let ((x, over), (y, under)) = (wrap[0].pixel(x, wide), wrap[1].pixel(y, high));
    let mut found = as_numbers(source.pixels[(y * wide + x) as usize], kind);
    if matches!(kind, Use::Bumps(_) | Use::Brush) {
        // In a mirror, bumps lean the other way.
        if over {
            found[0] = -found[0];
        }
        if under {
            found[1] = -found[1];
        }
    }
    found
}

/// Look at a texture between its pixels.
pub fn look(source: &Picture, wrap: [Wrap; 2], at: Vec2, kind: Use) -> [f32; 4] {
    let size = Vec2::new(source.size[0] as f32, source.size[1] as f32);
    // Far away from the first copy, there is nothing between the pixels of floating point numbers anyway.
    let at = (at * size - 0.5).clamp(Vec2::splat(-1e9), Vec2::splat(1e9));
    let low = at.floor();
    let share = at - low;
    let (x, y) = (low.x as i64, low.y as i64);
    let mut sum = [0.0; 4];
    for (i, j, share) in [
        (0, 0, (1.0 - share.x) * (1.0 - share.y)),
        (1, 0, share.x * (1.0 - share.y)),
        (0, 1, (1.0 - share.x) * share.y),
        (1, 1, share.x * share.y),
    ] {
        if share > 0.0 {
            let found = pixel(source, wrap, x + i, y + j, kind);
            for (sum, part) in sum.iter_mut().zip(found) {
                *sum += part * share;
            }
        }
    }
    sum
}

/// A picture with half as many pixels on each side, for places that are far from each other.
fn half(source: &Picture, kind: Use) -> Picture {
    let [wide, high] = source.size;
    let size = source.size.map(|side| (side / 2).max(1));
    let pixels = (0..size[1])
        .flat_map(|y| (0..size[0]).map(move |x| (2 * x, 2 * y)))
        .map(|(x, y)| {
            let mut sum = [0.0; 4];
            for (i, j) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (x, y) = ((x + i).min(wide - 1), (y + j).min(high - 1));
                let pixel = source.pixels[y as usize * wide as usize + x as usize];
                for (sum, part) in sum.iter_mut().zip(as_numbers(pixel, kind)) {
                    *sum += part / 4.0;
                }
            }
            // Here, bumps stay as high as they are.
            let kind = if let Use::Bumps(_) = kind {
                Use::Bumps(1.0)
            } else {
                kind
            };
            as_bytes(sum, kind, Mat2::IDENTITY)
        })
        .collect();
    Picture { size, pixels }
}

/// Make a new picture.
fn paint(source: &Picture, size: [u32; 2], kind: Use, bake: Option<&Bake>) -> Picture {
    let (place, wrap) = match bake {
        Some(bake) => (
            bake.texture.place * Affine2::from_scale_angle_translation(bake.size, 0.0, bake.low),
            bake.texture.wrap,
        ),
        None => (Affine2::IDENTITY, [Wrap::Repeat; 2]),
    };
    // A direction in the texture is another one on the surface if the texture is turned or mirrored there.
    let back = {
        let unit = |v: Vec2| v.normalize_or_zero();
        let m = place.matrix2;
        Mat2::from_cols(unit(m.x_axis), unit(m.y_axis)).transpose()
    };
    let step = Vec2::new(1.0 / size[0] as f32, 1.0 / size[1] as f32);
    // How many pixels of the source are between two of the new picture.
    let far = |source: &Picture| {
        [place.matrix2.x_axis * step.x, place.matrix2.y_axis * step.y]
            .map(|side| (side * Vec2::new(source.size[0] as f32, source.size[1] as f32)).length())
    };
    let mut smaller;
    let mut source = source;
    while far(source).iter().all(|far| *far > 2.01) && source.size != [1; 2] {
        smaller = half(source, kind);
        source = &smaller;
    }
    let looks = far(source).map(|far| libm::ceilf(far - 0.01).clamp(1.0, 4.0) as u32);
    let row = |y: u32| {
        (0..size[0]).map(move |x| {
            let mut sum = [0.0; 4];
            for i in 0..looks[0] * looks[1] {
                let part = Vec2::new(
                    ((i % looks[0]) as f32 + 0.5) / looks[0] as f32,
                    ((i / looks[0]) as f32 + 0.5) / looks[1] as f32,
                );
                let at = (Vec2::new(x as f32, y as f32) + part) * step;
                let found = look(source, wrap, place.transform_point2(at), kind);
                for (sum, part) in sum.iter_mut().zip(found) {
                    *sum += part / (looks[0] * looks[1]) as f32;
                }
            }
            as_bytes(sum, kind, back)
        })
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8) as u32);
    let rows = size[1].div_ceil(threads).max(1);
    let pixels = std::thread::scope(|scope| {
        let parts: Vec<_> = (0..threads)
            .map(|i| (i * rows).min(size[1])..((i + 1) * rows).min(size[1]))
            .map(|part| scope.spawn(move || part.flat_map(row).collect::<Vec<_>>()))
            .collect();
        parts
            .into_iter()
            .flat_map(|part| part.join().expect("nothing in it panics"))
            .collect()
    });
    Picture { size, pixels }
}

fn as_bytes(numbers: [f32; 4], kind: Use, back: Mat2) -> [u8; 4] {
    let plain = |v: f32| libm::roundf(v.clamp(0.0, 1.0) * 255.0) as u8;
    let [r, g, b, a] = numbers;
    match kind {
        Use::Colour => [to_srgb(r), to_srgb(g), to_srgb(b), plain(a)],
        Use::Numbers => numbers.map(plain),
        Use::Bumps(height) => {
            // Green is up, and places go down.
            let across = back * Vec2::new(r, -g) * height;
            let normal = Vec3::new(across.x, -across.y, b.max(1e-3)).normalize_or(Vec3::Z);
            let half = |v: f32| plain(v / 2.0 + 0.5);
            [half(normal.x), half(normal.y), half(normal.z), 255]
        }
        Use::Brush => {
            let across = back * Vec2::new(r, -g);
            [across.x / 2.0 + 0.5, 0.5 - across.y / 2.0, b, a].map(plain)
        }
    }
}

/// Read the bytes of a picture, and take its pixels from those that are left. `None` is a kind that isn't known.
fn decode(bytes: &[u8], left: &AtomicU64, place: &str) -> Found<Option<Picture>> {
    let picture = if bytes.starts_with(b"\x89PNG") {
        decode_png(bytes, left, place)?
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        decode_jpeg(bytes, left, place)?
    } else if bytes.starts_with(&ktx::MAGIC) {
        let wrong = |what: &str| FileError::Broken {
            place: place.to_owned(),
            what: what.to_owned(),
        };
        check_size(ktx::size(bytes).map_err(wrong)?, left, place)?;
        ktx::read(bytes).map_err(wrong)?
    } else {
        return Ok(None);
    };
    let [wide, high] = picture.size;
    if picture.pixels.len() as u64 != u64::from(wide) * u64::from(high) {
        return broken(place, "it doesn't have all of its pixels");
    }
    Ok(Some(picture))
}

fn check_size(size: [u32; 2], left: &AtomicU64, place: &str) -> Found<()> {
    let [wide, high] = size;
    if wide == 0 || high == 0 {
        return broken(place, "it has no pixels");
    }
    if wide.max(high) > MOST_SIDE {
        return Err(FileError::TooLarge(format!(
            "{place} has {wide}x{high} pixels, and {MOST_SIDE} is the most for a side"
        )));
    }
    take(left, u64::from(wide) * u64::from(high))
}

fn decode_png(bytes: &[u8], left: &AtomicU64, place: &str) -> Found<Picture> {
    let wrong = |why: png::DecodingError| FileError::Broken {
        place: place.to_owned(),
        what: why.to_string(),
    };
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    decoder.set_ignore_text_chunk(true);
    let info = decoder.read_header_info().map_err(wrong)?;
    let size = [info.width, info.height];
    check_size(size, left, place)?;
    let mut reader = decoder.read_info().map_err(wrong)?;
    let Some(length) = reader.output_buffer_size() else {
        return too_many();
    };
    let mut found = vec![0; length];
    let info = reader.next_frame(&mut found).map_err(wrong)?;
    let found = &found[..info.buffer_size().min(found.len())];
    let pixels: Vec<[u8; 4]> = match info.color_type {
        png::ColorType::Grayscale => found.iter().map(|v| [*v, *v, *v, 255]).collect(),
        png::ColorType::GrayscaleAlpha => found
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| [p[0], p[0], p[0], p[1]])
            .collect(),
        png::ColorType::Rgb => found
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| [p[0], p[1], p[2], 255])
            .collect(),
        png::ColorType::Rgba => found.as_chunks::<4>().0.to_vec(),
        png::ColorType::Indexed => return broken(place, "its colours are numbers in a list"),
    };
    Ok(Picture { size, pixels })
}

fn decode_jpeg(bytes: &[u8], left: &AtomicU64, place: &str) -> Found<Picture> {
    let wrong = |why: zune_jpeg::errors::DecodeErrors| FileError::Broken {
        place: place.to_owned(),
        what: why.to_string(),
    };
    let options = DecoderOptions::default()
        .set_max_width(MOST_SIDE as usize)
        .set_max_height(MOST_SIDE as usize)
        .jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(Cursor::new(bytes), options);
    decoder.decode_headers().map_err(wrong)?;
    let Some(info) = decoder.info() else {
        return broken(place, "it has no header");
    };
    let size = [u32::from(info.width), u32::from(info.height)];
    check_size(size, left, place)?;
    let found = decoder.decode().map_err(wrong)?;
    let pixels = found
        .as_chunks::<3>()
        .0
        .iter()
        .map(|[r, g, b]| [*r, *g, *b, 255])
        .collect();
    Ok(Picture { size, pixels })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn textures_go_on_beyond_their_edges() {
        for (wrap, want) in [
            (Wrap::Repeat, [1, 2, 0, 1, 2, 0, 1]),
            (Wrap::Clamp, [0, 0, 0, 1, 2, 2, 2]),
            (Wrap::Mirror, [1, 0, 0, 1, 2, 2, 1]),
        ] {
            let found: Vec<i64> = (-2..5).map(|at| wrap.pixel(at, 3).0).collect();
            assert_eq!(found, want, "{wrap:?}");
        }
    }

    /// Bumps that lean to the right of a texture lean elsewhere on a surface where it is turned.
    #[test]
    fn bumps_turn_with_their_picture() {
        let lean = Picture::from_fn([4, 4], |_, _| [218, 128, 218, 255]);
        let texture = Texture {
            image: 0,
            set: 0,
            // To the right on the surface is down in the texture.
            place: Affine2::from_mat2(Mat2::from_cols(Vec2::Y, Vec2::NEG_X)),
            wrap: [Wrap::Repeat; 2],
        };
        let bake = Bake {
            low: Vec2::ZERO,
            size: Vec2::ONE,
            texture,
        };
        let turned = paint(&lean, [4, 4], Use::Bumps(1.0), Some(&bake));
        // To the right in the texture is up on the surface.
        for pixel in turned.pixels {
            let [r, g, b, _] = pixel.map(i32::from);
            assert!(
                (r - 128).abs() < 3 && (g - 218).abs() < 3 && (b - 218).abs() < 3,
                "{pixel:?}"
            );
        }
        let lower = paint(&lean, [4, 4], Use::Bumps(0.5), None);
        assert!(lower.pixels[0][0] < 190, "{:?}", lower.pixels[0]);
    }

    #[test]
    fn broken_pictures_are_refused() {
        let left = AtomicU64::new(1 << 20);
        assert!(matches!(decode(b"RIFF....WEBP", &left, "x"), Ok(None)));
        for bytes in [&b"\x89PNG\r\n\x1a\nnothing"[..], b"\xff\xd8\xff\xe0nothing"] {
            assert!(decode(bytes, &left, "x").is_err());
        }
    }

    /// A picture with all kinds of blocks of UASTC, and one with ETC1S. The PNGs are what the program that made the
    /// files (Basis Universal) reads from them.
    #[test]
    fn packed_blocks_are_read() {
        let read = |bytes: &[u8]| {
            let left = AtomicU64::new(64 * 64);
            let read = decode(bytes, &left, "it").expect("it is fine");
            (read.expect("it is known"), left.into_inner())
        };
        for (name, packed, plain) in [
            (
                "UASTC",
                &include_bytes!("../../tests/files/uastc.ktx2")[..],
                &include_bytes!("../../tests/files/uastc.png")[..],
            ),
            (
                "ETC1S",
                include_bytes!("../../tests/files/etc1s.ktx2"),
                include_bytes!("../../tests/files/etc1s.png"),
            ),
        ] {
            let (found, left) = read(packed);
            assert_eq!((found.size, left), ([64, 64], 0), "{name}");
            assert!(found.pixels == read(plain).0.pixels, "{name}");
            assert!(matches!(
                decode(packed, &AtomicU64::new(64 * 63), "it"),
                Err(FileError::TooLarge(_))
            ));
        }
    }
}
