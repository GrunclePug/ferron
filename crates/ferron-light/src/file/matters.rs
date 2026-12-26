//! From the materials of a glTF file to ours.
//!
//! Both describe the same surfaces: matte with some shine, metals, and clear matter. What ours can't show gets as
//! close as it can, and a note says so.

use glam::{Affine2, Vec2};

use super::json::Material;
use super::pictures::{Bake, Gallery, Texture, Use, look};
use super::{Found, Notes};
use crate::{Bands, Matter, Picture, PictureId, Pictures};

/// Where the corners of all shapes with one material are in pictures: a box for each list of places.
pub type Uses = [Option<(Vec2, Vec2)>; 4];

/// A material, before it is known on what shape it is.
pub struct Look {
    pub matter: Matter,
    /// Some triangles have this instead, where a picture says so.
    pub marked: Option<Marked>,
    /// The list of places that its pictures use, and what to do with them.
    pub set: usize,
    pub place: Affine2,
    /// Both sides are the same.
    pub double: bool,
    /// How thick clear matter is. 0 for sheets.
    pub thick: f32,
    /// Nothing of it can be seen.
    pub gone: bool,
    name: String,
}

/// A picture that tells two materials apart.
pub struct Marked {
    texture: Texture,
    picture: std::rc::Rc<Picture>,
    channel: usize,
    pub matter: Matter,
}

impl Marked {
    pub fn set(&self) -> usize {
        self.texture.set
    }

    /// Whether a triangle has the second material.
    pub fn holds(&self, corners: [Vec2; 3]) -> bool {
        let [a, b, c] = corners;
        let middle = (a + b + c) / 3.0;
        let sum: f32 = [
            middle,
            (a + middle) / 2.0,
            (b + middle) / 2.0,
            (c + middle) / 2.0,
        ]
        .map(|at| {
            let at = self.texture.place.transform_point2(at);
            look(&self.picture, self.texture.wrap, at, Use::Numbers)[self.channel]
        })
        .iter()
        .sum();
        sum > 2.0
    }
}

fn part(v: f32) -> f32 {
    if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) }
}

fn colour(rgb: [f32; 3]) -> Bands {
    Bands::of_colour(rgb.map(part))
}

/// How much a smooth surface reflects straight back, and the bend that does so.
fn bend_of(reflects: f32) -> f32 {
    let root = libm::sqrtf(reflects.clamp(0.0, 0.9));
    (1.0 + root) / (1.0 - root)
}

fn reflects(bend: f32) -> f32 {
    let root = (bend - 1.0) / (bend + 1.0);
    root * root
}

/// `glow` is the luminance of light that is 1 in the file.
pub fn look_of(
    material: &Material,
    index: usize,
    uses: &Uses,
    glow: f32,
    gallery: &mut Gallery,
    notes: &mut Notes,
) -> Found<Look> {
    let name = if material.name.is_empty() {
        format!("material {index}")
    } else {
        let name: String = material.name.chars().take(80).collect();
        format!("material {index} ({name})")
    };
    let metallic = &material.pbr_metallic_roughness;
    let more = &material.extensions;
    // Occlusion isn't among them: light finds its way by itself here, and the standard says to ignore it then.
    let mut textures = [
        gallery.texture(metallic.base_color_texture.as_ref(), &name, notes)?,
        gallery.texture(metallic.metallic_roughness_texture.as_ref(), &name, notes)?,
        gallery.texture(material.normal_texture.as_ref(), &name, notes)?,
        gallery.texture(material.emissive_texture.as_ref(), &name, notes)?,
    ];

    let [r, g, b, solid] = metallic.base_color_factor;
    let mut matter = Matter {
        colour: colour([r, g, b]),
        rough: part(metallic.roughness_factor),
        metal: part(metallic.metallic_factor),
        ..Matter::default()
    };

    // Light of its own.
    let strength = more.strength.as_ref().map_or(1.0, |s| s.emissive_strength);
    let light = material
        .emissive_factor
        .map(|v| (v * strength * glow).clamp(0.0, 1e12));
    matter.glow = Bands::of_lit_colour(light);
    if matter.glow == Bands::NONE {
        textures[3] = None;
    }

    // Shine.
    let bend = more.bend.as_ref().map_or(1.5, |b| b.ior);
    // 0 stands for a surface that reflects everything, which doesn't exist.
    matter.bend = if bend >= 1.0 { bend.min(4.0) } else { 1.5 };
    let clear = more
        .transmission
        .as_ref()
        .map_or(0.0, |t| part(t.transmission_factor));
    if let Some(specular) = &more.specular {
        let mut sum = part(specular.specular_factor);
        if let Some(texture) = gallery.texture(specular.specular_texture.as_ref(), &name, notes)? {
            sum *= gallery.mean(texture.image, Use::Numbers, notes)?[3];
            notes.add(format!(
                "{name}: the picture of how much it shines became its mean"
            ));
        }
        let mut tint = specular.specular_color_factor.map(|v| v.clamp(0.0, 100.0));
        if let Some(texture) =
            gallery.texture(specular.specular_color_texture.as_ref(), &name, notes)?
        {
            let mean = gallery.mean(texture.image, Use::Colour, notes)?;
            for (tint, mean) in tint.iter_mut().zip(mean) {
                *tint *= mean;
            }
            notes.add(format!(
                "{name}: the picture of the colour of its shine became its mean"
            ));
        }
        let [low, high] = [f32::min, f32::max].map(|f| tint.iter().copied().reduce(f));
        if high.zip(low).is_some_and(|(high, low)| high > low + 0.05) {
            notes.add(format!("{name}: its shine has a colour, which is left out"));
        }
        sum *= 0.2126 * tint[0] + 0.7152 * tint[1] + 0.0722 * tint[2];
        if clear == 0.0 {
            matter.bend = bend_of(reflects(matter.bend) * sum);
        } else if (sum - 1.0).abs() > 0.05 {
            notes.add(format!(
                "{name}: how much clear matter shines follows from how it bends light"
            ));
        }
    }
    if let Some(coat) = &more.coat {
        let mut much = part(coat.clearcoat_factor);
        if let Some(texture) = gallery.texture(coat.clearcoat_texture.as_ref(), &name, notes)? {
            much *= gallery.mean(texture.image, Use::Numbers, notes)?[0];
        }
        let mut rough = part(coat.clearcoat_roughness_factor);
        if let Some(texture) =
            gallery.texture(coat.clearcoat_roughness_texture.as_ref(), &name, notes)?
        {
            rough *= gallery.mean(texture.image, Use::Numbers, notes)?[1];
        }
        let metal = match textures[1] {
            Some(texture) => matter.metal * gallery.mean(texture.image, Use::Numbers, notes)?[2],
            None => matter.metal,
        };
        // Our surfaces have one shine. On matte matter under varnish, that of the varnish is what one sees. On clear
        // matter, what is under it says whether one can look through.
        if much >= 0.5 && metal < 0.1 && clear == 0.0 {
            matter.rough = rough;
            matter.metal = 0.0;
            textures[1] = None;
            notes.add(format!(
                "{name}: its coat shines instead of what is under it"
            ));
        } else if much > 0.0 {
            notes.add(format!("{name}: its coat is left out"));
        }
    }

    // How solid it is.
    let mut gone = false;
    match material.alpha_mode.as_deref() {
        Some("MASK") => {
            let cut = material.alpha_cutoff.unwrap_or(0.5).max(0.0) / solid.max(1e-6);
            let pictured = textures[0].is_some();
            gone = cut > 1.0;
            matter.cut = if pictured { cut } else { 0.0 };
        }
        Some("BLEND") => {
            let (cut, much) = match textures[0] {
                Some(texture) => solidity(gallery, texture.image, notes)?,
                None => (false, 1.0),
            };
            let solid = part(solid) * much;
            if cut {
                matter.cut = 0.5;
                notes.add(format!(
                    "{name}: where it is half clear, it is solid or not there"
                ));
            } else if solid < 1.0 && clear == 0.0 {
                blend(&mut matter, solid);
                gone = solid <= 0.0;
                if textures[0].is_some() {
                    notes.add(format!(
                        "{name}: it is as clear everywhere as it is on average"
                    ));
                }
            }
        }
        _ => {}
    }

    // Light that goes through.
    let mut thick = 0.0;
    let before = matter;
    if clear > 0.0 {
        matter.clear = clear;
        if let Some(volume) = &more.volume {
            thick = volume.thickness_factor.max(0.0);
            if let Some(far) = volume.attenuation_distance.filter(|far| *far > 0.0) {
                let left = colour(volume.attenuation_color);
                matter.deep = Bands(left.0.map(|left| -libm::logf(left.max(1e-6)) / far));
            }
        }
        if let Some(dispersion) = &more.dispersion
            && dispersion.dispersion > 0.0
        {
            matter.abbe = 20.0 / dispersion.dispersion.min(20.0);
        }
    }
    if let Some(through) = &more.matte_transmission {
        let mut much = part(through.diffuse_transmission_factor);
        let mut tint = through.diffuse_transmission_color_factor;
        if let Some(texture) =
            gallery.texture(through.diffuse_transmission_texture.as_ref(), &name, notes)?
        {
            much *= gallery.mean(texture.image, Use::Numbers, notes)?[3];
            notes.add(format!(
                "{name}: the picture of how much light goes through became its mean"
            ));
        }
        if let Some(texture) = gallery.texture(
            through.diffuse_transmission_color_texture.as_ref(),
            &name,
            notes,
        )? {
            let mean = gallery.mean(texture.image, Use::Colour, notes)?;
            for (tint, mean) in tint.iter_mut().zip(mean) {
                *tint *= mean;
            }
            notes.add(format!(
                "{name}: the picture of the light that goes through became its mean"
            ));
        }
        if much > 0.0 {
            matter.through = colour(tint) * much;
            matter.colour = matter.colour * (1.0 - much);
        }
    }

    // Glass only where a picture says so.
    let mut marked = None;
    if clear > 0.0
        && let Some(texture) = gallery.texture(
            more.transmission
                .as_ref()
                .and_then(|t| t.transmission_texture.as_ref()),
            &name,
            notes,
        )?
        && let Some(picture) = gallery.get(texture.image, notes)?
    {
        notes.add(format!(
            "{name}: each of its triangles is clear or not, as a picture says for its middle"
        ));
        marked = Some(Marked {
            texture,
            picture,
            channel: 0,
            matter,
        });
        matter = before;
    }

    // Pictures of one surface are at the same places here.
    let first = textures.iter().flatten().next().copied();
    let set = first.map_or(0, |texture| texture.set);
    for (texture, what) in textures
        .iter_mut()
        .zip(["colour", "roughness", "bumps", "light"])
    {
        if texture.is_some_and(|texture| texture.set != set) {
            notes.add(format!(
                "{name}: the picture of its {what} uses other places than the first, and became its mean"
            ));
            let Some(other) = texture.take() else {
                continue;
            };
            let kind = match what {
                "colour" | "light" => Use::Colour,
                _ => Use::Numbers,
            };
            let mean = gallery.mean(other.image, kind, notes)?;
            let [r, g, b, _] = mean;
            for matter in [Some(&mut matter), marked.as_mut().map(|m| &mut m.matter)]
                .into_iter()
                .flatten()
            {
                match what {
                    "colour" => matter.colour = matter.colour * colour([r, g, b]),
                    "roughness" => {
                        (matter.rough, matter.metal) = (matter.rough * g, matter.metal * b)
                    }
                    "light" => matter.glow = matter.glow * colour([r, g, b]),
                    _ => {}
                }
            }
        }
    }
    let box_of = |set: usize| {
        uses.get(set)
            .copied()
            .flatten()
            .unwrap_or((Vec2::ZERO, Vec2::ONE))
    };
    let (mut low, mut high) = box_of(set);
    let same = textures.iter().flatten().all(|texture| {
        Some(texture.place) == first.map(|first| first.place) && texture.repeats(low, high)
    });
    let mut place = first.map_or(Affine2::IDENTITY, |first| first.place);
    if !same {
        // New pictures over all of the places that are used. A picture that is there once keeps its size.
        if low.min_element() >= -0.001 && high.max_element() <= 1.001 {
            (low, high) = (Vec2::ZERO, Vec2::ONE);
        }
        let size = (high - low).max(Vec2::splat(1e-6));
        high = low + size;
        place = Affine2::from_scale_angle_translation(1.0 / size, 0.0, -low / size);
    }
    let baked = |texture: Texture| {
        (!same).then_some(Bake {
            low,
            size: high - low,
            texture,
        })
    };
    let bumps = material.normal_texture.as_ref().map_or(1.0, |t| t.scale);
    let bumps = if bumps.is_finite() { bumps } else { 1.0 };
    let mut made = [None; 4];
    for ((made, texture), kind) in made.iter_mut().zip(textures).zip([
        Use::Colour,
        Use::Numbers,
        Use::Bumps(bumps),
        Use::Colour,
    ]) {
        if let Some(texture) = texture {
            *made = gallery
                .make(texture.image, kind, baked(texture), notes)?
                .map(|i| PictureId(i as u32));
        }
    }
    let [picture, surface, bumps, light] = made;
    let pictures = Pictures {
        colour: picture,
        surface,
        bumps,
        glow: light,
    };
    matter.pictures = pictures;
    if let Some(marked) = &mut marked {
        marked.matter.pictures = pictures;
    }
    Ok(Look {
        matter,
        marked,
        set,
        place,
        double: material.double_sided,
        thick,
        gone,
        name,
    })
}

/// Whether a picture says that things are either there or not. If it doesn't, how solid they are on average.
fn solidity(gallery: &mut Gallery, image: usize, notes: &mut Notes) -> Found<(bool, f32)> {
    let Some(picture) = gallery.get(image, notes)? else {
        return Ok((false, 1.0));
    };
    let (mut none, mut all, mut sum) = (0_u64, 0_u64, 0_u64);
    for [_, _, _, solid] in &picture.pixels {
        none += u64::from(*solid < 26);
        all += u64::from(*solid > 229);
        sum += u64::from(*solid);
    }
    let count = picture.pixels.len() as u64;
    if all == count {
        return Ok((false, 1.0));
    }
    let sharp = 10 * (none + all) > 6 * count && all > 0;
    Ok((sharp, sum as f32 / count as f32 / 255.0))
}

/// A surface of which only a part is there, such as a thin cloth. What isn't there lets all light through.
fn blend(matter: &mut Matter, solid: f32) {
    let gap = 1.0 - solid;
    let all = Bands(matter.colour.0.map(|c| gap + solid * c));
    // Our clear sheets tint what goes through. Together, both parts have exactly as much light as they should, and
    // what goes through is as near to white as it can be.
    let (sum, squares) = all
        .0
        .iter()
        .fold((0.0, 0.0), |(sum, squares), c| (sum + c, squares + c * c));
    matter.clear = (gap * sum / squares).clamp(0.0, 1.0);
    matter.colour = all;
}

impl Look {
    /// The materials for a shape: the usual one, and that where a picture marks it. `closed` says whether the
    /// shape has an inside, and `tint` is the colour of its corners.
    pub fn on(&self, closed: bool, tint: Bands, notes: &mut Notes) -> [Matter; 2] {
        let one = |mut matter: Matter| {
            matter.colour = matter.colour * tint;
            if matter.clear > 0.0 {
                let thick = self.thick > 0.0;
                matter.thin = !(thick && closed);
                if thick && !closed {
                    // Light still loses what it would on its way through.
                    matter.colour = Bands(std::array::from_fn(|i| {
                        matter.colour.0[i] * libm::expf(-matter.deep.0[i] * self.thick)
                    }));
                }
            } else {
                matter.thin = !closed && self.double || matter.through != Bands::NONE;
            }
            matter
        };
        let usual = one(self.matter);
        let marked = self.marked.as_ref().map_or(usual, |m| one(m.matter));
        if self.thick > 0.0 && !closed {
            notes.add(format!(
                "{}: it is thick, but its shape has holes, so it is a sheet",
                self.name
            ));
        }
        [usual, marked]
    }
}

#[cfg(test)]
mod tests {
    use super::super::pictures::Wrap;
    use super::*;

    #[test]
    fn a_part_that_is_there_loses_no_light() {
        for (rgb, solid) in [
            ([0.8, 0.8, 0.8], 0.3),
            ([0.0; 3], 0.5),
            ([0.9, 0.2, 0.1], 0.7),
        ] {
            let mut matter = Matter::matte(colour(rgb));
            let before = matter.colour;
            blend(&mut matter, solid);
            for i in 0..4 {
                let through = matter.clear * matter.colour.0[i];
                let back = (1.0 - matter.clear) * matter.colour.0[i];
                let want = 1.0 - solid + solid * before.0[i];
                assert!((through + back - want).abs() < 1e-6);
                assert!((through - (1.0 - solid)).abs() < 0.2, "{rgb:?} {through}");
            }
        }
    }

    #[test]
    fn shine_follows_from_bend() {
        for bend in [1.0, 1.33, 1.5, 2.4] {
            assert!((bend_of(reflects(bend)) - bend).abs() < 1e-4);
        }
    }

    #[test]
    fn boxes_know_which_textures_go_on() {
        let clamped = Texture {
            image: 0,
            set: 0,
            place: Affine2::from_scale(Vec2::splat(2.0)),
            wrap: [Wrap::Clamp; 2],
        };
        assert!(clamped.repeats(Vec2::ZERO, Vec2::splat(0.5)));
        assert!(!clamped.repeats(Vec2::ZERO, Vec2::ONE));
    }
}
