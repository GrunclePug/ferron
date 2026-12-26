//! From the materials of a glTF file to ours.
//!
//! Both describe the same surfaces: matte with some shine, metals, clear matter, and what can be on them. What ours can't
//! show gets as close as it can, and a note says so.

use glam::{Affine2, Vec2};

use super::json::Material;
use super::pictures::{Bake, FilmPictures, Gallery, Texture, Use, look};
use super::{Found, Notes};
use crate::{Bands, Film, Matter, Picture, PictureId, Pictures};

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
        // How thick a film is, where it is, and which way the surface is brushed.
        None,
        None,
        None,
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
        matter.varnish = part(coat.clearcoat_factor);
        if let Some(texture) = gallery.texture(coat.clearcoat_texture.as_ref(), &name, notes)? {
            matter.varnish *= gallery.mean(texture.image, Use::Numbers, notes)?[0];
            notes.add(format!(
                "{name}: the picture of where it has varnish became its mean"
            ));
        }
        matter.varnish_rough = part(coat.clearcoat_roughness_factor);
        if let Some(texture) =
            gallery.texture(coat.clearcoat_roughness_texture.as_ref(), &name, notes)?
        {
            matter.varnish_rough *= gallery.mean(texture.image, Use::Numbers, notes)?[1];
            notes.add(format!(
                "{name}: the picture of how rough its varnish is became its mean"
            ));
        }
        if matter.varnish > 0.0 && coat.clearcoat_normal_texture.is_some() {
            notes.add(format!("{name}: bumps of its varnish are left out"));
        }
        if matter.varnish > 0.0 && clear > 0.0 {
            notes.add(format!("{name}: varnish on clear matter is left out"));
        }
    }
    if let Some(sheen) = &more.sheen {
        let mut tint = sheen.sheen_color_factor.map(part);
        if let Some(texture) = gallery.texture(sheen.sheen_color_texture.as_ref(), &name, notes)? {
            let mean = gallery.mean(texture.image, Use::Colour, notes)?;
            for (tint, mean) in tint.iter_mut().zip(mean) {
                *tint *= mean;
            }
            notes.add(format!(
                "{name}: the picture of the colour of its fibres became its mean"
            ));
        }
        let mut rough = part(sheen.sheen_roughness_factor);
        if let Some(texture) =
            gallery.texture(sheen.sheen_roughness_texture.as_ref(), &name, notes)?
        {
            rough *= gallery.mean(texture.image, Use::Numbers, notes)?[3];
            notes.add(format!(
                "{name}: the picture of how rough its fibres are became its mean"
            ));
        }
        matter.fuzz = colour(tint);
        // The formula of the standard is another one. Ours reflects as much with this roughness, and nearly the same at
        // each angle.
        matter.fuzz_rough = 0.146 + 0.964 * rough - 0.332 * rough * rough;
    }
    if let Some(brush) = &more.brush {
        matter.brushed = part(brush.anisotropy_strength);
        matter.brush_turn = brush.anisotropy_rotation;
        textures[6] = gallery.texture(brush.anisotropy_texture.as_ref(), &name, notes)?;
        if !matter.brush_turn.is_finite() {
            matter.brush_turn = 0.0;
        }
    }
    // How much of a film's thickness is there where its picture is black and white.
    let mut film_parts = [1.0; 2];
    let mut film_much = 0.0;
    if let Some(film) = &more.film {
        film_much = part(film.iridescence_factor);
        if film_much > 0.0 && film_much < 0.99 {
            notes.add(format!(
                "{name}: its thin film is there as a whole or not at all"
            ));
        }
        let picture = gallery.texture(film.iridescence_thickness_texture.as_ref(), &name, notes)?;
        let mut ends = [
            film.iridescence_thickness_minimum,
            film.iridescence_thickness_maximum,
        ]
        .map(|v| {
            if v.is_finite() {
                v.clamp(0.0, 1e5)
            } else {
                0.0
            }
        });
        if picture.is_none() {
            ends[0] = ends[1];
        }
        let thick = ends[0].max(ends[1]);
        if film_much >= 0.5 && thick > 0.0 {
            let bend = film.iridescence_ior;
            matter.film = Some(Film {
                thick,
                bend: if bend.is_finite() {
                    bend.clamp(1.0, 4.0)
                } else {
                    1.3
                },
            });
            film_parts = ends.map(|end| end / thick);
            textures[4] = picture;
            textures[5] = gallery.texture(film.iridescence_texture.as_ref(), &name, notes)?;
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
            let solid = part(solid);
            gone = solid <= 0.0;
            let pictured = match textures[0] {
                Some(texture) => gallery
                    .get(texture.image, notes)?
                    .is_some_and(|picture| picture.pixels.iter().any(|p| p[3] < 255)),
                None => false,
            };
            if pictured {
                matter.sheer = Some(solid);
            } else if solid < 1.0 && clear == 0.0 {
                blend(&mut matter, solid);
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
    for (texture, what) in textures.iter_mut().zip([
        "colour",
        "roughness",
        "bumps",
        "light",
        "film's thickness",
        "film",
        "brushing",
    ]) {
        if texture.is_some_and(|texture| texture.set != set) {
            notes.add(format!(
                "{name}: the picture of its {what} uses other places than the first, and became its mean"
            ));
            let Some(other) = texture.take() else {
                continue;
            };
            let kind = match what {
                "colour" | "light" => Use::Colour,
                "brushing" => Use::Brush,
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
                    "film" => {
                        if film_much * r < 0.5 {
                            matter.film = None;
                        }
                    }
                    "brushing" => {
                        // Where all directions are in it, none of them is right for the whole surface.
                        matter.brushed *= b * libm::hypotf(r, g).min(1.0);
                        matter.brush_turn += libm::atan2f(g, r);
                    }
                    "film's thickness" => {
                        if let Some(film) = &mut matter.film {
                            film.thick *= film_parts[0] + (film_parts[1] - film_parts[0]) * g;
                        }
                    }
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
    let mut made = [None; 7];
    for ((made, texture), kind) in made.iter_mut().zip(textures).zip([
        Use::Colour,
        Use::Numbers,
        Use::Bumps(bumps),
        Use::Colour,
        Use::Numbers,
        Use::Numbers,
        Use::Brush,
    ]) {
        if let Some(texture) = texture {
            *made = gallery.make(texture.image, kind, baked(texture), notes)?;
        }
    }
    let film = FilmPictures {
        much: film_much,
        there: made[5],
        thick: made[4],
        parts: film_parts,
    };
    if matter.film.is_some() && (made[1].is_some() || film.there.is_some() || film.thick.is_some())
    {
        made[1] = Some(gallery.with_film(made[1], film)?);
    }
    let [picture, surface, bumps, light, _, _, brush] =
        made.map(|made| made.map(|i| PictureId(i as u32)));
    let pictures = Pictures {
        colour: picture,
        surface,
        bumps,
        glow: light,
        brush,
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
    /// shape has an inside.
    pub fn on(&self, closed: bool, notes: &mut Notes) -> [Matter; 2] {
        let one = |mut matter: Matter| {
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
