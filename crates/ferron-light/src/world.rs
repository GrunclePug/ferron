//! What there is to light: shapes, materials, things that move, the sky and the Sun.

use std::collections::BTreeSet;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{Affine3A, Vec3, Vec4};

use crate::air::{Aureole, Fine, between, square};
use crate::picture::Shown;
use crate::{Bands, Haze, LightError, Matter, Mesh, Picture, Smoke};

/// A shape in a [`World`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct MeshId(pub(crate) u32);

/// A material in a [`World`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct MatterId(pub(crate) u32);

/// A picture in a [`World`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PictureId(pub(crate) u32);

/// A thing in a [`World`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ThingId(pub(crate) u32);

/// A shape made of some material at some place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thing {
    /// Its shape.
    pub mesh: MeshId,
    /// What it is made of.
    pub matter: MatterId,
    /// How the shape is turned, stretched and moved to where it is.
    pub place: Affine3A,
}

/// The Sun, or another light so far away that all of its rays are nearly parallel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sun {
    /// The direction in which one sees it.
    pub towards: Vec3,
    /// Light on a surface that faces it, in lux. Outside, at noon and without clouds, there are
    /// 100,000.
    pub light: Bands,
    /// Its radius on the sky in radians. Ours has 0.00465, so its shadows get soft.
    pub radius: f32,
}

/// What is all around.
#[derive(Clone, Debug, PartialEq)]
pub struct Sky {
    /// Luminance in cd/m² for directions on a square: see [`Sky::direction`]. Rows and columns are as
    /// many as each other.
    pub(crate) pixels: Vec<Bands>,
    pub(crate) side: u32,
    /// The Sun, if it is up. This is the light of its disc: thin clouds turn up to all of it by a few degrees, and
    /// surfaces get that light as well.
    pub sun: Option<Sun>,
    /// Light right around the Sun, which the pixels don't have.
    pub(crate) aureole: Option<Aureole>,
    /// The same sky without pixels, for looking at it.
    pub(crate) fine: Option<Fine>,
}

impl Default for Sky {
    fn default() -> Self {
        Self::even(Bands::NONE)
    }
}

impl Sky {
    /// The same luminance in cd/m² everywhere, without a Sun.
    pub fn even(light: Bands) -> Self {
        Self {
            pixels: vec![light],
            side: 1,
            sun: None,
            aureole: None,
            fine: None,
        }
    }

    /// Luminance in cd/m² from a function of the direction. `side` squared directions are asked.
    pub fn from_fn(side: u32, light: impl Fn(Vec3) -> Bands) -> Self {
        let place = |i: u32| (i as f32 + 0.5) / side as f32;
        Self {
            pixels: (0..side)
                .flat_map(|y| (0..side).map(move |x| (x, y)))
                .map(|(x, y)| light(Self::direction(place(x), place(y))))
                .collect(),
            side,
            sun: None,
            aureole: None,
            fine: None,
        }
    }

    /// What it looks like on its way to another sky, for a `share` from 0 to 1. This is for a short time: clouds that
    /// go by, or the Sun that comes out. If the two are very different, like those of two worlds, light still goes
    /// over evenly, but what one sees of the sky itself changes at once in the middle.
    pub fn mix(&self, other: &Self, share: f32) -> Self {
        let share = share.clamp(0.0, 1.0);
        let near = if share < 0.5 { self } else { other };
        let mix = |a: Bands, b: Bands| a * (1.0 - share) + b * share;
        let pixels = if self.side == other.side {
            (self.pixels.iter().zip(&other.pixels))
                .map(|(a, b)| mix(*a, *b))
                .collect()
        } else {
            near.pixels.clone()
        };
        let dark = |sun: Sun| Sun {
            light: Bands::NONE,
            ..sun
        };
        let sun = match (self.sun, other.sun) {
            (None, None) => None,
            (a, b) => a.or(b).zip(b.or(a)).map(|(first, last)| {
                let a = a.unwrap_or(dark(first));
                let b = b.unwrap_or(dark(last));
                Sun {
                    towards: (a.towards.normalize_or_zero())
                        .lerp(b.towards.normalize_or_zero(), share),
                    light: mix(a.light, b.light),
                    radius: a.radius + (b.radius - a.radius) * share,
                }
            }),
        };
        let fine = (self.fine.as_ref().zip(other.fine.as_ref()))
            .and_then(|(a, b)| a.mix(b, share))
            .or_else(|| near.fine.clone());
        Self {
            pixels,
            side: near.side,
            sun,
            aureole: Aureole::mix(self.aureole, other.aureole, share),
            fine,
        }
    }

    /// The Sun with the light right around it, which does the same as its own.
    pub(crate) fn sunlight(&self) -> Option<Sun> {
        let more = self.aureole.map_or(Bands::NONE, |aureole| aureole.light);
        self.sun.map(|sun| Sun {
            light: sun.light + more,
            ..sun
        })
    }

    /// Luminance in cd/m² from a direction, without the disc of the [`Sun`]. A sky from [`Air`](crate::Air) has it
    /// for every direction by itself, with small clouds, but without single stars. Others are mixed between their
    /// pixels.
    pub fn light_from(&self, towards: Vec3) -> Bands {
        let towards = towards.normalize_or(Vec3::Y);
        if let Some(fine) = &self.fine {
            return fine.light(towards, 0.01);
        }
        let side = self.side as usize;
        Bands(between(square(towards), self.side as i32, |x, y| {
            self.pixels[y * side + x].0
        }))
    }

    /// The direction for a place on the square from 0 to 1. Equal areas on the square are equally large
    /// on the sky (Clarberg 2008). The middle is straight up.
    pub fn direction(x: f32, y: f32) -> Vec3 {
        let (u, v) = (2.0 * x - 1.0, 2.0 * y - 1.0);
        let down = 1.0 - (u.abs() + v.abs());
        let radius = 1.0 - down.abs();
        let turn = if radius == 0.0 {
            0.0
        } else {
            ((v.abs() - u.abs()) / radius + 1.0) * std::f32::consts::FRAC_PI_4
        };
        let up = (1.0 - radius * radius).copysign(down);
        let flat = radius * libm::sqrtf((2.0 - radius * radius).max(0.0));
        let (sin, cos) = libm::sincosf(turn);
        Vec3::new((flat * cos).copysign(u), up, (flat * sin).copysign(v))
    }
}

/// Which parts of a [`World`] are new since they went to the graphics card. Shapes, pictures and
/// materials that were added have numbers that the graphics card doesn't know yet.
#[derive(Clone, Debug, Default)]
pub(crate) struct Changes {
    /// Shapes that were bent.
    pub meshes: BTreeSet<u32>,
    /// Materials that were changed.
    pub matters: BTreeSet<u32>,
    /// Things that came, went, moved, or changed what they are.
    pub things: Touched,
    /// The sky or the Sun.
    pub sky: bool,
    /// The haze.
    pub haze: bool,
    /// The smoke.
    pub smoke: bool,
}

/// Numbers of things, each once.
#[derive(Clone, Debug, Default)]
pub(crate) struct Touched {
    pub list: Vec<u32>,
    marks: Vec<u8>,
}

impl Touched {
    const IS_IN: u8 = 1;
    const IS_FRESH: u8 = 2;

    /// `fresh` is for one that wasn't there before, so that it has no motion.
    pub fn add(&mut self, number: u32, fresh: bool) {
        let at = number as usize;
        if at >= self.marks.len() {
            self.marks.resize(at + 1, 0);
        }
        if self.marks[at] == 0 {
            self.list.push(number);
        }
        self.marks[at] |= Self::IS_IN | if fresh { Self::IS_FRESH } else { 0 };
    }

    pub fn is_fresh(&self, number: u32) -> bool {
        self.marks[number as usize] & Self::IS_FRESH != 0
    }
}

/// Everything that light can meet.
#[derive(Clone, Debug, Default)]
pub struct World {
    pub(crate) meshes: Vec<Mesh>,
    pub(crate) matters: Vec<Matter>,
    pub(crate) pictures: Vec<Shown>,
    pub(crate) things: Vec<Option<Thing>>,
    /// Numbers of things that were taken away.
    free: Vec<u32>,
    pub(crate) sky: Sky,
    /// Between which two it is, if it changes little by little, and how far.
    pub(crate) between: Option<([Arc<Sky>; 2], f32)>,
    pub(crate) haze: Option<Haze>,
    pub(crate) smoke: Option<Smoke>,
    pub(crate) changes: Changes,
}

impl World {
    /// An empty one in the dark.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a shape.
    ///
    /// # Errors
    ///
    /// If its triangles name corners that aren't there, its lists have different lengths, or a number
    /// isn't finite.
    pub fn add_mesh(&mut self, mesh: Mesh) -> Result<MeshId, LightError> {
        self.meshes.push(mesh.complete()?);
        Ok(MeshId(self.meshes.len() as u32 - 1))
    }

    /// Move the corners of a shape: a figure that walks, cloth or water. It keeps its triangles and the
    /// places of its pictures. All things with this shape change, and the light sees how they move.
    ///
    /// If there are no `normals`, the surface is smooth. If there are no `tangents`, they follow from
    /// the pictures.
    ///
    /// # Errors
    ///
    /// If there aren't as many corners as before, or a number isn't finite.
    pub fn bend(
        &mut self,
        id: MeshId,
        points: &[Vec3],
        normals: &[Vec3],
        tangents: &[Vec4],
    ) -> Result<(), LightError> {
        self.meshes[id.0 as usize].bend(points, normals, tangents)?;
        self.changes.meshes.insert(id.0);
        Ok(())
    }

    /// A shape, with everything that was missing when it was added.
    pub fn mesh(&self, id: MeshId) -> &Mesh {
        &self.meshes[id.0 as usize]
    }

    /// Add a picture for materials.
    ///
    /// # Errors
    ///
    /// If it doesn't have as many pixels as its size says.
    pub fn add_picture(&mut self, picture: Picture) -> Result<PictureId, LightError> {
        self.share_picture(Arc::new(picture))
    }

    /// The same for one that others also need, without a copy of its pixels.
    ///
    /// # Errors
    ///
    /// The same as for [`World::add_picture`].
    pub fn share_picture(&mut self, picture: Arc<Picture>) -> Result<PictureId, LightError> {
        self.pictures.push(Shown::new(picture)?);
        Ok(PictureId(self.pictures.len() as u32 - 1))
    }

    /// Forget the pixels of all pictures, once a [`Stage`](crate::Stage) has brought them to the graphics
    /// card, where they need a quarter of the room or less. After that, the world can't go to another
    /// stage, and no material can use one of these pictures in a new way.
    pub fn forget_pictures(&mut self) {
        self.pictures.iter_mut().for_each(Shown::forget);
    }

    /// Add a material.
    pub fn add_matter(&mut self, matter: Matter) -> MatterId {
        self.matters.push(matter);
        MatterId(self.matters.len() as u32 - 1)
    }

    /// Change a material, for example to switch a lamp on.
    pub fn set_matter(&mut self, id: MatterId, matter: Matter) {
        let old = &mut self.matters[id.0 as usize];
        if *old != matter {
            *old = matter;
            self.changes.matters.insert(id.0);
        }
    }

    /// A material.
    pub fn matter(&self, id: MatterId) -> &Matter {
        &self.matters[id.0 as usize]
    }

    /// Put a thing into the world.
    pub fn add_thing(&mut self, thing: Thing) -> ThingId {
        let number = self.free.pop().unwrap_or_else(|| {
            self.things.push(None);
            self.things.len() as u32 - 1
        });
        self.things[number as usize] = Some(thing);
        self.changes.things.add(number, true);
        ThingId(number)
    }

    /// Take a thing away. Its number goes to the next one that comes.
    pub fn remove_thing(&mut self, id: ThingId) {
        if self.things[id.0 as usize].take().is_some() {
            self.free.push(id.0);
            self.changes.things.add(id.0, true);
        }
    }

    /// Give a thing another shape or material.
    pub fn set_thing(&mut self, id: ThingId, thing: Thing) {
        if let Some(old) = &mut self.things[id.0 as usize]
            && *old != thing
        {
            *old = thing;
            self.changes.things.add(id.0, false);
        }
    }

    /// Move, turn or stretch a thing.
    pub fn move_thing(&mut self, id: ThingId, place: Affine3A) {
        if let Some(thing) = &mut self.things[id.0 as usize]
            && thing.place != place
        {
            thing.place = place;
            self.changes.things.add(id.0, false);
        }
    }

    /// A thing, unless it was taken away.
    pub fn thing(&self, id: ThingId) -> Option<&Thing> {
        self.things.get(id.0 as usize)?.as_ref()
    }

    /// All things that are there.
    pub fn things(&self) -> impl Iterator<Item = (ThingId, &Thing)> {
        (0..)
            .zip(&self.things)
            .filter_map(|(number, thing)| Some((ThingId(number), thing.as_ref()?)))
    }

    /// Change what is all around.
    pub fn set_sky(&mut self, sky: Sky) {
        if self.sky != sky {
            self.sky = sky;
            self.changes.sky = true;
        }
        self.between = None;
    }

    /// Change what is all around little by little: it is as far on its way from one sky to another as `share` says, from
    /// 0 to 1. Clouds that pass change the light all the time, and one can't afford a new [`Sky`] for each picture. So
    /// make one for every few seconds, and go from one to the next.
    pub fn set_sky_between(&mut self, from: &Arc<Sky>, to: &Arc<Sky>, share: f32) {
        self.set_sky(from.mix(to, share));
        self.between = Some(([from.clone(), to.clone()], share.clamp(0.0, 1.0)));
    }

    /// What is all around.
    pub fn sky(&self) -> &Sky {
        &self.sky
    }

    /// Fill the air with fog, dust or smoke, or clean it.
    ///
    /// Shaders for a world without haze are made without it, because that is faster. The first haze makes them anew,
    /// which can take some seconds. A world that gets haze later can begin with one that sends and takes nothing.
    pub fn set_haze(&mut self, haze: Option<Haze>) {
        if self.haze != haze {
            self.haze = haze;
            self.changes.haze = true;
        }
    }

    /// Put smoke somewhere, or take it away. For the shaders it counts as haze.
    pub fn set_smoke(&mut self, smoke: Option<Smoke>) {
        if self.smoke != smoke {
            self.smoke = smoke;
            self.changes.smoke = true;
        }
    }

    /// The haze that has a shape.
    pub fn smoke(&self) -> Option<&Smoke> {
        self.smoke.as_ref()
    }

    /// The height of the lowest point of all things, which is a good [`Haze::bottom`] if the world has a ground. It
    /// looks at every corner, so ask once and not for each picture.
    pub fn lowest(&self) -> Option<f32> {
        self.things()
            .flat_map(|(_, thing)| {
                let points = &self.mesh(thing.mesh).points;
                points
                    .iter()
                    .map(|point| thing.place.transform_point3(*point).y)
            })
            .min_by(f32::total_cmp)
    }

    /// What is in the air.
    pub fn haze(&self) -> Option<&Haze> {
        self.haze.as_ref()
    }

    /// Add a shape, a material and a thing at once.
    ///
    /// # Errors
    ///
    /// The same as for [`World::add_mesh`].
    pub fn add(
        &mut self,
        mesh: Mesh,
        matter: Matter,
        place: Affine3A,
    ) -> Result<ThingId, LightError> {
        let mesh = self.add_mesh(mesh)?;
        let matter = self.add_matter(matter);
        Ok(self.add_thing(Thing {
            mesh,
            matter,
            place,
        }))
    }
}

/// `Corner` in `world.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct CornerRow {
    pub at: Vec3,
    pub normal: u32,
    pub place: [f32; 2],
    pub tangent: u32,
    /// From [`pack_colour`].
    pub colour: u32,
}

const _: () = assert!(size_of::<CornerRow>() == 32);

/// A direction in 16 bits for each half, on an octahedron (Cigolle and others 2014).
pub(crate) fn pack_direction(v: Vec3) -> u32 {
    let sum = v.abs().element_sum().max(1e-20);
    let (mut x, mut y) = (v.x / sum, v.y / sum);
    if v.z < 0.0 {
        let (a, b) = (x, y);
        x = (1.0 - b.abs()).copysign(a);
        y = (1.0 - a.abs()).copysign(b);
    }
    let part = |v: f32| (libm::roundf(v.clamp(-1.0, 1.0) * 32767.0) as i32 & 0xffff) as u32;
    part(x) | part(y) << 16
}

/// Parts from 0 to 1 in 8 bits each. Their roots are, so that dark ones are as exact as bright ones look.
fn pack_colour(colour: Bands) -> u32 {
    let byte = |part: f32| libm::roundf(libm::sqrtf(part.clamp(0.0, 1.0)) * 255.0) as u8;
    u32::from_le_bytes(colour.0.map(byte))
}

impl CornerRow {
    pub fn of(mesh: &Mesh) -> impl Iterator<Item = Self> {
        (0..mesh.points.len()).map(|i| {
            let tangent = mesh.tangents[i];
            // The last bit says whether `y` is mirrored.
            let packed = pack_direction(tangent.truncate()) & !1;
            Self {
                at: mesh.points[i],
                normal: pack_direction(mesh.normals[i]),
                place: mesh.places[i].to_array(),
                tangent: packed | u32::from(tangent.w < 0.0),
                colour: mesh.colours.get(i).map_or(u32::MAX, |c| pack_colour(*c)),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sky_has_equal_areas() {
        // The average of a direction's squared parts is a third each, and straight up is the middle.
        let sky = Sky::from_fn(64, |d| {
            Bands([d.x * d.x, d.y * d.y, d.z * d.z, d.y.max(0.0)])
        });
        let mut sum = Bands::NONE;
        for pixel in &sky.pixels {
            sum += *pixel * (1.0 / 4096.0);
        }
        for (part, want) in sum.0.iter().zip([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.25]) {
            assert!((part - want).abs() < 1e-3, "{sum:?}");
        }
        assert!(Sky::direction(0.5, 0.5).abs_diff_eq(Vec3::Y, 1e-6));
        for (x, y) in [(0.1, 0.9), (0.7, 0.3), (0.99, 0.5), (0.0, 0.0)] {
            assert!((Sky::direction(x, y).length() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn a_sky_goes_over_into_another_one() {
        let day = {
            let mut sky = Sky::from_fn(4, |d| Bands([3.0 + d.x; 4]));
            sky.sun = Some(Sun {
                towards: Vec3::Y,
                light: Bands([100.0; 4]),
                radius: 0.005,
            });
            sky
        };
        let night = Sky::from_fn(4, |d| Bands([1.0 + d.z; 4]));
        for (share, sun) in [(0.0, 100.0), (0.25, 75.0), (1.0, 0.0), (2.0, 0.0)] {
            let sky = day.mix(&night, share);
            let share = share.min(1.0);
            for ((mixed, a), b) in sky.pixels.iter().zip(&day.pixels).zip(&night.pixels) {
                let want = a.0[0] * (1.0 - share) + b.0[0] * share;
                assert!((mixed.0[0] - want).abs() < 1e-5);
            }
            let there = sky.sun.expect("one of them has a Sun");
            assert_eq!((there.light.0[0], there.towards), (sun, Vec3::Y));
        }
        assert!(night.mix(&night, 0.5).sun.is_none());
        // One can't mix maps of another size.
        let small = Sky::even(Bands::ALL);
        assert_eq!(day.mix(&small, 0.4).pixels, day.pixels);
        assert_eq!(day.mix(&small, 0.6).pixels, small.pixels);
    }

    #[test]
    fn directions_fit_into_32_bits() {
        assert_eq!(pack_direction(Vec3::Z), 0);
        assert_eq!(pack_direction(Vec3::X), 32767);
        assert_eq!(pack_direction(-Vec3::Y), 0x8001 << 16);
    }

    #[test]
    fn things_come_and_go() {
        let mut world = World::new();
        let ball = world
            .add(Mesh::ball(1.0, 8), Matter::default(), Affine3A::IDENTITY)
            .expect("it is fine");
        let thing = *world.thing(ball).expect("it is there");
        let other = world.add_thing(thing);
        assert_ne!(ball, other);
        world.remove_thing(ball);
        world.remove_thing(ball);
        assert!(world.thing(ball).is_none());
        assert_eq!(world.add_thing(thing), ball);
        assert_ne!(world.add_thing(thing), other);
        assert_eq!(world.changes.things.list, [0, 1, 2]);
    }
}
