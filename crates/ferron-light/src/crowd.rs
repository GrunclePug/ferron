//! What the graphics card has to know of things and lamps, kept up to date while they move.
//!
//! A world can have many thousands of things. In each picture, only those that have changed cost time.

use std::collections::BTreeMap;

use bytemuck::{Pod, Zeroable};
use ferron_gpu::Placed;
use glam::{Affine3A, Mat3, Mat3A, Quat, Vec3, Vec3A};

use crate::matter::Matter;
use crate::picture::NONE;
use crate::world::{Touched, World};
use crate::{Bands, Thing};

/// Kinds of things for rays, as in `world.wgsl`.
const SOLID: u8 = 1;
const SHEET: u8 = 2;
const CLEAR: u8 = 4;
const LAMP: u8 = 8;

/// `Thing` in `world.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct ThingRow {
    place: [f32; 12],
    before: [f32; 12],
    first_corner: u32,
    first_face: u32,
    matter: u32,
    /// The first corner in the picture before, if the shape bends.
    old_corner: u32,
    shiner: u32,
    closed: u32,
    pad: [u32; 2],
}

const _: () = assert!(size_of::<ThingRow>() == 128);

/// `Lamp` in `lamps.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct LampRow {
    corner: Vec3,
    keep: f32,
    side: Vec3,
    alias_to: u32,
    other: Vec3,
    thing: u32,
    normal: Vec3,
    part: u32,
}

const _: () = assert!(size_of::<LampRow>() == 64);

/// `Shiner` in `lamps.wgsl`: a thing that shines.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct ShinerRow {
    /// Lumens in each band, without what a picture takes away.
    pub light: Bands,
    pub middle: Vec3,
    pub radius: f32,
    first: u32,
    count: u32,
    pub thing: u32,
    pub area: f32,
    pub chance: f32,
    keep: f32,
    alias_to: u32,
    /// Whether it faces one direction.
    flat: u32,
    most: Bands,
    now: Bands,
    was: Bands,
    quick: u32,
    pad: [u32; 3],
}

const _: () = assert!(size_of::<ShinerRow>() == 128);

/// What a lamp or the Sun did in the last pictures.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shone {
    light: Bands,
    /// Where it is, or the direction of the Sun.
    place: Affine3A,
    /// The first corner of its shape.
    corner: u32,
    /// Pictures since something changed.
    calm: u32,
    /// Whether it moves or flickers, so that surfaces shouldn't remember its light for long.
    quick: bool,
}

/// Pictures without a change after which a lamp counts as one that rests.
pub(crate) const CALM: u32 = 30;

/// The light that something shines with now and in the picture before.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shines {
    /// The more of both in each band, and the parts of that which they are.
    pub most: Bands,
    pub now: Bands,
    pub was: Bands,
    /// The same as `quick` of `Shiner` in `lamps.wgsl`.
    pub quick: u32,
}

impl Shines {
    /// Whether surfaces have to change what they remember of lamps that rest.
    fn changes(&self) -> bool {
        let rests = |part: Bands, bit| {
            if self.quick & bit == 0 {
                part
            } else {
                Bands::NONE
            }
        };
        let (now, was) = (rests(self.now, 1), rests(self.was, 2));
        now.0.iter().zip(was.0).any(|(a, b)| (a - b).abs() > 1e-3)
    }
}

/// How bright the sky and the Sun are in a picture, compared with others.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Level {
    /// The mean luminance of the sky without the Sun.
    pub sky: f32,
    /// The light of the Sun on a surface that faces it.
    pub sun: f32,
    /// The mean luminance of a sky that has the light of the Sun, too, if there is haze. That sends it to all sides.
    pub whole: f32,
    /// The part of the light in far haze that comes from the Sun.
    pub sunny: f32,
    /// How much of the light of the sky has ever gone to another place in it, over all of its light.
    pub shifted: f64,
    /// The natural logarithm of how much brighter the Sun ever got, a little at a time.
    pub sunnier: f64,
}

impl Level {
    pub const NONE: Self = Self {
        sky: 0.0,
        sun: 0.0,
        whole: 0.0,
        sunny: 0.0,
        shifted: 0.0,
        sunnier: 0.0,
    };
}

/// What has changed, as in `live.wgsl`.
pub(crate) const LAMPS_CHANGED: u32 = 1;
pub(crate) const SKY_CHANGED: u32 = 2;
pub(crate) const LAMP_GONE: u32 = 4;

fn lights(light: Bands) -> bool {
    light.0.iter().any(|b| *b > 0.0)
}

/// Take in what a lamp does in this picture. Something new shone with nothing before.
fn shines_now(
    before: Option<Shone>,
    light: Bands,
    place: Affine3A,
    corner: u32,
) -> (Shone, Shines) {
    let old = before.unwrap_or(Shone {
        light: Bands::NONE,
        place,
        corner,
        calm: CALM,
        quick: false,
    });
    // Something as slow as the Sun in the sky may be remembered.
    let moved = !old.place.abs_diff_eq(place, 2e-4) || old.corner != corner;
    let changed = moved || old.light != light;
    let calm = if changed {
        0
    } else {
        old.calm.saturating_add(1)
    };
    let quick = if changed {
        old.quick || moved || old.calm < CALM
    } else {
        old.quick && calm < CALM
    };
    let most = Bands(std::array::from_fn(|i| light.0[i].max(old.light.0[i])));
    let part = |of: Bands| {
        Bands(std::array::from_fn(|i| {
            if most.0[i] > 0.0 {
                of.0[i] / most.0[i]
            } else {
                0.0
            }
        }))
    };
    (
        Shone {
            light,
            place,
            corner,
            calm,
            quick,
        },
        Shines {
            most,
            now: part(light),
            was: part(old.light),
            quick: u32::from(quick) | u32::from(old.quick) << 1,
        },
    )
}

/// Three rows of a matrix.
fn rows(place: &Affine3A) -> [f32; 12] {
    let turn = Mat3A::transpose(&place.matrix3);
    let mut rows = [0.0; 12];
    for (i, row) in [turn.x_axis, turn.y_axis, turn.z_axis].iter().enumerate() {
        rows[4 * i..4 * i + 3].copy_from_slice(&row.to_array());
        rows[4 * i + 3] = place.translation[i];
    }
    rows
}

/// Where the corners and triangles of a shape are among those of all shapes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Part {
    pub first_corner: u32,
    /// Room for the corners of the next picture, once the shape has been bent.
    pub other_corner: Option<u32>,
    pub first_face: u32,
    /// Whether the shape has an inside.
    pub closed: bool,
    pub middle: Vec3,
    pub radius: f32,
}

/// For each of many choices, the chance to stay with it when a number is drawn evenly, and the other
/// one that gets the rest (Walker 1974, Vose 1991).
pub(crate) fn alias_table(weights: &[f64]) -> Vec<(f32, u32)> {
    let sum: f64 = weights.iter().sum();
    let count = weights.len();
    let mut table = vec![(1.0, 0); count];
    if sum <= 0.0 {
        return table;
    }
    let mut parts: Vec<f64> = weights.iter().map(|w| w / sum * count as f64).collect();
    let (mut small, mut large): (Vec<usize>, Vec<usize>) =
        (0..count).partition(|i| parts[*i] < 1.0);
    while let (Some(few), Some(&many)) = (small.pop(), large.last()) {
        table[few] = (parts[few] as f32, many as u32);
        parts[many] -= 1.0 - parts[few];
        if parts[many] < 1.0 {
            large.pop();
            small.push(many);
        }
    }
    table
}

/// What matters about a thing for the whole world.
#[derive(Clone, Copy, Debug)]
struct Known {
    /// A ball around it.
    middle: Vec3,
    radius: f32,
    is_sheet: bool,
    is_deep: bool,
    bends: bool,
}

/// Rows that the graphics card doesn't have yet.
#[derive(Default)]
pub(crate) struct News {
    pub things: Vec<u32>,
    pub placed: Vec<(u32, Placed)>,
    pub lamps: Vec<u32>,
    pub shiners: bool,
}

/// All things and lamps of a world.
#[derive(Default)]
pub(crate) struct Crowd {
    pub things: Vec<ThingRow>,
    known: Vec<Option<Known>>,
    /// Things that had a motion in the last picture. If they rest now, it ends.
    moved: Vec<u32>,
    pub lamps: Vec<LampRow>,
    /// Lamps that belong to nothing any more.
    lost: usize,
    pub shiners: Vec<ShinerRow>,
    /// What lamps did, by the number of their thing.
    shone: BTreeMap<u32, Shone>,
    sun: Option<Shone>,
    /// The natural logarithm of how much brighter it ever got, a little at a time.
    pub sunnier: f64,
    /// What has changed since the last picture: see `cut` in `live.wgsl`.
    pub changed: u32,
    /// A ball around everything.
    pub ball: (Vec3, f32),
    /// Whether there are sheets that light can go through on its way to a lamp.
    pub sheets: bool,
    /// Whether anything takes light from what goes through it, like water.
    pub depths: bool,
    /// Whether anything is clear or a smooth mirror.
    pub bends: bool,
}

impl Crowd {
    /// Follow what has changed in the world. `touched` are the things that aren't as they were.
    pub fn follow(&mut self, world: &World, parts: &[Part], touched: &Touched) -> News {
        let mut news = News::default();
        self.changed = 0;
        for number in std::mem::take(&mut self.moved) {
            let row = &mut self.things[number as usize];
            row.before = row.place;
            row.old_corner = row.first_corner;
            news.things.push(number);
        }
        self.things.resize(
            world.things.len().max(self.things.len()),
            ThingRow::zeroed(),
        );
        self.known.resize(self.things.len(), None);
        for &number in &touched.list {
            let at = number as usize;
            let fresh = touched.is_fresh(number);
            news.things.push(number);
            let Some(thing) = &there(world, number) else {
                self.things[at] = ThingRow::zeroed();
                self.known[at] = None;
                news.placed.push((number, Placed::NOWHERE));
                continue;
            };
            let matter = &world.matters[thing.matter.0 as usize];
            let part = &parts[thing.mesh.0 as usize];
            let place = rows(&thing.place);
            let old = self.things[at];
            // Another shape at the same number has no motion either.
            let same = !fresh && old.place != [0.0; 12] && old.first_face == part.first_face;
            let row = ThingRow {
                place,
                before: if same { old.place } else { place },
                first_corner: part.first_corner,
                first_face: part.first_face,
                matter: thing.matter.0,
                old_corner: if same {
                    old.first_corner
                } else {
                    part.first_corner
                },
                shiner: if old.place == [0.0; 12] {
                    NONE
                } else {
                    old.shiner
                },
                closed: part.closed.into(),
                pad: [0; 2],
            };
            if row.before != row.place || row.old_corner != row.first_corner {
                self.moved.push(number);
            }
            self.things[at] = row;
            let kinds = kinds(matter);
            let (middle, radius) = placed_ball(part, thing);
            self.known[at] = Some(Known {
                middle,
                radius,
                is_sheet: kinds & SHEET != 0,
                is_deep: kinds & CLEAR != 0 && matter.deep != Bands::NONE,
                bends: bends(matter),
            });
            news.placed.push((
                number,
                Placed {
                    form: thing.mesh.0,
                    place,
                    kinds,
                },
            ));
        }
        if !touched.list.is_empty() {
            self.look_at_all();
        }
        self.shine(world, parts, touched, &mut news);
        news
    }

    fn look_at_all(&mut self) {
        let mut low = Vec3::INFINITY;
        let mut high = Vec3::NEG_INFINITY;
        (self.sheets, self.depths, self.bends) = (false, false, false);
        for known in self.known.iter().flatten() {
            low = low.min(known.middle - known.radius);
            high = high.max(known.middle + known.radius);
            self.sheets |= known.is_sheet;
            self.depths |= known.is_deep;
            self.bends |= known.bends;
        }
        self.ball = if low.x > high.x {
            (Vec3::ZERO, 1.0)
        } else {
            ((low + high) / 2.0, low.distance(high) / 2.0)
        };
    }

    /// Whether every lamp has been the same for so long that nothing is left to do.
    fn is_settled(&self) -> bool {
        self.shone
            .values()
            .all(|lamp| lamp.calm > CALM && lights(lamp.light))
    }

    /// What the Sun does in this picture. `sky` is the light of the sky on flat ground.
    pub fn shine_sun(&mut self, world: &World, sky: f32) -> Shines {
        let sun = world.sky.sunlight();
        let place = Affine3A::from_translation(sun.map_or(Vec3::ZERO, |sun| sun.towards));
        let light = sun.map_or(Bands::NONE, |sun| sun.light);
        if let Some(old) = &mut self.sun {
            if !(lights(old.light) && lights(light)) {
                // It is behind a thick cloud, and didn't move.
                old.place = place;
            }
            // Where a cloud goes by, or hides it, cells follow by themselves: they know how much of their light is from
            // the Sun. Only when it comes back from nothing, they can't, unless that is little.
            let [before, now] = [old.light, light].map(|light| light.luminance());
            let follows = before > 1e-4 * now || now <= 0.05 * sky;
            if !old.quick && follows && old.place.abs_diff_eq(place, 2e-4) {
                if before > 0.0 {
                    self.sunnier += libm::log(f64::from(now / before).max(1e-12));
                }
                old.light = light;
            }
        }
        let (state, shines) = shines_now(self.sun, light, place, 0);
        self.sun = Some(state);
        if shines.changes() {
            self.changed |= LAMPS_CHANGED;
        }
        shines
    }

    /// Follow the lamps.
    fn shine(&mut self, world: &World, parts: &[Part], touched: &Touched, news: &mut News) {
        let glows = |number: u32| {
            there(world, number)
                .is_some_and(|thing| lights(world.matters[thing.matter.0 as usize].glow))
        };
        let settled = self.is_settled();
        let mut members: Vec<u32> = touched
            .list
            .iter()
            .copied()
            .filter(|number| self.shone.contains_key(number) || glows(*number))
            .collect();
        if settled && members.is_empty() {
            return;
        }
        members.extend(self.shone.keys());
        members.sort_unstable();
        members.dedup();

        // Holes among the lamps are closed when they take too much room.
        let anew = self.lost > 1024 + self.lamps.len() / 2;
        if anew {
            self.lamps.clear();
            self.lost = 0;
        }
        let before = std::mem::take(&mut self.shone);
        let old_shiners = std::mem::take(&mut self.shiners);
        // Where the lamps of a thing are, unless there are new ones.
        let old_of = |number: u32| {
            old_shiners
                .binary_search_by_key(&number, |shiner| shiner.thing)
                .ok()
                .map(|i| old_shiners[i])
        };
        for number in members {
            let known = before.get(&number).copied();
            let old = old_of(number);
            let there = there(world, number);
            let shining = there
                .as_ref()
                .map(|thing| (thing, &world.matters[thing.matter.0 as usize]));
            // One that was just switched off still counts, to take back what it brought.
            let shining = shining.filter(|(_, matter)| {
                lights(matter.glow) || known.is_some_and(|shone| lights(shone.light))
            });
            let Some((thing, matter)) = shining else {
                if !anew {
                    self.lost += old.map_or(0, |old| old.count as usize);
                }
                if there.is_some() && self.things[number as usize].shiner != NONE {
                    self.things[number as usize].shiner = NONE;
                    news.things.push(number);
                }
                continue;
            };
            let part = &parts[thing.mesh.0 as usize];
            let mesh = &world.meshes[thing.mesh.0 as usize];
            let count = mesh.faces.len() as u32;
            let stays = known.is_some_and(|shone| {
                shone.place == thing.place && shone.corner == part.first_corner
            });
            let mut row = match old {
                Some(old) if stays && !anew && old.count == count => old,
                _ => {
                    let first = match old {
                        Some(old) if !anew && old.count == count => old.first,
                        _ => {
                            if !anew {
                                self.lost += old.map_or(0, |old| old.count as usize);
                            }
                            let first = self.lamps.len() as u32;
                            self.lamps
                                .resize(self.lamps.len() + count as usize, LampRow::zeroed());
                            first
                        }
                    };
                    news.lamps.extend(first..first + count);
                    let range = first as usize..(first + count) as usize;
                    let [area, across] = fill_lamps(&mut self.lamps[range], world, thing, number);
                    ShinerRow {
                        first,
                        count,
                        thing: number,
                        area,
                        flat: u32::from(across > 0.99 * area),
                        ..ShinerRow::zeroed()
                    }
                }
            };
            let (state, shines) = shines_now(known, matter.glow, thing.place, part.first_corner);
            self.shone.insert(number, state);
            if shines.changes() {
                self.changed |= LAMPS_CHANGED;
            }
            let sides = if matter.thin { 2.0 } else { 1.0 };
            let glowing = Matter {
                glow: shines.most,
                ..*matter
            };
            (row.middle, row.radius) = placed_ball(part, thing);
            row.light = glowing.power() * (row.area * sides);
            (row.most, row.now, row.was, row.quick) =
                (shines.most, shines.now, shines.was, shines.quick);
            let place = self.shiners.len() as u32;
            if self.things[number as usize].shiner != place {
                self.things[number as usize].shiner = place;
                news.things.push(number);
            }
            self.shiners.push(row);
        }
        let gone = |(number, old): (&u32, &Shone)| {
            !old.quick && lights(old.light) && !self.shone.contains_key(number)
        };
        if before.iter().any(gone) {
            self.changed |= LAMP_GONE;
        }
        let powers: Vec<f64> = self
            .shiners
            .iter()
            .map(|s| f64::from(s.light.luminance()).max(1e-20))
            .collect();
        let sum: f64 = powers.iter().sum();
        for ((shiner, power), (keep, alias_to)) in self
            .shiners
            .iter_mut()
            .zip(&powers)
            .zip(alias_table(&powers))
        {
            shiner.chance = (power / sum) as f32;
            (shiner.keep, shiner.alias_to) = (keep, alias_to);
        }
        news.shiners = true;
    }

    /// Triangles that shine.
    pub fn triangles(&self) -> usize {
        self.lamps.len() - self.lost
    }

    /// The light of the Sun, whether lamps that move or flicker are there.
    pub fn any_quick(&self) -> bool {
        self.shiners.iter().any(|shiner| shiner.quick != 0)
    }
}

/// The triangles of a thing that shines. Returns their area, and how long the sum of their normals is
/// if each is as long as the area of its triangle.
fn fill_lamps(lamps: &mut [LampRow], world: &World, thing: &Thing, number: u32) -> [f32; 2] {
    let mesh = &world.meshes[thing.mesh.0 as usize];
    let mirrored = if thing.place.matrix3.determinant() < 0.0 {
        -1.0
    } else {
        1.0
    };
    let mut across = Vec3::ZERO;
    let mut areas = vec![];
    for ((part, face), lamp) in (0..).zip(&mesh.faces).zip(&mut *lamps) {
        let [a, b, c] = face.map(|i| thing.place.transform_point3(mesh.points[i as usize]));
        let double = (b - a).cross(c - a);
        *lamp = LampRow {
            corner: a,
            side: b - a,
            other: c - a,
            normal: double.normalize_or_zero() * mirrored,
            thing: number,
            part,
            ..LampRow::zeroed()
        };
        across += double * (mirrored / 2.0);
        areas.push(f64::from(double.length()) / 2.0);
    }
    for (lamp, (keep, alias_to)) in lamps.iter_mut().zip(alias_table(&areas)) {
        (lamp.keep, lamp.alias_to) = (keep, alias_to);
    }
    [areas.iter().sum::<f64>() as f32, across.length()]
}

/// A thing as rays can meet it. One at a place that isn't a number is nowhere.
fn there(world: &World, number: u32) -> Option<Thing> {
    let thing = world.things[number as usize]?;
    thing.place.is_finite().then(|| Thing {
        place: with_size(thing.place),
        ..thing
    })
}

/// Which rays look for a thing made of this.
fn kinds(matter: &Matter) -> u8 {
    let clear = matter.clear > 0.0 && matter.metal < 1.0;
    let kind = if matter.cut > 0.0 || matter.sheer.is_some() || clear && matter.thin {
        SHEET
    } else if clear {
        CLEAR
    } else {
        SOLID
    };
    kind | if matter.glow == Bands::NONE { 0 } else { LAMP }
}

/// Whether something made of this can bring light together.
fn bends(matter: &Matter) -> bool {
    matter.clear > 0.0 || matter.rough < 0.3 && (matter.metal > 0.0 || matter.bend > 1.0)
}

/// The same with a tiny size where it has none. Games hide things by making them as small as nothing, and
/// rays need a way back from a thing's place.
fn with_size(place: Affine3A) -> Affine3A {
    if place.inverse().is_finite() {
        return place;
    }
    let at = place.translation.into();
    let sides = [0, 1, 2].map(|i| place.matrix3.col(i));
    let longest = sides
        .map(|side| side.length())
        .into_iter()
        .fold(0.0, f32::max);
    let tiny = 1e-5 * longest.max(1.0);
    // Each side that is missing goes across the others.
    let side = |side: Vec3A, a: Vec3A, b: Vec3A| {
        if side.length() > 1e-6 * longest {
            return side;
        }
        let along = (a + b).normalize_or(Vec3A::X);
        a.normalize_or_zero()
            .cross(b.normalize_or_zero())
            .normalize_or(along.any_orthonormal_vector())
            * tiny
    };
    let [x, y, z] = sides;
    let x = side(x, y, z);
    let y = side(y, z, x);
    let z = side(z, x, y);
    let found = Affine3A::from_mat3_translation(Mat3::from_cols(x.into(), y.into(), z.into()), at);
    if found.inverse().is_finite() {
        found
    } else {
        Affine3A::from_scale_rotation_translation(Vec3::splat(tiny), Quat::IDENTITY, at)
    }
}

/// The ball around a shape, where the thing is.
fn placed_ball(part: &Part, thing: &Thing) -> (Vec3, f32) {
    let turn = &thing.place.matrix3;
    let longest = [turn.x_axis, turn.y_axis, turn.z_axis]
        .iter()
        .map(|axis| axis.length_squared())
        .sum::<f32>();
    let most = libm::sqrtf(longest).min(
        libm::sqrtf(3.0)
            * turn
                .x_axis
                .length()
                .max(turn.y_axis.length())
                .max(turn.z_axis.length()),
    );
    (
        thing.place.transform_point3(part.middle),
        part.radius * most,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Matter, Mesh, ThingId, World};

    fn parts(world: &World) -> Vec<Part> {
        let (mut corners, mut faces) = (0, 0);
        world
            .meshes
            .iter()
            .map(|mesh| {
                let part = Part {
                    first_corner: corners,
                    other_corner: None,
                    first_face: faces,
                    closed: mesh.is_closed(),
                    middle: mesh.middle(),
                    radius: mesh.radius(),
                };
                corners += mesh.points.len() as u32;
                faces += 3 * mesh.faces.len() as u32;
                part
            })
            .collect()
    }

    /// However a world came to be what it is, the graphics card sees the same in the end.
    #[test]
    fn following_ends_where_beginning_anew_does() {
        let mut world = World::new();
        let meshes = [
            world.add_mesh(Mesh::ball(0.5, 8)).unwrap(),
            world.add_mesh(Mesh::block(Vec3::ONE, 1.0)).unwrap(),
        ];
        let glow = |glow| Matter {
            glow: Bands([glow; 4]),
            ..Matter::default()
        };
        let matters = [0.0, 5.0, 80.0].map(|light| world.add_matter(glow(light)));
        let parts = parts(&world);
        let mut crowd = Crowd::default();
        let mut state = 7_u32;
        let mut roll = |below: usize| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 16) as usize % below
        };
        let mut things: Vec<ThingId> = vec![];
        for picture in 0..400 {
            for _ in 0..if picture < 300 { 6 } else { 0 } {
                let place = Affine3A::from_translation(Vec3::new(roll(40) as f32, 1.0, 2.0));
                let what = roll(10);
                if things.len() < 30 || what < 3 {
                    things.push(world.add_thing(Thing {
                        mesh: meshes[roll(2)],
                        matter: matters[roll(3)],
                        place,
                    }));
                } else if what < 6 {
                    world.remove_thing(things.swap_remove(roll(things.len())));
                } else if what < 9 {
                    world.move_thing(things[roll(things.len())], place);
                } else {
                    world.set_matter(matters[2], glow(roll(3) as f32 * 40.0));
                }
            }
            let mut touched = std::mem::take(&mut world.changes);
            for (number, thing) in (0..).zip(&world.things) {
                if thing.is_some_and(|thing| touched.matters.contains(&thing.matter.0)) {
                    touched.things.add(number, false);
                }
            }
            let news = crowd.follow(&world, &parts, &touched.things);
            assert!(picture < 340 || news.things.is_empty() && !news.shiners);
        }

        let mut all = Touched::default();
        for number in 0..world.things.len() as u32 {
            all.add(number, true);
        }
        let mut anew = Crowd::default();
        anew.follow(&world, &parts, &all);
        assert!(crowd.shiners.len() > 5 && crowd.lamps.len() < 4 * anew.lamps.len());
        assert_eq!(crowd.triangles(), anew.triangles());
        assert_eq!(crowd.ball, anew.ball);
        assert_eq!(crowd.things, anew.things);
        assert_eq!(crowd.shiners.len(), anew.shiners.len());
        for (a, b) in crowd.shiners.iter().zip(&anew.shiners) {
            let same = ShinerRow {
                first: a.first,
                was: a.was,
                quick: a.quick,
                ..*b
            };
            assert_eq!(*a, same);
            let lamps = |crowd: &Crowd, row: &ShinerRow| {
                crowd.lamps[row.first as usize..][..row.count as usize].to_vec()
            };
            assert_eq!(lamps(&crowd, a), lamps(&anew, b));
        }
    }

    #[test]
    fn choices_have_the_chances_that_they_should() {
        let weights = [3.0, 0.0, 1.0, 0.25, 5.0, 0.75];
        let table = alias_table(&weights);
        let mut chances = [0.0; 6];
        for (i, (keep, other)) in table.iter().enumerate() {
            chances[i] += f64::from(*keep) / 6.0;
            chances[*other as usize] += f64::from(1.0 - keep) / 6.0;
        }
        for (chance, weight) in chances.iter().zip(weights) {
            assert!((chance - weight / 10.0).abs() < 1e-6, "{chances:?}");
        }
    }

    /// Games hide things by making them as small as nothing.
    #[test]
    fn things_without_a_size_keep_a_way_back() {
        let turn = Quat::from_euler(glam::EulerRot::XYZ, 0.3, 1.9, -0.7);
        let at = Vec3::new(3.0, 4.0, 5.0);
        for scale in [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 2.0],
            [2.0, 3.0, 0.0],
            [2.0, 0.0, -3.0],
            [0.0, 2.0, 3.0],
            [1e-30, 1e-30, 1e-30],
        ] {
            let place = Affine3A::from_scale_rotation_translation(Vec3::from(scale), turn, at);
            let found = with_size(place);
            assert!(found.inverse().is_finite(), "{scale:?}: {found}");
            for corner in [Vec3::ONE, Vec3::X, Vec3::NEG_Y, Vec3::Z] {
                let (a, b) = (
                    place.transform_point3(corner),
                    found.transform_point3(corner),
                );
                assert!(a.abs_diff_eq(b, 1e-4), "{scale:?}: {a} {b}");
            }
        }
        let place = Affine3A::from_scale_rotation_translation(Vec3::splat(1e-3), turn, at);
        assert_eq!(with_size(place), place);
    }
}
