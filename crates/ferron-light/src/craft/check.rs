//! Checks for tests: whether shapes are closed, turned the right way, and don't lie in each other.

use std::collections::BTreeMap;

use glam::{Vec2, Vec3};

use crate::craft::kit::Assembly;
use crate::craft::{Kit, Skin};
use crate::{Bands, Matter, Mesh, World};

type Key = [u32; 3];

fn key(p: Vec3) -> Key {
    // Without a difference between 0 and -0.
    p.to_array().map(|v| (v + 0.0).to_bits())
}

/// What is wrong with a shape that should be closed.
pub(crate) fn faults(mesh: &Mesh) -> Vec<String> {
    let mut faults = vec![];
    if mesh.faces.is_empty() {
        return vec!["it has no triangles".into()];
    }
    if mesh.points.iter().any(|p| !p.is_finite()) || mesh.normals.iter().any(|n| !n.is_finite()) {
        return vec!["it has numbers that are none".into()];
    }
    // Every edge has one triangle on each side, which go along it in opposite directions.
    let mut numbers = BTreeMap::<Key, usize>::new();
    let ids: Vec<usize> = mesh
        .points
        .iter()
        .map(|p| {
            let next = numbers.len();
            *numbers.entry(key(*p)).or_insert(next)
        })
        .collect();
    let mut edges = BTreeMap::<(usize, usize), i32>::new();
    let mut group: Vec<usize> = (0..numbers.len()).collect();
    fn root(group: &mut [usize], mut i: usize) -> usize {
        while group[i] != i {
            group[i] = group[group[i]];
            i = group[i];
        }
        i
    }
    for face in &mesh.faces {
        let [a, b, c] = face.map(|i| ids[i as usize]);
        for (from, to) in [(a, b), (b, c), (c, a)] {
            let (low, high, one) = if from < to {
                (from, to, 1)
            } else {
                (to, from, -1)
            };
            *edges.entry((low, high)).or_default() += one;
            let (p, q) = (root(&mut group, from), root(&mut group, to));
            group[p] = q;
        }
    }
    let open: Vec<_> = edges.iter().filter(|(_, sum)| **sum != 0).collect();
    if !open.is_empty() {
        let at = numbers
            .iter()
            .find(|(_, i)| **i == open[0].0.0)
            .map(|(k, _)| k.map(f32::from_bits));
        faults.push(format!(
            "{} of {} edges are open, one at {at:?}",
            open.len(),
            edges.len()
        ));
    }
    // Each piece has its front outside.
    let mut volumes = BTreeMap::<usize, (f64, Vec3, u32)>::new();
    for face in &mesh.faces {
        let piece = root(&mut group, ids[face[0] as usize]);
        // As seen from its first corner, so that small pieces far from the origin count right.
        let first = mesh.points[face[0] as usize];
        let sum = volumes.entry(piece).or_insert((0.0, first, 0));
        sum.2 += 1;
        let [a, b, c] = face.map(|i| mesh.points[i as usize] - sum.1);
        sum.0 += f64::from(a.dot(b.cross(c))) / 6.0;
    }
    for (volume, at, count) in volumes.values() {
        if *volume < 0.0 {
            faults.push(format!(
                "a piece of {count} triangles near {at} is inside out, with {volume:.2e} m³"
            ));
        }
    }
    faults.extend(turned(mesh));
    faults
}

/// Normals that look away from the front of their triangles.
pub(crate) fn turned(mesh: &Mesh) -> Option<String> {
    let mut wrong = 0;
    let mut one = Vec3::ZERO;
    for face in &mesh.faces {
        let [a, b, c] = face.map(|i| mesh.points[i as usize]);
        let across = (b - a).cross(c - a);
        // Slivers have no direction that one could trust.
        if across.length() < 1e-9 {
            continue;
        }
        let normal = across.normalize();
        if face
            .iter()
            .any(|i| mesh.normals[*i as usize].dot(normal) < -0.1)
        {
            wrong += 1;
            one = a;
        }
    }
    (wrong > 0).then(|| {
        format!(
            "{wrong} of {} triangles have turned normals, one at {one}",
            mesh.faces.len()
        )
    })
}

/// A triangle in the world, and the thing that it belongs to.
struct Flat {
    corners: [Vec3; 3],
    normal: Vec3,
    thing: usize,
}

/// Area in which two triangles of a plane lie on each other.
fn shared(a: &Flat, b: &Flat) -> f32 {
    let right = a.normal.any_orthonormal_vector();
    let up = a.normal.cross(right);
    let middle = a.corners[0];
    let on = |p: Vec3| Vec2::new((p - middle).dot(right), (p - middle).dot(up));
    let mut left: Vec<Vec2> = a.corners.map(on).to_vec();
    let cut = b.corners.map(on);
    for i in 0..3 {
        let (p, q) = (cut[i], cut[(i + 1) % 3]);
        let side = |v: Vec2| (q - p).perp_dot(v - p);
        let mut next = vec![];
        for j in 0..left.len() {
            let (from, to) = (left[j], left[(j + 1) % left.len()]);
            let (s, t) = (side(from), side(to));
            if s >= 0.0 {
                next.push(from);
            }
            if (s > 0.0 && t < 0.0) || (s < 0.0 && t > 0.0) {
                next.push(from + (to - from) * (s / (s - t)));
            }
        }
        left = next;
        if left.len() < 3 {
            return 0.0;
        }
    }
    (1..left.len() - 1)
        .map(|i| (left[i] - left[0]).perp_dot(left[i + 1] - left[0]) / 2.0)
        .sum()
}

/// Places where surfaces that face the same way lie in one plane, so that a ray can't know which one it
/// meets: how much area, the things, and where. The largest come first.
pub(crate) fn fights(world: &World) -> Vec<(f32, [usize; 2], [Vec3; 2])> {
    const STEP: f32 = 4.0e-5;
    let mut planes = BTreeMap::<([i32; 3], i32), Vec<Flat>>::new();
    for (number, thing) in world.things.iter().enumerate() {
        let Some(thing) = thing else { continue };
        if world.matters[thing.matter.0 as usize].thin {
            continue;
        }
        let mesh = &world.meshes[thing.mesh.0 as usize];
        let large = thing.place.matrix3.x_axis.length() * mesh.radius();
        // Twigs and blades are too small to be seen.
        if mesh.faces.len() > 40_000 && large < 20.0 {
            continue;
        }
        for face in &mesh.faces {
            let corners = face.map(|i| thing.place.transform_point3(mesh.points[i as usize]));
            let across = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
            // Less than half a square centimetre can't be seen.
            if across.length() < 1.0e-4 {
                continue;
            }
            let normal = across.normalize();
            let way = (normal * 400.0).round().as_ivec3().to_array();
            let far = (normal.dot(corners[0]) / STEP) as i32;
            planes.entry((way, far)).or_default().push(Flat {
                corners,
                normal,
                thing: number,
            });
        }
    }
    let mut sums = BTreeMap::<[usize; 2], (f32, [Vec3; 2])>::new();
    let ends = |flat: &Flat| {
        let low = flat.corners[0].min(flat.corners[1]).min(flat.corners[2]);
        (
            low,
            flat.corners[0].max(flat.corners[1]).max(flat.corners[2]),
        )
    };
    for ((way, far), flats) in &planes {
        let next = planes.get(&(*way, far + 1));
        for (i, a) in flats.iter().enumerate() {
            let (low, high) = ends(a);
            let others = flats[i + 1..].iter().chain(next.into_iter().flatten());
            for b in others {
                let (l, h) = ends(b);
                if (l.cmpgt(high - 1e-4) & (h - l).cmpgt(Vec3::splat(1e-4))).any()
                    || (h.cmplt(low + 1e-4) & (h - l).cmpgt(Vec3::splat(1e-4))).any()
                {
                    continue;
                }
                // Two that lean by a hair can have the same numbers and still be apart.
                let apart = b
                    .corners
                    .map(|p| (p - a.corners[0]).dot(a.normal).abs())
                    .into_iter()
                    .fold(0.0, f32::max);
                if apart > 2.0 * STEP {
                    continue;
                }
                let area = shared(a, b);
                if area > 2.0e-5 {
                    let pair = [a.thing.min(b.thing), a.thing.max(b.thing)];
                    let sum = sums.entry(pair).or_insert((
                        0.0,
                        [(a.corners[0] + a.corners[1] + a.corners[2]) / 3.0, a.normal],
                    ));
                    sum.0 += area;
                }
            }
        }
    }
    let mut all: Vec<_> = sums
        .into_iter()
        .map(|(pair, (area, at))| (area, pair, at))
        .collect();
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    all
}

/// Whether all triangles lie in one plane and look the same way.
fn is_flat(mesh: &Mesh) -> bool {
    let normal = |face: &[u32; 3]| {
        let [a, b, c] = face.map(|i| mesh.points[i as usize]);
        (b - a).cross(c - a).normalize_or_zero()
    };
    let first = mesh.faces.first().map_or(Vec3::ZERO, normal);
    mesh.faces
        .iter()
        .all(|face| normal(face).dot(first) > 0.9999)
        && mesh
            .points
            .iter()
            .all(|p| (*p - mesh.points[0]).dot(first).abs() < 1e-6)
}

/// Everything that is wrong in a world.
pub(crate) fn world_faults(world: &World) -> Vec<String> {
    let mut faults = vec![];
    let mut seen = std::collections::BTreeSet::new();
    for (number, thing) in world.things.iter().enumerate() {
        let Some(thing) = thing else { continue };
        let matter = &world.matters[thing.matter.0 as usize];
        if !seen.insert((thing.mesh, matter.thin)) {
            continue;
        }
        let mesh = &world.meshes[thing.mesh.0 as usize];
        let at = thing.place.transform_point3(mesh.points[0]);
        let wrong = if matter.thin {
            turned(mesh).into_iter().collect()
        } else if matter.glow != Bands::NONE && is_flat(mesh) {
            // A lamp that shines to one side.
            vec![]
        } else {
            self::faults(mesh)
        };
        faults.extend(
            wrong
                .into_iter()
                .map(|fault| format!("thing {number} at {at:.2}: {fault}")),
        );
    }
    // The box around a thing.
    let around = |number: usize| {
        let Some(thing) = &world.things[number] else {
            return String::new();
        };
        let mesh = &world.meshes[thing.mesh.0 as usize];
        let (mut low, mut high) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for point in &mesh.points {
            let point = thing.place.transform_point3(*point);
            (low, high) = (low.min(point), high.max(point));
        }
        format!("{number} from {low:.2} to {high:.2}")
    };
    for (area, [a, b], [at, normal]) in fights(world) {
        faults.push(format!(
            "{:.2} cm² of a plane at {at:.3} that looks along {normal:.2} belong to {} and {}",
            area * 1e4,
            around(a),
            around(b),
        ));
    }
    faults
}

/// Materials that send out more light than falls on them, in one of the bands. Light that is thrown
/// back and forth between such things would grow forever.
pub(crate) fn gains(world: &World) -> Vec<String> {
    let mut faults = vec![];
    for (number, matter) in world.matters.iter().enumerate() {
        let mut most = Bands::NONE;
        match matter.pictures.colour {
            None => most = Bands::ALL,
            Some(picture) => {
                for [r, g, b, _] in world.pictures[picture.0 as usize]
                    .picture
                    .pixels
                    .iter()
                    .step_by(61)
                {
                    let colour = Bands::of_srgb([*r, *g, *b]);
                    most = Bands(std::array::from_fn(|i| most.0[i].max(colour.0[i])));
                }
            }
        }
        let clear = matter.clear * (1.0 - matter.metal);
        for i in 0..4 {
            let sent = matter.colour.0[i] * most.0[i]
                + matter.through.0[i] * (1.0 - matter.metal) * (1.0 - clear);
            if sent > 1.001 && clear < 1.0 && matter.metal < 1.0 {
                faults.push(format!(
                    "matter {number} sends out {sent:.2} of band {i}: {matter:?}"
                ));
                break;
            }
        }
    }
    faults
}

/// A few materials for tests of shapes.
pub(crate) struct Palette {
    pub(crate) kit: Kit,
    pub(crate) solid: [Skin; 4],
    pub(crate) thin: Skin,
}

impl Palette {
    pub(crate) fn new() -> Self {
        let mut kit = Kit::default();
        let solid = std::array::from_fn(|_| kit.plain(Matter::default()));
        let thin = kit.plain(Matter {
            thin: true,
            ..Matter::default()
        });
        Self { kit, solid, thin }
    }

    /// Put it alone into a world and look for what is wrong.
    pub(crate) fn faults(&self, assembly: Assembly) -> Vec<String> {
        let mut kit = self.kit.clone();
        match kit.build(assembly, glam::Affine3A::IDENTITY) {
            Ok(_) => world_faults(&kit.world),
            Err(error) => vec![error.to_string()],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::craft::*;

    fn one(skin: Skin, mesh: Mesh) -> Assembly {
        let mut all = Assembly::new();
        all.add(skin, mesh);
        all
    }

    #[test]
    fn finds_what_is_wrong() {
        let block = Mesh::block(Vec3::ONE, 1.0);
        assert_eq!(faults(&block), Vec::<String>::new());
        assert!(!faults(&block.clone().inside_out()).is_empty());
        let mut open = block.clone();
        open.faces.pop();
        assert!(!faults(&open).is_empty());
        let palette = Palette::new();
        let mut both = one(palette.solid[0], block.clone());
        both.add(palette.solid[1], block.at(0.5, 0.0, 0.0));
        // Half of four sides lies in the other block's.
        let found = palette.faults(both);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].contains("20000.00 cm²"), "{found:?}");
    }

    #[test]
    fn all_shapes_are_whole() {
        let palette = Palette::new();
        let [a, b, c, d] = palette.solid;
        let t = palette.thin;
        let window = WindowSkins {
            wood: a,
            glass: t,
            metal: b,
        };
        let wide = Vec2::new(0.6, 1.4);
        let (case, rooms) = bookcase(Vec3::new(0.9, 2.2, 0.3), 6, a);
        let (tub, water) = bathtub(a, b, c);
        let plants = |(wood, leaves): (Mesh, Mesh)| {
            let mut all = one(a, wood);
            all.add(t, leaves);
            all
        };
        let mut shades = Assembly::new();
        shades.copies(a, slat(0.5, 0.046, 0.007), slat_places(wide, 20.0));
        let growth = Growth {
            high: 6.0,
            wide: 4.0,
            bare: 1.8,
            trunk: 0.12,
            leaves: 3000,
            leaf: 0.08,
        };
        let mut posts = Assembly::new();
        posts.include(
            railing(
                &[
                    Vec3::ZERO,
                    Vec3::new(2.0, 0.0, 0.0),
                    Vec3::new(4.0, 1.0, 0.0),
                ],
                0.95,
                0.12,
                &baluster(0.95),
                a,
                b,
            ),
            at(0.0, 0.0, 0.0),
        );
        posts.add(a, newel(1.05).at(-0.1, 0.0, 0.0));
        let vault = Vault {
            spring: 3.0,
            rise: 2.4,
            point: 0.27,
        };
        let v = Vec2::new;
        let circles = [
            (Vec2::ZERO, 0.5),
            (v(0.5, 0.0), 0.16),
            (v(-0.5, 0.0), 0.16),
            (v(0.0, 0.5), 0.16),
            (v(0.0, -0.5), 0.16),
        ];
        let pier = shafts(&circles, 96);
        let mut leaves = Assembly::new();
        leaves.copies(a, crocket(0.2), wreath(&pier, 0.2, 0.03, 0.0));
        let hole = Hole::arched(0.4, 0.0, 1.6, 2.6, Arch::Pointed);
        let all: Vec<(&str, Assembly)> = vec![
            (
                "web",
                one(a, vault.web(Vec2::ZERO, [v(2.0, 1.5), v(2.0, -1.5)], 0.2)),
            ),
            (
                "web of an apse",
                one(a, vault.web(Vec2::ZERO, [v(2.0, 0.0), v(1.6, -1.2)], 0.2)),
            ),
            (
                "rib",
                one(
                    a,
                    rib(
                        &vault.arch(v(-2.0, -1.5), v(2.0, 1.5), 16),
                        &rib_outline(0.2, 0.2),
                    ),
                ),
            ),
            ("foot", one(a, stack(&circles, 96, &foot_rings(0.6, 0.18)))),
            (
                "capital",
                one(a, stack(&circles, 96, &capital_rings(1.0, 1.6, 0.2))),
            ),
            ("leaf", one(a, crocket(0.3))),
            ("leaves", leaves),
            ("tracery", one(a, tracery(v(2.4, 6.0), 0.12, 0.24))),
            ("rose", one(a, rose_tracery(3.0, 0.12, 0.24))),
            (
                "hood",
                one(a, hood(&hole, 0.0, 0.1, &rib_outline(0.1, 0.1))),
            ),
            ("finial", one(a, finial(0.5))),
            ("chain", one(a, chain(1.0, 0.06))),
            ("wing", wing(wide, [2, 4], 0.0, true, &window)),
            (
                "glass door",
                wing(Vec2::new(0.7, 2.2), [2, 4], 0.4, true, &window),
            ),
            ("window frame", window_frame(wide, 0.1, true, a)),
            ("door frame", window_frame(wide, 0.1, false, a)),
            ("shutter", shutter(wide, a, b)),
            ("slats", shades),
            ("door", door(Vec2::new(0.85, 2.05), &[0.7, 1.0], a, b)),
            ("railing", posts),
            ("stairs", stairs(9, 0.175, 0.28, 1.0, a, b)),
            ("curtain", one(t, curtain(Vec2::new(0.8, 2.4), 6.0, 1))),
            ("rod", rod(1.8, a)),
            (
                "car",
                car(&CarSkins {
                    paint: a,
                    chrome: b,
                    glass: t,
                    red: t,
                    rubber: c,
                    white: d,
                    leather: c,
                    dark: d,
                })
                .body,
            ),
            ("mantel", mantel(a, b)),
            (
                "crown",
                one(
                    a,
                    along(
                        &[
                            Vec2::ZERO,
                            Vec2::new(4.0, 0.0),
                            Vec2::new(4.0, 3.0),
                            Vec2::new(0.0, 3.0),
                            Vec2::ZERO,
                        ],
                        2.8,
                        &Moulding::Crown.outline(0.1, 0.1),
                    ),
                ),
            ),
            (
                "casing",
                one(
                    a,
                    around(wide, &Moulding::Casing.outline(0.09, 0.02), false),
                ),
            ),
            (
                "table",
                table(Vec3::new(1.8, 0.75, 0.9), turned_leg(0.72, 0.07), a),
            ),
            (
                "tapered table",
                table(Vec3::new(1.0, 0.45, 0.6), tapered_leg(0.42, 0.05), a),
            ),
            ("round table", round_table(0.35, 0.72, a, b)),
            ("chair", chair(a, b)),
            ("sofa", sofa(2.1, a, b, &[c, d])),
            ("armchair", armchair(a, b, 3)),
            ("bookcase", case),
            ("books", books_row(0.8, rooms[1].1, 0.25, 0.95, 5, a, b)),
            (
                "lying book",
                lying_book(Vec3::new(0.03, 0.22, 0.15), 7, a, b),
            ),
            ("open book", open_book(a, b)),
            (
                "counter",
                counter(
                    &[
                        (Unit::Door, 0.45),
                        (Unit::Sink, 0.6),
                        (Unit::Drawers, 0.6),
                        (Unit::Gap, 0.6),
                        (Unit::Door, 0.4),
                    ],
                    a,
                    b,
                    c,
                ),
            ),
            ("sink", butler_sink(a, b)),
            ("tap", tap(0.2, 0.3, a)),
            ("tub", tub),
            ("bath water", one(a, water)),
            ("basin", washbasin(a, b)),
            ("wine glass", one(a, wine_glass())),
            ("wine", one(a, wine())),
            ("tumbler", one(a, tumbler())),
            ("bottle", one(a, bottle())),
            ("pan", pan(0.12, 0.07, a, b)),
            ("pot", pot(0.11, 0.13, a, b)),
            ("kettle", kettle(a, b)),
            ("bowl", one(a, bowl(0.14, 0.08))),
            ("plate", one(a, plate(0.13))),
            ("cup", one(a, cup(0.04, 0.085))),
            ("vase", one(a, vase(0.3))),
            ("framed", framed(Vec2::new(0.6, 0.4), 0.05, a, b)),
            ("prism", one(a, prism(0.06, 0.12))),
            ("towel", one(a, towel(Vec2::new(0.5, 1.2), 0.012, 1))),
            ("folded", one(a, folded(Vec3::new(0.4, 0.12, 0.3), 4))),
            ("logs", logs(12, 0.6, 0.35, a, b, 3)),
            ("apple", one(a, apple())),
            ("lemon", one(a, lemon())),
            ("globe", earth_globe(a, b, c)),
            ("knife", one(a, knife())),
            ("fork", one(a, fork())),
            ("spoon", one(a, spoon())),
            ("long clock", long_clock(4.2, a, b, c, d, t)),
            ("ladder", ladder(a)),
            ("clock", wall_clock(0.16, 10.15, a, b, c, t)),
            ("stool", stool(0.65, a)),
            ("page", one(t, page(Vec2::new(0.21, 0.297), 2))),
            ("filament", one(a, filament())),
            ("bulb", bulb(t, a)),
            ("ball", one(a, craft_ball())),
            ("flame", one(a, flame())),
            ("candle", candle(0.2, 0.011, a, b, 4).body),
            ("candlestick", candlestick(0.2, a)),
            ("lantern", lantern(0.25, t, a).body),
            ("desk lamp", desk_lamp(a, b, c).body),
            ("table lamp", shaded_lamp(0.55, a, t, b).body),
            ("floor lamp", shaded_lamp(1.6, a, t, b).body),
            ("pendant", pendant(0.8, a, b, c).body),
            ("bare bulb", bare_bulb(0.8, t, a).body),
            ("sconce", sconce(a, t).body),
            ("chandelier", chandelier(8, 0.5, 1.0, a, b, c).body),
            ("spot", spot(40.0, a).body),
            ("neon", one(a, neon("OPEN 24", 0.2).1)),
            ("lantern post", lantern_post(a, t).body),
            ("tree", plants(tree(&growth, 3))),
            ("grass", one(t, grass(500, 0.08, 3))),
            ("hedge", {
                let (leaves, dark) = hedge(Vec3::new(1.0, 1.2, 0.6), false, 900, 0.05, 3);
                plants((dark, leaves))
            }),
            ("bush", {
                let (leaves, dark) = hedge(Vec3::new(0.8, 0.8, 0.8), true, 700, 0.05, 3);
                plants((dark, leaves))
            }),
            ("ivy", plants(ivy(Vec2::new(2.0, 3.0), 5, 900, 2))),
            ("flowerpot", flowerpot(0.15, 0.26, a, b)),
            ("rubber plant", plants(potted(Pot::Rubber, 1))),
            ("fern", plants(potted(Pot::Fern, 2))),
            ("sword", {
                let (_, leaves) = potted(Pot::Sword, 3);
                one(t, leaves)
            }),
            ("herb", plants(potted(Pot::Herb, 4))),
            ("palm", plants(potted(Pot::Palm, 5))),
            ("flowers", {
                let [stems, leaves, petals] = flowers(9, 0.4, 0.15, 0.05, 6);
                let mut all = plants((stems, leaves));
                all.add(t, petals);
                all
            }),
            ("fallen", one(t, fallen(50, 2.0, 0.07, 6))),
        ];
        let mut wrong = 0;
        for (name, assembly) in all {
            for fault in palette.faults(assembly) {
                println!("{name}: {fault}");
                wrong += 1;
            }
        }
        assert_eq!(wrong, 0);
    }

    fn craft_ball() -> Mesh {
        globe(0.03)
    }
}
