//! A small room that has one of everything, and is made in a few milliseconds.

use glam::{Affine3A, Vec2, Vec3};

use super::{EYES, Kind, Place, Site};
use crate::craft::furniture::{table, tapered_leg};
use crate::craft::kit::{Assembly, at, turned};
use crate::craft::lamps::{desk_lamp, globe, pendant};
use crate::craft::places::clear_sky;
use crate::craft::shapes::{Arch, Hole, bow, lathe, pierced};
use crate::{Bands, Eye, LightError, Matter, Mesh, Metal};

/// How thick the walls are.
const WALL: f32 = 0.2;
/// The inside of the room.
const SIZE: Vec3 = Vec3::new(5.0, 2.6, 4.0);

/// A small room with a window to the south, a door to the west, two lamps, a mirror and some things to
/// throw, in a meadow. It has few triangles and no pictures, so it also suits tests and slow computers.
///
/// # Errors
///
/// Returns an error if the world can't take one of its shapes, which would be a bug.
pub fn room() -> Result<Place, LightError> {
    let mut site = Site::default();
    let kit = &mut site.kit;
    let plaster = kit.plain(Matter::matte(Bands::of_srgb([232, 228, 218])));
    let green = kit.plain(Matter::matte(Bands::of_srgb([96, 132, 104])));
    let floor = kit.plain(Matter::glossy(Bands::of_srgb([142, 98, 62]), 0.28));
    let meadow = kit.plain(Matter::matte(Bands::of_srgb([92, 112, 52])));
    let paint = kit.plain(Matter::glossy(Bands::of_srgb([168, 44, 34]), 0.2));
    let blue = kit.plain(Matter::glossy(Bands::of_srgb([44, 74, 122]), 0.3));
    let white = kit.plain(Matter::glossy(Bands::of_srgb([236, 234, 228]), 0.35));
    let wood = kit.plain(Matter::glossy(Bands::of_srgb([178, 132, 84]), 0.4));
    let steel = kit.plain(Matter::metal(Metal::Aluminium, 0.18));
    let silver = kit.plain(Matter::metal(Metal::Silver, 0.0));
    let glass = kit.plain(Matter::glass());

    // The south wall with the window, and the west wall with the door.
    let half = Vec3::new(SIZE.x / 2.0, 0.0, SIZE.z / 2.0);
    let window = Hole {
        low: Vec2::new(1.4, 0.9),
        high: Vec2::new(3.0, 2.1),
        arch: Arch::Flat,
    };
    let door = Hole {
        low: Vec2::new(2.6, 0.0),
        high: Vec2::new(3.5, 2.05),
        arch: Arch::Flat,
    };
    let mut walls = Assembly::new();
    let west = turned(-half.x - WALL / 2.0, 0.0, half.z, 90.0);
    walls.add(
        plaster,
        pierced(Vec2::new(SIZE.x, SIZE.y), WALL, &[window]).at(-half.x, 0.0, half.z + WALL / 2.0),
    );
    walls.add(
        green,
        pierced(Vec2::new(SIZE.z, SIZE.y), WALL, &[door]).placed(west),
    );
    let block = |low: Vec3, high: Vec3| {
        let middle = (low + high) / 2.0;
        Mesh::block(high - low, 1.0).at(middle.x, middle.y, middle.z)
    };
    let boxes = [
        // North and east.
        (
            plaster,
            Vec3::new(-half.x, 0.0, -half.z - WALL),
            Vec3::new(half.x, SIZE.y, -half.z),
        ),
        (
            blue,
            Vec3::new(half.x, 0.0, -half.z),
            Vec3::new(half.x + WALL, SIZE.y, half.z),
        ),
        // The roof goes over the walls.
        (
            white,
            Vec3::new(-half.x - WALL, SIZE.y, -half.z - WALL),
            Vec3::new(half.x + WALL, SIZE.y + 0.15, half.z + WALL),
        ),
        (
            floor,
            Vec3::new(-half.x - WALL, -0.1, -half.z - WALL),
            Vec3::new(half.x + WALL, 0.0, half.z + WALL),
        ),
    ];
    for (skin, low, high) in boxes {
        walls.add(skin, block(low, high));
        site.solid(low, high);
    }
    let far = Vec3::new(30.0, 0.0, 30.0);
    walls.add(meadow, block(-far - Vec3::Y, far - Vec3::Y * 0.05));
    // A frame around the mirror on the north wall.
    walls.add(
        wood,
        block(
            Vec3::new(-1.0, 0.7, -half.z),
            Vec3::new(0.6, 2.0, -half.z + 0.03),
        ),
    );
    walls.add(
        silver,
        block(
            Vec3::new(-0.94, 0.76, -half.z + 0.03),
            Vec3::new(0.54, 1.94, -half.z + 0.034),
        ),
    );
    site.kit.build(walls, Affine3A::IDENTITY)?;
    site.solid(-far - Vec3::Y, far - Vec3::Y * 0.05);
    // What is left of the walls beside the openings, for people.
    for (low, high) in [
        (Vec2::ZERO, Vec2::new(window.low.x, SIZE.y)),
        (Vec2::new(window.high.x, 0.0), Vec2::new(SIZE.x, SIZE.y)),
        (
            Vec2::new(window.low.x, 0.0),
            Vec2::new(window.high.x, window.low.y),
        ),
    ] {
        let from = Vec3::new(-half.x, 0.0, half.z);
        site.solid(from + low.extend(0.0), from + high.extend(WALL));
    }
    for (low, high) in [(0.0, door.low.x), (door.high.x, SIZE.z)] {
        site.solid(
            Vec3::new(-half.x - WALL, 0.0, half.z - high),
            Vec3::new(-half.x, SIZE.y, half.z - low),
        );
    }

    let leaf = Vec3::new(0.88, 2.03, 0.04);
    let hung = |size: Vec3| Mesh::block(size, 1.0).at(size.x / 2.0, size.y / 2.0, 0.0);
    let mut all = Assembly::new();
    all.add(white, hung(leaf));
    for side in [-0.05, 0.05] {
        all.add(steel, globe(0.028).at(leaf.x - 0.07, 1.0, side));
    }
    site.hinged(
        ("door", Kind::Door),
        all,
        None,
        west * at(door.low.x + 0.01, 0.01, 0.0),
        (0.0, 105.0),
        Some(leaf),
    )?;
    let one = Vec3::new(0.795, 1.19, 0.03);
    let edge = half.z + WALL + 0.03;
    let edges = [window.low.x, window.high.x].map(|x| x - half.x);
    for (hinge, open) in [
        (at(edges[0], window.low.y, edge), -172.0),
        (turned(edges[1], window.low.y, edge, 180.0), 172.0),
    ] {
        let mut all = Assembly::new();
        all.add(paint, hung(one));
        site.hinged(
            ("shutters", Kind::Shutter),
            all,
            None,
            hinge,
            (0.0, open),
            None,
        )?;
    }

    let desk = Vec3::new(1.4, 0.74, 0.7);
    let spot = at(1.55, 0.0, -1.35);
    let leg = tapered_leg(0.70, 0.05);
    site.kit.build(table(desk, leg, wood), spot)?;
    let from = Vec3::new(1.55, 0.0, -1.35);
    let around = Vec3::new(desk.x / 2.0, 0.0, desk.z / 2.0);
    site.solid(
        from - around + Vec3::Y * (desk.y - 0.1),
        from + around + Vec3::Y * desk.y,
    );
    site.lamp(
        "ceiling lamp",
        pendant(0.5, paint, white, steel),
        (globe(0.045), Bands::of_heat(2_900.0), 900.0),
        at(0.4, SIZE.y, 0.1),
    )?;
    site.lamp(
        "desk lamp",
        desk_lamp(blue, white, steel),
        (globe(0.028), Bands::of_heat(3_200.0), 450.0),
        turned(2.0, desk.y, -1.45, 150.0),
    )?;

    // Things to take and to throw.
    let ball = |radius: f32| {
        let mut line = bow(radius, -90.0, 90.0, 24);
        (line[0].x, line[24].x) = (0.0, 0.0);
        lathe(&line, 48, 1.0).at(0.0, radius, 0.0)
    };
    for (name, skin, mesh, place, mass, size) in [
        (
            "glass ball",
            glass,
            ball(0.07),
            at(1.25, desk.y, -1.25),
            3.6,
            Vec3::splat(0.14),
        ),
        (
            "mirror ball",
            silver,
            ball(0.09),
            at(-0.9, 0.0, 0.9),
            0.8,
            Vec3::splat(0.18),
        ),
        (
            "crate",
            wood,
            Mesh::block(Vec3::splat(0.42), 1.0).at(0.0, 0.21, 0.0),
            turned(1.9, 0.0, 1.35, 24.0),
            7.0,
            Vec3::splat(0.42),
        ),
        (
            "book",
            paint,
            Mesh::block(Vec3::new(0.16, 0.035, 0.23), 1.0).at(0.0, 0.0175, 0.0),
            turned(1.62, desk.y, -1.2, -18.0),
            0.6,
            Vec3::new(0.16, 0.035, 0.23),
        ),
    ] {
        let mut all = Assembly::new();
        all.add(skin, mesh);
        site.loose(name, all, place, mass, size)?;
    }

    let direction = Vec3::new(-0.32, 0.56, 0.76).normalize();
    site.kit.world.set_sky(clear_sky(direction, 0.32, 64, 1));
    let eye = |from: [f32; 3], to: [f32; 3]| Eye {
        fov: 1.1,
        ..Eye::towards(Vec3::from(from), Vec3::from(to))
    };
    let start = eye([-1.9, EYES, 1.4], [1.2, 0.9, -1.4]);
    let mut place = site.finish(start, 1_500.0, &[("shutters", 1.0)]);
    place.views = vec![
        ("room", start),
        ("window", eye([1.9, EYES, -0.9], [-0.6, 1.2, 2.0])),
        ("mirror", eye([0.9, EYES, 1.5], [-0.4, 1.3, -2.0])),
        ("outside", eye([-6.0, EYES, 5.5], [-0.5, 1.2, 0.5])),
    ];
    Ok(place)
}
