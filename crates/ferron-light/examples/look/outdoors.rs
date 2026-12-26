//! A place outdoors for looking at the sky: a house by a lake, trees, a wall and hills.

use ferron_light::glam::{Affine3A, Quat, Vec2, Vec3};
use ferron_light::{Bands, Eye, Matter, Mesh, World};

/// A cheap number from 0 to 1 that looks random.
fn chance(a: u32, b: u32) -> f32 {
    let mut n = a
        .wrapping_mul(0x9e37_79b1)
        .wrapping_add(b.wrapping_mul(0x85eb_ca77))
        .wrapping_add(1);
    for _ in 0..2 {
        n = (n ^ n >> 15).wrapping_mul(0xd168_aaad);
        n = (n ^ n >> 15).wrapping_mul(0xaf72_3597);
    }
    (n ^ n >> 15) as f32 / u32::MAX as f32
}

/// Smooth lumps about 1 wide.
fn lumps(at: Vec2, seed: u32) -> f32 {
    let cell = at.floor();
    let share = at - cell;
    let share = share * share * (3.0 - 2.0 * share);
    let corner = |x: f32, y: f32| {
        let (x, y) = ((cell.x + x) as i32, (cell.y + y) as i32);
        chance(x as u32 ^ seed << 16, y as u32)
    };
    let near = corner(0.0, 0.0) * (1.0 - share.x) + corner(1.0, 0.0) * share.x;
    let far = corner(0.0, 1.0) * (1.0 - share.x) + corner(1.0, 1.0) * share.x;
    near * (1.0 - share.y) + far * share.y
}

fn step(from: f32, to: f32, v: f32) -> f32 {
    let t = ((v - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// How high the land is. The lake has its surface at -1 m.
fn land(at: Vec2) -> f32 {
    let far = at.length();
    let rough = 0.35 * lumps(at / 9.0, 1) + 0.08 * lumps(at / 1.7, 2) - 0.2;
    let lake = ((at - Vec2::new(-75.0, 12.0)) / Vec2::new(52.0, 36.0)).length();
    let shore = step(1.25, 0.8, lake) * 3.5;
    let hills = step(250.0, 2200.0, far) * 110.0 * lumps(at / 620.0, 3)
        + step(60.0, 300.0, far) * 7.0 * lumps(at / 90.0, 4);
    rough + hills - shore
}

fn ground() -> Mesh {
    // Rings that get wider, so that there are small triangles near the eye.
    let (rings, around) = (190_u32, 256_u32);
    let mut mesh = Mesh::default();
    mesh.points.push(Vec3::Y * land(Vec2::ZERO));
    for ring in 1..=rings {
        let far = 0.35 * (libm::expf(ring as f32 * 0.0496) - 1.0) / 0.0496;
        for i in 0..around {
            let (sin, cos) = libm::sincosf(i as f32 / around as f32 * std::f32::consts::TAU);
            let at = Vec2::new(cos, sin) * far;
            mesh.points.push(Vec3::new(at.x, land(at), at.y));
        }
    }
    let corner = |ring: u32, i: u32| 1 + (ring - 1) * around + i % around;
    for i in 0..around {
        mesh.faces.push([0, corner(1, i + 1), corner(1, i)]);
        for ring in 1..rings {
            let [a, b] = [corner(ring, i), corner(ring, i + 1)];
            let [c, d] = [corner(ring + 1, i), corner(ring + 1, i + 1)];
            mesh.faces.extend([[a, b, d], [a, d, c]]);
        }
    }
    mesh.smooth()
}

/// Leaves of a tree: small sheets on a few round lumps, which are thicker on the outside.
fn leaves(seed: u32, high: f32, count: u32) -> Mesh {
    let mut mesh = Mesh::default();
    for i in 0..count {
        let n = |k: u32| chance(seed * 97 + k, i);
        let lump = (n(0) * 9.0) as u32;
        let m = |k: u32| chance(seed * 31 + lump, 500 + k);
        let middle = Vec3::new(m(0) - 0.5, m(1) * 0.6 - 0.1, m(2) - 0.5) * high * 0.5;
        let (sin, cos) = libm::sincosf(n(1) * std::f32::consts::TAU);
        let up = 2.0 * n(2) - 1.0;
        let out = Vec3::new(sin, 0.0, cos) * (1.0 - up * up).sqrt() + Vec3::Y * up;
        let at = middle + out * high * 0.19 * (0.35 + 0.65 * n(3)).sqrt() + Vec3::Y * high * 0.62;
        // They hang a little, and face the light.
        let normal = (out + Vec3::Y + Vec3::new(n(4), n(5), n(6)) * 1.6 - 0.8).normalize();
        let side = normal.any_orthonormal_vector();
        let side = Quat::from_axis_angle(normal, n(7) * 6.0) * side * (0.05 + 0.05 * n(8));
        let other = normal.cross(side) * 0.7;
        let first = mesh.points.len() as u32;
        mesh.points
            .extend([at - side, at - other, at + side, at + other]);
        mesh.faces
            .extend([[first, first + 1, first + 2], [first, first + 2, first + 3]]);
    }
    mesh
}

fn at(x: f32, y: f32, z: f32) -> Affine3A {
    Affine3A::from_translation(Vec3::new(x, y, z))
}

pub fn world() -> (World, Eye) {
    let mut world = World::new();
    let mut put = |mesh: Mesh, matter: Matter, place: Affine3A| {
        world.add(mesh, matter, place).expect("the shapes are fine");
    };
    let paint = |r, g, b| Matter::matte(Bands::of_srgb([r, g, b]));
    let grass = Matter {
        grain: 0.6,
        ..Matter::glossy(Bands::of_colour([0.085, 0.12, 0.035]), 0.75)
    };
    put(ground(), grass, Affine3A::IDENTITY);
    // The lake: small waves, so that it mirrors the sky but not like glass.
    let mut water = Mesh::default();
    let (wide, many) = (130.0, 320_u32);
    for y in 0..=many {
        for x in 0..=many {
            let p = (Vec2::new(x as f32, y as f32) / many as f32 - 0.5) * wide;
            let wave = 0.018 * lumps(p / Vec2::new(0.9, 1.6), 7) + 0.03 * lumps(p / 3.7, 8);
            water.points.push(Vec3::new(p.x, wave, p.y));
        }
    }
    for y in 0..many {
        for x in 0..many {
            let a = y * (many + 1) + x;
            let [b, c, d] = [a + 1, a + many + 1, a + many + 2];
            water.faces.extend([[a, c, d], [a, d, b]]);
        }
    }
    let lake = Matter {
        colour: Bands::of_colour([0.012, 0.02, 0.018]),
        bend: 1.333,
        rough: 0.04,
        ..Matter::default()
    };
    put(water.smooth(), lake, at(-75.0, -1.0, 12.0));

    // The house, with its front to the east.
    let house = at(-10.0, 0.1, -4.0) * Affine3A::from_rotation_y(0.35);
    let white = paint(226, 220, 206);
    let wood = Matter::glossy(Bands::of_srgb([92, 62, 42]), 0.5);
    let tiles = Matter::glossy(Bands::of_srgb([150, 74, 52]), 0.55);
    let wall =
        |put: &mut dyn FnMut(Mesh, Matter, Affine3A), size: [f32; 3], middle: [f32; 3], m| {
            put(
                Mesh::block(Vec3::from(size), 1.0),
                m,
                house * Affine3A::from_translation(Vec3::from(middle)),
            );
        };
    // Walls around a room of 8 x 2.8 x 6 m, with two windows and a door towards the eye (+z).
    wall(&mut put, [0.3, 3.2, 6.6], [-4.15, 1.4, 0.0], white);
    wall(&mut put, [0.3, 3.2, 6.6], [4.15, 1.4, 0.0], white);
    wall(&mut put, [8.0, 3.2, 0.3], [0.0, 1.4, -3.15], white);
    for (left, right) in [(-4.0, -2.9), (-1.5, -0.6), (0.6, 1.5), (2.9, 4.0)] {
        let middle = (left + right) / 2.0;
        wall(
            &mut put,
            [right - left, 3.2, 0.3],
            [middle, 1.4, 3.15],
            white,
        );
    }
    for x in [-2.2, 2.2] {
        wall(&mut put, [1.4, 1.1, 0.3], [x, 0.35, 3.15], white);
        wall(&mut put, [1.4, 0.7, 0.3], [x, 2.65, 3.15], white);
        wall(&mut put, [0.05, 1.4, 0.06], [x, 1.6, 3.15], wood);
        wall(&mut put, [1.4, 0.05, 0.06], [x, 1.6, 3.15], wood);
        let pane = Matter {
            thin: true,
            ..Matter::glass()
        };
        wall(&mut put, [1.4, 1.4, 0.004], [x, 1.6, 3.14], pane);
    }
    wall(&mut put, [1.2, 0.9, 0.3], [0.0, 2.55, 3.15], white);
    wall(&mut put, [1.2, 2.3, 0.08], [0.0, 0.95, 3.1], wood);
    wall(&mut put, [8.6, 0.2, 6.6], [0.0, -0.1, 0.0], wood);
    wall(&mut put, [8.6, 0.15, 6.6], [0.0, 3.05, 0.0], white);
    // The roof, and what is under it.
    for side in [-1.0, 1.0] {
        let tilt = Affine3A::from_rotation_x(side * 0.62);
        put(
            Mesh::block(Vec3::new(9.6, 0.14, 4.9), 1.0),
            tiles,
            house * at(0.0, 4.35, side * 1.93) * tilt,
        );
    }
    let mut gable = Mesh::default();
    for (x, turn) in [(-4.3_f32, true), (4.3, false)] {
        let first = gable.points.len() as u32;
        gable.points.extend([
            Vec3::new(x, 3.0, 3.3),
            Vec3::new(x, 3.0, -3.3),
            Vec3::new(x, 5.4, 0.0),
        ]);
        let face = [first, first + 1, first + 2];
        gable.faces.push(if turn {
            [face[1], face[0], face[2]]
        } else {
            face
        });
    }
    let sheet = Matter {
        thin: true,
        ..white
    };
    put(gable, sheet, house);
    wall(
        &mut put,
        [0.7, 1.9, 0.7],
        [2.4, 5.0, -1.2],
        paint(140, 120, 108),
    );
    // A lamp under the ceiling with 1,500 lm.
    let bulb = 0.09;
    let area = 4.0 * std::f32::consts::PI * bulb * bulb;
    put(
        Mesh::ball(bulb, 24),
        Matter::lamp(Bands::of_heat(2700.0), 1500.0, area),
        house * at(-0.4, 2.3, 0.4),
    );
    // A table and a chair in there.
    wall(&mut put, [1.6, 0.06, 0.9], [-1.6, 0.75, 1.2], wood);
    wall(&mut put, [0.5, 1.2, 0.5], [-2.9, 0.6, 1.0], tiles);

    // Trees.
    let bark = Matter {
        grain: 0.8,
        ..paint(94, 78, 62)
    };
    let leaf = Matter {
        colour: Bands::of_colour([0.05, 0.09, 0.02]),
        through: Bands::of_colour([0.035, 0.085, 0.012]),
        rough: 0.45,
        bend: 1.42,
        thin: true,
        ..Matter::default()
    };
    for (i, (x, z, high)) in [
        (-19.0, -10.0, 9.5),
        (-17.0, 17.0, 8.0),
        (-3.0, -13.0, 8.0),
        (-31.0, -22.0, 11.0),
        (-24.0, 34.0, 8.5),
        (-46.0, -34.0, 10.0),
        (-60.0, -38.0, 9.0),
    ]
    .into_iter()
    .enumerate()
    {
        let foot = land(Vec2::new(x, z)) - 0.1;
        let stem = [
            Vec2::new(0.034, 0.0),
            Vec2::new(0.022, 0.08),
            Vec2::new(0.017, 0.4),
            Vec2::new(0.004, 0.8),
            Vec2::new(0.0, 0.8),
        ]
        .map(|p| p * high);
        put(Mesh::turned(&stem, 16, 0.6), bark, at(x, foot, z));
        put(leaves(i as u32 + 1, high, 16_000), leaf, at(x, foot, z));
    }
    // A low wall of rough stones.
    let stone = Matter {
        grain: 0.5,
        ..Matter::glossy(Bands::of_srgb([142, 136, 126]), 0.7)
    };
    for i in 0..46_u32 {
        for row in 0..3_u32 {
            let n = |k| chance(i * 4 + row, k) - 0.5;
            let (x, z) = (-5.0 + i as f32 * 0.31 + 0.15 * (row % 2) as f32, 2.0);
            let z = z - 0.012 * (x - 4.0) * (x - 4.0);
            let size = Vec3::new(0.3 + 0.05 * n(0), 0.2 + 0.03 * n(1), 0.32 + 0.1 * n(2));
            let y = land(Vec2::new(x, z)) + 0.05 + 0.19 * row as f32;
            let turn = Quat::from_euler(
                ferron_light::glam::EulerRot::XYZ,
                0.12 * n(3),
                0.3 * n(4),
                0.12 * n(5),
            );
            put(
                Mesh::block(size, 1.0),
                stone,
                Affine3A::from_rotation_translation(turn, Vec3::new(x, y, z)),
            );
        }
    }
    // Things to compare colours with: a white, a grey and a red ball, and one of steel.
    for (i, matter) in [
        paint(243, 243, 243),
        paint(118, 118, 118),
        Matter::glossy(Bands::of_srgb([190, 30, 24]), 0.25),
        Matter::metal(ferron_light::Metal::Aluminium, 0.05),
    ]
    .into_iter()
    .enumerate()
    {
        let (x, z) = (0.6 + 0.75 * i as f32, 6.0 - 0.25 * i as f32);
        put(
            Mesh::ball(0.3, 64),
            matter,
            at(x, land(Vec2::new(x, z)) + 0.28, z),
        );
    }
    // To the west, over the lake.
    let from = Vec3::new(8.5, land(Vec2::new(8.5, 9.5)) + 1.7, 9.5);
    let mut eye = Eye::towards(from, Vec3::new(-14.0, 4.2, 4.0));
    eye.fov = 0.9;
    (world, eye)
}
