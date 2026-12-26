//! The land around a house, up to the hills at the horizon.

use std::f32::consts::TAU;

use glam::{IVec2, Vec2, Vec3};

use super::Site;
use crate::LightError;
use crate::craft::noise::layers;
use crate::craft::shapes::sheet;
use crate::craft::{Skin, turned};

/// Rings around the origin: how far away, how high, and how high its hills are.
const RINGS: [[f32; 3]; 11] = [
    [31.0, -0.9, 0.0],
    [50.0, -1.0, 0.0],
    [85.0, -2.5, 0.5],
    [140.0, -7.0, 2.0],
    [230.0, -12.0, 5.0],
    [370.0, -10.0, 14.0],
    [560.0, 0.0, 30.0],
    [800.0, 12.0, 50.0],
    [1_050.0, 26.0, 78.0],
    [1_350.0, 44.0, 112.0],
    [1_700.0, 50.0, 150.0],
];
/// Which of them belong to the meadows, the woods and the hills, how many corners there are around and
/// from one ring to the next, and how large the picture is in metres.
const PARTS: [([usize; 2], [u32; 2], f32); 3] = [
    ([0, 5], [220, 5], 64.0),
    ([5, 8], [360, 8], 96.0),
    ([8, 10], [460, 10], 600.0),
];

/// How high the land is.
fn height(turn: f32, ring: f32, seed: u32) -> f32 {
    let i = (ring as usize).min(RINGS.len() - 2);
    let t = ring - i as f32;
    let [_, low, much] = std::array::from_fn(|k| RINGS[i][k] + (RINGS[i + 1][k] - RINGS[i][k]) * t);
    let far = layers(
        Vec2::new(turn * 14.0, ring * 0.5),
        IVec2::new(14, 64),
        4,
        seed,
    );
    low + much * (far + 0.25)
}

/// Meadows, woods and hills around a garden with a side of 68 m, and trees between them.
pub(super) fn land(site: &mut Site, skins: [Skin; 3], seed: u32) -> Result<(), LightError> {
    for (skin, ([from, to], [around, each], metres)) in skins.into_iter().zip(PARTS) {
        let counts = [around, each * (to - from) as u32];
        // The picture has to fit a whole number of times.
        let long = (RINGS[from][0] + RINGS[to][0]) * 0.5 * TAU;
        let size = Vec2::new(
            libm::roundf(long / metres).max(1.0) * metres,
            RINGS[to][0] - RINGS[from][0],
        );
        let ring = sheet(counts, size, |p| {
            let ring = from as f32 + (to - from) as f32 * p.y;
            let i = (ring as usize).min(RINGS.len() - 2);
            let far = RINGS[i][0] + (RINGS[i + 1][0] - RINGS[i][0]) * (ring - i as f32);
            // From above, right is where `x` goes, and the outside is up.
            let (sin, cos) = libm::sincosf(p.x * TAU);
            Vec3::new(sin * far, height(p.x, ring, seed), -cos * far)
        });
        site.kit.set(skin, ring, glam::Affine3A::IDENTITY)?;
    }
    Ok(())
}

/// Where a tree can stand between two distances, turned by some angle.
pub(super) fn spot(turn: f32, far: f32, seed: u32) -> glam::Affine3A {
    let i = RINGS
        .windows(2)
        .position(|w| far < w[1][0])
        .unwrap_or(RINGS.len() - 2);
    let ring = i as f32 + (far - RINGS[i][0]) / (RINGS[i + 1][0] - RINGS[i][0]);
    let (sin, cos) = libm::sincosf(turn * TAU);
    turned(
        sin * far,
        height(turn, ring, seed) - 0.1,
        -cos * far,
        turn * 9_000.0,
    )
}
