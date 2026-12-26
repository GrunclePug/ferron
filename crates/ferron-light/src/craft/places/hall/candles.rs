//! Candles and everything that holds them.

use std::f32::consts::{FRAC_PI_2, TAU};

use glam::{Affine3A, Vec2, Vec3};

use super::super::Site;
use super::*;
use crate::craft::*;
use crate::{Bands, LightError};

type Done = Result<(), LightError>;

/// The lumens of one candle, and its heat in kelvins.
const LUMENS: f32 = 12.0;
const HEAT: f64 = 1_850.0;

/// Put something with burning candles somewhere.
pub(super) fn flames(
    site: &mut Site,
    name: &str,
    body: Assembly,
    lights: Vec<Affine3A>,
    place: Affine3A,
) -> Done {
    let lumens = LUMENS * lights.len() as f32;
    site.lamp(
        name,
        Lamp { body, lights },
        (flame(), Bands::of_heat(HEAT), lumens),
        place,
    )
}

/// A candle that burned for a while at a place in something larger.
fn stand(
    all: &mut Assembly,
    lights: &mut Vec<Affine3A>,
    s: &Skins,
    [high, radius]: [f32; 2],
    place: Affine3A,
    seed: u32,
) {
    let one = candle(high, radius, s.wax, s.wick, seed);
    lights.extend(one.lights.iter().map(|light| place * *light));
    all.include(one.body, place);
}

/// A dish for a candle with a spike, whose upper side is at the origin.
fn dish(radius: f32) -> crate::Mesh {
    let r = radius;
    let line = [
        [0.0, -0.030],
        [0.30 * r, -0.030],
        [0.42 * r, -0.020],
        [0.96 * r, -0.004],
        [r, 0.006],
        [0.96 * r, 0.008],
        [0.86 * r, 0.0],
        [0.0, 0.0],
    ]
    .map(Vec2::from);
    lathe(&line, 24, 0.7)
}

/// A crown of light: a ring with candles that hangs on a chain. The origin is at the ceiling, and the
/// ring `down` metres below it.
fn corona(radius: f32, count: u32, down: f32, s: &Skins, seed: u32) -> (Assembly, Vec<Affine3A>) {
    let mut all = Assembly::new();
    let mut lights = vec![];
    let around: Vec<Vec3> = (0..=96)
        .map(|i| {
            let (sin, cos) = libm::sincosf((i % 96) as f32 / 96.0 * TAU);
            Vec3::new(radius * cos, -down, radius * sin)
        })
        .collect();
    let band = [
        [-0.004, -0.085],
        [0.004, -0.085],
        [0.004, 0.085],
        [-0.004, 0.085],
    ]
    .map(Vec2::from);
    all.add(s.gilding, sweep(&around, &band, Vec3::Y, 0.5));
    for (y, thick) in [
        (-0.088, 0.013),
        (0.088, 0.013),
        (-0.045, 0.006),
        (0.045, 0.006),
    ] {
        all.add(s.brass, ring(radius, thick, 96, 8).at(0.0, y - down, 0.0));
    }
    let mut roses = vec![];
    let mut points = vec![];
    for i in 0..count {
        let turn = Affine3A::from_rotation_y(i as f32 / count as f32 * TAU);
        let foot = turn * at(0.0, 0.135 - down, radius);
        all.add(s.brass, dish(0.048).placed(foot));
        all.add(
            s.brass,
            tube(&[Vec3::Y * -0.028, Vec3::Y * -0.052], |_| 0.012, 10).placed(foot),
        );
        let high = 0.15 + 0.07 * ((i * 7 + seed) % 5) as f32 / 5.0;
        stand(
            &mut all,
            &mut lights,
            s,
            [high, 0.0135],
            foot * at(0.0, -0.0005, 0.0),
            seed + i,
        );
        roses.push(turn * at(0.0, -down, radius + 0.003) * Affine3A::from_rotation_x(FRAC_PI_2));
        points.push(
            Affine3A::from_rotation_y((i as f32 + 0.5) / count as f32 * TAU)
                * at(0.0, 0.09 - down, radius),
        );
    }
    let rose = [
        [0.0, 0.0],
        [0.030, 0.0],
        [0.026, 0.008],
        [0.016, 0.006],
        [0.010, 0.014],
        [0.0, 0.016],
    ]
    .map(Vec2::from);
    all.copies(s.brass, lathe(&rose, 12, 0.6), roses);
    all.copies(s.gilding, crocket(0.13), points);
    // Six rods up to a knob on the chain.
    let top = -down + radius * 1.35;
    for i in 0..6 {
        let (sin, cos) = libm::sincosf((i as f32 + 0.25) / 6.0 * TAU);
        let out = Vec3::new(sin * radius, -down + 0.09, cos * radius);
        all.add(
            s.iron,
            tube(
                &[out, Vec3::new(sin * 0.05, top, cos * 0.05)],
                |_| 0.0075,
                8,
            ),
        );
    }
    let knob = [
        [0.0, -0.16],
        [0.02, -0.15],
        [0.012, -0.11],
        [0.06, -0.06],
        [0.085, 0.0],
        [0.06, 0.05],
        [0.02, 0.08],
        [0.028, 0.12],
        [0.0, 0.14],
    ]
    .map(Vec2::from);
    all.add(
        s.brass,
        lathe(
            &curve(&knob, 3)
                .into_iter()
                .map(|p| Vec2::new(p.x.max(0.0), p.y))
                .collect::<Vec<_>>(),
            24,
            0.8,
        )
        .at(0.0, top, 0.0),
    );
    all.add(s.iron, chain(-top - 0.13, 0.13));
    (all, lights)
}

/// A turned stick of brass for one large candle that stands on the floor.
fn floor_stick(high: f32, s: &Skins) -> Assembly {
    let mut all = Assembly::new();
    let h = high;
    let mut line = vec![Vec2::ZERO];
    line.extend(curve(
        &[
            [0.150, 0.0],
            [0.152, 0.018],
            [0.120, 0.040],
            [0.060, 0.070],
            [0.030, 0.110],
            [0.046, 0.150],
            [0.022, 0.190],
            [0.017, h * 0.38],
            [0.040, h * 0.43],
            [0.017, h * 0.48],
            [0.015, h * 0.80],
            [0.034, h * 0.84],
            [0.016, h * 0.88],
            [0.040, h * 0.95],
            [0.085, h - 0.008],
            [0.088, h + 0.004],
        ]
        .map(Vec2::from),
        4,
    ));
    line.push(Vec2::new(0.078, h + 0.002));
    line.push(Vec2::new(0.03, h - 0.004));
    line.push(Vec2::new(0.0, h - 0.004));
    all.add(s.brass, lathe(&line, 32, 0.7));
    all
}

/// The same with its candle.
pub(super) fn tall_candle(high: f32, s: &Skins, seed: u32) -> (Assembly, Vec<Affine3A>) {
    let mut all = floor_stick(high, s);
    let mut lights = vec![];
    let tall = 0.42 + 0.05 * (seed % 4) as f32;
    stand(
        &mut all,
        &mut lights,
        s,
        [tall, 0.026],
        at(0.0, high - 0.0045, 0.0),
        seed,
    );
    (all, lights)
}

/// A stand with seven candles on two arms that bow upwards, `high` metres to the lowest one.
fn seven(high: f32, s: &Skins, seed: u32) -> (Assembly, Vec<Affine3A>) {
    let mut all = Assembly::new();
    let h = high;
    let mut line = vec![Vec2::ZERO];
    line.extend(curve(
        &[
            [0.17, 0.0],
            [0.17, 0.02],
            [0.12, 0.05],
            [0.05, 0.09],
            [0.028, 0.16],
            [0.050, 0.20],
            [0.022, 0.25],
            [0.020, h * 0.52],
            [0.045, h * 0.57],
            [0.020, h * 0.62],
            [0.018, h * 1.10],
            [0.030, h * 1.16],
            [0.014, h * 1.20],
            [0.014, h * 1.24],
        ]
        .map(Vec2::from),
        4,
    ));
    line.push(Vec2::new(0.0, h * 1.24));
    all.add(s.brass, lathe(&line, 28, 0.7));
    let mut lights = vec![];
    for k in -3_i32..=3 {
        let x = k as f32 * 0.135;
        let y = h * 1.24 + 0.03 - 0.045 * (k * k) as f32 * 0.5;
        if k != 0 {
            let low = h * (0.92 - 0.10 * k.abs() as f32) + 0.10;
            let path = curve(
                &[
                    Vec3::new(0.0, low, 0.0),
                    Vec3::new(x * 0.55, low + 0.02, 0.0),
                    Vec3::new(x * 0.95, low + (y - low) * 0.45, 0.0),
                    Vec3::new(x, y - 0.025, 0.0),
                ],
                8,
            );
            all.add(s.brass, tube(&path, |_| 0.0085, 10));
        }
        all.add(s.brass, dish(0.042).at(x, y, 0.0));
        stand(
            &mut all,
            &mut lights,
            s,
            [0.20 + 0.02 * ((k + 5) as u32 * 3 % 5) as f32, 0.0125],
            at(x, y - 0.0005, 0.0),
            seed + (k + 3) as u32,
        );
    }
    (all, lights)
}

/// A rack with small candles in cups of red glass, on steps of iron. About half of them burn.
fn rack(s: &Skins, seed: u32) -> (Assembly, Vec<Affine3A>) {
    let mut all = Assembly::new();
    let mut lights = vec![];
    let cup = [
        [0.0, 0.0],
        [0.024, 0.0],
        [0.0285, 0.012],
        [0.031, 0.062],
        [0.0295, 0.062],
        [0.027, 0.014],
        [0.0225, 0.006],
        [0.0, 0.006],
    ]
    .map(Vec2::from);
    let cup = lathe(&cup, 20, 0.7);
    let mut cups = vec![];
    let mut dice = crate::craft::noise::Dice::new(seed);
    for row in 0..4 {
        let (y, z) = (0.78 + 0.11 * row as f32, 0.20 - 0.13 * row as f32);
        all.add(
            s.iron,
            rounded(Vec3::new(1.16, 0.010, 0.115), 0.003).at(0.0, y - 0.0052, z),
        );
        for side in [-1.0_f32, 1.0] {
            all.add(
                s.iron,
                bar(
                    Vec3::new(side * 0.55, 0.0, z),
                    Vec3::new(side * 0.55, y - 0.008, z),
                    0.018,
                    0.018,
                    0.003,
                ),
            );
        }
        for k in 0..13 {
            let place = at((k as f32 - 6.0) * 0.086, y + 0.0002, z + dice.about(0.004));
            cups.push(place);
            let wax = dice.within(0.012, 0.034);
            all.add(
                s.wax,
                lathe(
                    &[
                        Vec2::new(0.0, 0.0063),
                        Vec2::new(0.0205, 0.0063),
                        Vec2::new(0.0205, 0.0063 + wax),
                        Vec2::new(0.0, 0.006 + wax),
                    ],
                    14,
                    0.6,
                )
                .placed(place),
            );
            if dice.chance(0.55) {
                lights.push(
                    place * at(0.0, 0.0105 + wax, 0.0) * Affine3A::from_scale(Vec3::splat(0.75)),
                );
            }
            all.add(
                s.wick,
                tube(
                    &[Vec3::Y * (0.004 + wax), Vec3::Y * (0.0125 + wax)],
                    |_| 0.0007,
                    6,
                )
                .placed(place),
            );
        }
    }
    all.copies(s.ruby_cup, cup, cups);
    for y in [0.12, 0.62] {
        all.add(
            s.iron,
            bar(
                Vec3::new(-0.55, y, -0.18),
                Vec3::new(0.55, y, -0.18),
                0.016,
                0.016,
                0.003,
            ),
        );
        for side in [-1.0_f32, 1.0] {
            all.add(
                s.iron,
                bar(
                    Vec3::new(side * 0.55, y, -0.18),
                    Vec3::new(side * 0.55, y, 0.2),
                    0.016,
                    0.016,
                    0.003,
                ),
            );
        }
    }
    (all, lights)
}

pub(super) fn candles(site: &mut Site, s: &Skins, seed: u32) -> Done {
    // The crowns hang from the middles of the bays.
    let crown = NAVE_TOP - 0.42;
    for (i, bay) in [1.5_f32, 2.5, 3.5].into_iter().enumerate() {
        let (body, lights) = corona(1.25, 24, crown - 6.6, s, seed ^ (10 * i as u32));
        flames(
            site,
            &format!("crown {}", i + 1),
            body,
            lights,
            at(0.0, crown, -BAY * bay),
        )?;
    }
    // Stands with seven candles at the steps and at the altar.
    for (i, (x, y, z, turn)) in [
        (-3.55, CHOIR, -26.75, 12.0),
        (3.55, CHOIR, -26.75, -12.0),
        (-2.75, CHOIR, -35.0, 25.0),
        (2.75, CHOIR, -35.0, -25.0),
    ]
    .into_iter()
    .enumerate()
    {
        let (body, lights) = seven(1.22, s, 40 + 10 * i as u32);
        flames(
            site,
            &format!("seven candles {}", i + 1),
            body,
            lights,
            turned(x, y, z, turn),
        )?;
        site.solid(
            Vec3::new(x - 0.2, y, z - 0.2),
            Vec3::new(x + 0.2, y + 1.9, z + 0.2),
        );
    }
    let (body, lights) = rack(s, seed ^ 3);
    let place = turned(-9.35, 0.0, -15.0, 90.0);
    flames(site, "small candles", body, lights, place)?;
    site.solid(Vec3::new(-10.0, 0.0, -15.6), Vec3::new(-9.05, 1.2, -14.4));
    // Candles in the aisles, on arms at the piers.
    for (i, z) in [-6.0_f32, -12.0, -18.0, -24.0, -30.0]
        .into_iter()
        .enumerate()
    {
        for side in [-1.0_f32, 1.0] {
            if side < 0.0 && i == 3 {
                // The stairs of the pulpit are there.
                continue;
            }
            let mut arm = Assembly::new();
            let mut lights = vec![];
            arm.add(
                s.iron,
                extrude(&circle(0.055, 20), 0.014, 0.4).at(0.0, 0.0, 0.004),
            );
            let scroll = curve(
                &[
                    Vec3::new(0.0, 0.0, 0.005),
                    Vec3::new(0.0, -0.07, 0.10),
                    Vec3::new(0.0, -0.05, 0.22),
                    Vec3::new(0.0, 0.055, 0.265),
                ],
                8,
            );
            arm.add(s.iron, tube(&scroll, |_| 0.008, 8));
            arm.add(s.brass, dish(0.055).at(0.0, 0.085, 0.265));
            stand(
                &mut arm,
                &mut lights,
                s,
                [0.21, 0.0155],
                at(0.0, 0.0845, 0.265),
                70 + i as u32,
            );
            let place = turned(side * (AXIS + 0.79), 2.12, z, side * 90.0);
            let name = if side < 0.0 { "north" } else { "south" };
            flames(
                site,
                &format!("{name} candle {}", i + 1),
                arm,
                lights,
                place,
            )?;
        }
    }
    Ok(())
}

/// Six sticks of an altar with their candles, a lamp of red glass that always burns, and the large
/// candle of Easter.
pub(super) fn altar_lights(site: &mut Site, s: &Skins, altar: Affine3A, top: f32) -> Done {
    for k in 0..6 {
        let x: f32 = [-1.22, -0.92, -0.62, 0.62, 0.92, 1.22][k];
        let high = 0.36 - 0.05 * (x.abs() - 0.62) / 0.6;
        let mut one = candlestick(high, s.gold);
        let mut lights = vec![];
        stand(
            &mut one,
            &mut lights,
            s,
            [0.30 - 0.02 * (k % 3) as f32, 0.013],
            at(0.0, high - 0.0055, 0.0),
            k as u32,
        );
        flames(
            site,
            &format!("altar candle {}", k + 1),
            one,
            lights,
            altar * at(x, top + 0.0045, -0.24),
        )?;
    }
    // The red lamp hangs far down from the vault.
    let from = NAVE_TOP - 0.36;
    let hook = at(0.0, from, -33.0);
    let down = from - 4.3;
    let mut all = Assembly::new();
    let mut lights = vec![];
    let bowl = [
        [0.0, -0.13],
        [0.03, -0.128],
        [0.075, -0.09],
        [0.092, -0.02],
        [0.085, 0.05],
        [0.080, 0.05],
        [0.087, -0.02],
        [0.071, -0.086],
        [0.03, -0.123],
        [0.0, -0.125],
    ]
    .map(Vec2::from);
    all.add(s.ruby_cup, lathe(&bowl, 32, 0.8).at(0.0, -down, 0.0));
    all.add(
        s.gold,
        ring(0.087, 0.0075, 40, 8).at(0.0, 0.053 - down, 0.0),
    );
    all.add(
        s.gold,
        ring(0.048, 0.007, 32, 8).at(0.0, -0.118 - down, 0.0),
    );
    stand(
        &mut all,
        &mut lights,
        s,
        [0.10, 0.024],
        at(0.0, -0.1228 - down, 0.0),
        9,
    );
    for i in 0..3 {
        let (sin, cos) = libm::sincosf(i as f32 * TAU / 3.0);
        all.add(
            s.gold,
            tube(
                &[
                    Vec3::new(0.087 * sin, 0.055 - down, 0.087 * cos),
                    Vec3::new(0.012 * sin, 0.62 - down, 0.012 * cos),
                ],
                |_| 0.0028,
                6,
            ),
        );
    }
    all.add(
        s.gold,
        lathe(
            &[
                [0.0, 0.60],
                [0.03, 0.605],
                [0.034, 0.62],
                [0.015, 0.66],
                [0.0, 0.67],
            ]
            .map(Vec2::from),
            20,
            0.7,
        )
        .at(0.0, -down, 0.0),
    );
    all.add(s.brass, chain(down - 0.66, 0.05));
    flames(site, "red lamp", all, lights, hook)?;
    let mut body = floor_stick(1.02, s);
    let mut lights = vec![];
    stand(
        &mut body,
        &mut lights,
        s,
        [1.05, 0.040],
        at(0.0, 1.0155, 0.0),
        21,
    );
    flames(site, "large candle", body, lights, at(-2.2, CHOIR, -33.9))?;
    site.solid(
        Vec3::new(-2.4, CHOIR, -34.1),
        Vec3::new(-2.0, CHOIR + 2.0, -33.7),
    );
    Ok(())
}
