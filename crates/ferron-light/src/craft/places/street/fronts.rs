//! What the buildings along the street have in common: walls with windows and the rooms behind them,
//! shop windows, and what ends the street.

use glam::{Affine3A, Vec2, Vec3};

use super::{ALLEY, END, FACE, Front, NORTH, SOUTH, Site, Skins, tubes};
use crate::craft::Skin;
use crate::craft::fittings::{bar, curtain, slat, wing};
use crate::craft::kit::{Assembly, Model, at, turned};
use crate::craft::lamps::globe;
use crate::craft::noise::Dice;
use crate::craft::places::Kind;
use crate::craft::places::building::{Laid, laid};
use crate::craft::shapes::{Arch, Hole, lathe, pierced, rounded, rounded_between, sweep, tube};
use crate::{Bands, LightError, Matter, Mesh};

/// The upper part of a building.
pub(super) struct House {
    /// Height of the shop below.
    pub ground: f32,
    /// Height of each storey.
    pub storey: f32,
    pub floors: u32,
    /// Windows in each storey.
    pub bays: u32,
    pub wall: Skin,
    pub trim: Skin,
    /// Which of the two window colours.
    pub dark: bool,
    /// Rooms with light: the storey and the window, each from 0, with kelvins and lumens.
    pub lit: &'static [(u32, u32, f64, f32)],
}

/// Shapes that all buildings use.
pub(super) struct Stock {
    sashes: [Model; 2],
    niche: Model,
    blind: [Model; 3],
    gauze: Model,
    drape: Model,
    sill: Mesh,
    lintel: Mesh,
    bracket: Mesh,
}

/// The opening of a window.
const WINDOW: Vec2 = Vec2::new(1.06, 1.78);

/// A window of two parts that slide up and down, in its frame. The middle of its lower edge is at the
/// origin.
fn sash(wood: Skin, pane: Skin, metal: Skin) -> Assembly {
    let mut all = Assembly::new();
    let (w, h) = (WINDOW.x, WINDOW.y);
    let (x, thick) = (w / 2.0, 0.05);
    let post = |x0: f32, y0: f32, x1: f32, y1: f32, z: f32, deep: f32| {
        rounded_between(
            Vec3::new(x0, y0, z - deep / 2.0),
            Vec3::new(x1, y1, z + deep / 2.0),
            0.004,
        )
    };
    // The frame, which goes a bit into the wall.
    all.add(
        wood,
        post(-x - 0.01, -0.01, -x + thick, h + 0.01, 0.0, 0.14),
    );
    all.add(wood, post(x - thick, -0.01, x + 0.01, h + 0.01, 0.0, 0.14));
    all.add(
        wood,
        post(
            -x + thick - 0.002,
            h - thick,
            x - thick + 0.002,
            h + 0.01,
            0.0,
            0.1385,
        ),
    );
    all.add(
        wood,
        post(
            -x + thick - 0.002,
            -0.01,
            x - thick + 0.002,
            thick,
            0.0,
            0.1385,
        ),
    );
    let half = h / 2.0;
    for (y0, y1, z) in [
        (thick, half + 0.02, -0.022),
        (half - 0.02, h - thick, 0.022),
    ] {
        let (a, b) = (-x + thick - 0.001, x - thick + 0.001);
        let bar_ = 0.045;
        all.add(wood, post(a, y0 - 0.001, a + bar_, y1 + 0.001, z, 0.036));
        all.add(wood, post(b - bar_, y0 - 0.001, b, y1 + 0.001, z, 0.036));
        for (p, q) in [(y0 - 0.001, y0 + bar_), (y1 - 0.038, y1 + 0.001)] {
            all.add(
                wood,
                post(a + bar_ - 0.002, p, b - bar_ + 0.002, q, z, 0.0352),
            );
        }
        all.add(
            wood,
            post(-0.011, y0 + bar_ - 0.002, 0.011, y1 - 0.036, z, 0.026),
        );
        let size = Vec2::new(b - a - 2.0 * bar_ + 0.004, y1 - y0 - 0.079);
        all.add(
            pane,
            Mesh::wall(size, 1.0).at(0.0, (y0 + bar_ + y1 - 0.038) / 2.0, z),
        );
    }
    all.add(
        metal,
        rounded(Vec3::new(0.05, 0.018, 0.03), 0.006).at(0.0, half + 0.026, -0.03),
    );
    all
}

impl Stock {
    pub(super) fn new(site: &mut Site, s: &Skins) -> Result<Self, LightError> {
        // A room behind a window, open towards the street.
        let mut niche = Assembly::new();
        let (wide, high, deep) = (1.985, 2.78, 2.6);
        let tunnel = pierced(
            Vec2::new(wide, high),
            deep,
            &[Hole::flat(0.04, 0.05, wide - 0.08, high - 0.09)],
        );
        niche.add(s.warm, tunnel.at(-wide / 2.0, -0.80, -deep / 2.0));
        niche.add(
            s.warm,
            rounded(Vec3::new(wide - 0.002, high - 0.002, 0.05), 0.002).at(
                0.0,
                high / 2.0 - 0.80,
                -deep - 0.02,
            ),
        );
        // A shelf and a picture at the back, for those who look up.
        niche.add(
            s.walnut,
            rounded(Vec3::new(0.9, 0.9, 0.30), 0.004).at(0.52, 0.55, -deep + 0.16),
        );
        niche.include(
            crate::craft::furniture::framed(Vec2::new(0.55, 0.72), 0.04, s.brass, s.sea),
            at(-0.50, 0.95, -deep + 0.012),
        );
        let half_blind = |site: &mut Site, down: f32| {
            let mut all = Assembly::new();
            let slat = slat(WINDOW.x + 0.02, 0.05, 0.003);
            let count = (down / 0.042) as u32;
            let tilt = Affine3A::from_rotation_x(0.75);
            all.copies(
                s.ivory,
                slat,
                (0..count)
                    .map(|i| at(0.0, WINDOW.y + 0.01 - 0.042 * i as f32, 0.0) * tilt)
                    .collect(),
            );
            site.kit.model(all)
        };
        let one = |mesh: Mesh, skin: Skin| {
            let mut all = Assembly::new();
            all.add(skin, mesh);
            all
        };
        let sill = [
            [-0.205, -0.09],
            [0.075, -0.09],
            [0.085, -0.075],
            [0.085, -0.02],
            [0.070, -0.005],
            [-0.205, 0.012],
        ]
        .map(Vec2::from);
        let path = |half: f32| [Vec3::X * -half, Vec3::X * half];
        let lintel = [
            [-0.10, 0.0],
            [0.030, 0.0],
            [0.036, 0.012],
            [0.036, 0.185],
            [0.060, 0.205],
            [0.060, 0.235],
            [-0.10, 0.245],
        ]
        .map(Vec2::from);
        let bracket = [
            [-0.05, -0.40],
            [0.03, -0.38],
            [0.07, -0.30],
            [0.07, -0.20],
            [0.16, -0.11],
            [0.23, -0.08],
            [0.23, 0.0],
            [-0.05, 0.0],
        ]
        .map(Vec2::from);
        Ok(Self {
            sashes: [
                site.kit.model(sash(s.white_wood, s.pane, s.brass))?,
                site.kit.model(sash(s.green, s.pane, s.brass))?,
            ],
            niche: site.kit.model(niche)?,
            blind: [
                half_blind(site, 0.55)?,
                half_blind(site, 1.05)?,
                half_blind(site, 1.80)?,
            ],
            gauze: site
                .kit
                .model(one(curtain(Vec2::new(0.54, 2.0), 3.6, 21), s.gauze))?,
            drape: site
                .kit
                .model(one(curtain(Vec2::new(0.42, 2.0), 2.7, 22), s.drape))?,
            sill: sweep(&path(WINDOW.x / 2.0 + 0.11), &sill, Vec3::Y, 0.4),
            lintel: sweep(&path(WINDOW.x / 2.0 + 0.16), &lintel, Vec3::Y, 0.4),
            bracket: sweep(&[Vec3::X * -0.055, Vec3::X * 0.055], &bracket, Vec3::Y, 0.5),
        })
    }

    /// Everything above the shops.
    pub(super) fn upper(
        &self,
        site: &mut Site,
        s: &Skins,
        f: &Front,
        house: &House,
        seed: u32,
    ) -> Result<(), LightError> {
        let mut dice = Dice::new(seed ^ 0xb1);
        let high = house.floors as f32 * house.storey + 1.0;
        let top = house.ground + high;
        let step = f.wide / house.bays as f32;
        let mut windows = vec![];
        for floor in 0..house.floors {
            for bay in 0..house.bays {
                windows.push((
                    floor,
                    bay,
                    Vec2::new(
                        (bay as f32 + 0.5) * step,
                        house.ground + floor as f32 * house.storey + 0.86,
                    ),
                ));
            }
        }
        let holes: Vec<Hole> = windows
            .iter()
            .map(|(_, _, p)| {
                Hole::flat(p.x - WINDOW.x / 2.0, p.y - house.ground, WINDOW.x, WINDOW.y)
            })
            .collect();
        let mut all = Assembly::new();
        all.add(
            house.wall,
            pierced(Vec2::new(f.wide - 0.004, high), 0.34, &holes)
                .shifted(Vec2::new(dice.unit() * 2.0, dice.unit() * 2.0))
                .at(0.002, house.ground, -0.17),
        );
        let spots: Vec<Affine3A> = windows.iter().map(|(_, _, p)| at(p.x, p.y, 0.0)).collect();
        all.copies(house.trim, self.sill.clone(), spots.clone());
        all.copies(
            house.trim,
            self.lintel.clone(),
            spots
                .iter()
                .map(|p| *p * at(0.0, WINDOW.y - 0.001, 0.0))
                .collect(),
        );
        // The cornice on its brackets, and a band over the shop.
        let cornice = [
            [-0.10, 0.0],
            [0.06, 0.0],
            [0.08, 0.05],
            [0.24, 0.07],
            [0.26, 0.16],
            [0.31, 0.19],
            [0.36, 0.27],
            [0.37, 0.33],
            [-0.10, 0.36],
        ]
        .map(Vec2::from);
        let long = |y: f32| [Vec3::new(0.003, y, 0.0), Vec3::new(f.wide - 0.003, y, 0.0)];
        all.add(house.trim, sweep(&long(top - 0.42), &cornice, Vec3::Y, 0.4));
        let count = (f.wide / 0.62) as u32;
        all.copies(
            house.trim,
            self.bracket.clone(),
            (0..count)
                .map(|i| {
                    at(
                        (i as f32 + 0.5) * f.wide / count as f32,
                        top - 0.421 + 0.055,
                        0.0,
                    )
                })
                .collect(),
        );
        let band = [
            [-0.05, 0.0],
            [0.05, 0.0],
            [0.055, 0.05],
            [0.10, 0.08],
            [0.10, 0.13],
            [-0.05, 0.16],
        ]
        .map(Vec2::from);
        all.add(
            house.trim,
            sweep(&long(house.ground - 0.02), &band, Vec3::Y, 0.4),
        );
        // What is behind: the roof and the mass of the house.
        all.add(
            s.concrete,
            rounded_between(
                Vec3::new(0.01, top - 0.62, -2.98),
                Vec3::new(f.wide - 0.01, top - 0.40, -0.32),
                0.004,
            ),
        );
        all.add(
            house.wall,
            rounded_between(
                Vec3::new(0.012, house.ground - 0.4, -9.0),
                Vec3::new(f.wide - 0.012, top - 0.41, -2.97),
                0.004,
            ),
        );
        site.kit.build(all, f.place)?;
        for (floor, bay, p) in windows {
            let here = f.place * at(p.x, p.y, 0.0);
            site.kit.put(
                &self.sashes[usize::from(house.dark)],
                here * at(0.0, 0.0, -0.13),
            );
            site.kit.put(&self.niche, here * at(0.0, 0.0, -0.335));
            let lit = house
                .lit
                .iter()
                .find(|(f, b, _, _)| (*f, *b) == (floor, bay));
            let what = dice.below(6);
            let inside = here * at(0.0, 0.0, -0.40);
            match what {
                0 | 1 => {
                    for side in [-1.0_f32, 1.0] {
                        let x = side * dice.within(0.30, 0.52);
                        site.kit
                            .put(&self.gauze, inside * at(x, WINDOW.y + 0.08, 0.0));
                    }
                }
                2 => {
                    for side in [-1.0_f32, 1.0] {
                        let x = side * dice.within(0.42, 0.62);
                        site.kit
                            .put(&self.drape, inside * at(x, WINDOW.y + 0.08, 0.0));
                    }
                }
                _ => {
                    let which = if lit.is_some() {
                        dice.below(2)
                    } else {
                        what - 3
                    };
                    site.kit.put(&self.blind[which], inside);
                }
            }
            if let Some((_, _, kelvins, lumens)) = lit {
                let shape = globe(0.10);
                let area = shape.area();
                let place = here * at(dice.about(0.2), 1.55, -1.7);
                let middle = Vec3::from(place.translation);
                site.glow(
                    &format!(
                        "{} {}{}",
                        f.name,
                        ["first", "second", "third"][floor as usize],
                        bay
                    ),
                    (shape, vec![Affine3A::IDENTITY], area),
                    (Bands::of_heat(*kelvins), *lumens),
                    place,
                    middle,
                )?;
            }
        }
        Ok(())
    }
}

/// A shop at the street: where its door is, and how it is painted.
pub(super) struct Shop {
    /// Name of its door.
    pub name: &'static str,
    /// The middle of the door, and the width of the opening.
    pub door: f32,
    pub paint: Skin,
    pub pier: Skin,
    /// Height of what is below the glass.
    pub riser: f32,
    /// The least number of panes on both sides of the door.
    pub floor: Skin,
    pub floor2: Skin,
    pub laid: Laid,
    pub wall: Skin,
    /// How deep the room is.
    pub deep: f32,
}

const HEAD: f32 = 3.06;
/// Height of the ceilings in the shops.
pub(super) const CEILING: f32 = 3.32;
const DOOR: Vec2 = Vec2::new(0.98, 2.42);
/// Half of a pier at the ends.
pub(super) const PIER: f32 = 0.42;

impl Shop {
    /// The front, and the empty room behind it.
    pub(super) fn build(
        &self,
        site: &mut Site,
        s: &Skins,
        f: &Front,
        house: &House,
        seed: u32,
    ) -> Result<(), LightError> {
        let mut all = Assembly::new();
        let wide = f.wide;
        let mut dice = Dice::new(seed ^ 0x5b);
        // Piers with a foot and a head.
        for x in [PIER / 2.0, wide - PIER / 2.0] {
            let post = |w: f32, y0: f32, y1: f32, z: f32| {
                rounded_between(
                    Vec3::new(x - w / 2.0, y0, -0.35 - 0.1 * z),
                    Vec3::new(x + w / 2.0, y1, z),
                    0.006,
                )
            };
            all.add(self.pier, post(PIER - 0.006, 0.42, HEAD + 0.02, 0.040));
            all.add(self.pier, post(PIER - 0.002, -0.01, 0.40, 0.075));
            all.add(self.pier, post(PIER - 0.004, 0.40, 0.44, 0.058));
            all.add(
                self.pier,
                post(PIER - 0.003, HEAD - 0.20, HEAD - 0.02, 0.062),
            );
        }
        // The board for the name, with a cornice.
        let top = house.ground - 0.02;
        // Duller than the rest, so that it doesn't show the letters twice.
        let board = site.kit.like(self.paint, |matter| Matter {
            rough: matter.rough * 4.0,
            ..matter
        });
        all.add(
            board,
            rounded_between(
                Vec3::new(0.004, HEAD, -0.335),
                Vec3::new(wide - 0.004, top, 0.030),
                0.004,
            ),
        );
        let frame = [
            [-0.03, 0.0],
            [0.018, 0.0],
            [0.030, 0.012],
            [0.030, 0.028],
            [0.018, 0.045],
            [-0.03, 0.045],
        ]
        .map(Vec2::from);
        for y in [HEAD + 0.045, top - 0.13] {
            all.add(
                self.paint,
                sweep(
                    &[Vec3::new(0.08, y, 0.03), Vec3::new(wide - 0.08, y, 0.03)],
                    &frame,
                    Vec3::Y,
                    0.4,
                ),
            );
        }
        // Glass on both sides of the door.
        let z = -0.17;
        let (d0, d1) = (
            self.door - DOOR.x / 2.0 - 0.06,
            self.door + DOOR.x / 2.0 + 0.06,
        );
        let post = |x0: f32, y0: f32, x1: f32, y1: f32, deep: f32| {
            rounded_between(
                Vec3::new(x0, y0, z - deep / 2.0),
                Vec3::new(x1, y1, z + deep / 2.0),
                0.004,
            )
        };
        let transom = DOOR.y + 0.03;
        let mut runs = vec![];
        if d0 > PIER + 0.3 {
            runs.push((PIER - 0.004, d0 + 0.002));
        }
        if d1 < wide - PIER - 0.3 {
            runs.push((d1 - 0.002, wide - PIER + 0.004));
        }
        for (a, b) in &runs {
            let (a, b) = (*a, *b);
            // The riser with its fields.
            all.add(self.paint, post(a, -0.01, b, self.riser, 0.10));
            all.add(
                self.paint,
                rounded_between(
                    Vec3::new(a, self.riser - 0.002, z - 0.09),
                    Vec3::new(b, self.riser + 0.045, z + 0.115),
                    0.008,
                ),
            );
            let count = libm::roundf((b - a) / 1.55).max(1.0) as u32;
            let step = (b - a) / count as f32;
            for i in 0..count {
                let x = a + step * (i as f32 + 0.5);
                if self.riser > 0.3 {
                    let field = Vec3::new(step - 0.20, self.riser - 0.18, 0.020);
                    all.add(
                        self.paint,
                        rounded(field, 0.008).at(x, self.riser / 2.0, z + 0.055),
                    );
                }
            }
            let low = self.riser + 0.043;
            for i in 0..=count {
                let x = a + step * i as f32;
                let half = if i == 0 || i == count { 0.035 } else { 0.022 };
                let (p, q) = ((x - half).max(a), (x + half).min(b));
                all.add(self.paint, post(p, low, q, HEAD + 0.002, 0.075));
            }
            all.add(
                self.paint,
                post(a + 0.003, transom, b - 0.003, transom + 0.05, 0.068),
            );
            all.add(
                self.paint,
                post(a + 0.003, HEAD - 0.05, b - 0.003, HEAD + 0.004, 0.066),
            );
            for (y0, y1) in [(low, transom + 0.004), (transom + 0.046, HEAD - 0.045)] {
                let size = Vec2::new(b - a - 0.05, y1 - y0);
                all.add(
                    s.pane,
                    Mesh::wall(size, 1.0).at((a + b) / 2.0, (y0 + y1) / 2.0, z),
                );
            }
            f.solid(
                site,
                Vec3::new(a, 0.0, z - 0.1),
                Vec3::new(b, HEAD, z + 0.1),
            );
        }
        // The door with a window over it.
        for x in [d0, d1 - 0.056] {
            all.add(self.paint, post(x, -0.01, x + 0.056, HEAD + 0.003, 0.11));
        }
        all.add(
            self.paint,
            post(
                d0 + 0.054,
                transom - 0.024,
                d1 - 0.054,
                transom + 0.03,
                0.105,
            ),
        );
        all.add(
            s.pane,
            Mesh::wall(Vec2::new(DOOR.x + 0.02, HEAD - transom - 0.02), 1.0).at(
                self.door,
                (HEAD + transom + 0.02) / 2.0,
                z,
            ),
        );
        all.add(
            s.stone,
            rounded_between(
                Vec3::new(d0 + 0.052, -0.05, -0.345),
                Vec3::new(d1 - 0.052, 0.014, 0.05),
                0.006,
            ),
        );
        // The room.
        let (x0, x1, back) = (0.10, wide - 0.10, -self.deep);
        let mut wall = |a: Vec3, b: Vec3| {
            all.add(
                self.wall,
                rounded_between(a, b, 0.002)
                    .shifted(Vec2::new(dice.unit() * 2.0, dice.unit() * 2.0)),
            );
        };
        wall(
            Vec3::new(x0 - 0.09, -0.028, back - 0.1),
            Vec3::new(x0, CEILING + 0.04, -0.33),
        );
        wall(
            Vec3::new(x1, -0.028, back - 0.1),
            Vec3::new(x1 + 0.09, CEILING + 0.04, -0.33),
        );
        wall(
            Vec3::new(x0 - 0.05, -0.029, back - 0.099),
            Vec3::new(x1 + 0.05, CEILING + 0.039, back),
        );
        all.add(
            s.white,
            rounded_between(
                Vec3::new(x0 - 0.06, CEILING, back - 0.06),
                Vec3::new(x1 + 0.06, CEILING + 0.05, -0.30),
                0.002,
            ),
        );
        let [first, second] = laid(
            Vec2::new(x0 - 0.01, back - 0.01),
            Vec2::new(x1 + 0.01, -0.24),
            0.0,
            0.02,
            self.laid,
            seed ^ 0xf1,
        );
        for mesh in first {
            all.add(self.floor, mesh);
        }
        for mesh in second {
            all.add(self.floor2, mesh);
        }
        all.add(
            s.concrete,
            rounded_between(
                Vec3::new(x0 - 0.08, -0.30, back - 0.08),
                Vec3::new(x1 + 0.08, -0.018, -0.02),
                0.002,
            ),
        );
        site.kit.build(all, f.place)?;
        for (a, b) in [
            (
                Vec3::new(0.0, 0.0, back - 0.1),
                Vec3::new(x0, CEILING, 0.04),
            ),
            (
                Vec3::new(x1, 0.0, back - 0.1),
                Vec3::new(wide, CEILING, 0.04),
            ),
            (
                Vec3::new(0.0, 0.0, back - 0.4),
                Vec3::new(wide, CEILING, back),
            ),
            (Vec3::new(0.0, 0.0, -0.36), Vec3::new(PIER, CEILING, 0.06)),
            (
                Vec3::new(wide - PIER, 0.0, -0.36),
                Vec3::new(wide, CEILING, 0.06),
            ),
        ] {
            f.solid(site, a, b);
        }
        // The door opens into the shop.
        let mut leaf = wing(
            Vec2::new(DOOR.x - 0.016, DOOR.y - 0.03),
            [1, 1],
            0.34,
            false,
            &crate::craft::fittings::WindowSkins {
                wood: self.paint,
                glass: s.pane,
                metal: s.brass,
            },
        );
        for z in [-0.075, 0.075] {
            leaf.add(
                s.brass,
                tube(
                    &[
                        Vec3::new(DOOR.x - 0.045, 0.82, z),
                        Vec3::new(DOOR.x - 0.045, 1.38, z),
                    ],
                    |_| 0.011,
                    12,
                ),
            );
            for y in [0.90, 1.30] {
                leaf.add(
                    s.brass,
                    tube(
                        &[
                            Vec3::new(DOOR.x - 0.045, y, z),
                            Vec3::new(DOOR.x - 0.045, y, z.signum() * 0.018),
                        ],
                        |_| 0.007,
                        10,
                    ),
                );
            }
        }
        site.hinged(
            (&format!("{} door", self.name), Kind::Door),
            leaf,
            None,
            f.place * at(self.door - DOOR.x / 2.0 + 0.008, 0.018, z),
            (0.0, 100.0),
            Some(Vec3::new(DOOR.x, DOOR.y, 0.06)),
        )
    }
}

/// A sign of bent glass on its holders, and the board behind it. `place` is the lower left corner of
/// its words, 9 cm before the board.
pub(super) fn held(meshes: &[(&Mesh, f32)], s: &Skins) -> Assembly {
    let mut all = Assembly::new();
    for (mesh, step) in meshes {
        // A holder at some of the corners of the tube.
        let mut last = Vec3::splat(9.0);
        for p in &mesh.points {
            if p.distance(last) > *step && p.z < 0.0 {
                all.add(
                    s.milk_solid,
                    tube(&[p.with_z(-0.004), p.with_z(-0.086)], |_| 0.0035, 6),
                );
                last = *p;
            }
        }
    }
    all
}

/// The cinema at the end of the street.
pub(super) fn cinema(site: &mut Site, s: &Skins, seed: u32) -> Result<(), LightError> {
    let f = Front {
        name: "cinema",
        place: at(-FACE, 0.0, NORTH),
        wide: 2.0 * FACE,
    };
    let mut dice = Dice::new(seed ^ 0xc1);
    let (wide, middle) = (f.wide, FACE);
    let mut all = Assembly::new();
    // The front steps back over the entrance.
    let entrance = 7.6;
    let (e0, e1) = (middle - entrance / 2.0, middle + entrance / 2.0);
    let high = 15.2;
    all.add(
        s.render,
        pierced(
            Vec2::new(wide - 0.004, high),
            0.40,
            &[Hole::flat(e0, 0.0, entrance, 3.60)],
        )
        .at(0.002, -0.02, -0.20),
    );
    // Steps of the front up to the tower in the middle.
    for (i, (half, top, z)) in [(3.5_f32, 15.9, 0.16), (2.4, 16.7, 0.32), (1.3, 17.6, 0.48)]
        .into_iter()
        .enumerate()
    {
        let less = 0.01 * i as f32;
        all.add(
            s.render,
            rounded_between(
                Vec3::new(middle - half, 5.55 + less, -0.6 + less),
                Vec3::new(middle + half, top, z),
                0.02,
            )
            .shifted(Vec2::new(dice.unit(), dice.unit())),
        );
    }
    for side in [-1.0_f32, 1.0] {
        // Ribs on both sides.
        for i in 0..5 {
            let x = middle + side * (3.95 + 0.42 * i as f32);
            all.add(
                s.render,
                rounded_between(
                    Vec3::new(x - 0.10, 5.2, -0.1),
                    Vec3::new(x + 0.10, 14.6 - 0.75 * i as f32, 0.14),
                    0.05,
                ),
            );
        }
        all.add(
            s.granite,
            rounded_between(
                Vec3::new(if side < 0.0 { 0.007 } else { e1 }, -0.03, -0.41),
                Vec3::new(if side < 0.0 { e0 } else { wide - 0.007 }, 1.05, 0.05),
                0.01,
            ),
        );
    }
    // The foyer: carpet, gold and red.
    let back = -6.2;
    let (r0, r1) = (0.6, wide - 0.6);
    for (a, b) in [
        (
            Vec3::new(r0 - 0.1, -0.028, back),
            Vec3::new(r0, 3.62, -0.39),
        ),
        (
            Vec3::new(r1, -0.028, back),
            Vec3::new(r1 + 0.1, 3.62, -0.39),
        ),
        (
            Vec3::new(r0 - 0.09, -0.029, back - 0.1),
            Vec3::new(r1 + 0.09, 3.621, back + 0.001),
        ),
    ] {
        all.add(s.red_wall, rounded_between(a, b, 0.002));
    }
    all.add(
        s.white,
        rounded_between(
            Vec3::new(r0 - 0.08, 3.565, back - 0.08),
            Vec3::new(r1 + 0.08, 3.66, -0.38),
            0.002,
        ),
    );
    let [first, second] = laid(
        Vec2::new(r0 - 0.01, back),
        Vec2::new(r1 + 0.01, 0.10),
        0.004,
        0.02,
        Laid::Squares(0.60),
        seed ^ 0xc2,
    );
    for mesh in first {
        all.add(s.marble, mesh);
    }
    for mesh in second {
        all.add(s.black_marble, mesh);
    }
    all.add(
        s.concrete,
        rounded_between(
            Vec3::new(r0, -0.3, back),
            Vec3::new(r1, -0.015, 0.02),
            0.002,
        ),
    );
    // Columns and pictures in the foyer.
    for x in [middle - 2.6, middle + 2.6] {
        let line = [
            [0.0, 0.0],
            [0.24, 0.0],
            [0.24, 0.10],
            [0.19, 0.16],
            [0.17, 0.20],
            [0.17, 3.20],
            [0.20, 3.26],
            [0.26, 3.34],
            [0.26, 3.60],
            [0.0, 3.60],
        ];
        all.add(
            s.gold,
            lathe(&line.map(Vec2::from), 32, 0.5).at(x, 0.0, -3.6),
        );
        f.solid(
            site,
            Vec3::new(x - 0.2, 0.0, -3.8),
            Vec3::new(x + 0.2, 3.6, -3.4),
        );
    }
    for (i, x) in [middle - 4.2, middle - 1.4, middle + 1.4, middle + 4.2]
        .into_iter()
        .enumerate()
    {
        all.include(
            crate::craft::furniture::framed(Vec2::new(1.0, 1.42), 0.07, s.gold, s.posters[i % 4]),
            at(x, 1.72, back + 0.012),
        );
    }
    // The box where one gets tickets.
    let booth = [
        [0.0, 0.0],
        [0.72, 0.0],
        [0.72, 0.12],
        [0.68, 0.16],
        [0.68, 0.94],
        [0.76, 0.98],
        [0.76, 1.04],
        [0.0, 1.04],
    ];
    all.add(
        s.red,
        lathe(&booth.map(Vec2::from), 40, 0.4).at(middle, 0.004, -0.55),
    );
    let roof = [
        [0.0, 2.36],
        [0.74, 2.36],
        [0.78, 2.42],
        [0.78, 2.62],
        [0.70, 2.70],
        [0.0, 2.74],
    ];
    all.add(
        s.gold,
        lathe(&roof.map(Vec2::from), 40, 0.4).at(middle, 0.0, -0.55),
    );
    let glass = [[0.66, 1.03], [0.66, 2.37]];
    all.add(
        s.pane,
        lathe(&glass.map(Vec2::from), 40, 0.4).at(middle, 0.0, -0.55),
    );
    for i in 0..8 {
        let (sin, cos) = libm::sincosf(std::f32::consts::TAU * (i as f32 + 0.5) / 8.0);
        let foot = Vec3::new(middle + 0.67 * sin, 1.02, -0.55 + 0.67 * cos);
        all.add(
            s.chrome,
            tube(&[foot, foot + Vec3::Y * 1.36], |_| 0.012, 10),
        );
    }
    f.solid(
        site,
        Vec3::new(middle - 0.6, 0.0, -1.2),
        Vec3::new(middle + 0.6, 2.7, 0.1),
    );
    site.kit.build(all, f.place)?;
    f.solid(site, Vec3::new(0.0, 0.0, -0.4), Vec3::new(e0, 4.0, 0.05));
    f.solid(site, Vec3::new(e1, 0.0, -0.4), Vec3::new(wide, 4.0, 0.05));
    f.solid(
        site,
        Vec3::new(0.0, 0.0, back - 0.4),
        Vec3::new(wide, 4.0, back),
    );
    f.solid(site, Vec3::new(0.0, 0.0, back), Vec3::new(r0, 4.0, -0.4));
    f.solid(site, Vec3::new(r1, 0.0, back), Vec3::new(wide, 4.0, -0.4));
    let shape = globe(0.05);
    site.lamp(
        "ticket box",
        crate::craft::lamps::Lamp {
            body: Assembly::new(),
            lights: vec![at(0.0, 0.0, 0.0)],
        },
        (shape, Bands::of_heat(2_900.0), 420.0),
        f.place * at(middle, 2.26, -0.55),
    )?;
    let lamp = crate::craft::lamps::chandelier(8, 0.55, 0.35, s.gold, s.wax, s.iron);
    site.lamp(
        "foyer",
        lamp,
        (globe(0.028), Bands::of_heat(2_700.0), 5_200.0),
        f.place * at(middle, 3.58, -3.6),
    )?;
    marquee(site, s, &f)?;
    // Cases with pictures on both sides.
    for (i, x) in [1.28, wide - 1.28].into_iter().enumerate() {
        case(
            site,
            s,
            &format!("poster {}", i + 1),
            s.posters_lit[i],
            f.place * at(x, 1.22, 0.05),
        )?;
    }
    Ok(())
}

/// A flat case with a picture that shines from behind, 1.1 m wide and 1.6 m high, on a wall.
pub(super) fn case(
    site: &mut Site,
    s: &Skins,
    name: &str,
    picture: Skin,
    place: Affine3A,
) -> Result<(), LightError> {
    let mut all = Assembly::new();
    let size = Vec2::new(1.10, 1.60);
    let outline = [
        [0.0, -0.045],
        [0.05, -0.045],
        [0.05, 0.040],
        [0.035, 0.05],
        [0.010, 0.05],
        [0.0, 0.035],
    ]
    .map(Vec2::from);
    all.add(
        s.chrome,
        crate::craft::fittings::around(size, &outline, true).placed(at(0.0, 0.0, 0.045)),
    );
    all.add(
        s.black,
        rounded(Vec3::new(size.x + 0.02, size.y + 0.02, 0.03), 0.002).at(0.0, size.y / 2.0, 0.016),
    );
    all.add(s.pane, Mesh::wall(size, 1.0).at(0.0, size.y / 2.0, 0.078));
    site.kit.build(all, place)?;
    site.bright(
        name,
        picture,
        crate::craft::furniture::block_with_picture(size - 0.004, 0.010),
        place * at(0.0, size.y / 2.0, 0.040),
    )
}

/// The roof over the entrance with letters and bulbs, and the name above it.
fn marquee(site: &mut Site, s: &Skins, f: &Front) -> Result<(), LightError> {
    let middle = f.wide / 2.0;
    let (half, deep) = (4.6, 2.7);
    let (y0, y1) = (3.92, 5.20);
    let mut all = Assembly::new();
    // The box, whose sides carry the letters.
    all.add(
        s.red,
        rounded_between(
            Vec3::new(middle - half, y0, -0.05),
            Vec3::new(middle + half, y0 + 0.14, deep),
            0.02,
        ),
    );
    all.add(
        s.red,
        rounded_between(
            Vec3::new(middle - half, y1 - 0.14, -0.05),
            Vec3::new(middle + half, y1, deep),
            0.02,
        ),
    );
    all.add(
        s.iron,
        rounded_between(
            Vec3::new(middle - half + 0.12, y0 + 0.13, -0.05),
            Vec3::new(middle + half - 0.12, y1 - 0.13, deep - 0.12),
            0.01,
        ),
    );
    for (x, z) in [
        (middle - half + 0.05, deep - 0.05),
        (middle + half - 0.05, deep - 0.05),
    ] {
        all.add(
            s.red,
            rounded_between(
                Vec3::new(x - 0.048, y0 + 0.12, z - 0.048),
                Vec3::new(x + 0.048, y1 - 0.12, z + 0.048),
                0.01,
            ),
        );
    }
    // Rods that hold it.
    for x in [middle - half + 0.5, middle + half - 0.5] {
        all.add(
            s.iron,
            tube(
                &[
                    Vec3::new(x, y1 - 0.05, deep - 0.4),
                    Vec3::new(x, y1 + 2.6, 0.02),
                ],
                |_| 0.018,
                10,
            ),
        );
    }
    // Sockets for the bulbs below, in rows.
    let mut spots = vec![];
    for i in 0..15 {
        for j in 0..5 {
            spots.push(at(
                middle - half + 0.42 + (2.0 * half - 0.84) * i as f32 / 14.0,
                y0,
                0.38 + (deep - 0.72) * j as f32 / 4.0,
            ));
        }
    }
    let socket = [
        [0.0, -0.022],
        [0.020, -0.022],
        [0.026, -0.010],
        [0.040, 0.004],
        [0.0, 0.004],
    ]
    .map(Vec2::from);
    all.copies(s.brass, lathe(&socket, 12, 0.5), spots.clone());
    site.kit.build(all, f.place)?;
    let bulb = globe(0.030);
    let area = bulb.area() * spots.len() as f32;
    let lights = spots.iter().map(|p| *p * at(0.0, -0.048, 0.0)).collect();
    site.glow(
        "marquee bulbs",
        (bulb, lights, area),
        (Bands::of_heat(2_500.0), 75.0 * 55.0),
        f.place,
        Vec3::from(f.place.transform_point3a(Vec3::new(middle, y0, 1.4).into())),
    )?;
    // Boards with letters: in front and at the sides.
    let tall = y1 - y0 - 0.27;
    let board =
        |wide: f32| crate::craft::furniture::block_with_picture(Vec2::new(wide, tall), 0.012);
    let y = (y0 + y1) / 2.0;
    site.bright(
        "marquee",
        s.letters,
        board(2.0 * half - 0.19),
        f.place * at(middle, y, deep - 0.03),
    )?;
    for side in [-1.0_f32, 1.0] {
        site.bright(
            if side < 0.0 {
                "marquee left"
            } else {
                "marquee right"
            },
            s.letters_side,
            board(deep - 0.12),
            f.place
                * turned(
                    middle + side * (half - 0.03),
                    y,
                    deep / 2.0 - 0.045,
                    side * 90.0,
                ),
        )?;
    }
    // Neon around it and the name.
    let red = Bands::of_lit_colour([1.0, 0.10, 0.04]);
    let edge = |y: f32, out: f32| {
        let (h, d) = (half + out, deep + out);
        [
            Vec3::new(middle - h, y, 0.05),
            Vec3::new(middle - h, y, d),
            Vec3::new(middle + h, y, d),
            Vec3::new(middle + h, y, 0.05),
        ]
    };
    let lines: Vec<Mesh> = [y0 + 0.07, y1 - 0.07]
        .iter()
        .map(|y| {
            tube(
                &crate::craft::shapes::bent(&edge(*y, 0.05), 0.05, 4),
                |_| 0.0075,
                8,
            )
        })
        .collect();
    tubes(
        site,
        "marquee neon",
        Mesh::joined(lines),
        red,
        260.0,
        f.place,
        s,
        false,
    )?;
    let teal = Bands::of_lit_colour([0.05, 0.75, 0.85]);
    let mut name = vec![];
    for (i, c) in ["L", "U", "X"].iter().enumerate() {
        let (wide, _) = crate::craft::lamps::neon(c, 1.75);
        for grow in [0.0_f32, 0.075] {
            let (_, mesh) = crate::craft::lamps::neon(c, 1.75 - 2.0 * grow);
            let shrink = (1.75 - 2.0 * grow) / 1.75;
            name.push(mesh.at(
                middle - wide * shrink / 2.0,
                13.1 - 2.35 * i as f32 + grow,
                0.60 + 0.02 * grow,
            ));
        }
    }
    tubes(
        site,
        "cinema name",
        Mesh::joined(name),
        teal,
        520.0,
        f.place,
        s,
        true,
    )?;
    let mut ribs = vec![];
    for side in [-1.0_f32, 1.0] {
        for (x, top, z) in [(1.12, 17.2, 0.55), (2.2, 16.3, 0.39), (3.3, 15.5, 0.23)] {
            let p = Vec3::new(middle + side * x, 5.9, z);
            ribs.push(tube(&[p, p.with_y(top)], |_| 0.0075, 8));
        }
    }
    let pink = Bands::of_lit_colour([1.0, 0.16, 0.34]);
    tubes(
        site,
        "cinema ribs",
        Mesh::joined(ribs),
        pink,
        260.0,
        f.place,
        s,
        false,
    )
}

/// The railway over the street at its other end, with an arch and what is behind it.
pub(super) fn bridge(site: &mut Site, s: &Skins) -> Result<(), LightError> {
    let half = FACE + 0.2;
    let (z0, z1) = (SOUTH, SOUTH + 5.2);
    let arch = Hole::arched(half - 5.35, 0.0, 10.7, 6.55, Arch::Round);
    let mut all = Assembly::new();
    all.add(
        s.dark_brick,
        pierced(Vec2::new(2.0 * half, 9.2), z1 - z0, &[arch]).at(-half, -0.02, (z0 + z1) / 2.0),
    );
    // A ring of stones around the arch, and a cornice with a railing.
    let count = 33;
    let mut stones = vec![];
    for i in 0..count {
        let turn = std::f32::consts::PI * (i as f32 + 0.5) / count as f32;
        let (sin, cos) = libm::sincosf(turn);
        stones.push(
            at(5.35 * cos, 1.18 + 5.35 * sin, z0 - 0.02)
                * Affine3A::from_rotation_z(turn - std::f32::consts::FRAC_PI_2)
                * at(0.0, 0.245, 0.0),
        );
    }
    let stone = rounded(Vec3::new(0.50, 0.50, 0.22), 0.015);
    all.copies(s.stone, stone, stones);
    let cornice = [
        [-0.10, 0.0],
        [0.05, 0.0],
        [0.09, 0.06],
        [0.20, 0.10],
        [0.22, 0.26],
        [-0.10, 0.28],
    ]
    .map(Vec2::from);
    all.add(
        s.stone,
        sweep(
            &[
                Vec3::new(half - 0.012, 8.0, z0),
                Vec3::new(-half + 0.012, 8.0, z0),
            ],
            &cornice,
            Vec3::Y,
            0.4,
        ),
    );
    // What is behind: a wall with a gate for lorries.
    all.add(
        s.dark_brick,
        rounded_between(
            Vec3::new(-half, -0.3, END - 0.02),
            Vec3::new(half, 9.0, END + 0.4),
            0.01,
        ),
    );
    for i in 0..22 {
        let x = -2.31 + 0.22 * i as f32;
        all.add(
            s.gate,
            rounded(Vec3::new(0.214, 3.9, 0.05), 0.006)
                .shifted(Vec2::new(0.0, 0.17 * i as f32))
                .at(x, 1.80, END - 0.045),
        );
    }
    for y in [0.35, 1.9, 3.4] {
        all.add(
            s.iron,
            rounded(Vec3::new(4.8, 0.10, 0.02), 0.004).at(0.0, y, END - 0.080),
        );
    }
    for side in [-1.0_f32, 1.0] {
        // The space between the bridge and that wall.
        all.add(
            s.dark_brick,
            rounded_between(
                Vec3::new(
                    (side * (half - 0.02)).min(side * (half + 0.4)),
                    -0.3,
                    z1 - 0.01,
                ),
                Vec3::new(
                    (side * (half - 0.02)).max(side * (half + 0.4)),
                    9.0,
                    END + 0.2,
                ),
                0.01,
            )
            .across_grain(),
        );
    }
    all.add(
        s.iron,
        rounded_between(
            Vec3::new(-half - 0.1, 9.0, z1 - 0.5),
            Vec3::new(half + 0.1, 9.12, END + 0.4),
            0.01,
        ),
    );
    site.kit.build(all, at(0.0, 0.0, 0.0))?;
    for side in [-1.0_f32, 1.0] {
        let (a, b) = (side * 5.33, side * (half + 0.3));
        site.solid(
            Vec3::new(a.min(b), 0.0, z0),
            Vec3::new(a.max(b), 5.0, END + 0.3),
        );
        site.lamp(
            if side < 0.0 {
                "bridge lamp left"
            } else {
                "bridge lamp right"
            },
            bulkhead(s),
            (globe(0.045), Bands::of_heat(2_300.0), 900.0),
            turned(side * 5.34, 2.55, z0 + 2.6, -side * 90.0),
        )?;
    }
    site.solid(
        Vec3::new(-half, 0.0, END - 0.1),
        Vec3::new(half, 5.0, END + 0.4),
    );
    Ok(())
}

/// A lamp for walls that has to stand the rain: a glass in a cage.
pub(super) fn bulkhead(s: &Skins) -> crate::craft::lamps::Lamp {
    let mut body = Assembly::new();
    let foot = [
        [0.0, 0.0],
        [0.11, 0.0],
        [0.11, 0.03],
        [0.095, 0.05],
        [0.0, 0.05],
    ];
    let out = Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2);
    body.add(s.iron, lathe(&foot.map(Vec2::from), 32, 0.4).placed(out));
    let dome: Vec<Vec2> = (0..=10)
        .map(|i| {
            let (sin, cos) = libm::sincosf(i as f32 / 10.0 * std::f32::consts::FRAC_PI_2);
            Vec2::new(0.085 * cos, 0.05 + 0.11 * sin)
        })
        .collect();
    body.add(s.milk, lathe(&dome, 32, 0.8).placed(out));
    for turn in [0.0_f32, 60.0, 120.0] {
        let bow: Vec<Vec3> = (0..=12)
            .map(|i| {
                let (sin, cos) = libm::sincosf(std::f32::consts::PI * i as f32 / 12.0);
                Vec3::new(0.097 * cos, 0.04 + 0.135 * sin, 0.0)
            })
            .collect();
        body.add(
            s.iron,
            tube(&bow, |_| 0.0045, 6).placed(out * turned(0.0, 0.0, 0.0, turn)),
        );
    }
    crate::craft::lamps::Lamp {
        body,
        lights: vec![at(0.0, 0.0, 0.09)],
    }
}

/// The alley between two buildings: walls, a fire escape, and a lamp at its end.
pub(super) fn alley(site: &mut Site, s: &Skins) -> Result<(), LightError> {
    let [z0, z1] = ALLEY;
    let deep = -FACE - 11.0;
    let mut all = Assembly::new();
    // In the walls are windows, high up.
    for (z, thick, skin) in [(z0, -0.2, s.dark_brick), (z1, 0.2, s.red_brick)] {
        all.add(
            skin,
            rounded_between(
                Vec3::new(deep - 0.2, -0.33, z.min(z + thick)),
                Vec3::new(-FACE - 0.345, 12.6, z.max(z + thick)),
                0.004,
            )
            .across_grain(),
        );
    }
    all.add(
        s.dark_brick,
        rounded_between(
            Vec3::new(deep - 0.25, -0.34, z0 - 0.1),
            Vec3::new(deep, 5.4, z1 + 0.1),
            0.004,
        )
        .across_grain(),
    );
    // A door at the end with a step.
    all.include(
        crate::craft::fittings::door(Vec2::new(0.95, 2.1), &[0.9, 1.0], s.green, s.brass),
        turned(deep + 0.045, 0.16, (z0 + z1) / 2.0 + 0.475, 90.0),
    );
    all.add(
        s.stone,
        rounded_between(
            Vec3::new(deep - 0.01, -0.05, (z0 + z1) / 2.0 - 0.7),
            Vec3::new(deep + 0.42, 0.155, (z0 + z1) / 2.0 + 0.7),
            0.012,
        ),
    );
    // The fire escape: floors of bars, with ladders between them.
    let (x0, x1) = (-FACE - 6.2, -FACE - 2.6);
    let z = z1;
    for y in [3.6, 6.8, 10.0] {
        let mut z_ = z - 0.98;
        while z_ < z - 0.02 {
            all.add(
                s.iron,
                rounded_between(
                    Vec3::new(x0, y - 0.03, z_),
                    Vec3::new(x1, y, z_ + 0.008),
                    0.002,
                ),
            );
            z_ += 0.045;
        }
        for x in [x0, (x0 + x1) / 2.0, x1] {
            all.add(
                s.iron,
                bar(
                    Vec3::new(x, y - 0.045, z + 0.02),
                    Vec3::new(x, y - 0.045, z - 1.0),
                    0.04,
                    0.03,
                    0.003,
                ),
            );
            all.add(
                s.iron,
                tube(
                    &[
                        Vec3::new(x, y - 0.05, z - 0.95),
                        Vec3::new(x, y - 0.75, z + 0.01),
                    ],
                    |_| 0.012,
                    8,
                ),
            );
        }
        for mesh in super::ground::bars(
            Vec3::new(x0, y, z - 1.0),
            Vec3::new(x1, y, z - 1.0),
            1.0,
            0.16,
        ) {
            all.add(s.iron, mesh);
        }
        if y < 9.0 {
            // A steep stair to the next floor.
            let (from, to) = (
                Vec3::new(x0 + 0.5, y, z - 0.32),
                Vec3::new(x1 - 0.6, y + 3.2, z - 0.32),
            );
            for side in [-0.26, 0.26] {
                all.add(
                    s.iron,
                    bar(
                        from + Vec3::Z * side,
                        to + Vec3::Z * side,
                        0.12,
                        0.012,
                        0.002,
                    ),
                );
            }
            for i in 1..13 {
                let p = from.lerp(to, i as f32 / 13.0);
                all.add(
                    s.iron,
                    rounded(Vec3::new(0.20, 0.02, 0.515), 0.003).at(p.x, p.y, p.z),
                );
            }
        }
    }
    site.kit.build(all, at(0.0, 0.0, 0.0))?;
    site.lamp(
        "alley lamp",
        bulkhead(s),
        (globe(0.045), Bands::of_heat(2_200.0), 1_100.0),
        turned(deep + 0.002, 2.75, (z0 + z1) / 2.0, 90.0),
    )?;
    site.solid(
        Vec3::new(deep - 0.3, 0.0, z0 - 0.2),
        Vec3::new(-FACE - 0.3, 5.0, z0),
    );
    site.solid(
        Vec3::new(deep - 0.3, 0.0, z1),
        Vec3::new(-FACE - 0.3, 5.0, z1 + 0.2),
    );
    site.solid(Vec3::new(deep - 0.3, 0.0, z0), Vec3::new(deep, 5.0, z1));
    Ok(())
}
