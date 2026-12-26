//! Surfaces: pictures of colour, roughness and bumps that belong together.

use glam::{IVec2, Vec2, Vec3};

use crate::bands::to_srgb;
use crate::craft::noise::{cells, hash, layers, mix, smooth, unit};
use crate::{Bands, LightError, Matter, MatterId, Picture, World};

/// One place on a surface.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dot {
    /// In linear Rec. 709.
    pub colour: Vec3,
    pub rough: f32,
    pub metal: f32,
    /// Metres above the lowest place.
    pub height: f32,
}

impl Dot {
    pub fn new(colour: Vec3, rough: f32, height: f32) -> Self {
        Self {
            colour,
            rough,
            metal: 0.0,
            height,
        }
    }

    /// Partly something else.
    pub fn over(self, other: Self, part: f32) -> Self {
        Self {
            colour: self.colour.lerp(other.colour, part),
            rough: mix(self.rough, other.rough, part),
            metal: mix(self.metal, other.metal, part),
            height: mix(self.height, other.height, part),
        }
    }
}

/// How bright a colour in linear Rec. 709 is.
pub(crate) fn bright(colour: Vec3) -> f32 {
    colour.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

/// Linear light of a colour in sRGB.
pub(crate) fn srgb(r: u8, g: u8, b: u8) -> Vec3 {
    Vec3::from([r, g, b].map(crate::bands::from_srgb))
}

/// Work on the rows of something in all threads.
fn in_rows<T: Send>(all: &mut [T], wide: usize, work: impl Fn(usize, &mut [T]) + Sync) {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let high = all.len() / wide;
    let some = high.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (part, rows) in all.chunks_mut(some * wide).enumerate() {
            let work = &work;
            scope.spawn(move || {
                for (i, row) in rows.chunks_mut(wide).enumerate() {
                    work(part * some + i, row);
                }
            });
        }
    });
}

/// A surface while it is made.
#[derive(Clone, Debug)]
pub(crate) struct Canvas {
    pub side: u32,
    /// The size of the picture on a real surface.
    pub metres: Vec2,
    pub dots: Vec<Dot>,
}

impl Canvas {
    /// Ask a function for each dot. It gets the place from 0 to 1, to the right and down.
    pub fn new(side: u32, metres: Vec2, dot: impl Fn(Vec2) -> Dot + Sync) -> Self {
        let blank = Dot::new(Vec3::ZERO, 1.0, 0.0);
        let mut dots = vec![blank; (side * side) as usize];
        let step = 1.0 / side as f32;
        in_rows(&mut dots, side as usize, |y, row| {
            for (x, place) in row.iter_mut().enumerate() {
                *place = dot((Vec2::new(x as f32, y as f32) + 0.5) * step);
            }
        });
        Self { side, metres, dots }
    }

    /// Change each dot.
    pub fn with(mut self, change: impl Fn(Vec2, Dot) -> Dot + Sync) -> Self {
        let step = 1.0 / self.side as f32;
        in_rows(&mut self.dots, self.side as usize, |y, row| {
            for (x, dot) in row.iter_mut().enumerate() {
                *dot = change((Vec2::new(x as f32, y as f32) + 0.5) * step, *dot);
            }
        });
        self
    }

    /// Give the whole the average colour of what one sees, if something else covers parts of it. A ray
    /// that is wider than a dot gets an average, and it may not find light there that nobody sees.
    /// `covered` says how far a place is from the edge of what covers it, and is less than nothing where
    /// one sees it. Places that are more than `deep` below it can't be seen from the side either, and get
    /// a new colour.
    pub fn hiding(self, deep: f32, covered: impl Fn(Vec2) -> f32 + Sync) -> Self {
        let side = self.side as usize;
        let step = 1.0 / self.side as f32;
        // The sums and the counts of what one sees, and of what stays but is seen from the side only.
        // Each row has its own, so that small numbers aren't lost in a large sum.
        let mut rows = vec![[(Vec3::ZERO, 0.0_f32); 2]; side];
        in_rows(&mut rows, 1, |y, sums| {
            for x in 0..side {
                let far = covered((Vec2::new(x as f32, y as f32) + 0.5) * step);
                if far <= deep {
                    let sum = &mut sums[0][usize::from(far > 0.0)];
                    sum.0 += self.dots[y * side + x].colour * step;
                    sum.1 += step;
                }
            }
        });
        let of = |i: usize| {
            let all = rows.iter().map(|row| row[i]);
            all.fold((Vec3::ZERO, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
        };
        let (seen, edge) = (of(0), of(1));
        let rest = side as f32 - seen.1 - edge.1;
        if seen.1 < 0.5 || rest < 0.5 {
            return self;
        }
        let mean = seen.0 / seen.1;
        let new = ((mean * (side as f32 - seen.1) - edge.0) / rest).max(Vec3::splat(0.002));
        self.with(|p, dot| Dot {
            colour: if covered(p) > deep { new } else { dot.colour },
            ..dot
        })
    }

    /// Make the whole reflect this part of daylight.
    pub fn reflecting(mut self, part: f32) -> Self {
        // Nothing reflects more than fresh snow, so bright dots stay behind.
        for _ in 0..4 {
            let mean =
                self.dots.iter().map(|d| bright(d.colour)).sum::<f32>() / self.dots.len() as f32;
            let by = part / mean.max(1e-4);
            for dot in &mut self.dots {
                dot.colour = (dot.colour * by).clamp(Vec3::splat(0.002), Vec3::splat(0.93));
            }
        }
        self
    }

    /// Fine scratches, as things get when they are used for years. `much` from 0 to 1.
    pub fn scratched(self, much: f32, seed: u32) -> Self {
        let count = ((self.metres.x * 8.0) as i32).max(2);
        // About a quarter of a millimetre, but no less than a dot.
        let thin = (0.0025 / 8.0 / self.metres.x).max(0.7 / self.side as f32) * count as f32;
        self.with(|p, mut dot| {
            let mut line: f32 = 0.0;
            for layer in 0..5 {
                let seed = seed.wrapping_add(layer * 977);
                let grid = IVec2::splat(count);
                let place = p * count as f32;
                let low = Vec2::new(libm::floorf(place.x), libm::floorf(place.y));
                // One in each square, which may reach into the next ones.
                for at in 0..9 {
                    let square = low.as_ivec2() + IVec2::new(at % 3 - 1, at / 3 - 1);
                    let id = hash(
                        seed,
                        square.x.rem_euclid(grid.x),
                        square.y.rem_euclid(grid.y),
                    );
                    if unit(hash(id, 5, 0)) > much {
                        continue;
                    }
                    let middle =
                        square.as_vec2() + Vec2::new(unit(hash(id, 1, 0)), unit(hash(id, 2, 0)));
                    let turn = unit(hash(id, 3, 0)) * std::f32::consts::TAU;
                    let (sin, cos) = libm::sincosf(turn);
                    let from = place - middle;
                    let along = from.x * cos + from.y * sin;
                    // A little bent.
                    let across = from.y * cos - from.x * sin
                        + 0.12 * along * along * (unit(hash(id, 6, 0)) - 0.5);
                    let half = 0.15 + 0.6 * unit(hash(id, 4, 0));
                    if along.abs() < half {
                        let wide = thin * (1.0 + unit(hash(id, 7, 0)));
                        let deep = 1.0 - smooth(0.0, wide, across.abs());
                        line = line.max(deep * (1.0 - along.abs() / half));
                    }
                }
            }
            dot.rough = mix(dot.rough, (dot.rough + 0.25).min(0.8), line * 0.6);
            dot.height -= line * 1.5e-5;
            dot
        })
    }

    /// Dust, and the marks of hands and cloths in it.
    pub fn dusty(self, much: f32, seed: u32) -> Self {
        let dust = srgb(168, 158, 142);
        self.with(|p, mut dot| {
            let film = layers(p * 5.0, IVec2::splat(5), 6, seed) * 0.5 + 0.5;
            let wiped =
                layers(p * Vec2::new(3.0, 11.0), IVec2::new(3, 11), 4, seed ^ 7) * 0.5 + 0.5;
            let speck = cells(p * 90.0, IVec2::splat(90), 0.0, seed ^ 13);
            let grain = if speck.id.is_multiple_of(5) {
                1.0 - smooth(0.05, 0.16, speck.near)
            } else {
                0.0
            };
            let part = much * (0.35 * film * film + 0.3 * smooth(0.45, 0.8, wiped) + 0.35 * grain);
            dot.colour = dot.colour.lerp(dust, part * 0.35);
            dot.rough = mix(dot.rough, 0.75, part * 0.6);
            dot
        })
    }

    /// Turn it into pictures.
    pub fn finish(self, matter: Matter) -> Surface {
        let side = self.side as usize;
        let size = [self.side; 2];
        // A sheet can't send out more than it gets, back and through, not even at its brightest dot.
        let most = self
            .dots
            .iter()
            .fold(Vec3::ZERO, |most, dot| most.max(dot.colour));
        let most = Bands::of_colour(most.to_array());
        let part = Bands(std::array::from_fn(|i| {
            (0.98 / (most.0[i] + matter.through.0[i]).max(0.98)).min(1.0)
        }));
        let part = if matter.thin { part } else { Bands::ALL };
        let through = Bands(std::array::from_fn(|i| matter.through.0[i] * part.0[i]));
        let step = self.metres / self.side as f32;
        let mut colour = vec![[0; 4]; side * side];
        in_rows(&mut colour, side, |y, row| {
            for (x, pixel) in row.iter_mut().enumerate() {
                let [r, g, b] = self.dots[y * side + x].colour.to_array().map(to_srgb);
                *pixel = [r, g, b, 255];
            }
        });
        let mut surface = vec![[0; 4]; side * side];
        in_rows(&mut surface, side, |y, row| {
            for (x, pixel) in row.iter_mut().enumerate() {
                let dot = self.dots[y * side + x];
                let part = |v: f32| (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                *pixel = [0, part(dot.rough), part(dot.metal), 255];
            }
        });
        let mut bumps = vec![[0; 4]; side * side];
        in_rows(&mut bumps, side, |y, row| {
            let height = |x: usize, y: usize| self.dots[y % side * side + x % side].height;
            for (x, pixel) in row.iter_mut().enumerate() {
                let right = (height(x + 1, y) - height(x + side - 1, y)) / (2.0 * step.x);
                let down = (height(x, y + 1) - height(x, y + side - 1)) / (2.0 * step.y);
                let normal = Vec3::new(-right, down, 1.0).normalize();
                // Slopes are finer than the steps of a byte. Chance hides these.
                let byte = |v: f32, part: i32| {
                    let more = if right == 0.0 && down == 0.0 {
                        0.5
                    } else {
                        unit(hash(part as u32, x as i32, y as i32))
                    };
                    libm::floorf(v * 127.0 + 128.0 + more).clamp(1.0, 255.0) as u8
                };
                *pixel = [byte(normal.x, 1), byte(normal.y, 2), byte(normal.z, 3), 255];
            }
        });
        Surface {
            colour: Picture {
                size,
                pixels: colour,
            },
            rough: Picture {
                size,
                pixels: surface,
            },
            bumps: Picture {
                size,
                pixels: bumps,
            },
            metres: self.metres,
            matter: Matter {
                colour: part,
                rough: 1.0,
                through,
                ..matter
            },
        }
    }
}

/// Pictures that make up a material: they fit together, and go on without a seam where they begin
/// again.
#[derive(Clone, Debug, PartialEq)]
pub struct Surface {
    /// The colour: how much of daylight comes back.
    pub colour: Picture,
    /// Roughness in green, and how much of it is bare metal in blue.
    pub rough: Picture,
    /// Which way the surface faces, from its real heights.
    pub bumps: Picture,
    /// How wide and how high the pictures are on a real surface, in metres.
    pub metres: Vec2,
    /// Everything that the pictures don't say.
    pub matter: Matter,
}

impl Surface {
    /// Bring it into a world.
    ///
    /// # Errors
    ///
    /// Never for surfaces that this module made. See [`World::add_picture`].
    pub fn add_to(self, world: &mut World) -> Result<Skin, LightError> {
        // A sheet of clear glass is smooth, and has no use for these.
        let plain = self.matter.thin && self.matter.clear >= 1.0 && self.matter.rough == 0.0;
        let mut more = |picture| (!plain).then(|| world.add_picture(picture)).transpose();
        let (surface, bumps) = (more(self.rough)?, more(self.bumps)?);
        let pictures = crate::Pictures {
            colour: Some(world.add_picture(self.colour)?),
            surface,
            bumps,
            glow: None,
            brush: None,
        };
        Ok(Skin {
            matter: world.add_matter(Matter {
                pictures,
                ..self.matter
            }),
            metres: self.metres,
        })
    }

    /// The part of daylight that the whole picture throws back.
    pub fn reflects(&self) -> f32 {
        let light: Vec<f32> = (0..=255).map(crate::bands::from_srgb).collect();
        let sum: f64 = self
            .colour
            .pixels
            .iter()
            .map(|p| {
                f64::from(bright(Vec3::new(
                    light[p[0] as usize],
                    light[p[1] as usize],
                    light[p[2] as usize],
                )))
            })
            .sum();
        (sum / self.colour.pixels.len() as f64) as f32
    }
}

/// A material in a [`World`], and how large its pictures are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Skin {
    /// The material.
    pub matter: MatterId,
    /// How wide and how high its pictures are in metres. Shapes of this module have places in metres:
    /// [`crate::Mesh::for_skin`] makes them fit.
    pub metres: Vec2,
}
