//! Thin films, whose colours come from light that meets itself again.

use std::f32::consts::{PI, TAU};

use glam::{IVec2, UVec2, Vec2, Vec3, Vec3Swizzles, ivec2, vec2};

use super::super::scene::Thing;
use super::super::shape::Shape;
use super::super::spectrum::Glass;
use super::complex::{Complex, complex};
use super::polar::Change;

/// What a layer is made of.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Index {
    /// Glass, water and so on, with its measured index.
    Glass(Glass),
    /// The same index at all wavelengths, and its imaginary part, which absorbs light.
    Even(f32, f32),
}

impl Index {
    /// At a wavelength in nanometres.
    pub fn at(self, nanometres: f64) -> Complex {
        match self {
            Self::Glass(glass) => glass.index(nanometres).into(),
            Self::Even(n, k) => complex(n.into(), k.into()),
        }
    }
}

/// One layer of a film.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Layer {
    /// What it is made of.
    pub index: Index,
    /// How thick it is, in nanometres.
    pub thickness: f32,
}

/// Most different layers of a film.
pub const MOST_LAYERS: usize = 4;
/// Most times that they follow each other.
pub const MOST_TIMES: u32 = 64;

/// Layers so thin that light waves which both sides reflect meet again. All reflections between all
/// layers count.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Film {
    /// The layers from the outside in. Those with a thickness of 0 don't count.
    pub layers: [Layer; MOST_LAYERS],
    /// How often all of them follow each other.
    pub times: u32,
    /// Number of the [`FilmMap`] that says how thick the layers are at each place, as a factor. All
    /// places have the same thickness if there is none.
    pub map: Option<u32>,
}

/// No layer.
const NONE: Layer = Layer {
    index: Index::Even(1.0, 0.0),
    thickness: 0.0,
};

impl Film {
    /// One layer.
    pub const fn one(index: Index, thickness: f32) -> Self {
        Self {
            layers: [Layer { index, thickness }, NONE, NONE, NONE],
            times: 1,
            map: None,
        }
    }

    /// Two layers by turns, as in the wing cases of beetles and in mirrors for lasers.
    pub const fn pairs(first: Layer, second: Layer, times: u32) -> Self {
        Self {
            layers: [first, second, NONE, NONE],
            times,
            map: None,
        }
    }

    /// A film of soap water whose thickness in nanometres is in a map.
    pub const fn soap(map: u32) -> Self {
        Self {
            map: Some(map),
            ..Self::one(Index::Glass(Glass::Water), 1.0)
        }
    }

    /// The layer that takes away the reflection of glass for a wavelength in nanometres: a quarter of
    /// a wave of magnesium fluoride.
    pub const fn clear_coat(nanometres: f32) -> Self {
        Self::one(Index::Even(1.38, 0.0), nanometres / 4.0 / 1.38)
    }

    /// The layers that count.
    pub(super) fn used(&self) -> impl DoubleEndedIterator<Item = &Layer> + Clone {
        self.layers.iter().filter(|layer| layer.thickness > 0.0)
    }

    /// What the film does to light of a wavelength in nanometres that arrives from a medium with the
    /// index `before`, under a cosine. `behind` is the index of what the film lies on, and `scale` the
    /// factor for the thickness.
    pub fn at(
        &self,
        nanometres: f64,
        before: f64,
        behind: Complex,
        cosine: f64,
        scale: f64,
    ) -> Coat {
        let times = self.times.clamp(1, MOST_TIMES) as usize;
        let layers: Vec<(Complex, f64)> = (self.used())
            .map(|layer| {
                (
                    layer.index.at(nanometres),
                    f64::from(layer.thickness) * scale,
                )
            })
            .collect();
        let count = layers.len() * times;
        let all: Vec<_> = layers.into_iter().cycle().take(count).collect();
        coat(&all, nanometres, before, behind, cosine)
    }
}

/// How thick a film is at each place of a thing, as a factor for its layers.
///
/// On a ball, the rows go from its top (`y`) to its bottom, and the numbers of a row go around it from
/// `-x` over `-z`. On anything flat, they cover the thing from its lowest `x` and `y`, a row for each `y`.
/// On water they do the same with `x` and `z`, seen from above, and on all other things too, but there
/// they cover the ball around the thing.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FilmMap {
    /// Numbers in a row, and rows.
    pub size: [u32; 2],
    /// The rows one after the other.
    pub factors: Vec<f32>,
}

impl FilmMap {
    /// The factor at a place on a thing, as the shaders find it.
    pub fn at(&self, thing: &Thing, place: Vec3) -> f32 {
        let local = thing.turn.inverse() * (place - thing.place);
        let round = matches!(thing.shape, Shape::Ball(_));
        // From 0 to 1 along a row and over the rows.
        let at = match thing.shape {
            Shape::Ball(_) => {
                let toward = local.normalize_or(Vec3::Y);
                vec2(
                    libm::atan2f(toward.z, toward.x) / TAU + 0.5,
                    libm::acosf(toward.y.clamp(-1.0, 1.0)) / PI,
                )
            }
            Shape::Sheet([width, height]) => 0.5 * local.xy() / vec2(width, height) + 0.5,
            Shape::Disc(radius, _) => 0.5 * local.xy() / radius + 0.5,
            Shape::Water { half, .. } => 0.5 * local.xz() / half.xz() + 0.5,
            _ => 0.5 * local.xz() / thing.shape.reach() + 0.5,
        };
        let size = UVec2::from(self.size).as_ivec2();
        if size.min_element() < 1 {
            return 0.0;
        }
        let cell = at * size.as_vec2() - 0.5;
        let (low, part) = (cell.floor().as_ivec2(), cell - cell.floor());
        let corners = [ivec2(0, 0), ivec2(1, 0), ivec2(0, 1), ivec2(1, 1)];
        (corners.into_iter())
            .map(|corner| {
                let mut node = low + corner;
                if round {
                    node.x = node.x.rem_euclid(size.x);
                }
                let node = node.clamp(IVec2::ZERO, size - 1);
                let share = Vec2::select(corner.cmpeq(IVec2::ONE), part, 1.0 - part);
                let factor = self.factors.get((node.y * size.x + node.x) as usize);
                share.x * share.y * factor.copied().unwrap_or(0.0)
            })
            .sum()
    }

    /// Rows of four numbers that it takes.
    pub(in super::super) fn rows(&self) -> usize {
        (self.size[0] as usize * self.size[1] as usize).div_ceil(4)
    }

    pub(in super::super) fn packed(&self) -> impl Iterator<Item = [f32; 4]> {
        let at = |index: usize| self.factors.get(index).copied().unwrap_or(0.0);
        (0..self.rows()).map(move |row| [0, 1, 2, 3].map(|i| at(4 * row + i)))
    }
}

/// What a film and the surface below it do to light: factors for the field across the plane of the
/// light and within it, as in [`Surface`](super::polar::Surface).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coat {
    /// Reflected fields.
    pub reflected: [Complex; 2],
    /// Fields that go through.
    pub through: [Complex; 2],
    /// From the squares of the last two to energy.
    pub flow: f64,
}

impl Coat {
    /// What is reflected.
    pub fn reflection(&self) -> Change {
        Change::of(self.reflected[0], self.reflected[1], 1.0)
    }

    /// What goes through.
    pub fn transmission(&self) -> Change {
        Change::of(self.through[0], self.through[1], self.flow)
    }
}

/// Layers with their index and thickness, from the side that light arrives on.
///
/// This goes up from the lowest surface. A surface with the factor `a` above layers that reflect `r`
/// reflects `(a + r e) / (1 + a r e)`, where `e` is what the wave goes through on its way down and up
/// (Airy 1833, and Rouard 1937 for many layers).
fn coat(
    layers: &[(Complex, f64)],
    nanometres: f64,
    before: f64,
    behind: Complex,
    cosine: f64,
) -> Coat {
    let square = before * before * (1.0 - cosine * cosine);
    // Index times cosine in each layer.
    let down = |index: Complex| (index * index - square.into()).fading_root();
    let first = complex(before * cosine, 0.0);
    let mut reflected = [Complex::ZERO; 2];
    let mut through = [Complex::ONE; 2];
    let last = down(behind);
    let mut below = (behind, last);
    // How much the wave changes on its way through what is below. Nothing for the lowest surface.
    let mut once = Complex::ONE;
    let above = std::iter::once((before.into(), first, 0.0));
    let above: Vec<_> = above
        .chain(
            layers
                .iter()
                .map(|(index, thick)| (*index, down(*index), *thick)),
        )
        .collect();
    for (index, normal, thick) in above.into_iter().rev() {
        let (n1, q1, n2, q2) = (index, normal, below.0, below.1);
        let sums = [(q1, q2), (n2 * n2 * q1, n1 * n1 * q2)];
        let enter = [q1 * 2.0, n1 * n2 * q1 * 2.0];
        let twice = once * once;
        for i in 0..2 {
            let (a, b) = sums[i];
            let own = (a - b) / (a + b);
            let back = reflected[i] * twice;
            let under = Complex::ONE + own * back;
            reflected[i] = (own + back) / under;
            through[i] = enter[i] / (a + b) * through[i] * once / under;
        }
        let turns = std::f64::consts::TAU * thick / nanometres;
        once = (Complex::I * normal * turns).exp();
        below = (index, normal);
    }
    Coat {
        reflected,
        through,
        flow: last.re / first.re,
    }
}

#[cfg(test)]
mod tests {
    use super::super::polar::Surface;
    use super::super::{Maps, Needs, check};
    use super::*;

    /// The same by the matrices of Abelès, which carry the fields along the surfaces through each
    /// layer: another way with nothing in common but the numbers.
    fn by_matrices(
        layers: &[(Complex, f64)],
        nanometres: f64,
        before: f64,
        behind: Complex,
        cosine: f64,
    ) -> [Complex; 2] {
        let square = before * before * (1.0 - cosine * cosine);
        let down = |index: Complex| (index * index - square.into()).fading_root();
        let lean = |index: Complex| [down(index), index * index / down(index)];
        [0, 1].map(|part| {
            let mut m = [[Complex::ONE, Complex::ZERO], [Complex::ZERO, Complex::ONE]];
            for (index, thick) in layers {
                let turn = down(*index) * (std::f64::consts::TAU * thick / nanometres);
                let y = lean(*index)[part];
                let (cos, sin) = (turn.cos(), turn.sin());
                let own = [
                    [cos, -(Complex::I * sin / y)],
                    [-(Complex::I * sin * y), cos],
                ];
                m = [0, 1].map(|i| [0, 1].map(|j| m[i][0] * own[0][j] + m[i][1] * own[1][j]));
            }
            let (a, b) = (lean(before.into())[part], lean(behind)[part]);
            let field = m[0][0] + m[0][1] * b;
            let other = m[1][0] + m[1][1] * b;
            let r = (a * field - other) / (a * field + other);
            // Here the field within the plane has the other sign.
            if part == 0 { r } else { -r }
        })
    }

    const CHITIN: Layer = Layer {
        index: Index::Even(1.56, 0.0),
        thickness: 90.0,
    };
    const DARK: Layer = Layer {
        index: Index::Even(1.70, 0.03),
        thickness: 85.0,
    };

    #[test]
    fn two_ways_to_add_all_reflections_agree() {
        let films = [
            (
                Film::one(Index::Glass(Glass::Water), 420.0),
                complex(1.0, 0.0),
            ),
            (Film::one(Index::Even(1.47, 0.0), 700.0), complex(1.33, 0.0)),
            (Film::one(Index::Even(2.4, 0.0), 60.0), complex(1.4, 6.5)),
            (Film::pairs(CHITIN, DARK, 12), complex(1.7, 0.1)),
        ];
        let mut worst = 0.0_f64;
        for (film, behind) in films {
            for step in 1..100 {
                let cosine = f64::from(step) / 100.0;
                let found = film.at(550.0, 1.0, behind, cosine, 1.0);
                let one: Vec<_> = (film.used())
                    .map(|layer| (layer.index.at(550.0), f64::from(layer.thickness)))
                    .collect();
                let all: Vec<_> = (one.iter().copied().cycle())
                    .take(one.len() * film.times as usize)
                    .collect();
                let right = by_matrices(&all, 550.0, 1.0, behind, cosine);
                for i in 0..2 {
                    worst = worst.max((found.reflected[i] - right[i]).abs());
                }
            }
        }
        println!("largest difference {worst:.1e}");
        assert!(worst < 1e-12, "{worst}");
    }

    #[test]
    fn clear_films_lose_no_light() {
        for thickness in [0.0, 80.0, 500.0, 3000.0] {
            let film = Film::pairs(
                Layer {
                    index: Index::Even(2.3, 0.0),
                    thickness,
                },
                CHITIN,
                5,
            );
            for step in 1..100 {
                let coat = film.at(550.0, 1.0, 1.5.into(), f64::from(step) / 100.0, 1.0);
                for i in 0..2 {
                    let sum = coat.reflected[i].square() + coat.flow * coat.through[i].square();
                    assert!((sum - 1.0).abs() < 1e-12, "{thickness}: {sum}");
                }
            }
        }
        // Without layers, only the surface is left.
        let bare = Film::one(Index::Even(1.3, 0.0), 0.0).at(550.0, 1.0, 1.5.into(), 0.4, 1.0);
        let surface = Surface::new(1.0, 1.5.into(), 0.4);
        assert!((bare.reflected[1] - surface.rp).abs() < 1e-15);
        assert!((bare.through[1] - surface.tp).abs() < 1e-15);
    }

    /// A quarter of a wave of magnesium fluoride leaves `((n² - g) / (n² + g))²` of the light that
    /// glass with the index `g` reflects.
    #[test]
    fn a_clear_coat_takes_reflections_away() {
        let glass = 1.52;
        let found = Film::clear_coat(550.0).at(550.0, 1.0, glass.into(), 1.0, 1.0);
        let square = 1.38 * 1.38;
        let right = (square - glass) / (square + glass);
        println!("{:.5} of the light left", found.reflected[0].square());
        assert!((found.reflected[0].square() - right * right).abs() < 1e-9);
    }

    /// The shader's films against the exact ones, from both sides.
    #[test]
    fn the_shader_has_the_same_films() {
        let lengths = [410.0, 505.0, 590.0, 680.0];
        let mut most = 0.0_f64;
        for (film, scale, front, behind) in [
            (
                Film::one(Index::Glass(Glass::Water), 1.0),
                30.0,
                1.0,
                complex(1.0, 0.0),
            ),
            (
                Film::one(Index::Glass(Glass::Water), 1.0),
                900.0,
                1.0,
                complex(1.0, 0.0),
            ),
            (
                Film::one(Index::Even(1.47, 0.0), 400.0),
                1.0,
                1.0,
                complex(1.33, 0.0),
            ),
            (
                Film::one(Index::Even(1.47, 0.0), 400.0),
                1.0,
                1.33,
                complex(1.0, 0.0),
            ),
            (
                Film::one(Index::Even(2.4, 0.0), 60.0),
                1.0,
                1.0,
                complex(1.4, 6.5),
            ),
            (Film::pairs(CHITIN, DARK, 16), 1.1, 1.0, complex(1.7, 0.1)),
        ] {
            let optic = super::super::Optic::Skin(film);
            let rows = optic.rows(&Shape::Ball(1.0), lengths, &Maps::default());
            let source = format!(
                "    let both = film_change(0u, a.x, a.y, Light({front:?}), \
                 Wave(Light({:?}), Light({:?})), false);\n    \
                 out[0] = vec4(both.reflected.whole.x, both.reflected.cross.y, both.reflected.re.z, both.reflected.im.w);\n    \
                 out[1] = vec4(both.through.whole.x, both.through.cross.y, both.through.re.z, both.through.im.w);",
                behind.re, behind.im
            );
            let inputs: Vec<_> = (1..200)
                .map(|step| [[step as f32 / 200.0, scale as f32, 0.0, 0.0], [0.0; 4]])
                .collect();
            let needs = Needs {
                polar: true,
                films: true,
                ..Needs::default()
            };
            let found = check::run(needs, &rows, &inputs, &source);
            for (found, [input, _]) in found.iter().zip(&inputs) {
                let parts: [[Change; 2]; 4] = lengths.map(|length| {
                    let coat = film.at(length, front, behind, input[0].into(), scale);
                    [coat.reflection(), coat.transmission()]
                });
                let right = [0, 1].map(|i| {
                    [
                        parts[0][i].whole,
                        parts[1][i].cross,
                        parts[2][i].twist.re,
                        parts[3][i].twist.im,
                    ]
                });
                let worst = check::worst(found, &right);
                most = most.max(worst);
                assert!(
                    worst < 3e-4,
                    "{film:?} {input:?}: {found:?}, should be {right:?}"
                );
            }
        }
        println!("largest difference {most:.1e}");
    }

    #[test]
    fn a_map_is_read_where_it_lies() {
        use super::super::super::presets::{matte, waves};
        use super::super::super::scene::Thing;
        use super::super::Bubble;
        use glam::{Quat, vec3};

        let turn = Quat::from_rotation_y(0.7) * Quat::from_rotation_x(0.4);
        let place = vec3(0.3, -0.2, 0.5);
        // The gap below a lens is known at each place.
        let map = waves::newton_gap(waves::NEWTON_RADIUS, 40.0);
        let disc = Thing::new(Shape::Disc(0.024, 0.0), matte([0.5; 3]), place).turned(turn);
        for (x, y) in [(0.0, 0.0), (0.011, 0.004), (-0.017, 0.013)] {
            let found = map.at(&disc, place + turn * vec3(x, y, 0.0));
            let right = 40.0 + (x * x + y * y) / (2.0 * waves::NEWTON_RADIUS) * 1e9;
            println!("gap at {x}, {y}: {found:.2} nm, should be {right:.2}");
            assert!((found - right).abs() < 0.3);
        }
        // A bubble knows its thickness by itself, by a smoother way to look it up.
        let bubble: Bubble = waves::fresh_bubble(1);
        let map = bubble.map();
        let ball = Thing::new(Shape::Ball(0.03), matte([0.5; 3]), place).turned(turn);
        for toward in [
            vec3(0.2, 0.9, 0.4),
            vec3(-1.0, 0.1, 0.01),
            vec3(-1.0, -0.4, -0.01),
        ] {
            let toward = toward.normalize();
            let found = map.at(&ball, place + turn * toward * 0.03);
            let right = bubble.thickness(toward) as f32;
            println!("film at {toward}: {found:.2} nm, should be {right:.2}");
            assert!((found / right - 1.0).abs() < 0.01);
        }
    }
}
