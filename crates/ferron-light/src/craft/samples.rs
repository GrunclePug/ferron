//! One of each surface: for boards with samples, and to test them.

use glam::Vec2;

use crate::Metal;
use crate::craft::Surface;
use crate::craft::surfaces::*;

/// A surface to look at.
pub struct Sample {
    /// What it is, in one word.
    pub name: &'static str,
    /// How much of the light that one sees it should reflect. For metals, that is over what the bare metal
    /// does, and for windows, how much goes through.
    pub reflects: f32,
    /// Whether the picture goes on where it begins again. Those of paintings, windows and rugs don't,
    /// and neither do sheets with many leaves, books or letters.
    pub repeats: bool,
    /// Makes it.
    pub make: Box<dyn Fn() -> Surface + Send + Sync>,
}

/// One of each surface from a seed, with pictures of at most `finest` pixels on each side.
pub fn one_of_each(seed: u32, finest: u32) -> Vec<Sample> {
    type Maker = Box<dyn Fn() -> Surface + Send + Sync>;
    let fine = move |side: u32| side.min(finest);
    let tile = |size: [f32; 2], colours: Vec<[u8; 3]>, shifted, rough, uneven, reflects| Tiles {
        size: Vec2::from(size),
        colours,
        pattern: None,
        grout: [190, 186, 176],
        shifted,
        rough,
        uneven,
        reflects,
    };
    let metro = tile([0.15, 0.075], vec![[236, 234, 226]], true, 0.08, 0.5, 0.72);
    let green = tile(
        [0.1, 0.1],
        vec![[46, 96, 78], [38, 84, 70], [58, 108, 84]],
        false,
        0.1,
        1.0,
        0.12,
    );
    let mut star = tile(
        [0.2, 0.2],
        vec![[226, 220, 204], [44, 62, 88], [168, 96, 62]],
        false,
        0.45,
        0.4,
        0.4,
    );
    star.pattern = Some(star_pattern);
    let all: Vec<(&str, f32, Maker)> = vec![
        (
            "oak",
            0.27,
            Box::new(move || boards(seed ^ 1, Wood::Oak, fine(2048))),
        ),
        (
            "walnut",
            0.09,
            Box::new(move || boards(seed ^ 2, Wood::Walnut, fine(2048))),
        ),
        (
            "pine",
            0.45,
            Box::new(move || boards(seed ^ 3, Wood::Pine, fine(2048))),
        ),
        (
            "mahogany",
            0.08,
            Box::new(move || boards(seed ^ 4, Wood::Mahogany, fine(2048))),
        ),
        (
            "grey-wood",
            0.25,
            Box::new(move || boards(seed ^ 5, Wood::Grey, fine(2048))),
        ),
        (
            "white-wood",
            0.78,
            Box::new(move || boards(seed ^ 6, Wood::White, fine(1024))),
        ),
        (
            "planks",
            0.12,
            Box::new(move || planks(seed ^ 7, Wood::OldOak, fine(2048))),
        ),
        (
            "varnish",
            0.08,
            Box::new(move || varnished(seed ^ 52, Wood::Mahogany, 0.6, fine(2048))),
        ),
        (
            "parquet",
            0.27,
            Box::new(move || parquet(seed ^ 8, Wood::Oak, fine(2048))),
        ),
        (
            "plaster",
            0.80,
            Box::new(move || plaster(seed ^ 9, [240, 238, 232], 0.8, fine(1024))),
        ),
        (
            "red-plaster",
            0.14,
            Box::new(move || plaster(seed ^ 10, [146, 78, 64], 0.14, fine(1024))),
        ),
        (
            "bricks",
            0.17,
            Box::new(move || bricks(seed ^ 11, [150, 92, 74], 0.17, fine(2048))),
        ),
        (
            "concrete",
            0.32,
            Box::new(move || concrete(seed ^ 12, fine(2048))),
        ),
        (
            "metro-tiles",
            0.72,
            Box::new(move || tiles(seed ^ 13, &metro, fine(1024))),
        ),
        (
            "green-tiles",
            0.12,
            Box::new(move || tiles(seed ^ 14, &green, fine(1024))),
        ),
        (
            "star-tiles",
            0.40,
            Box::new(move || tiles(seed ^ 15, &star, fine(1024))),
        ),
        (
            "terrazzo",
            0.45,
            Box::new(move || {
                terrazzo(
                    seed ^ 16,
                    &[
                        [206, 200, 190],
                        [236, 232, 224],
                        [120, 112, 104],
                        [170, 96, 70],
                        [60, 62, 66],
                        [196, 160, 110],
                    ],
                    0.45,
                    fine(2048),
                )
            }),
        ),
        (
            "white-marble",
            0.62,
            Box::new(move || marble(seed ^ 17, Marble::White, fine(2048))),
        ),
        (
            "black-marble",
            0.05,
            Box::new(move || marble(seed ^ 18, Marble::Black, fine(2048))),
        ),
        (
            "green-marble",
            0.09,
            Box::new(move || marble(seed ^ 19, Marble::Green, fine(1024))),
        ),
        (
            "red-marble",
            0.14,
            Box::new(move || marble(seed ^ 20, Marble::Red, fine(1024))),
        ),
        (
            "yellow-marble",
            0.42,
            Box::new(move || marble(seed ^ 21, Marble::Yellow, fine(1024))),
        ),
        (
            "limestone",
            0.45,
            Box::new(move || stone(seed ^ 22, Stone::Lime, fine(1024))),
        ),
        (
            "granite",
            0.22,
            Box::new(move || stone(seed ^ 23, Stone::Granite, fine(1024))),
        ),
        (
            "slate",
            0.09,
            Box::new(move || stone(seed ^ 24, Stone::Slate, fine(1024))),
        ),
        (
            "ashlar",
            0.45,
            Box::new(move || ashlar(seed ^ 25, Stone::Lime, fine(2048))),
        ),
        (
            "roof",
            0.17,
            Box::new(move || roof(seed ^ 26, [160, 98, 74], fine(1024))),
        ),
        (
            "linen",
            0.50,
            Box::new(move || {
                cloth(
                    seed ^ 27,
                    [[206, 196, 176], [222, 214, 198]],
                    0.0009,
                    0.5,
                    0.2,
                    fine(1024),
                )
            }),
        ),
        (
            "wool",
            0.09,
            Box::new(move || {
                cloth(
                    seed ^ 28,
                    [[52, 70, 92], [70, 88, 108]],
                    0.0022,
                    0.09,
                    0.0,
                    fine(1024),
                )
            }),
        ),
        (
            "leather",
            0.08,
            Box::new(move || leather(seed ^ 29, [94, 62, 44], 0.08, fine(1024))),
        ),
        (
            "rug",
            0.10,
            Box::new(move || {
                rug(
                    seed ^ 30,
                    &Rug {
                        size: Vec2::new(2.0, 2.0),
                        colours: [
                            [128, 28, 30],
                            [24, 34, 66],
                            [222, 204, 168],
                            [190, 104, 52],
                            [92, 124, 130],
                        ],
                        reflects: 0.1,
                    },
                    fine(2048),
                )
            }),
        ),
        (
            "steel",
            0.95,
            Box::new(move || brushed(seed ^ 31, Metal::Aluminium, 0.28, fine(1024))),
        ),
        (
            "brass",
            0.94,
            Box::new(move || polished(seed ^ 32, Metal::Gold, 0.12, fine(1024))),
        ),
        (
            "copper",
            0.85,
            Box::new(move || hammered(seed ^ 33, Metal::Copper, 0.16, fine(1024))),
        ),
        ("rust", 0.12, Box::new(move || rust(seed ^ 34, fine(1024)))),
        (
            "enamel",
            0.08,
            Box::new(move || enamel(seed ^ 35, [36, 84, 92], 0.08, 0.15, 0.55, fine(1024))),
        ),
        (
            "asphalt",
            0.11,
            Box::new(move || asphalt(seed ^ 36, Asphalt::Dry, fine(2048))),
        ),
        (
            "wet-asphalt",
            0.05,
            Box::new(move || asphalt(seed ^ 36, Asphalt::Wet, fine(2048))),
        ),
        (
            "puddles",
            0.05,
            Box::new(move || asphalt(seed ^ 36, Asphalt::Puddles, fine(2048))),
        ),
        (
            "earth",
            0.12,
            Box::new(move || earth(seed ^ 37, fine(1024))),
        ),
        (
            "gravel",
            0.30,
            Box::new(move || gravel(seed ^ 38, fine(1024))),
        ),
        ("lawn", 0.09, Box::new(move || lawn(seed ^ 39, fine(1024)))),
        (
            "cream-stone",
            0.54,
            Box::new(move || ashlar(seed ^ 57, Stone::Cream, fine(2048))),
        ),
        (
            "stars",
            0.08,
            Box::new(move || starry(seed ^ 58, fine(1024))),
        ),
        (
            "brocade",
            0.23,
            Box::new(move || brocade(seed ^ 59, [120, 20, 24], fine(1024))),
        ),
        (
            "beads",
            0.05,
            Box::new(move || beaded(seed ^ 60, [36, 84, 92], 0.05, fine(1024))),
        ),
        (
            "petals",
            0.24,
            Box::new(move || petals(seed ^ 61, [[222, 140, 140], [176, 60, 74]], 0.24, fine(512))),
        ),
        (
            "globe",
            0.33,
            Box::new(move || globe_map(seed ^ 62, 0.15, fine(2048))),
        ),
        ("bark", 0.14, Box::new(move || bark(seed ^ 40, fine(1024)))),
        (
            "meadow",
            0.11,
            Box::new(move || country(seed ^ 48, Cover::Meadow, fine(1024))),
        ),
        (
            "woods",
            0.06,
            Box::new(move || country(seed ^ 48, Cover::Woods, fine(1024))),
        ),
        (
            "hills",
            0.10,
            Box::new(move || country(seed ^ 48, Cover::Hills, fine(1024))),
        ),
        (
            "leaves",
            0.085,
            Box::new(move || {
                foliage(
                    seed ^ 41,
                    [[112, 142, 52], [62, 96, 40], [168, 140, 60]],
                    fine(1024),
                )
            }),
        ),
        (
            "paper",
            0.60,
            Box::new(move || paper(seed ^ 42, [244, 232, 206], 0.6, 0.3, fine(512))),
        ),
        (
            "books",
            0.12,
            Box::new(move || books(seed ^ 43, fine(2048))),
        ),
        (
            "letter",
            0.74,
            Box::new(move || writing(seed ^ 44, false, fine(1024))),
        ),
        (
            "page",
            0.74,
            Box::new(move || writing(seed ^ 45, true, fine(1024))),
        ),
        (
            "sea",
            0.185,
            Box::new(move || painting(seed ^ 46, Scene::Sea, Vec2::new(1.0, 0.7), fine(1024))),
        ),
        (
            "painted-hills",
            0.30,
            Box::new(move || painting(seed ^ 47, Scene::Hills, Vec2::new(1.0, 0.7), fine(1024))),
        ),
        (
            "shapes",
            0.49,
            Box::new(move || painting(seed ^ 48, Scene::Shapes, Vec2::new(0.9, 0.9), fine(1024))),
        ),
        (
            "lake",
            0.11,
            Box::new(move || painting(seed ^ 49, Scene::Lake, Vec2::new(1.0, 0.7), fine(1024))),
        ),
        (
            "flowers",
            0.065,
            Box::new(move || painting(seed ^ 50, Scene::Flowers, Vec2::new(0.7, 0.9), fine(1024))),
        ),
        (
            "stained",
            0.29,
            Box::new(move || stained(seed ^ 51, &GLASS, fine(1024))),
        ),
        (
            "window-stories",
            0.11,
            Box::new(move || leaded(seed ^ 53, Window::Stories, Vec2::new(4.8, 6.0), fine(3072))),
        ),
        (
            "window-pale",
            0.24,
            Box::new(move || leaded(seed ^ 54, Window::Pale, Vec2::new(4.8, 4.7), fine(2048))),
        ),
        (
            "window-people",
            0.17,
            Box::new(move || leaded(seed ^ 55, Window::People, Vec2::new(4.5, 12.0), fine(3072))),
        ),
        (
            "window-rose",
            0.09,
            Box::new(move || leaded(seed ^ 56, Window::Rose, Vec2::splat(6.1), fine(2048))),
        ),
    ];
    const ALONE: [&str; 17] = [
        "petals",
        "globe",
        "sea",
        "painted-hills",
        "shapes",
        "lake",
        "flowers",
        "window-stories",
        "window-pale",
        "window-people",
        "window-rose",
        "leaves",
        "books",
        "letter",
        "page",
        "rug",
        "stained",
    ];
    all.into_iter()
        .map(|(name, reflects, make)| Sample {
            name,
            reflects,
            repeats: !ALONE.contains(&name),
            make,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Picture;

    /// How much two rows of pixels differ on average, or two columns with `across`.
    fn step(picture: &Picture, across: bool, i: u32) -> f32 {
        let [wide, high] = picture.size;
        let count = if across { high } else { wide };
        let pixel = |i: u32, j: u32| {
            let (x, y) = if across { (i % wide, j) } else { (j, i % high) };
            picture.pixels[(y * wide + x) as usize]
        };
        let sum: u32 = (0..count)
            .map(|j| {
                let (a, b) = (pixel(i, j), pixel(i + 1, j));
                (0..3).map(|k| u32::from(a[k].abs_diff(b[k]))).sum::<u32>()
            })
            .sum();
        sum as f32 / count as f32
    }

    /// Everything that is wrong with one of them.
    fn faults(seed: u32, number: usize) -> Vec<String> {
        let sample = one_of_each(seed, 512).swap_remove(number);
        let name = sample.name;
        let mut faults = vec![];
        let surface = (sample.make)();
        let reflects = surface.reflects();
        if (reflects / sample.reflects - 1.0).abs() > 0.06 {
            faults.push(format!(
                "{name} reflects {reflects:.3}, not {:.3}",
                sample.reflects
            ));
        }
        if (sample.make)() != surface {
            faults.push(format!("{name} is another one the second time"));
        }
        let other = one_of_each(seed + 1, 512).swap_remove(number);
        if (other.make)() == surface {
            faults.push(format!("{name} is the same for each seed"));
        }
        let pictures = [&surface.colour, &surface.rough, &surface.bumps];
        for (what, picture) in ["colour", "roughness", "bumps"].into_iter().zip(pictures) {
            for across in [true, false] {
                let count = picture.size[usize::from(!across)];
                let inside: Vec<f32> = (0..count - 1).map(|i| step(picture, across, i)).collect();
                let most = inside.iter().fold(0.0_f32, |a, b| a.max(*b));
                let seam = step(picture, across, count - 1);
                if sample.repeats && seam > 1.2 * most + 0.5 {
                    faults.push(format!(
                        "{name}: a seam of {seam:.1} in its {what}, others have up to {most:.1}"
                    ));
                }
            }
        }
        faults
    }

    #[test]
    fn surfaces_have_no_seams_and_reflect_what_they_should() {
        let count = one_of_each(1, 64).len();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let faults = std::sync::Mutex::new(vec![]);
        std::thread::scope(|scope| {
            for _ in 0..6 {
                scope.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= count {
                            break;
                        }
                        faults.lock().unwrap().extend(self::faults(1, i));
                    }
                });
            }
        });
        let faults = faults.into_inner().unwrap();
        assert!(faults.is_empty(), "{}", faults.join("\n"));
    }
}
