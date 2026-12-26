//! PET: how far positrons get, what a ring of crystals sees, and what the picture says.

use ferron_gpu::{GpuContext, read_buffer};
use ferron_radiation::{
    APART, Body, LIGHT, Matter, PARTS, Pet, PetPair, PetPicture, PetPictureSettings, PetSettings,
    PetTally, Ring, Space, Tracer, Uptake,
};

/// Jødal, Le Loirec and Champion 2012: how close to a line through the place of the decay half of all
/// positrons end \[mm\], by their mean energy \[MeV\]. From a code that follows each hit.
fn half_within(mean: f64) -> f64 {
    let a = 0.0266 * libm::pow(mean, -1.716);
    let b = 0.1119 * libm::pow(mean, -1.934);
    ((b * b + 4.0 * a * core::f64::consts::LN_2).sqrt() - b) / (2.0 * a)
}

/// Codes differ by 20% and more in how far positrons get, and there are few measurements (Cal-González et
/// al. 2013). Ours have to be between the shortest and the longest that are published.
#[test]
fn positrons_get_as_far_as_others_say() {
    const COUNT: u64 = 40_000;
    // How long their way is on average in water \[mm\] (Conti and Eriksson 2016).
    for (tracer, way) in [
        (Tracer::FLUORINE, 0.6),
        (Tracer::CARBON, 1.2),
        (Tracer::OXYGEN, 3.0),
        (Tracer::GALLIUM, 3.5),
    ] {
        let ends = tracer.ways(&Matter::water(), false, COUNT, 3).unwrap();
        let mut close: Vec<f64> = ends
            .iter()
            .map(|end| 1e3 * libm::hypot(end[0], end[1]))
            .collect();
        close.sort_by(f64::total_cmp);
        let half = close[COUNT as usize / 2];
        let far = ends
            .iter()
            .map(|e| 1e3 * (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt());
        let far = far.sum::<f64>() / COUNT as f64;
        let other = half_within(tracer.mean());
        println!(
            "{}: {far:.3} mm away on a way of {way} mm, half within {half:.3} mm of a line, others {other:.3} mm",
            tracer.name
        );
        assert!(far < way && far > 0.65 * way);
        assert!(half < other);
    }
    // About 2.2 mm (Gavriilidis et al. 2024).
    let ends = Tracer::GALLIUM
        .ways(&Matter::water(), false, COUNT, 4)
        .unwrap();
    let far = ends
        .iter()
        .map(|e| 1e3 * (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt());
    let far = far.sum::<f64>() / COUNT as f64;
    assert!((far / 2.2 - 1.0).abs() < 0.2, "{far}");
}

fn software() -> GpuContext {
    GpuContext::new_headless(true).expect("a software device")
}

/// Let so many decays happen, a few million at a time.
fn scan(gpu: &GpuContext, pet: &mut Pet, decays: u64) -> PetTally {
    const MOST: u64 = 1 << 21;
    while pet.decays() < decays {
        let next = (decays - pet.decays()).min(MOST) as u32;
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        pet.encode(gpu, &mut encoder, next, 1.0);
        gpu.queue.submit(Some(encoder.finish()));
    }
    tally(gpu, pet)
}

fn tally(gpu: &GpuContext, pet: &Pet) -> PetTally {
    let words: Vec<u32> = read_buffer(gpu, pet.tally(), 4).expect("the tally");
    PetTally::read(&words)
}

/// A bottle of water with fluorine-18 in it.
fn bottle(radius: f64, half: f64) -> (Space, Uptake) {
    let space = Space::new(vec![Matter::water()], vec![Body::tube(0, radius, half)]);
    let uptake = Uptake {
        tracer: Tracer::FLUORINE,
        amounts: vec![1.0],
    };
    (space.expect("a bottle"), uptake)
}

/// The full physics on the processor against what the graphics card leaves out: electrons in crystals,
/// light that whole atoms turn, and how electrons are bound.
#[test]
fn the_card_sees_what_the_full_physics_says() {
    const SLOW: u64 = 600_000;
    let gpu = software();
    for flat in [false, true] {
        let (mut space, uptake) = bottle(0.1, 0.1);
        space.flat = flat;
        let mut ring = Ring::for_people();
        if flat {
            ring = ring.flat();
        }
        let count = if flat { SLOW / 10 } else { SLOW };
        let pairs = ring.pairs(&space, &uptake, 0, count, 5).unwrap();
        let both = pairs.iter().filter(|p| p.hits.iter().all(Option::is_some));
        let slow = both.clone().count() as f64;
        let turned = both.filter(|p| p.turned[0] || p.turned[1]).count() as f64;
        let one = pairs.iter().filter(|p| p.hits[0].is_some()).count() as f64;
        let mut pet = Pet::new(&gpu, &ring, &space, &uptake, PetSettings::default()).unwrap();
        let fast = scan(&gpu, &mut pet, 20 * count);
        assert_eq!(fast.decays(), 20 * count);
        let count = count as f64;
        let [a, b] = [slow / count, fast.share()];
        let [c, d] = [
            turned / slow,
            f64::from(fast.turned) / f64::from(fast.pairs),
        ];
        let first = 1.0 - f64::from(fast.first_lost) / fast.decays() as f64;
        println!(
            "flat {flat}: first photon {:.3}% and {:.3}%, pairs {:.4}% and {:.4}%, turned {:.2}% and {:.2}%",
            100.0 * one / count,
            100.0 * first,
            100.0 * a,
            100.0 * b,
            100.0 * c,
            100.0 * d,
        );
        assert!((a / b - 1.0).abs() < 3.0 / slow.sqrt() + 0.01);
        assert!((c - d).abs() < 3.0 * (c * (1.0 - c) / slow).sqrt() + 0.005);
    }
}

/// Van Sluis et al. 2019 measured this scanner. NEMA's rules say how: a line of 70 cm without anything around
/// it for how much it sees, and one in a tube of polyethylene for how much is scattered.
#[test]
fn a_scanner_sees_as_much_as_a_real_one() {
    let gpu = software();
    let ring = Ring::for_people();
    let tracer = Tracer::FLUORINE;
    for (off, real) in [(0.0, 16.4), (0.1, 16.3)] {
        // Water as thin as air keeps the positrons, but not the photons.
        let space = Space::new(
            vec![Matter::air(1e-6)],
            vec![Body::tube(0, 1.6e-3, 0.35).at([off, 0.0, 0.0])],
        )
        .unwrap();
        let uptake = Uptake {
            tracer,
            amounts: vec![1.0],
        };
        let mut pet = Pet::new(&gpu, &ring, &space, &uptake, PetSettings::default()).unwrap();
        let seen = scan(&gpu, &mut pet, 16 << 20);
        // Each decay sends out a positron only so often.
        let own = 1000.0 * seen.share() * tracer.positrons;
        println!(
            "{:.0} cm off: {own:.2} pairs a second for each kBq, really {real}",
            100.0 * off
        );
        assert!((own / real - 1.0).abs() < 0.1, "{own}");
    }
    let plastic = Matter::molecule("polyethylene", 0.96, &[(6, 1.0), (1, 2.0)], 57.4).unwrap();
    let space = Space::new(
        vec![plastic, Matter::water()],
        vec![
            Body::tube(0, 0.1015, 0.35),
            Body::tube(1, 1.6e-3, 0.35).at([0.0, -0.045, 0.0]),
        ],
    )
    .unwrap();
    let uptake = Uptake {
        tracer,
        amounts: vec![0.0, 1.0],
    };
    let mut pet = Pet::new(&gpu, &ring, &space, &uptake, PetSettings::default()).unwrap();
    let seen = scan(&gpu, &mut pet, 32 << 20);
    let turned = f64::from(seen.turned) / f64::from(seen.pairs);
    println!(
        "scattered: {:.1}% of {} pairs, really 38.7%, and 36.2% with GATE",
        100.0 * turned,
        seen.pairs
    );
    assert!((turned - 0.375).abs() < 0.04, "{turned}");
}

/// How wide a hill is at half of its height.
fn width(mut values: Vec<f64>, bin: f64) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values[values.len() / 2];
    let mut bins = [0.0; 81];
    for value in &values {
        let place = (value - middle) / bin + 40.5;
        if (0.0..81.0).contains(&place) {
            bins[place as usize] += 1.0;
        }
    }
    let top = bins[39..=41].iter().sum::<f64>() / 3.0;
    let edge = |up: bool| {
        let at = |i: usize| if up { bins[40 + i] } else { bins[40 - i] };
        let i = (1..40).find(|i| at(*i) < 0.5 * top).expect("a hill");
        i as f64 - (0.5 * top - at(i)) / (at(i - 1) - at(i))
    };
    (edge(true) + edge(false)) * bin
}

/// A point 1 cm off the middle: how far lines pass it, and how far off the times put it.
#[test]
fn lines_are_as_sharp_as_crystals_and_photons_allow() {
    let gpu = software();
    let ring = Ring::for_people();
    let at = [0.01, 0.0, 0.0];
    let space = Space::new(
        vec![Matter::air(1e-6)],
        vec![Body::ball(0, 0.02), Body::ball(0, 1e-5).at(at)],
    )
    .unwrap();
    let uptake = Uptake {
        tracer: Tracer::FLUORINE,
        amounts: vec![0.0, 1.0],
    };
    let mut pet = Pet::new(&gpu, &ring, &space, &uptake, PetSettings::default()).unwrap();
    let seen = scan(&gpu, &mut pet, 8 << 20);
    let words: Vec<u32> = read_buffer(&gpu, pet.pairs(), 2 * seen.pairs as usize).unwrap();
    let pairs: Vec<PetPair> = words
        .as_chunks::<2>()
        .0
        .iter()
        .map(|words| PetPair::read(*words))
        .collect();
    let mut off = vec![];
    let mut late = vec![];
    for pair in &pairs {
        // Most photons are stopped about 7 mm deep.
        let [a, b] = pair.crystals.map(|crystal| {
            let (place, normal) = ring.place(crystal);
            [0, 1, 2].map(|i| place[i] - 7e-3 * normal[i])
        });
        let way = [b[0] - a[0], b[1] - a[1]];
        let long = libm::hypot(way[0], way[1]);
        off.push(1e3 * ((at[0] - a[0]) * way[1] - (at[1] - a[1]) * way[0]) / long);
        // From the middle to where it is.
        let along = (at[0] - 0.5 * (a[0] + b[0])) * way[0] / long;
        late.push(pair.late - 2.0 * along / LIGHT);
    }
    let [sharp, time] = [width(off, 0.25), width(late, 0.02)];
    // Moses 2011: half a crystal, and photons that aren't quite opposite, on their way of half the ring. More
    // comes from photons that go on to a neighbour, and from flat modules that look past the middle. Taking
    // a picture makes it 1.25 times as wide.
    let crystal = 0.5e3 * ring.size[0];
    let apart = 1e3 * 0.5 * (ring.radius + 7e-3) * APART;
    let least = libm::hypot(crystal, apart);
    println!(
        "{} pairs: lines are {sharp:.2} mm wide, at least {least:.2} mm; pictures {:.2} mm, really 3.5 to \
         3.6 mm; times {:.0} ps, really 214 ps",
        pairs.len(),
        1.25 * sharp,
        1e3 * time,
    );
    assert!(sharp > least);
    assert!((1.25 * sharp / 3.55 - 1.0).abs() < 0.06);
    assert!((time / 0.214 - 1.0).abs() < 0.03);
}

/// Take a picture of a scan, with a number of steps.
fn picture(
    gpu: &GpuContext,
    ring: &Ring,
    space: &Space,
    pet: &Pet,
    settings: PetPictureSettings,
    steps: u32,
) -> (PetPicture, Vec<f32>) {
    let mut picture = PetPicture::new(gpu, ring, space, settings, 3).expect("it fits");
    let submit = |work: &mut dyn FnMut(&mut _) -> bool| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let more = work(&mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
        more
    };
    while submit(&mut |encoder| picture.prepare(gpu, encoder)) {}
    submit(&mut |encoder| {
        picture.restart(gpu, encoder);
        true
    });
    for step in 0..steps {
        submit(&mut |encoder| {
            picture.step(gpu, encoder, pet, step % PARTS, ring.time);
            true
        });
    }
    let cells = settings.cells.iter().product::<u32>() as usize;
    let values = read_buffer(gpu, picture.picture(), cells).expect("a picture");
    (picture, values)
}

/// Water with a hot ball and one of plastic without anything, as the scan sees it and as it really is.
#[test]
fn pictures_say_how_much_is_where() {
    const TIMES: f64 = 1000.0;
    let gpu = software();
    for flat in [false, true] {
        let ball = |matter, x| Body::ball(matter, 0.012).at([x, 0.0, 0.0]);
        let mut space = Space::new(
            vec![Matter::water(), Matter::plastic()],
            vec![Body::tube(0, 0.06, 0.04), ball(0, 0.03), ball(1, -0.03)],
        )
        .unwrap();
        space.flat = flat;
        let uptake = Uptake {
            tracer: Tracer::FLUORINE,
            amounts: vec![5.0 * TIMES, 20.0 * TIMES, 0.0],
        };
        let (ring, thick) = if flat {
            (Ring::for_people().flat(), Some(3.2e-3))
        } else {
            (Ring::for_people(), None)
        };
        let settings = PetPictureSettings {
            cells: if flat { [72, 72, 1] } else { [48, 48, 36] },
            cell: if flat { 2e-3 } else { 3e-3 },
            decays: 12 << 20,
            ..PetPictureSettings::default()
        };
        let mut pet = Pet::new(&gpu, &ring, &space, &uptake, PetSettings::default()).unwrap();
        let seen = scan(&gpu, &mut pet, if flat { 8 << 20 } else { 48 << 20 });
        let (made, values) = picture(&gpu, &ring, &space, &pet, settings, 32);
        let unit = made.unit(uptake.activity(&space, thick.unwrap_or(1.0)), thick) / TIMES;
        // The mean over a ball, or a circle in 2D.
        let mean = |at: [f64; 2], radius: f64| {
            let (mut sum, mut count) = (0.0, 0.0);
            for (i, value) in values.iter().enumerate() {
                let place = [
                    i % settings.cells[0] as usize,
                    i / settings.cells[0] as usize,
                    0,
                ];
                let place = [
                    place[0],
                    place[1] % settings.cells[1] as usize,
                    place[1] / settings.cells[1] as usize,
                ];
                let off: f64 = (0..3)
                    .map(|k| {
                        let own = place[k] as f64 + 0.5 - 0.5 * f64::from(settings.cells[k]);
                        let there = [at[0], at[1], 0.0][k];
                        (own * settings.cell - there) * (own * settings.cell - there)
                    })
                    .sum();
                if off < radius * radius {
                    sum += f64::from(*value) * unit;
                    count += 1.0;
                }
            }
            sum / count
        };
        let water = 0.5 * (mean([0.0, 0.035], 0.012) + mean([0.0, -0.035], 0.012));
        let [hot, cold] = [mean([0.03, 0.0], 6e-3), mean([-0.03, 0.0], 6e-3)];
        println!(
            "flat {flat}, {} pairs: water {water:.2}, really 5; hot ball {hot:.1}, really 20; empty {cold:.2}",
            seen.pairs
        );
        assert!((water / 5.0 - 1.0).abs() < 0.03, "{water}");
        assert!((hot / 20.0 - 1.0).abs() < 0.1, "{hot}");
        assert!(cold < 0.8, "{cold}");
    }
}

/// The same decays in other portions come in another order, and make the same picture, bit for bit.
#[test]
fn the_order_of_pairs_does_not_matter() {
    let gpu = software();
    let (mut space, uptake) = bottle(0.05, 0.05);
    space.flat = true;
    let ring = Ring::for_people().flat();
    let settings = PetPictureSettings {
        cells: [40, 40, 1],
        cell: 3e-3,
        decays: 1 << 21,
        ..PetPictureSettings::default()
    };
    let pictures = [1 << 18, 50_000].map(|portion| {
        let mut pet = Pet::new(&gpu, &ring, &space, &uptake, PetSettings::default()).unwrap();
        while pet.decays() < 1 << 19 {
            let next = portion.min((1 << 19) - pet.decays()) as u32;
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            pet.encode(&gpu, &mut encoder, next, 1.0);
            gpu.queue.submit(Some(encoder.finish()));
        }
        let seen = tally(&gpu, &pet);
        let (_, values) = picture(&gpu, &ring, &space, &pet, settings, 5);
        (seen, values)
    });
    assert!(pictures[0].0.pairs > 20_000);
    assert!(pictures[0].1.iter().any(|v| *v > 1.0));
    assert!(pictures[0] == pictures[1]);
}
