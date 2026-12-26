//! Large detectors against geometry and against what the real ones see.

use std::f64::consts::PI;

use ferron_gpu::{GpuContext, Way};
use ferron_radiation::{
    Cuts, Detector, Fate, Kind, LIGHT, Light, LightSettings, Matter, Optics, Particle, Row, Sensor,
    Source, Sparks, Tally, Tank, cherenkov, histories, ice_array,
};

const BAND: [f64; 2] = [300.0, 700.0];

fn follow(detector: &Detector, settings: LightSettings, sources: &[Source]) -> Tally {
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    let mut light =
        Light::new(&gpu, Way::Tree, &detector.scenery, settings).expect("the scenery is fine");
    light.follow(&gpu, sources).expect("the device works")
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3)
        .map(|i| (a[i] - b[i]) * (a[i] - b[i]))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn they_are_as_large_as_the_real_ones() {
    let tank = Tank::large();
    let detector = tank.detector(Matter::water(), false);
    assert_eq!(detector.sensors.len(), 11_129);
    let walls = 2.0 * PI * tank.radius * (2.0 * tank.half_height + tank.radius);
    let covered = 11_129.0 * PI * tank.size[0] * tank.size[0] / walls;
    println!("{:.1}% of the walls are sensors", 100.0 * covered);
    // Super-Kamiokande says 40%.
    assert!((covered - 0.4).abs() < 0.005);
    let ice = ice_array(Matter::ice(0.04, 0.008), 1.0);
    assert_eq!(ice.sensors.len(), 5160);
    for (detector, least) in [(&detector, 2.0 * tank.size[0]), (&ice, 0.34)] {
        let sensors = &detector.sensors;
        for (i, a) in sensors.iter().enumerate() {
            assert!(sensors[..i].iter().all(|b| distance(*a, *b) > least));
        }
    }
    assert_eq!(tank.detector(Matter::water(), true).sensors.len(), 150);
}

/// A straight track in water that doesn't absorb: the light on each sensor and when it comes, by hand.
#[test]
fn a_ring_is_where_it_should_be() {
    let index = 1.34;
    let optics = Optics::new(|_| Row {
        index,
        ..Default::default()
    })
    .expect("the numbers are fine");
    let water = Matter::water().with_optics(optics);
    let mut tank = Tank::large();
    tank.sensor = Sensor::perfect();
    tank.wall = 0.0;
    let detector = tank.detector(water.clone(), false);
    let (from, to) = ([-5.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    let density = cherenkov(&water, 1.0, 1.0, BAND);
    // As many as 20 particles.
    let many = 20.0;
    let count = (many * density * 6.0) as u32;
    let tally = follow(
        &detector,
        LightSettings::default(),
        &[Source::track(0, from, to, 0.0, 1.0, count)],
    );
    let cos = 1.0 / index;
    let sin = (1.0 - cos * cos).sqrt();
    let [wide, deep] = tank.size;
    let (mut expected, mut seen, mut lit) = (0.0, 0.0, 0);
    let (mut chi, mut free, mut worst) = (0.0, 0, 0.0_f64);
    for (i, at) in detector.sensors.iter().enumerate() {
        // Where on the track the light for this sensor comes from.
        let away = (at[1] * at[1] + at[2] * at[2]).sqrt();
        let start = at[0] - away * cos / sin;
        let margin = 0.5 / sin;
        if start < from[0] - margin || start > to[0] + margin {
            assert_eq!(tally.seen[i], 0, "sensor {i} is outside the ring");
            continue;
        }
        if start < from[0] + margin || start > to[0] - margin {
            continue;
        }
        // How the half ball looks from there: half of its outline, and half of its round base.
        let along = [cos, sin * at[1] / away, sin * at[2] / away];
        let side = at[2].abs() > 18.0;
        let out = if side {
            [0.0, 0.0, at[2].signum()]
        } else {
            [at[0] / 16.9, at[1] / 16.9, 0.0]
        };
        let slope: f64 = (0..3).map(|i| along[i] * out[i]).sum();
        let outline = (wide * wide * slope * slope + deep * deep * (1.0 - slope * slope)).sqrt();
        let area = 0.5 * PI * wide * (outline + wide * slope);
        let mean = many * density * area / (2.0 * PI * away * sin);
        expected += mean;
        seen += f64::from(tally.seen[i]);
        lit += 1;
        // Neighbours can stand before each other, and the wall is round, so not all of them count.
        if slope > 0.6 && !side {
            let more = f64::from(tally.seen[i]) - mean;
            chi += more * more / mean;
            free += 1;
            // The first light comes from the part that stands out furthest.
            let when = (start - from[0]) / LIGHT + away / sin * index / LIGHT;
            let early = when - f64::from(tally.first[i]);
            worst = worst.max((early - 0.5 * deep * index / LIGHT).abs());
        }
    }
    println!(
        "{lit} sensors in the ring saw {seen} photons, {expected:.0} by hand; first light within \
         {worst:.2} ns, chi² {chi:.0} for {free}"
    );
    assert!(lit > 600);
    assert!((seen / expected - 1.0).abs() < 0.004);
    assert!(chi / f64::from(free) < 1.2);
    assert!(worst < 0.7);
    assert_eq!(tally.fates[Fate::Absorbed as usize], 0);
}

/// How much light the sensors of Super-Kamiokande see for each MeV.
#[test]
fn electrons_are_as_bright_as_the_real_ones() {
    let detector = Tank::large().detector(Matter::water(), false);
    let space = detector.space().expect("water is fine");
    const COUNT: u64 = 300;
    // The best sensor sees 15.4% of the light, so a fifth is enough.
    let share = 0.2;
    let sparks = histories(
        &space,
        Cuts::default(),
        |_, dice| {
            vec![Particle {
                kind: Kind::Electron,
                at: [0.0; 3],
                along: dice.direction(false),
                energy: 10.0,
                time: 0.0,
            }]
        },
        |first| Sparks::new(&space, BAND, share, first),
        COUNT,
        10,
        3,
    )
    .expect("cuts are fine");
    let made: f64 = sparks.iter().map(|(own, _)| own.mean[0]).sum();
    let sources: Vec<Source> = sparks
        .into_iter()
        .flat_map(|(own, _)| own.sources)
        .collect();
    let settings = LightSettings {
        share,
        ..Default::default()
    };
    let tally = follow(&detector, settings, &sources);
    let energy = COUNT as f64 * 10.0;
    let seen = f64::from(tally.fates[Fate::Seen as usize]) / energy;
    println!(
        "{:.0} photons for each MeV, and {seen:.2} of them are seen",
        made / energy
    );
    // About 7 by an estimate for 40% covered walls (Rubbia 2009, section 2), and about 6
    // sensors that are hit for each MeV (Nakahata et al. 1999), which is a little less than photons.
    assert!(seen > 6.0 && seen < 7.5);
}

/// Showers that aren't followed shine as much as those that are.
#[test]
fn short_cuts_for_showers_are_as_bright() {
    let space = ice_array(Matter::ice(0.04, 0.008), 1.0)
        .space()
        .expect("ice is fine");
    let start = Particle {
        kind: Kind::Electron,
        at: [0.0; 3],
        along: [0.0, 0.0, 1.0],
        energy: 10_000.0,
        time: 0.0,
    };
    let made = |shower: f64| {
        let cuts = Cuts {
            shower,
            // Slower electrons don't shine in ice.
            charged: 0.2,
            hit: 0.5,
            light: 0.5,
            photon: 0.2,
            ..Default::default()
        };
        let light = histories(
            &space,
            cuts,
            |_, _| vec![start],
            |first| Sparks::new(&space, BAND, 1e-3, first),
            12,
            1,
            5,
        )
        .expect("cuts are fine");
        let sources: Vec<Source> = light
            .iter()
            .flat_map(|(own, _)| own.sources.clone())
            .collect();
        let mean = light.iter().map(|(own, _)| own.mean[0]).sum::<f64>() / 12.0;
        assert!(!sources.is_empty());
        mean
    };
    // 10 GeV: followed to the end, and cut off below 2 GeV.
    let (whole, short) = (made(f64::INFINITY), made(2000.0));
    let track = whole / 10.0 / cherenkov(&space.matters[0], 1.0, 1.0, BAND);
    println!(
        "{whole:.3e} photons from a shower of 10 GeV, as from {track:.3} m of track for each GeV; \
         {short:.3e} with short cuts"
    );
    assert!((short / whole - 1.0).abs() < 0.05);
}
