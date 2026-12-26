//! Light in matter that does more: against a plain version and against formulas.

use ferron_core::glam::Vec3;
use ferron_fields::{
    Atoms, Change, D2, D3, Dim, Edge, Envelope, Grain, Late, Map, Matter, Maxwell, Polarisation,
    Pole, Rich, Shape, Signal, Slant, Stencil,
};

use crate::common::{lavapipe, noise, read, sizes, submit, worst};
use crate::maxwell::{Plain, cavity, parts};
use crate::rich::Strong;

/// Atoms that have everything.
fn some_atoms() -> Atoms {
    Atoms {
        frequency: 0.12,
        width: 0.2,
        strength: 0.4,
        energy: 2.0,
        density: 30.0,
        pump: 0.05,
        stays: [3.0, 50.0, 4.0],
        two: false,
        seed: 0x1234_5678,
    }
}

/// Things that can do everything between them.
fn odd_things() -> [(&'static str, Rich); 6] {
    let poles = vec![Pole::Lorentz {
        strength: 0.5,
        frequency: 0.1,
        friction: 0.03,
    }];
    let glass = Rich::glass(1.4);
    [
        (
            "atoms and poles",
            Rich {
                atoms: Some(some_atoms()),
                poles: poles.clone(),
                conductivity: 0.02,
                ..glass.clone()
            },
        ),
        (
            "atoms with two levels, and bending",
            Rich {
                atoms: Some(Atoms {
                    two: true,
                    density: f32::INFINITY,
                    pump: 0.0,
                    ..some_atoms()
                }),
                square: [0.05, 0.1, 0.15],
                ..glass.clone()
            },
        ),
        (
            "all that bends",
            Rich {
                poles,
                square: [0.1, 0.0, 0.1],
                kerr: 0.12,
                late: Some(Late {
                    strength: 0.1,
                    frequency: 0.05,
                    friction: 0.04,
                }),
                ..glass.clone()
            },
        ),
        (
            "changes",
            Rich {
                changes: vec![
                    Change::jump(0.8, 1.5, 4.0),
                    Change {
                        by: 0.4,
                        signal: Signal {
                            frequency: 0.2,
                            phase: 0.1,
                            start: 5.0,
                            envelope: Envelope::Burst {
                                length: 4.0,
                                again: None,
                            },
                        },
                        delay: Vec3::new(0.3, -0.2, 0.1),
                    },
                ],
                kerr: 0.03,
                conductivity: 0.01,
                ..glass.clone()
            },
        ),
        (
            "grain around a line",
            Rich {
                grain: Grain::Around {
                    centre: Vec3::new(2.2, 3.1, 0.0),
                    axis: Vec3::Z,
                },
                electric: vec![
                    Slant {
                        strengths: [0.4, 0.0, 0.1],
                        frequency: 0.0,
                        friction: 0.02,
                    },
                    Slant {
                        strengths: [0.0, 0.8, 0.3],
                        frequency: 0.15,
                        friction: 0.0,
                    },
                ],
                permeable: vec![Slant {
                    strengths: [0.3, 0.1, 0.5],
                    frequency: 0.0,
                    friction: 0.01,
                }],
                ..glass.clone()
            },
        ),
        (
            "magnetic poles and a slanted grain",
            Rich {
                magnetic: vec![Pole::Drude {
                    plasma: 0.09,
                    friction: 0.03,
                }],
                grain: Grain::Along {
                    first: Vec3::new(1.0, 2.0, 0.5),
                    third: Vec3::new(0.5, -0.5, 1.0),
                },
                electric: vec![Slant {
                    strengths: [0.5, 0.2, 0.0],
                    frequency: 0.2,
                    friction: 0.05,
                }],
                ..glass
            },
        ),
    ]
}

fn rich_matter_matches<D: Dim>(
    size: D::PerAxis<u32>,
    stencil: Stencil,
    polarisation: Polarisation,
    edges: [Edge; 3],
) {
    let gpu = lavapipe();
    for (name, rich) in odd_things() {
        let matter = vec![
            Matter::empty(),
            Matter::Metal,
            Matter::glass(1.6),
            rich.into(),
        ];
        let mut settings = cavity::<D>(matter, stencil, 0.8);
        settings.polarisation = polarisation;
        settings.edges = D::per_axis(|axis| [edges[axis]; 2]);
        settings.time_step = 0.8 * settings.longest_time_step(1.0);
        let mut map = Map::<D>::new(size, 1.0);
        let upper = map.upper();
        let block = |from: f32, to: f32| Shape::Block {
            lower: D::vec(|axis| (from * upper[axis]).round()),
            upper: D::vec(|axis| (to * upper[axis]).round()),
        };
        map.fill(2, &block(0.5, 1.0));
        map.fill(1, &block(0.45, 0.6));
        map.fill(3, &block(0.0, 0.5));
        let sizes = sizes(&map);
        let count: usize = sizes.iter().product();
        let start = noise(3, count * (D::AXES * 3 - 3));
        let steps = 25;
        let plain = Strong(Plain {
            settings: &settings,
            map: &map,
            size: sizes,
            weights: settings.weights(map.spacing()),
        });
        let (mut expected, levels) = plain.run(&start, steps);
        let mut maxwell = Maxwell::new(&gpu, settings.clone(), map.clone()).expect("valid");
        submit(&gpu, |encoder| {
            maxwell
                .encode_values(&gpu, encoder, &start)
                .expect("the size is right");
            maxwell.encode(&gpu, encoder, steps);
        });
        let mut got = read(&gpu, maxwell.values(), 0, start.len());
        let electric = parts(&settings)[0];
        for (c, part) in electric.iter().enumerate() {
            let Some(part) = part else { continue };
            for i in (0..count).filter(|&i| plain.0.dead(i, c)) {
                expected[part * count + i] = 0.0;
                got[part * count + i] = 0.0;
            }
        }
        let (off, most) = worst(&expected, &got);
        println!(
            "{}D {polarisation:?} {stencil:?}, {name}: {off:.1e} of {most:.2}",
            D::AXES
        );
        assert!(off < 4e-6 * most, "{off:e} of {most}");
        if let Some(first) = maxwell.levels_at() {
            let parts = electric.iter().flatten().count();
            let memory = read(&gpu, maxwell.memory(), first as usize, 3 * parts * count);
            let mut own = 0;
            let mut worst: f64 = 0.0;
            for (c, part) in electric.iter().enumerate() {
                if part.is_none() {
                    continue;
                }
                for i in (0..count).filter(|&i| !plain.0.dead(i, c)) {
                    for (level, expected) in levels[c][i].iter().enumerate() {
                        let two = name.contains("two levels");
                        let rest = if two && level == 0 { 1.0 } else { 0.0 };
                        let got = memory[(level * parts + own) * count + i] + rest;
                        // Without atoms they stay as they were.
                        if levels[c][i] != [0.0; 3] && levels[c][i] != [1.0, 0.0, 0.0] {
                            worst = worst.max((got - expected).abs());
                        }
                    }
                }
                own += 1;
            }
            println!("  levels: {worst:.1e}");
            assert!(worst < 1e-6, "{worst:e}");
        }
    }
}

#[test]
fn gpu_and_cpu_agree() {
    use Edge::{Wall, Wrap};
    use Polarisation::{Across, Within};
    rich_matter_matches::<D2>([40, 27], Stencil::Simple, Across, [Wall; 3]);
    let wide = Stencil::Wide { shortest: 4.0 };
    rich_matter_matches::<D2>([27, 34], wide, Within, [Wrap, Wall, Wall]);
}

#[test]
fn gpu_and_cpu_agree_in_3d() {
    use Edge::{Wall, Wrap};
    rich_matter_matches::<D3>(
        [14, 12, 13],
        Stencil::Simple,
        Polarisation::Across,
        [Wall, Wrap, Wrap],
    );
}
