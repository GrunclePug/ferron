//! The two black holes that the Event Horizon Telescope took pictures of: what was measured, and
//! gas by formula that looks like it.
//!
//! The gas was found by trying some thousand sets of numbers for a [`HotFlow`], and keeping those
//! that give the measured light, size of the ring and polarisation. Other sets do so as well. So
//! they show how such a picture comes about, but say nothing about how the hole spins.

use crate::gas::{FieldLines, HotFlow};
use crate::telescope::angle;

/// A hole on the sky.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Target {
    pub name: &'static str,
    /// Its mass in suns.
    pub suns: f64,
    /// How far away it is in parsecs.
    pub parsecs: f64,
    /// Between its axis and the way to us, in degrees.
    pub theta: f64,
    /// Where its axis points on the sky, from north towards east, in degrees.
    pub roll: f64,
    /// Width of a picture that shows it well, in millionths of a second of arc.
    pub field: f64,
    pub spin: f64,
    pub flow: HotFlow,
    pub measured: Measured,
}

/// What was measured at 230 GHz. Those with two numbers are ranges.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Measured {
    /// Diameter of the ring in millionths of a second of arc.
    pub ring: [f64; 2],
    /// Light in Jy.
    pub light: f64,
    /// How much of all light together swings along a line, in hundredths.
    pub net: Option<[f64; 2]>,
    /// The same for each place of the picture after a blur of 20 millionths of a second of arc.
    pub average: Option<[f64; 2]>,
    /// Size of `β2`, and its angle in degrees.
    pub swirl: Option<[[f64; 2]; 2]>,
}

/// Width of the beam of the Event Horizon Telescope in millionths of a second of arc.
pub const BEAM: f64 = 20.0;

/// The first one, in the galaxy M87. Mass, distance and ring: paper VI of 2019 [209]. Polarisation:
/// papers VII and VIII of 2021 [210]. Its axis is that of the jet, which points to 288 degrees and
/// towards us, and the hole spins the other way.
pub const M87: Target = Target {
    name: "M87*",
    suns: 6.5e9,
    parsecs: 16.8e6,
    theta: 163.0,
    roll: 108.0,
    field: 130.0,
    spin: 0.25,
    flow: HotFlow {
        density: 1.42e5,
        heat: 147.0,
        height: 0.235,
        magnetism: 0.262,
        infall: 1.0,
        lines: FieldLines {
            radial: 0.67,
            vertical: -0.06,
            around: 0.295,
        },
    },
    measured: Measured {
        ring: [39.0, 45.0],
        light: 0.6,
        net: Some([1.0, 3.7]),
        average: Some([5.7, 10.7]),
        swirl: Some([[0.04, 0.07], [-163.0, -129.0]]),
    },
};

/// The one in the middle of the Milky Way. Mass and distance: GRAVITY (2022). Ring and light: paper
/// I of 2022 [211]. Polarisation: papers VII and VIII of 2024 [212]. How its axis lies on the sky
/// isn't known.
pub const SGR_A: Target = Target {
    name: "Sgr A*",
    suns: 4.297e6,
    parsecs: 8277.0,
    theta: 150.0,
    roll: 0.0,
    field: 160.0,
    spin: 0.6,
    flow: HotFlow {
        density: 6.25e7,
        heat: 41.0,
        height: 0.75,
        magnetism: 0.0245,
        infall: 0.275,
        lines: FieldLines {
            radial: 0.43,
            vertical: 0.68,
            around: 0.67,
        },
    },
    measured: Measured {
        ring: [49.5, 54.1],
        light: 2.4,
        net: None,
        average: Some([24.0, 28.0]),
        swirl: None,
    },
};

impl Target {
    /// `G M / c²` on the sky, in millionths of a second of arc.
    pub fn unit(&self) -> f64 {
        angle(self.suns, self.parsecs)
    }

    /// `G M / c³` in seconds.
    pub fn second(&self) -> f64 {
        self.suns * crate::synchrotron::SUN_SECONDS
    }
}
