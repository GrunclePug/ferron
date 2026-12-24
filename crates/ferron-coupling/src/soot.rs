//! Hot smoke and the light that it gives off.

use ferron_core::D3;
use ferron_core::glam::Vec3;
use ferron_fluids::smoke::SmokeSettings;
use ferron_photons::volume::scene::{Gas, Matter, Thing};
use ferron_photons::volume::shape::Shape;

/// How much a square metre of a black body of 1 kelvin glows, in watts.
const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;

/// The usual air: its temperature, which is what a heat of 0 stands for on both sides, and the
/// heat that warms a kilogram of it by 1 kelvin at a constant pressure, in joules.
const KELVIN: f64 = 293.0;
const HEAT_CAPACITY: f64 = 1006.0;

/// What smoke does to light, for both sides: a [`Tracer`](ferron_photons::volume::Tracer) that
/// follows light through it, and a [`Smoke`](ferron_fluids::smoke::Smoke) that loses the heat that
/// the light takes away. The smoke has to be in metres, seconds and kilograms.
///
/// Put [`Soot::glow`] into its settings and [`Soot::thing`] into the scene, and let the tracer
/// read [`Smoke::stuff`](ferron_fluids::smoke::Smoke::stuff) with
/// [`Tracer::set_gas`](ferron_photons::volume::Tracer::set_gas) after each step that should be
/// seen.
///
/// The heat leaves for good: smoke doesn't get warm from the light of other smoke or of lamps. For
/// a thick cloud, where little of the light gets out, that is too much. [`Soot::depth`] says how
/// thick one is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Soot {
    /// Part of the light that is taken away for each metre through one unit of smoke.
    pub thickness: f32,
    /// How much of that is scattered. The smoke absorbs the rest, and glows by as much.
    pub white: f32,
}

impl Soot {
    /// What [`SmokeSettings::smoke_glow`] has to be, for air with the density in the settings.
    ///
    /// A cubic metre that takes away the part `a` of light in each metre sends `4 a s T^4` in all
    /// directions, with the constant `s` of Stefan and Boltzmann, and gets the same from
    /// surroundings with their temperature.
    pub fn glow(&self, density: f32) -> f32 {
        let absorbs = f64::from(self.thickness) * (1.0 - f64::from(self.white));
        let sends = 4.0 * absorbs * STEFAN_BOLTZMANN * KELVIN * KELVIN * KELVIN;
        (sends / (f64::from(density) * HEAT_CAPACITY)) as f32
    }

    /// The box of the smoke in a scene, with its lowest corner at `corner`. `brightness` is how
    /// bright a black body at 1800 K is there, as in [`Gas::brightness`].
    pub fn thing(&self, smoke: &SmokeSettings<D3>, corner: Vec3, brightness: f32) -> Thing {
        let half = 0.5 * smoke.cell_size * Vec3::from_array(smoke.cells.map(|n| n as f32));
        let gas = Gas {
            cells: smoke.cells,
            thickness: self.thickness,
            white: self.white,
            brightness,
            by_mass: smoke.thin,
        };
        Thing::new(Shape::block(half), Matter::Gas(gas), corner + half)
    }

    /// How thick this much smoke is for its own light, over a way in metres. Of what is sent from
    /// one end, the part `1 - exp(-depth)` doesn't get to the other.
    pub fn depth(&self, smoke: f32, way: f32) -> f32 {
        self.thickness * (1.0 - self.white) * smoke * way
    }
}
