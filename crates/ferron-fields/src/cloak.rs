//! A shell that leads light around what is in it.

use ferron_core::Dim;
use ferron_core::glam::Vec3;

use crate::{Grain, Map, Matter, Rich};

/// A cloak (Pendry, Schurig and Smith 2006): a shell of matter that light goes around in, so that
/// behind it everything looks as if there was nothing. It is round, or in 2D a tube.
///
/// Light in it goes as if space was stretched. A small ball in empty space becomes the whole inside,
/// so to light the thing inside is as small as that ball. With a ball of size 0 nobody would see it,
/// but then the matter has to be infinitely strong at the inner surface (Kohn et al. 2008).
///
/// It only works for one frequency. Light next to the inside would have to be faster than light in
/// empty space, and only the crests of a steady wave can be.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cloak<D: Dim> {
    /// Its middle.
    pub centre: D::Vec,
    /// The radius of what is inside.
    pub inner: f32,
    /// How far the shell reaches.
    pub outer: f32,
    /// How large the inside looks. Above 0.
    pub looks: f32,
    /// The frequency it is made for, in turns for each unit of time.
    pub frequency: f32,
    /// How many layers it has.
    pub layers: u8,
}

impl<D: Dim> Cloak<D> {
    /// What it does to space at some distance from its middle: the distance that this place seems to
    /// have, and how fast that changes.
    fn stretch(&self, far: f64) -> [f64; 2] {
        let [inner, outer, looks] = [self.inner, self.outer, self.looks].map(f64::from);
        let slope = (outer - looks) / (outer - inner);
        [looks + slope * (far - inner), slope]
    }

    /// The permittivity and also the permeability at some distance from its middle: away from it,
    /// around it, and in the third direction, which is along the tube in 2D and also around in 3D.
    pub fn tensor(&self, far: f32) -> [f64; 3] {
        let far = f64::from(far);
        let [seems, slope] = self.stretch(far);
        if D::AXES == 2 {
            let ratio = seems / far;
            [ratio / slope, slope / ratio, ratio * slope]
        } else {
            let ratio = seems / far;
            [ratio * ratio / slope, slope, slope]
        }
    }

    /// Put it into a map, with one new material for each layer. Fill the inside afterwards.
    pub fn put(&self, map: &mut Map<D>, matter: &mut Vec<Matter>) {
        let first = matter.len();
        let thick = (self.outer - self.inner) / f32::from(self.layers);
        let centre = Vec3::from_array(std::array::from_fn(|axis| {
            if axis < D::AXES {
                self.centre[axis]
            } else {
                0.0
            }
        }));
        let grain = if D::AXES == 2 {
            Grain::Around {
                centre,
                axis: Vec3::Z,
            }
        } else {
            Grain::From { centre }
        };
        for layer in 0..self.layers {
            let tensor = self.tensor(self.inner + (f32::from(layer) + 0.5) * thick);
            let rich = Rich::tensor(grain, tensor, tensor, f64::from(self.frequency));
            matter.push(rich.into());
        }
        map.fill_cells(|place| {
            let away = place - self.centre;
            let square: f32 = (0..D::AXES).map(|axis| away[axis] * away[axis]).sum();
            // The inside belongs to the first layer until something else fills it. Casts of floats stop
            // at the ends of the range.
            let layer = ((square.sqrt() - self.inner) / thick) as usize;
            let there = layer < usize::from(self.layers);
            there.then(|| u8::try_from(first + layer).unwrap_or(u8::MAX))
        });
    }
}
