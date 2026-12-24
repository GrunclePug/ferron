//! What pulls on the bodies of [`Orbits`](crate::Orbits).

use ferron_core::Dim;

/// Where bodies are, in two parts: a place, and how far they moved since then.
///
/// Adding these up would round away the distance between two bodies that are close to each other
/// but far from the origin. The difference of the first parts is exact for those.
#[derive(Clone, Copy)]
pub struct Places<'a, D: Dim> {
    pub from: &'a [D::DVec],
    pub moved: &'a [D::DVec],
}

impl<D: Dim> Places<'_, D> {
    /// The way from body `i` to body `j`.
    fn away(&self, i: usize, j: usize) -> D::DVec {
        (self.from[j] - self.from[i]) + (self.moved[j] - self.moved[i])
    }
}

/// The masses times the constant of gravity, and how fast light is.
#[derive(Clone, Debug)]
pub struct Forces {
    pub pulls: Vec<f64>,
    /// The square of the speed of light, if relativity counts.
    pub light_squared: Option<f64>,
}

impl Forces {
    /// Whether how fast bodies are matters for the forces.
    pub fn need_velocities(&self) -> bool {
        self.light_squared.is_some()
    }

    /// Work out the acceleration of every body.
    pub fn accelerate<D: Dim>(
        &self,
        places: Places<D>,
        velocities: &[D::DVec],
        out: &mut [D::DVec],
    ) {
        out.fill(D::DVec::default());
        for i in 1..self.pulls.len() {
            for j in 0..i {
                let (pull_i, pull_j) = (self.pulls[i], self.pulls[j]);
                if pull_i == 0.0 && pull_j == 0.0 {
                    continue;
                }
                let away = places.away(i, j);
                let squared = D::dot(away, away);
                let near = 1.0 / (squared * squared.sqrt());
                out[i] += away * (pull_j * near);
                out[j] -= away * (pull_i * near);
            }
        }
        if let Some(light_squared) = self.light_squared {
            self.correct::<D>(light_squared, places, velocities, out);
        }
    }

    /// Add what general relativity changes, to first order in `1 / c^2`: the equations of
    /// Einstein, Infeld and Hoffmann, as in Newhall, Standish and Williams 1983.
    fn correct<D: Dim>(
        &self,
        light_squared: f64,
        places: Places<D>,
        velocities: &[D::DVec],
        out: &mut [D::DVec],
    ) {
        let newton = out.to_vec();
        let depths = self.depths::<D>(places);
        for (i, total) in out.iter_mut().enumerate() {
            let v_i = velocities[i];
            let mut sum = D::DVec::default();
            for (j, &pull) in self.pulls.iter().enumerate() {
                if i == j || pull == 0.0 {
                    continue;
                }
                let v_j = velocities[j];
                let away = places.away(i, j);
                let squared = D::dot(away, away);
                let near = 1.0 / squared.sqrt();
                let along = D::dot(away, v_j) * near;
                let factor = D::dot(v_i, v_i) + 2.0 * D::dot(v_j, v_j)
                    - 4.0 * D::dot(v_i, v_j)
                    - 4.0 * depths[i]
                    - depths[j]
                    - 1.5 * along * along
                    + 0.5 * D::dot(away, newton[j]);
                let drag = D::dot(away, v_j * 3.0 - v_i * 4.0);
                let cubed = near / squared;
                sum += (away * factor + (v_i - v_j) * drag) * (pull * cubed)
                    + newton[j] * (3.5 * pull * near);
            }
            *total += sum * (1.0 / light_squared);
        }
    }

    /// How deep each body is in the gravity of the others: the sum of pull over distance.
    fn depths<D: Dim>(&self, places: Places<D>) -> Vec<f64> {
        let mut depths = vec![0.0; self.pulls.len()];
        for i in 1..self.pulls.len() {
            for j in 0..i {
                let away = places.away(i, j);
                let near = 1.0 / D::dot(away, away).sqrt();
                depths[i] += self.pulls[j] * near;
                depths[j] += self.pulls[i] * near;
            }
        }
        depths
    }

    /// The energy of all bodies, times the constant of gravity. With relativity it has the terms
    /// that belong to the forces (Landau and Lifshitz, The Classical Theory of Fields, § 106).
    pub fn energy<D: Dim>(&self, places: Places<D>, velocities: &[D::DVec]) -> f64 {
        let depths = self.depths::<D>(places);
        let mut energy = 0.0;
        for (i, &pull) in self.pulls.iter().enumerate() {
            let squared = D::dot(velocities[i], velocities[i]);
            energy += 0.5 * pull * (squared - depths[i]);
            let Some(light_squared) = self.light_squared else {
                continue;
            };
            let mut change =
                0.375 * squared * squared + 1.5 * squared * depths[i] + 0.5 * depths[i] * depths[i];
            for (j, &other) in self.pulls.iter().enumerate() {
                if i == j {
                    continue;
                }
                let away = places.away(i, j);
                let near = 1.0 / D::dot(away, away).sqrt();
                let along = D::dot(velocities[i], away) * D::dot(velocities[j], away) * near * near;
                change -=
                    0.25 * other * near * (7.0 * D::dot(velocities[i], velocities[j]) + along);
            }
            energy += pull * change / light_squared;
        }
        energy
    }
}
