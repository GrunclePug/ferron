//! What a source does over time.

use std::f64::consts::TAU;

/// How strong a signal is while it lasts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Envelope {
    /// It rises to its full strength and stays there.
    Steady {
        /// How long that takes. Sudden starts have all frequencies in them, also those that the
        /// grid can't follow.
        rise: f32,
    },
    /// It comes and goes as `exp(-(t / length)^2)`. The peak is at the start time.
    Burst {
        /// How long it is.
        length: f32,
        /// How long until it comes again, if it does.
        again: Option<f32>,
    },
}

/// A sine wave that begins, and perhaps ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Signal {
    /// In turns for each unit of time. With 0 it is the envelope alone.
    pub frequency: f32,
    /// Where in a turn it is at the start, from 0 to 1. A quarter makes it a cosine.
    pub phase: f32,
    /// When it starts, or when a burst is strongest.
    pub start: f32,
    /// How strong it is over time.
    pub envelope: Envelope,
}

impl Signal {
    /// A tone that takes two turns to rise.
    pub fn tone(frequency: f32) -> Self {
        Self {
            frequency,
            phase: 0.0,
            start: 0.0,
            envelope: Envelope::Steady {
                rise: 2.0 / frequency,
            },
        }
    }

    /// A burst of about three waves, or `length` times as many. It starts from almost nothing.
    pub fn burst(frequency: f32, length: f32) -> Self {
        let length = length / frequency;
        Self {
            frequency,
            phase: 0.25,
            start: 3.0 * length,
            envelope: Envelope::Burst {
                length,
                again: None,
            },
        }
    }

    /// The turns so far without the whole ones, and the time since it began.
    pub(crate) fn beat(&self, time: f64) -> [f64; 2] {
        let mut since = time - f64::from(self.start);
        if let Envelope::Burst {
            again: Some(again), ..
        } = self.envelope
        {
            // The nearest peak counts, but none comes before the first.
            let again = f64::from(again);
            since -= (since / again).round().max(0.0) * again;
        }
        let turns = f64::from(self.frequency) * since + f64::from(self.phase);
        [turns - turns.floor(), since]
    }

    /// Its value at some time, from -1 to 1.
    pub fn at(&self, time: f64) -> f64 {
        let [turns, since] = self.beat(time);
        let envelope = match self.envelope {
            Envelope::Steady { rise } => {
                let part = (since / f64::from(rise)).clamp(0.0, 1.0);
                part * part * (3.0 - 2.0 * part)
            }
            Envelope::Burst { length, .. } => {
                let far = since / f64::from(length);
                libm::exp(-far * far)
            }
        };
        envelope * libm::sin(TAU * turns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signals_begin_and_repeat() {
        let tone = Signal::tone(2.0);
        assert_eq!(tone.at(0.0), 0.0);
        assert!((tone.at(100.125) - 1.0).abs() < 1e-9);
        let mut burst = Signal::burst(2.0, 1.0);
        assert!((burst.at(1.5) - 1.0).abs() < 1e-9);
        assert!(burst.at(0.0).abs() < 2e-4);
        burst.envelope = Envelope::Burst {
            length: 0.5,
            again: Some(5.0),
        };
        for time in [1.5, 6.5, 11.5] {
            assert!((burst.at(time) - 1.0).abs() < 1e-9);
        }
        assert!(burst.at(-3.5).abs() < 1e-9);
    }
}
