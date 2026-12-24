//! Turning the time between frames into steps of a simulation.

/// Counts the steps that are due.
#[derive(Debug, Clone)]
pub struct Clock {
    pub paused: bool,
    /// Simulated seconds that have passed but were not enough for a step yet.
    pub owed: f32,
    /// Most steps in one frame. If that isn't enough, the simulation runs slower than it should
    /// instead of making the next frame even later.
    limit: u32,
    /// The same for now. It drops when frames take long, so that the studio still answers on a
    /// slow computer.
    pub most: u32,
}

impl Clock {
    pub fn new(limit: u32) -> Self {
        Self {
            paused: false,
            owed: 0.0,
            limit,
            most: limit,
        }
    }

    /// Start over with another limit, but stay paused if it is.
    pub fn restart(&mut self, limit: u32) {
        *self = Self {
            paused: self.paused,
            ..Self::new(limit)
        };
    }

    /// Let `dt` seconds pass. Returns how many steps of `step` simulated seconds are due when
    /// `speed` of those go by in each second.
    pub fn pass(&mut self, dt: f32, speed: f32, step: f32) -> u32 {
        if self.paused {
            return 0;
        }
        if dt > 1.0 / 25.0 {
            self.most = (self.most / 2).max(1);
        } else if dt < 1.0 / 50.0 {
            self.most = (self.most + self.most / 8 + 1).min(self.limit);
        }
        self.owed += dt * speed;
        let due = (self.owed / step) as u32;
        self.owed -= due as f32 * step;
        due.min(self.most)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slow_frames_take_fewer_steps() {
        let mut clock = Clock::new(8);
        let mut due = |dt| clock.pass(dt, 1.0, 1.0 / 240.0);
        assert_eq!([due(0.1), due(0.1), due(0.1), due(0.1)], [4, 2, 1, 1]);
        for _ in 0..8 {
            due(0.01);
        }
        assert_eq!(clock.most, 8);
    }

    #[test]
    fn time_is_not_lost_between_frames() {
        let mut clock = Clock::new(8);
        let steps: u32 = (0..600).map(|_| clock.pass(1.0 / 60.0, 0.5, 0.02)).sum();
        assert!((249..=250).contains(&steps), "{steps}");
        clock.paused = true;
        assert_eq!(clock.pass(1.0, 1.0, 0.02), 0);
    }
}
