//! What can be chosen for all kinds of gas.

/// How the values within a cell are taken from those of its neighbours.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Slopes {
    /// They are the same in a whole cell (Godunov).
    Flat,
    /// They go up or down evenly, with van Leer's limit where they turn.
    #[default]
    Linear,
    /// They are curved: five cells for each side of a face (WENO-Z).
    Curved,
}

/// How what goes through a face follows from the gas to both sides of it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Solver {
    /// From the fastest wave to each side (HLL, with the speeds of Davis).
    Simple,
    /// From all five waves (HLLD).
    #[default]
    Full,
}

/// How the electric field along the edges of cells follows from that on their faces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Corners {
    /// As the mean of the four faces around it (Balsara and Spicer 1999).
    Mean,
    /// The same with slopes, taken from where the gas comes from (Gardiner and Stone 2005).
    #[default]
    Upwind,
}

/// How a step is put together.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Steps {
    /// Half a step with flat cells, and a whole one from what is found there (van Leer).
    #[default]
    Middle,
    /// The mean of two (Heun).
    Two,
    /// Three, for third order (Shu and Osher).
    Three,
}

/// How gas is followed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Method {
    /// Within cells.
    pub slopes: Slopes,
    /// Through faces.
    pub solver: Solver,
    /// Along edges.
    pub corners: Corners,
    /// In time.
    pub steps: Steps,
}

/// One part of a step: `keep` times the start, `mix` times the part before and `go` times what flows
/// in a whole step. For the edges, `carry` times what was there before and `go` times the new.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Part {
    pub keep: f64,
    pub mix: f64,
    pub go: f64,
    pub carry: f64,
    pub slopes: Slopes,
}

impl Method {
    /// The simplest one: the reference that better ones are compared with.
    pub const SIMPLE: Self = Self {
        slopes: Slopes::Flat,
        solver: Solver::Simple,
        corners: Corners::Mean,
        steps: Steps::Two,
    };

    pub(crate) fn parts(&self) -> Vec<Part> {
        let slopes = self.slopes;
        let part = |[keep, mix, go, carry]: [f64; 4], slopes| Part {
            keep,
            mix,
            go,
            carry,
            slopes,
        };
        match self.steps {
            Steps::Middle => vec![
                part([1.0, 0.0, 0.5, 0.0], Slopes::Flat),
                part([1.0, 0.0, 1.0, 0.0], slopes),
            ],
            Steps::Two => vec![
                part([1.0, 0.0, 1.0, 0.0], slopes),
                part([0.5, 0.5, 0.5, 0.5], slopes),
            ],
            Steps::Three => vec![
                part([1.0, 0.0, 1.0, 0.0], slopes),
                part([0.75, 0.25, 0.25, 0.25], slopes),
                part([1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0], slopes),
            ],
        }
    }
}

/// What is at one end of an axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    /// The other end follows. It has to say the same.
    Wrap,
    /// Gas and field leave.
    Open,
    /// A wall without friction that conducts perfectly, so no field gets through.
    Wall,
    /// What was there at the start stays there: a nozzle, or gas that keeps coming.
    Held,
    /// The field is rooted in something heavy, such as the surface of the Sun, that moves as
    /// `drive` says and drags the ends of the lines along. Gas doesn't get through.
    Rooted,
}
