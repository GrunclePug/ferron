//! What can be chosen for all kinds of gas.

use crate::PlasmaError;
use crate::error::check;
use crate::plan::{Border, Plan};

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

/// One part of a step: the start, `mix` times how far the part before is from it, and `go` times what
/// flows in a whole step. For the edges, `carry` times what was there before and `go` times the new.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Part {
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
        let part = |[mix, go, carry]: [f64; 3], slopes| Part {
            mix,
            go,
            carry,
            slopes,
        };
        match self.steps {
            Steps::Middle => vec![
                part([0.0, 0.5, 0.0], Slopes::Flat),
                part([0.0, 1.0, 0.0], slopes),
            ],
            Steps::Two => vec![part([0.0, 1.0, 0.0], slopes), part([0.5, 0.5, 0.5], slopes)],
            Steps::Three => vec![
                part([0.0, 1.0, 0.0], slopes),
                part([0.25, 0.25, 0.25], slopes),
                part([2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0], slopes),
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

/// Cells around a black hole of mass 1: even steps of `ln r`, of a number that goes with `θ`, and
/// of `φ`, in the coordinates that fall in with light (Kerr and Schild). Lengths and times are in
/// units of `GM/c²` and `GM/c³`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hole {
    /// Along the radius, along `θ` and around the axis. One cell around the axis means that all is
    /// the same around it.
    pub cells: [u32; 3],
    /// How fast it turns, from -1 to 1.
    pub spin: f64,
    /// The inner edge, which has to be behind the horizon.
    pub inner: f64,
    /// The outer edge.
    pub outer: f64,
    /// How much closer cells are at the equator: `θ = π y + squeeze/2 sin 2πy`, where `y` goes from
    /// 0 to 1. From 0 to below 1.
    pub squeeze: f64,
    /// What is beyond the outer edge: [`Edge::Open`], or [`Edge::Held`] for gas that keeps coming.
    pub beyond: Edge,
}

impl Hole {
    /// Radius of the horizon.
    #[must_use]
    pub fn horizon(&self) -> f64 {
        1.0 + libm::sqrt(1.0 - self.spin * self.spin)
    }
}

/// Where the gas is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum World {
    /// Even cells in flat space.
    Flat {
        /// Along x, y and z. With one cell along an axis, all is the same along it. Speed and field
        /// can still point that way.
        cells: [u32; 3],
        /// The width of a cell.
        spacing: f64,
        /// What is at the lower and the upper end of each axis.
        edges: [[Edge; 2]; 3],
    },
    /// Around a black hole.
    Hole(Hole),
}

/// A piece of a disk that turns, seen by somebody who turns with it (Hill 1878). x points away from
/// the middle of the disk, y along its axis, and z against the way it turns, with one cell along z.
///
/// Only what differs from the disk's own motion counts as speed.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Shear {
    /// How fast it turns, in radians for each unit of time.
    pub spin: f64,
    /// How much slower further outside: `Ω ~ r^-shear`. Planets and thin disks have 1.5.
    pub shear: f64,
}

/// Everything about a run but the gas at its start.
///
/// The units of the field are such that its pressure is `B²/2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Where the gas is.
    pub world: World,
    /// How it is followed.
    pub method: Method,
    /// If it can be about as fast as light. Then the speed of light is 1, and speeds are given as
    /// `γv`. Around a hole it always is.
    pub fast: bool,
    /// Ratio of the specific heats: 5/3 for most gases, 4/3 for one that is as hot as light.
    pub heat_ratio: f64,
    /// The least density and pressure. Around a hole they fall with the radius to the powers -3/2
    /// and -5/2, and are for a radius of 1.
    pub least: [f64; 2],
    /// Below this share of the whole energy, heat comes from the entropy: there the rest of the
    /// energy is so large that the heat would be nothing but rounding.
    pub trust: f64,
    /// The largest `γv`.
    pub fastest: f64,
    /// The most field for each density, as `b²/ρ`. Where there is more, gas is added. Only around a
    /// hole.
    pub magnetic: f64,
    /// How many cells the fastest wave crosses in a step, added up over the axes. Up to 1, and
    /// what [`Settings::slow`] and the others choose leaves some room.
    pub courant: f64,
    /// How fast field slips through gas, as an area for each unit of time. Only for slow gas.
    pub resistance: f64,
    /// Gas in a piece of a disk.
    pub shear: Option<Shear>,
    /// How many times stronger than at the start the field can become. Fields are kept as whole
    /// numbers, and this says how large the unit is: 256 leaves as many digits as a `f32` has.
    pub room: f64,
}

impl Settings {
    /// Slow gas in a box whose ends follow each other.
    #[must_use]
    pub fn slow(cells: [u32; 3], spacing: f64) -> Self {
        Self {
            world: World::Flat {
                cells,
                spacing,
                edges: [[Edge::Wrap; 2]; 3],
            },
            method: Method::default(),
            fast: false,
            heat_ratio: 5.0 / 3.0,
            least: [1e-6, 1e-8],
            trust: 1e-3,
            fastest: 50.0,
            magnetic: 100.0,
            courant: if cells.contains(&1) { 0.8 } else { 0.6 },
            resistance: 0.0,
            shear: None,
            room: 256.0,
        }
    }

    /// The same for gas that can be about as fast as light.
    #[must_use]
    pub fn fast(cells: [u32; 3], spacing: f64) -> Self {
        Self {
            fast: true,
            courant: if cells.contains(&1) { 0.8 } else { 0.6 },
            ..Self::slow(cells, spacing)
        }
    }

    /// Gas around a hole.
    #[must_use]
    pub fn hole(hole: Hole) -> Self {
        Self {
            world: World::Hole(hole),
            fast: true,
            heat_ratio: 4.0 / 3.0,
            least: [1e-5, 1e-7 / 3.0],
            courant: 0.8,
            ..Self::slow(hole.cells, 1.0)
        }
    }

    /// With other edges.
    ///
    /// # Panics
    ///
    /// If this isn't flat space.
    #[must_use]
    pub fn between(mut self, edges: [[Edge; 2]; 3]) -> Self {
        let World::Flat { edges: own, .. } = &mut self.world else {
            panic!("a hole has its own edges");
        };
        *own = edges;
        self
    }

    /// How many cells there are along each axis.
    #[must_use]
    pub fn cells(&self) -> [u32; 3] {
        match self.world {
            World::Flat { cells, .. } => cells,
            World::Hole(hole) => hole.cells,
        }
    }

    pub(crate) fn plan(&self) -> Result<Plan, PlasmaError> {
        self.check()?;
        let borders = match self.world {
            World::Flat { edges, .. } => edges.map(|ends| ends.map(Border::Edge)),
            World::Hole(hole) => {
                // Nothing gets out at the inner edge, which is behind the horizon. At the outer one
                // gas could come in from nowhere.
                let beyond = match hole.beyond {
                    Edge::Open => Border::Outlet,
                    held => Border::Edge(held),
                };
                [
                    [Border::Edge(Edge::Open), beyond],
                    [Border::Axis; 2],
                    [Border::Edge(Edge::Wrap); 2],
                ]
            }
        };
        Ok(Plan {
            cells: self.cells().map(|cells| cells as usize),
            borders,
            settings: *self,
        })
    }

    fn check(&self) -> Result<(), PlasmaError> {
        let positive = |name, value: f64| {
            let ok = value.is_finite() && value > 0.0;
            check(name, value, ok, "a number above 0")
        };
        positive("the least density", self.least[0])?;
        positive("the least pressure", self.least[1])?;
        positive("the largest speed", self.fastest)?;
        positive("the most field for each density", self.magnetic)?;
        let cells = self.cells();
        for (axis, count) in cells.into_iter().enumerate() {
            let name = ["cells along x", "cells along y", "cells along z"][axis];
            let ok = count == 1 || (4..=65_535).contains(&count);
            check(name, count.into(), ok, "1, or from 4 to 65535")?;
        }
        check(
            "the number of cells",
            cells.iter().map(|count| f64::from(*count)).product(),
            cells
                .iter()
                .map(|count| u64::from(*count) + 6)
                .product::<u64>()
                < 1 << 28,
            "below 268 million with those around the grid",
        )?;
        let ratio = self.heat_ratio;
        check(
            "the ratio of heats",
            ratio,
            ratio > 1.0 && ratio <= 2.0,
            "above 1 and up to 2",
        )?;
        let ok = self.trust >= 0.0 && self.trust < 1.0;
        check("the share to trust", self.trust, ok, "from 0 to below 1")?;
        let ok = self.courant > 0.0 && self.courant <= 1.0;
        check(
            "the Courant number",
            self.courant,
            ok,
            "above 0 and up to 1",
        )?;
        let ok = self.room >= 1.0 && self.room <= 65_536.0;
        check("the room for the field", self.room, ok, "from 1 to 65536")?;
        let ok = self.resistance.is_finite() && self.resistance >= 0.0;
        check(
            "the resistance",
            self.resistance,
            ok,
            "a number, and not below 0",
        )?;
        if self.resistance > 0.0 && self.fast {
            return Err(PlasmaError::Apart("only slow gas can have a resistance"));
        }
        if cells == [1; 3] {
            return Err(PlasmaError::Apart("one cell alone does nothing"));
        }
        if self.shear.is_some() && (self.fast || cells[2] != 1 || cells[0] == 1) {
            return Err(PlasmaError::Apart(
                "a piece of a disk is for slow gas, with one cell along z and more along x",
            ));
        }
        match self.world {
            World::Flat { spacing, edges, .. } => {
                positive("the width of a cell", spacing)?;
                for (axis, [below, above]) in edges.into_iter().enumerate() {
                    if (below == Edge::Wrap) != (above == Edge::Wrap) {
                        return Err(PlasmaError::Wrap(axis));
                    }
                }
                let rooted = edges.iter().filter(|ends| ends.contains(&Edge::Rooted));
                if rooted.count() > 1 {
                    return Err(PlasmaError::Apart("only one axis can have rooted ends"));
                }
                Ok(())
            }
            World::Hole(hole) => {
                let Hole { cells, spin, .. } = hole;
                check("the spin", spin, libm::fabs(spin) < 1.0, "between -1 and 1")?;
                let inner = hole.inner;
                let deepest = 1.0 - libm::sqrt(1.0 - spin * spin);
                let ok = inner > deepest.max(0.1) && inner < hole.horizon();
                check(
                    "the inner radius",
                    inner,
                    ok,
                    "between both horizons, and above 0.1",
                )?;
                let ok = hole.outer.is_finite() && hole.outer > 2.0 * hole.horizon();
                check(
                    "the outer radius",
                    hole.outer,
                    ok,
                    "above two times the horizon",
                )?;
                let ok = (0.0..1.0).contains(&hole.squeeze);
                check("the squeeze", hole.squeeze, ok, "from 0 to below 1")?;
                if !self.fast || self.shear.is_some() {
                    return Err(PlasmaError::Apart("around a hole gas is fast"));
                }
                if !matches!(hole.beyond, Edge::Open | Edge::Held) {
                    return Err(PlasmaError::Apart(
                        "beyond the outer edge around a hole it can only be open or held",
                    ));
                }
                if cells[0] < 8 || cells[1] < 8 {
                    return Err(PlasmaError::Apart(
                        "a hole needs at least 8 cells along the radius and along θ",
                    ));
                }
                if cells[2] != 1 && !cells[2].is_multiple_of(8) {
                    return Err(PlasmaError::Apart(
                        "cells around the axis have to be 1 or a multiple of 8",
                    ));
                }
                Ok(())
            }
        }
    }
}
