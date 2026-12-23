//! Jelly and cloth in the studio.

use ferron_core::glam::Vec3;
use ferron_core::{D2, Dim, Rng};
use ferron_particles::{Bond, GridSettings, Pull, Springs, Start};
use ferron_view::points::PointShape;
use winit::keyboard::KeyCode;

use super::{Crowd, Hand, Model, Preset, pick, scene};
use crate::studio::simulation::Scene;
use crate::studio::widgets::{labeled_slider, section_label};

/// How close particles come before they push each other away, as a fraction of their distance in
/// the material. Below 1, so that a material at rest has no contacts.
const CONTACT: f32 = 0.95;

/// Particles closer than this many spacings are tied: all that touch.
const REACH: f32 = 1.1;

/// In a cloth this includes the ones after that, so that it doesn't fold without resistance.
const CLOTH_REACH: f32 = 1.8;

/// How far around the pointer the hand grabs.
const HAND: f32 = 0.12;

/// The acceleration towards the pointer for each unit of distance.
const GRIP: f32 = 1000.0;

/// How quickly things in the hand take on its speed, per second.
const HOLD: f32 = 200.0;

/// Where the hammock or the cloth hangs, and how thick the hammock is.
const HEIGHT: f32 = 0.55;
const THICK: f32 = 0.03;

const HINTS: [&str; 2] = [
    "Drag Pan · Right-Drag Grab · Scroll Zoom · Space Pause · N New Shapes · C Start Over · H Hide UI",
    "Drag Orbit · Right-Drag Grab · Scroll Zoom · Space Pause · N New Shapes · C Start Over · H Hide UI",
];

/// What jelly and cloth have in common.
#[derive(Debug, Clone, PartialEq)]
struct Soft<D: Dim> {
    grid: GridSettings<D>,
    /// How many things there are.
    bodies: u32,
    /// The square of about how fast sound is in the material. Unlike the stiffness of a spring,
    /// it doesn't depend on how many particles there are.
    firmness: f32,
    /// How much springs resist changes, as a fraction of what stops them from swinging at all.
    damping: f32,
    /// How far springs stretch before they break, as a fraction of their length.
    stretch: f32,
    gravity: f32,
}

impl<D: Dim> Soft<D> {
    /// The distance between particles in the material.
    fn spacing(&self) -> f32 {
        self.grid.radius / CONTACT
    }

    /// Choose the spacing so that `area` of cloth and `volume` of anything else, which is an area
    /// in 2D, take about `count` particles.
    fn fit(&mut self, count: u32, area: f32, volume: f32) {
        let tight = pick::<D, _>([2.0 / 3.0_f32.sqrt(), std::f32::consts::SQRT_2]);
        let needed = |spacing: f32| {
            let square = spacing * spacing;
            let cell = if D::AXES == 2 {
                square
            } else {
                square * spacing
            };
            area * 2.0 / 3.0_f32.sqrt() / square + volume * tight / cell
        };
        let (mut low, mut high) = (1e-4, 0.3);
        for _ in 0..40 {
            let middle = (low + high) / 2.0;
            if needed(middle) > count as f32 {
                low = middle;
            } else {
                high = middle;
            }
        }
        self.grid.radius = high * CONTACT;
    }

    fn rules(&self, hand: Option<Hand>) -> Springs<D> {
        let stiffness = self.firmness / (self.spacing() * self.spacing());
        let grip = |hand: Hand| Pull {
            at: D::vec(|axis| hand.at[axis]),
            along: D::vec(|axis| hand.along[axis]),
            velocity: D::vec(|axis| hand.velocity[axis]),
            reach: HAND,
            strength: GRIP,
            drag: HOLD,
        };
        let mut rules = Springs {
            grid: self.grid,
            stiffness,
            // Stiffer than the material, so that a corner can't push its way in.
            contact: 3.0 * stiffness,
            // A pair of particles stops without swinging at sqrt(2 k).
            damping: self.damping * libm::sqrtf(2.0 * stiffness),
            stretch: self.stretch,
            gravity: D::vec(|axis| if axis == 1 { -self.gravity } else { 0.0 }),
            half_life: 2.0,
            // The time step has to be short enough for when it does.
            pull: Some(grip(Hand {
                at: Vec3::ZERO,
                along: Vec3::ZERO,
                velocity: Vec3::ZERO,
            })),
            time_step: 1.0,
        };
        // Nothing in the scenes has more bonds than one particle that is tied to this many.
        let most = pick::<D, _>([6, 12]);
        let crowd = Start::<D> {
            positions: vec![self.grid.lower; most as usize + 1],
            bonds: (1..=most)
                .map(|other| Bond {
                    ends: [0, other],
                    length: 1.0,
                    stiffness: 1.0,
                })
                .collect(),
            ..Start::default()
        };
        rules.time_step = 0.8 * rules.longest_time_step(&crowd);
        rules.pull = hand.map(grip);
        rules
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        section_label(ui, "MATERIAL");
        labeled_slider(ui, "Firmness", &mut self.firmness, 0.5..=50.0, true);
        labeled_slider(ui, "Damping", &mut self.damping, 0.0..=0.5, false);
        labeled_slider(ui, "Tears at", &mut self.stretch, 0.02..=3.0, true);
        labeled_slider(ui, "Gravity", &mut self.gravity, 0.0..=10.0, false);
    }

    /// Bodies filled with particles, each tied together. Their species count from `first`.
    fn filled(&self, bodies: &[Body<D>], first: u32) -> Start<D> {
        let spacing = self.spacing();
        Start::packed(&self.grid, spacing, |p| {
            (first..)
                .zip(bodies)
                .find_map(|(species, body)| body.contains(&p).then_some(species))
        })
        .tied(&self.grid, REACH * spacing, 1.0)
    }
}

#[derive(Debug, Clone, Copy)]
enum Shape {
    Ball,
    Block,
    /// A hole in the middle, around z.
    Ring,
}

impl Shape {
    /// How far from the centre it reaches, in sizes.
    fn reach<D: Dim>(self) -> f32 {
        pick::<D, _>(match self {
            Self::Ball => [1.0, 1.0],
            Self::Block => [1.26, 1.4],
            Self::Ring => [1.2, 1.43],
        })
    }
}

/// Something to drop. All shapes of a size have the same area in 2D, or volume in 3D.
#[derive(Debug, Clone, Copy)]
struct Body<D: Dim> {
    shape: Shape,
    centre: D::Vec,
    /// The radius of the ball.
    size: f32,
}

impl<D: Dim> Body<D> {
    /// The size of `bodies` bodies that take up `volume` together.
    fn size(volume: f32, bodies: u32) -> f32 {
        let each = volume / bodies as f32 / std::f32::consts::PI;
        if D::AXES == 2 {
            libm::sqrtf(each)
        } else {
            libm::cbrtf(each * 0.75)
        }
    }

    /// `count` bodies at random places between two corners, where they don't overlap if there is
    /// enough room.
    fn scattered(
        shapes: &[Shape],
        size: f32,
        count: u32,
        [lower, upper]: [D::Vec; 2],
        rng: &mut Rng,
    ) -> Vec<Self> {
        let mut bodies: Vec<Self> = Vec::new();
        // Bodies that are in the way of the next one take their places again.
        for attempt in 1..=1000 {
            bodies.clear();
            for _ in 0..count {
                let shape = shapes[rng.below(shapes.len() as u32) as usize];
                let edge = size * shape.reach::<D>();
                for _ in 0..50 {
                    let centre = D::vec(|axis| {
                        let (from, to) = (lower[axis] + edge, upper[axis] - edge);
                        if from < to {
                            from + (to - from) * rng.next_f32()
                        } else {
                            (from + to) / 2.0
                        }
                    });
                    let free = bodies.iter().all(|other| {
                        let apart = length::<D>(&(centre - other.centre));
                        apart > edge + size * other.shape.reach::<D>()
                    });
                    if free || attempt == 1000 {
                        bodies.push(Self {
                            shape,
                            centre,
                            size,
                        });
                        break;
                    }
                }
            }
            if bodies.len() == count as usize {
                break;
            }
        }
        bodies
    }

    fn contains(&self, p: &D::Vec) -> bool {
        let way = (*p - self.centre) * (1.0 / self.size);
        let flat = D::AXES == 2;
        match self.shape {
            Shape::Ball => length::<D>(&way) < 1.0,
            Shape::Block => {
                // Half of sqrt(pi), and half of cbrt(4 pi / 3).
                let half = if flat { 0.8862 } else { 0.806 };
                (0..D::AXES).all(|axis| way[axis].abs() < half)
            }
            Shape::Ring if flat => (0.6633..1.2).contains(&length::<D>(&way)),
            Shape::Ring => {
                // A tube of 2 pi^2 * 0.95 * 0.4726^2 = 4 pi / 3.
                let out = libm::hypotf(way[0], way[1]) - 0.95;
                libm::hypotf(out, way[2]) < 0.4726
            }
        }
    }
}

fn length<D: Dim>(v: &D::Vec) -> f32 {
    libm::sqrtf((0..D::AXES).map(|axis| v[axis] * v[axis]).sum())
}

/// Soft things that fall on top of each other.
#[derive(Debug, Clone, PartialEq)]
pub struct Jelly<D: Dim>(Soft<D>);

impl<D: Dim> Jelly<D> {
    /// How much of the box is jelly: an area in 2D.
    const VOLUME: [f32; 2] = [0.36, 0.08];
}

impl<D: Dim> Model for Jelly<D> {
    type Dim = D;
    type Rules = Springs<D>;

    const SCENES: [&'static [Scene]; 2] = [
        &[scene(
            "jelly-2d",
            "Jelly 2D",
            "Jelly",
            "2D",
            &[KeyCode::KeyJ],
        )],
        &[scene(
            "jelly-3d",
            "Jelly 3D",
            "Jelly",
            "3D",
            &[KeyCode::KeyG],
        )],
    ];
    const HINTS: [&'static str; 2] = HINTS;
    const PRESETS: [Preset; 2] = [
        Preset {
            count: 6000,
            species: 6,
            radius: 0.008,
            seed: 1,
            size: 0.5,
            by_direction: false,
        },
        Preset {
            count: 12_000,
            species: 6,
            radius: 0.02,
            seed: 1,
            size: 0.5,
            by_direction: false,
        },
    ];
    const RENEW: &'static str = "New shapes";
    const RENEWS_START: bool = true;
    const MAX_SPECIES: u32 = 16;
    const SPECIES: &'static str = "Shapes";
    const SHAPE: PointShape = PointShape::Round;
    const RANGED: bool = false;
    const WRAPS: bool = false;
    const GRABS: bool = true;
    const MAX_STEPS: u32 = 64;

    fn new(grid: GridSettings<D>, species: u32, _seed: u32) -> Self {
        Self(Soft {
            grid,
            bodies: species,
            firmness: 8.0,
            damping: 0.1,
            stretch: 3.0,
            gravity: 2.0,
        })
    }

    fn rules(&self, hand: Option<Hand>) -> Springs<D> {
        self.0.rules(hand)
    }

    fn grid(&self) -> &GridSettings<D> {
        &self.0.grid
    }

    fn grid_mut(&mut self) -> &mut GridSettings<D> {
        &mut self.0.grid
    }

    fn set_count(&mut self, count: u32, _crowd: Crowd) {
        self.0.fit(count, 0.0, pick::<D, _>(Self::VOLUME));
    }

    fn set_species(&mut self, species: u32, _seed: u32) {
        self.0.bodies = species;
    }

    fn renew(&mut self, _seed: u32) {}

    fn start(&self, _count: u32, _species: u32, seed: u32) -> Start<D> {
        let grid = &self.0.grid;
        let bodies = Body::scattered(
            &[Shape::Ball, Shape::Block, Shape::Ring],
            Body::<D>::size(pick::<D, _>(Self::VOLUME), self.0.bodies),
            self.0.bodies,
            [grid.lower, grid.lower + grid.size],
            &mut Rng::new(u64::from(seed), 1),
        );
        self.0.filled(&bodies, 0)
    }

    fn step_time(&self) -> f32 {
        self.0.rules(None).time_step
    }

    fn apart(&self) -> f32 {
        self.0.spacing()
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        self.0.controls(ui);
    }
}

/// Balls that fall into a hammock in 2D, and onto a cloth that is held at its corners in 3D.
#[derive(Debug, Clone, PartialEq)]
pub struct Cloth<D: Dim>(Soft<D>);

impl<D: Dim> Cloth<D> {
    /// How much all balls take up: an area in 2D.
    const BALLS: [f32; 2] = [0.06, 0.006];

    /// How far the hammock or the cloth stays away from the sides of the box.
    const EDGE: f32 = 0.1;

    /// How far apart its ends are, as a fraction of its length.
    const SLACK: f32 = 0.92;

    fn fit(&mut self, count: u32) {
        let balls = if self.0.bodies > 1 {
            pick::<D, _>(Self::BALLS)
        } else {
            0.0
        };
        let [width, depth] = [self.0.grid.size[0], 1.0].map(|side| side - 2.0 * Self::EDGE);
        let (area, volume) = pick::<D, _>([(0.0, width * THICK), (width * depth, 0.0)]);
        self.0.fit(count, area, volume + balls);
    }

    /// The hammock or the cloth, fixed at both ends or all corners.
    fn hanging(&self) -> Start<D> {
        let grid = &self.0.grid;
        let spacing = self.0.spacing();
        let width = grid.size[0] - 2.0 * Self::EDGE;
        let mut start = if D::AXES == 2 {
            Start::packed(grid, spacing, |p| {
                let inside = (p[0] - grid.size[0] / 2.0).abs() < width / 2.0
                    && (p[1] - HEIGHT).abs() < THICK / 2.0;
                inside.then_some(0)
            })
        } else {
            let sheet = GridSettings::<D2> {
                lower: [Self::EDGE; 2].into(),
                size: [width; 2].into(),
                wrap: [false; 2],
                radius: grid.radius,
            };
            let flat = Start::packed(&sheet, spacing, |_| Some(0));
            Start {
                positions: flat
                    .positions
                    .iter()
                    .map(|p| D::vec(|axis| [p.x, HEIGHT, p.y][axis]))
                    .collect(),
                velocities: vec![D::vec(|_| 0.0); flat.positions.len()],
                species: flat.species,
                ..Start::default()
            }
        };
        start.masses = start
            .positions
            .iter()
            .map(|p| {
                let held = (0..D::AXES).filter(|axis| *axis != 1).all(|axis| {
                    let middle = grid.size[axis] / 2.0;
                    (p[axis] - middle).abs() > middle - Self::EDGE - 0.04
                });
                if held { f32::INFINITY } else { 1.0 }
            })
            .collect();
        let reach = pick::<D, _>([REACH, CLOTH_REACH]);
        let mut start = start.tied(grid, reach * spacing, 1.0);
        // Pushed together a bit, so that it hangs loosely.
        for p in &mut start.positions {
            for axis in (0..D::AXES).filter(|axis| *axis != 1) {
                let middle = grid.size[axis] / 2.0;
                p[axis] = middle + (p[axis] - middle) * Self::SLACK;
            }
        }
        start
    }
}

impl<D: Dim> Model for Cloth<D> {
    type Dim = D;
    type Rules = Springs<D>;

    const SCENES: [&'static [Scene]; 2] = [
        &[scene(
            "cloth-2d",
            "Cloth 2D",
            "Hammock",
            "2D",
            &[KeyCode::KeyT],
        )],
        &[scene(
            "cloth-3d",
            "Cloth 3D",
            "Cloth",
            "3D",
            &[KeyCode::KeyY],
        )],
    ];
    const HINTS: [&'static str; 2] = HINTS;
    const PRESETS: [Preset; 2] = [
        Preset {
            count: 3000,
            species: 4,
            radius: 0.006,
            seed: 1,
            size: 0.5,
            by_direction: false,
        },
        Preset {
            count: 14_000,
            species: 4,
            radius: 0.011,
            seed: 1,
            size: 0.5,
            by_direction: false,
        },
    ];
    const RENEW: &'static str = "New shapes";
    const RENEWS_START: bool = true;
    const MAX_SPECIES: u32 = 16;
    const SPECIES: &'static str = "Shapes";
    const SHAPE: PointShape = PointShape::Round;
    const RANGED: bool = false;
    const WRAPS: bool = false;
    const GRABS: bool = true;
    const MAX_STEPS: u32 = 64;

    fn new(grid: GridSettings<D>, species: u32, _seed: u32) -> Self {
        Self(Soft {
            grid,
            bodies: species,
            firmness: 12.0,
            damping: 0.1,
            stretch: 1.0,
            gravity: 1.0,
        })
    }

    fn rules(&self, hand: Option<Hand>) -> Springs<D> {
        self.0.rules(hand)
    }

    fn grid(&self) -> &GridSettings<D> {
        &self.0.grid
    }

    fn grid_mut(&mut self) -> &mut GridSettings<D> {
        &mut self.0.grid
    }

    fn set_count(&mut self, count: u32, _crowd: Crowd) {
        self.fit(count);
    }

    fn set_species(&mut self, species: u32, _seed: u32) {
        self.0.bodies = species;
    }

    fn renew(&mut self, _seed: u32) {}

    fn start(&self, _count: u32, _species: u32, seed: u32) -> Start<D> {
        let grid = &self.0.grid;
        let hanging = self.hanging();
        let balls = self.0.bodies - 1;
        if balls == 0 {
            return hanging;
        }
        let mut lower = D::vec(|_| Self::EDGE);
        lower[1] = HEIGHT + THICK;
        let mut upper = grid.lower + grid.size - D::vec(|_| Self::EDGE);
        upper[1] = grid.lower[1] + grid.size[1];
        let bodies = Body::scattered(
            &[Shape::Ball],
            Body::<D>::size(pick::<D, _>(Self::BALLS), balls),
            balls,
            [lower, upper],
            &mut Rng::new(u64::from(seed), 1),
        );
        hanging.with(self.0.filled(&bodies, 1))
    }

    fn step_time(&self) -> f32 {
        self.0.rules(None).time_step
    }

    fn apart(&self) -> f32 {
        self.0.spacing()
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        self.0.controls(ui);
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::D3;

    use super::*;
    use crate::studio::particles::{Choices, ParticleSetup};

    /// The number of particles is about what the user asked for, and the time step fits them.
    fn check<M: Model<Rules = Springs<<M as Model>::Dim>>>() {
        for (count, accuracy) in [(1000, 0.4), (12_000, 0.2)] {
            for species in [1, 2, 16] {
                let choices = Choices::<M>::new(ParticleSetup {
                    count: Some(count),
                    species: Some(species),
                    ..ParticleSetup::default()
                });
                let start = choices.model.start(count, species, 3);
                let got = start.positions.len() as f32 / count as f32;
                assert!((got - 1.0).abs() < accuracy, "{count} {species}: {got}");
                assert_eq!(start.species.iter().max(), Some(&(species - 1)));
                let rules = choices.model.rules(None);
                let longest = rules.longest_time_step(&start);
                assert!(rules.time_step < longest, "{count} {species}");
            }
        }
    }

    #[test]
    fn soft_things_are_as_asked_for() {
        check::<Jelly<D2>>();
        check::<Jelly<D3>>();
        check::<Cloth<D2>>();
        check::<Cloth<D3>>();
    }
}
