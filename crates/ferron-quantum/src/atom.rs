//! One atom with two levels, one mode of light between two mirrors, and the world around them (Jaynes
//! and Cummings, 1963).
//!
//! There are two ways to follow them. [`Mixture`] has the chances for everything at once: it is
//! the master equation of Lindblad. [`Run`] is one single run of the experiment, with a click for every
//! photon that gets out. The mean of many runs is the mixture.
//!
//! Every step is made of parts that are each solved exactly: the atom and the light with each other, lasers
//! that shine on them, and what gets lost. All of these are things that nature could do, so chances
//! can't get negative and always add up to one. The order in which the parts follow each other is what
//! has an error, and it falls with the square of the step (Strang, 1968).
//!
//! Frequencies are angles in a time, and the unit of time is free. All phases are seen from
//! something that turns with the light, whose own frequency doesn't show up anywhere. That needs a
//! coupling much weaker than this frequency, as in every experiment with single atoms and light.

use ferron_core::Rng;

use crate::light::Photons;
use crate::{Complex, Light, LightState, WaveError, fraction};

/// The atom, the light, and what is around them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtomSettings {
    /// Room for less than so many photons. With 1 there is only the atom.
    pub levels: usize,
    /// How strongly the atom and one photon feel each other. An excited atom without any light
    /// gives its energy away and takes it back with the frequency `2 * coupling`.
    pub coupling: f64,
    /// By how much the frequency of the atom is above that of the light.
    pub detuning: f64,
    /// A laser on the atom from the side: how fast it would turn the atom over and back.
    pub drive: f64,
    /// A laser through one of the mirrors: how fast it makes the amplitude of the light grow.
    pub feed: Complex,
    /// How often a photon leaves through a mirror, for each photon and in a time of 1.
    pub leak: f64,
    /// How often an excited atom sends a photon to the side in a time of 1.
    pub decay: f64,
    /// How many photons of heat the world around has in this mode.
    pub heat: f64,
    /// How long a step is.
    pub time_step: f64,
}

impl AtomSettings {
    /// An atom and light with nothing around them.
    pub fn new(levels: usize, coupling: f64, time_step: f64) -> Self {
        Self {
            levels,
            coupling,
            detuning: 0.0,
            drive: 0.0,
            feed: Complex::ZERO,
            leak: 0.0,
            decay: 0.0,
            heat: 0.0,
            time_step,
        }
    }

    fn check(&self) -> Result<(), WaveError> {
        let at_least_0 = "at least 0";
        for (name, value, ok, range) in [
            (
                "the room for photons",
                self.levels as f64,
                (1..=512).contains(&self.levels),
                "from 1 to 512",
            ),
            (
                "the coupling",
                self.coupling,
                self.coupling.is_finite(),
                "finite",
            ),
            (
                "the detuning",
                self.detuning,
                self.detuning.is_finite(),
                "finite",
            ),
            ("the drive", self.drive, self.drive.is_finite(), "finite"),
            (
                "the feed",
                self.feed.size(),
                self.feed.size().is_finite(),
                "finite",
            ),
            ("the leak", self.leak, self.leak >= 0.0, at_least_0),
            ("the decay", self.decay, self.decay >= 0.0, at_least_0),
            ("the heat", self.heat, self.heat >= 0.0, at_least_0),
            (
                "the time step",
                self.time_step,
                self.time_step > 0.0 && self.time_step.is_finite(),
                "above 0",
            ),
        ] {
            if !ok {
                return Err(WaveError::Setting { name, value, range });
            }
        }
        Ok(())
    }
}

/// A change of two amplitudes into each other.
type Turn = [[Complex; 2]; 2];

/// What `exp(-i time (a, b; b, c))` does, for real numbers.
fn turn([a, b, c]: [f64; 3], time: f64) -> Turn {
    let mean = 0.5 * (a + c);
    let off = 0.5 * (a - c);
    let fast = libm::hypot(off, b);
    let (sin, cos) = libm::sincos(fast * time);
    let by = if fast > 0.0 { sin / fast } else { time };
    let whole = Complex::turned(1.0, -mean * time);
    [
        [
            whole * Complex::new(cos, -off * by),
            whole * Complex::new(0.0, -b * by),
        ],
        [
            whole * Complex::new(0.0, -b * by),
            whole * Complex::new(cos, off * by),
        ],
    ]
}

/// All parts of a step. States are numbered by `2 * photons`, plus 1 for an excited atom.
#[derive(Clone, Debug)]
struct Step {
    settings: AtomSettings,
    /// The atom and the light for half a step: for each number of photons from 1 on, the excited atom
    /// with one photon less and this one with all of them.
    together: Vec<Turn>,
    /// The state that has nothing to couple with, because there is no room for another photon.
    alone: Complex,
    /// The laser on the atom, for half a step.
    drive: Option<Turn>,
    /// The laser on the light, for half a step.
    feed: Complex,
    lost: Option<Photons>,
    gained: Option<Photons>,
    /// The chance that an excited atom doesn't stay so.
    decays: f64,
}

impl Step {
    fn new(settings: AtomSettings) -> Result<Self, WaveError> {
        settings.check()?;
        let time = settings.time_step;
        let levels = settings.levels;
        let together = |photons: usize| {
            let coupling = settings.coupling * libm::sqrt(photons as f64);
            turn([settings.detuning, coupling, 0.0], 0.5 * time)
        };
        // Loss to a warm world is the same as loss to a cold one that is then amplified
        // (Caruso, Giovannetti and Holevo, 2006).
        let left = libm::exp(-settings.leak * time);
        let gain = 1.0 + (1.0 - left) * settings.heat;
        let some = settings.leak > 0.0 && levels > 1;
        Ok(Self {
            together: (1..levels).map(together).collect(),
            alone: Complex::turned(1.0, -0.5 * settings.detuning * time),
            drive: (settings.drive != 0.0)
                .then(|| turn([0.0, 0.5 * settings.drive, 0.0], 0.5 * time)),
            feed: settings.feed * (0.5 * time),
            lost: some.then(|| Photons::lose(levels, 1.0 - left / gain)),
            gained: (some && gain > 1.0).then(|| Photons::amplify(levels, gain)),
            decays: -libm::expm1(-settings.decay * time),
            settings,
        })
    }

    /// Half a step of everything that has no chance in it, for one state. `first` is whether it is
    /// the first half.
    fn half(&self, state: &mut [Complex], scratch: &mut Vec<Complex>, first: bool) {
        if first {
            self.lasers(state, scratch);
        }
        // There are always an excited atom and a photon less next to each other.
        for (turn, pair) in self.together.iter().zip(state[1..].as_chunks_mut::<2>().0) {
            let [a, b] = [pair[0], pair[1]];
            pair[0] = turn[0][0] * a + turn[0][1] * b;
            pair[1] = turn[1][0] * a + turn[1][1] * b;
        }
        if let Some(last) = state.last_mut() {
            *last = *last * self.alone;
        }
        if !first {
            self.lasers(state, scratch);
        }
    }

    fn lasers(&self, state: &mut [Complex], scratch: &mut Vec<Complex>) {
        if let Some(turn) = &self.drive {
            for pair in state.as_chunks_mut::<2>().0 {
                let [a, b] = [pair[0], pair[1]];
                pair[0] = turn[0][0] * a + turn[0][1] * b;
                pair[1] = turn[1][0] * a + turn[1][1] * b;
            }
        }
        if self.feed != Complex::ZERO {
            push(state, self.feed, scratch);
        }
    }
}

/// Shift the amplitude of the light by adding `by` to it, for one state.
fn push(state: &mut [Complex], by: Complex, term: &mut Vec<Complex>) {
    // The sum of the exponential function, in pieces that are small enough for it.
    let levels = state.len() / 2;
    let size = 2.0 * by.size() * libm::sqrt(levels as f64);
    let pieces = libm::ceil(size).max(1.0);
    let by = by * (1.0 / pieces);
    for _ in 0..pieces as usize {
        term.clear();
        term.extend_from_slice(state);
        for k in 1..60 {
            // `by * a† - conj(by) * a`, one row after the other.
            let mut below = [Complex::ZERO; 2];
            let mut most: f64 = 0.0;
            for n in 0..levels {
                let here = [term[2 * n], term[2 * n + 1]];
                for s in 0..2 {
                    let mut value = below[s] * by * libm::sqrt(n as f64);
                    if n + 1 < levels {
                        value -= term[2 * n + 2 + s] * by.conj() * libm::sqrt((n + 1) as f64);
                    }
                    let value = value * (1.0 / f64::from(k));
                    term[2 * n + s] = value;
                    state[2 * n + s] += value;
                    most = most.max(value.power());
                }
                below = here;
            }
            if most < 1e-36 {
                break;
            }
        }
    }
}

/// What can be asked about the atom and the light.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AtomFacts {
    /// All chances together.
    pub total: f64,
    /// The chance that the atom is excited.
    pub excited: f64,
    /// The mean number of photons.
    pub photons: f64,
    /// The state of the atom as an arrow. It is 1 long if the atom has a state of its own, and shorter
    /// the more the atom is entangled with something. Excited is up.
    pub arrow: [f64; 3],
    /// The amplitude of the light.
    pub amplitude: Complex,
}

/// The chances for everything that the atom and the light can do.
#[derive(Clone, Debug)]
pub struct Mixture {
    step: Step,
    /// The density matrix, row by row.
    values: Vec<Complex>,
    steps: u64,
}

impl Mixture {
    /// Light and an atom with these amplitudes for its lower and its upper level.
    ///
    /// # Errors
    ///
    /// If a setting makes no sense.
    pub fn new(
        settings: AtomSettings,
        light: LightState,
        atom: [Complex; 2],
    ) -> Result<Self, WaveError> {
        let step = Step::new(settings)?;
        let wide = 2 * settings.levels;
        let light = Light::new(settings.levels, light);
        let mut values = vec![Complex::ZERO; wide * wide];
        for (row, values) in values.chunks_exact_mut(wide).enumerate() {
            for (column, value) in values.iter_mut().enumerate() {
                *value = light.at(row / 2, column / 2) * (atom[row % 2] * atom[column % 2].conj());
            }
        }
        Ok(Self {
            step,
            values,
            steps: 0,
        })
    }

    /// The settings.
    pub fn settings(&self) -> &AtomSettings {
        &self.step.settings
    }

    /// Other settings from now on, with the same room for photons.
    ///
    /// # Errors
    ///
    /// If a setting makes no sense.
    ///
    /// # Panics
    ///
    /// If there is other room for photons.
    pub fn set(&mut self, settings: AtomSettings) -> Result<(), WaveError> {
        assert_eq!(settings.levels, self.step.settings.levels, "the same room");
        self.step = Step::new(settings)?;
        Ok(())
    }

    /// How many steps there were.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Change both sides of the density matrix, one after the other.
    fn both(&mut self, change: impl Fn(&mut [Complex], &mut Vec<Complex>)) {
        let wide = 2 * self.step.settings.levels;
        let mut scratch = vec![];
        for _ in 0..2 {
            // A row with the other sign of the imaginary part is a column.
            for row in self.values.chunks_exact_mut(wide) {
                row.iter_mut().for_each(|value| *value = value.conj());
                change(row, &mut scratch);
            }
            for row in 0..wide {
                for column in 0..row {
                    self.values.swap(row * wide + column, column * wide + row);
                }
            }
        }
    }

    /// Go on by so many steps.
    pub fn advance(&mut self, steps: usize) {
        for _ in 0..steps {
            let step = self.step.clone();
            self.both(|row, scratch| step.half(row, scratch, true));
            self.lose();
            self.both(|row, scratch| step.half(row, scratch, false));
            self.steps += 1;
        }
    }

    fn lose(&mut self) {
        let levels = self.step.settings.levels;
        let wide = 2 * levels;
        if let Some(lost) = &self.step.lost {
            let mut after = vec![Complex::ZERO; wide * wide];
            for (k, factors) in lost.factors.iter().enumerate() {
                for row in 0..2 * factors.len() {
                    let from = &self.values[(row + 2 * k) * wide + 2 * k..];
                    let to = &mut after[row * wide..];
                    let by = factors[row / 2];
                    for (m, factor) in factors.iter().enumerate() {
                        let by = by * factor;
                        to[2 * m] += from[2 * m] * by;
                        to[2 * m + 1] += from[2 * m + 1] * by;
                    }
                }
            }
            self.values = after;
        }
        if let Some(gained) = &self.step.gained {
            let mut after = vec![Complex::ZERO; wide * wide];
            for (k, factors) in gained.factors.iter().enumerate() {
                for row in 0..2 * factors.len() {
                    let from = &self.values[row * wide..];
                    let to = &mut after[(row + 2 * k) * wide + 2 * k..];
                    let by = factors[row / 2];
                    for (m, factor) in factors.iter().enumerate() {
                        let by = by * factor;
                        to[2 * m] += from[2 * m] * by;
                        to[2 * m + 1] += from[2 * m + 1] * by;
                    }
                }
            }
            self.values = after;
        }
        if self.step.decays > 0.0 {
            let falls = self.step.decays;
            let stays = libm::sqrt(1.0 - falls);
            for n in 0..levels {
                for m in 0..levels {
                    let low = 2 * n * wide + 2 * m;
                    let excited = self.values[low + wide + 1];
                    self.values[low] += excited * falls;
                    self.values[low + wide + 1] = excited * (1.0 - falls);
                    self.values[low + 1] = self.values[low + 1] * stays;
                    self.values[low + wide] = self.values[low + wide] * stays;
                }
            }
        }
    }

    /// Push the light with a short flash of a laser through a mirror, which adds this to its
    /// amplitude.
    pub fn push(&mut self, by: Complex) {
        self.both(|row, scratch| push(row, by, scratch));
    }

    /// Look at the atom, and find it excited or not with the chances that it has. What the light knows
    /// about the atom changes at that moment.
    pub fn look(&mut self, rng: &mut Rng) -> bool {
        let facts = self.facts();
        let excited = fraction(rng) * facts.total < facts.excited;
        self.keep(excited);
        excited
    }

    /// Keep only what fits to finding the atom excited, or not.
    pub fn keep(&mut self, excited: bool) {
        let wide = 2 * self.step.settings.levels;
        let mut total = 0.0;
        for row in 0..wide {
            for column in 0..wide {
                if row % 2 != usize::from(excited) || column % 2 != usize::from(excited) {
                    self.values[row * wide + column] = Complex::ZERO;
                }
            }
            total += self.values[row * wide + row].re;
        }
        if total > 0.0 {
            let by = 1.0 / total;
            self.values
                .iter_mut()
                .for_each(|value| *value = *value * by);
        }
    }

    /// The light alone.
    pub fn light(&self) -> Light {
        let levels = self.step.settings.levels;
        let wide = 2 * levels;
        let mut values = Vec::with_capacity(levels * levels);
        for n in 0..levels {
            for m in 0..levels {
                let low = 2 * n * wide + 2 * m;
                values.push(self.values[low] + self.values[low + wide + 1]);
            }
        }
        Light::from_values(levels, values)
    }

    /// What is asked most often.
    pub fn facts(&self) -> AtomFacts {
        let levels = self.step.settings.levels;
        let wide = 2 * levels;
        let at = |n: usize, m: usize| self.values[n * wide + m];
        let mut facts = AtomFacts::default();
        let mut turn = Complex::ZERO;
        for n in 0..levels {
            let [low, high] = [at(2 * n, 2 * n).re, at(2 * n + 1, 2 * n + 1).re];
            facts.total += low + high;
            facts.excited += high;
            facts.photons += n as f64 * (low + high);
            facts.arrow[2] += high - low;
            turn += at(2 * n, 2 * n + 1);
            if n > 0 {
                let both = at(2 * n, 2 * n - 2) + at(2 * n + 1, 2 * n - 1);
                facts.amplitude += both * libm::sqrt(n as f64);
            }
        }
        facts.arrow[0] = 2.0 * turn.re;
        facts.arrow[1] = 2.0 * turn.im;
        facts
    }

    /// 1 if nothing got lost to the world around, and less the more that knows.
    pub fn purity(&self) -> f64 {
        self.values.iter().map(|value| value.power()).sum()
    }
}

/// Photons that got out in a step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Escaped {
    /// How many went through the mirror.
    pub mirror: usize,
    /// Whether the atom sent one to the side.
    pub side: bool,
}

/// A single run of the experiment: a state that jumps whenever a photon gets out (Dalibard, Castin and
/// Mølmer, 1992).
#[derive(Clone, Debug)]
pub struct Run {
    step: Step,
    state: Vec<Complex>,
    scratch: Vec<Complex>,
    steps: u64,
}

impl Run {
    /// One run. Light with more than one possible state gets one of them by chance.
    ///
    /// # Errors
    ///
    /// If a setting makes no sense.
    pub fn new(
        settings: AtomSettings,
        light: LightState,
        atom: [Complex; 2],
        rng: &mut Rng,
    ) -> Result<Self, WaveError> {
        let step = Step::new(settings)?;
        let parts = light.parts(settings.levels);
        let total: f64 = parts.iter().map(|(chance, _)| chance).sum();
        let mut left = fraction(rng) * total;
        let part = parts.iter().find(|(chance, _)| {
            left -= chance;
            left < 0.0
        });
        let light = &part.unwrap_or(&parts[0]).1;
        let mut run = Self {
            step,
            state: light
                .iter()
                .flat_map(|value| atom.map(|atom| *value * atom))
                .collect(),
            scratch: vec![],
            steps: 0,
        };
        run.normal();
        Ok(run)
    }

    /// The settings.
    pub fn settings(&self) -> &AtomSettings {
        &self.step.settings
    }

    /// Other settings from now on, with the same room for photons.
    ///
    /// # Errors
    ///
    /// If a setting makes no sense.
    ///
    /// # Panics
    ///
    /// If there is other room for photons.
    pub fn set(&mut self, settings: AtomSettings) -> Result<(), WaveError> {
        assert_eq!(settings.levels, self.step.settings.levels, "the same room");
        self.step = Step::new(settings)?;
        Ok(())
    }

    /// How many steps there were.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    fn normal(&mut self) {
        let total: f64 = self.state.iter().map(|value| value.power()).sum();
        let by = 1.0 / libm::sqrt(total);
        self.state.iter_mut().for_each(|value| *value = *value * by);
    }

    /// Go on by a step, and tell what got out.
    pub fn advance(&mut self, rng: &mut Rng) -> Escaped {
        let mut escaped = Escaped::default();
        self.step.half(&mut self.state, &mut self.scratch, true);
        if let Some(lost) = &self.step.lost {
            // Each number of lost photons has an exact chance.
            let mut left = fraction(rng);
            for (k, factors) in lost.factors.iter().enumerate() {
                let next = |row: usize| self.state[row + 2 * k] * factors[row / 2];
                let chance: f64 = (0..2 * factors.len()).map(|row| next(row).power()).sum();
                left -= chance;
                if left < 0.0 || k + 1 == lost.factors.len() {
                    // If only rounding is left over, nothing happens.
                    if left < 0.0 {
                        escaped.mirror = k;
                        let mut after: Vec<Complex> = (0..2 * factors.len()).map(next).collect();
                        after.resize(self.state.len(), Complex::ZERO);
                        self.state = after;
                    }
                    break;
                }
            }
            self.normal();
        }
        if let Some(gained) = &self.step.gained {
            let mut left = fraction(rng);
            for (k, factors) in gained.factors.iter().enumerate() {
                let next = |row: usize| self.state[row] * factors[row / 2];
                let chance: f64 = (0..2 * factors.len()).map(|row| next(row).power()).sum();
                left -= chance;
                if left < 0.0 {
                    let mut after = vec![Complex::ZERO; 2 * k];
                    after.extend((0..2 * factors.len()).map(next));
                    self.state = after;
                    break;
                }
            }
            self.normal();
        }
        if self.step.decays > 0.0 {
            let falls = self.step.decays;
            let excited: f64 = self
                .state
                .iter()
                .skip(1)
                .step_by(2)
                .map(|a| a.power())
                .sum();
            escaped.side = fraction(rng) < falls * excited;
            for pair in self.state.as_chunks_mut::<2>().0 {
                if escaped.side {
                    pair[0] = pair[1];
                    pair[1] = Complex::ZERO;
                } else {
                    pair[1] = pair[1] * libm::sqrt(1.0 - falls);
                }
            }
            self.normal();
        }
        self.step.half(&mut self.state, &mut self.scratch, false);
        self.steps += 1;
        escaped
    }

    /// Push the light with a short flash of a laser through a mirror, which adds this to its
    /// amplitude.
    pub fn push(&mut self, by: Complex) {
        push(&mut self.state, by, &mut self.scratch);
    }

    /// Look at the atom, and find it excited or not with the chances that it has.
    pub fn look(&mut self, rng: &mut Rng) -> bool {
        let facts = self.facts();
        let excited = fraction(rng) * facts.total < facts.excited;
        for (i, value) in self.state.iter_mut().enumerate() {
            if i % 2 != usize::from(excited) {
                *value = Complex::ZERO;
            }
        }
        self.normal();
        excited
    }

    /// The light alone.
    pub fn light(&self) -> Light {
        let levels = self.step.settings.levels;
        let mut values = Vec::with_capacity(levels * levels);
        for a in self.state.as_chunks::<2>().0 {
            for b in self.state.as_chunks::<2>().0 {
                values.push(a[0] * b[0].conj() + a[1] * b[1].conj());
            }
        }
        Light::from_values(levels, values)
    }

    /// What is asked most often.
    pub fn facts(&self) -> AtomFacts {
        let mut facts = AtomFacts::default();
        let mut turn = Complex::ZERO;
        let mut below = [Complex::ZERO; 2];
        for (n, pair) in self.state.as_chunks::<2>().0.iter().enumerate() {
            let [low, high] = [pair[0].power(), pair[1].power()];
            facts.total += low + high;
            facts.excited += high;
            facts.photons += n as f64 * (low + high);
            facts.arrow[2] += high - low;
            turn += pair[0] * pair[1].conj();
            let both = pair[0] * below[0].conj() + pair[1] * below[1].conj();
            facts.amplitude += both * libm::sqrt(n as f64);
            below = [pair[0], pair[1]];
        }
        facts.arrow[0] = 2.0 * turn.re;
        facts.arrow[1] = 2.0 * turn.im;
        facts
    }
}

/// How much time is between photons at two detectors: the pairs that are this far apart, by how many
/// there would be if the photons didn't know of each other.
#[derive(Clone, Debug)]
pub struct Delays {
    width: f64,
    counts: Vec<u64>,
    clicks: [u64; 2],
    time: f64,
    /// Clicks that are still close enough to count.
    recent: Vec<(f64, usize)>,
}

impl Delays {
    /// Pairs up to `bins * width` apart.
    pub fn new(bins: usize, width: f64) -> Self {
        Self {
            width,
            counts: vec![0; bins],
            clicks: [0; 2],
            time: 0.0,
            recent: vec![],
        }
    }

    /// One of both detectors clicked. Clicks have to come in their order.
    pub fn click(&mut self, time: f64, detector: usize) {
        let far = self.width * self.counts.len() as f64;
        self.recent.retain(|(before, _)| time - before < far);
        for (before, other) in &self.recent {
            if *other != detector {
                let bin = ((time - before) / self.width) as usize;
                if let Some(count) = self.counts.get_mut(bin) {
                    *count += 1;
                }
            }
        }
        self.recent.push((time, detector));
        self.clicks[detector] += 1;
    }

    /// The experiment went on up to this time.
    pub fn until(&mut self, time: f64) {
        self.time = time;
    }

    /// How often each detector clicked.
    pub fn clicks(&self) -> [u64; 2] {
        self.clicks
    }

    /// For each bin the time in its middle, the value, and one standard deviation of it from counting.
    pub fn values(&self) -> Vec<[f64; 3]> {
        let [a, b] = self.clicks.map(|clicks| clicks as f64);
        // Either detector can be the first.
        let expected = 2.0 * a * b / self.time.max(f64::MIN_POSITIVE) * self.width;
        let counts = self.counts.iter().enumerate();
        counts
            .map(|(bin, count)| {
                let count = *count as f64;
                let by = if expected > 0.0 { 1.0 / expected } else { 0.0 };
                let error = libm::sqrt(count.max(1.0)) * by;
                [(bin as f64 + 0.5) * self.width, count * by, error]
            })
            .collect()
    }
}
