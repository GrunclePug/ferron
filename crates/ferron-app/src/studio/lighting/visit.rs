//! A visit to a place: everything in it that moves, without the pictures of it.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use ferron_light::craft::places::{Hour, Kind, Place, hall, house, room, street};
use ferron_light::glam::{Affine3A, Mat3A, Vec2, Vec3};
use ferron_light::{
    Air, AirKind, Bands, Clouds, Eye, Haze, HazeKind, Matter, MatterId, Mesh, MeshId, Metal, Model,
    Moment, Motion, Placed, Reading, Sky, Thing, ThingId, World,
};

use super::super::worker::Worker;
use super::fire::{Camp, Wood};
use super::person::{Person, Wants};
use super::solids::{STEP, Seen, Solids};

/// Where a visit goes.
#[derive(Debug, Clone, PartialEq)]
pub enum Goal {
    House,
    Church,
    Street,
    Room,
    /// A glTF file.
    File(std::path::PathBuf),
}

/// The places made in code are in the south of France.
const HERE: ferron_light::Place = ferron_light::Place {
    north: 43.6,
    east: 5.0,
};
/// The day of a visit at first, from the first of January: the 24th of October, two days before a full Moon.
pub const DAY: u32 = 297;
/// Seconds from 1970 to the start of 2026, and how far the clocks there are ahead of universal time, without
/// summer time.
const YEAR: f64 = 20_454.0 * 86_400.0;
const AHEAD: f64 = 3600.0;
/// Most balls at the same time.
const MOST_BALLS: usize = 64;
/// How far one can reach, and from how far one can switch lamps, in metres.
const REACH: f32 = 2.4;
const FAR: f32 = 6.0;

/// Balls to throw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ball {
    Glowing,
    Glass,
    Mirror,
    Rubber,
}

impl Ball {
    pub const ALL: [Self; 4] = [Self::Glowing, Self::Glass, Self::Mirror, Self::Rubber];

    pub fn name(self) -> &'static str {
        match self {
            Self::Glowing => "Glowing",
            Self::Glass => "Glass",
            Self::Mirror => "Mirror",
            Self::Rubber => "Rubber",
        }
    }

    /// Its radius in metres, its mass in kilograms, and the part of its speed that it keeps when it falls on
    /// something hard. The glass one is solid, those that glow and the mirror are hollow.
    fn body(self) -> (f32, f32, f32) {
        match self {
            Self::Glowing => (0.055, 0.15, 0.7),
            Self::Glass => (0.06, 2.27, 0.55),
            Self::Mirror => (0.075, 0.6, 0.3),
            Self::Rubber => (0.05, 0.16, 0.85),
        }
    }

    fn matters(self) -> Vec<Matter> {
        let (radius, ..) = self.body();
        let area = 4.0 * std::f32::consts::PI * radius * radius;
        match self {
            Self::Glowing => [
                Bands::of_heat(2_700.0),
                Bands::of_lit_colour([0.1, 0.55, 1.0]),
                Bands::of_lit_colour([1.0, 0.18, 0.1]),
                Bands::of_lit_colour([0.15, 1.0, 0.35]),
            ]
            .map(|light| Matter::lamp(light * (1.0 / light.luminance()), 400.0, area))
            .into(),
            Self::Glass => vec![Matter::glass()],
            Self::Mirror => vec![Matter::metal(Metal::Silver, 0.0)],
            Self::Rubber => [[196, 48, 32], [232, 176, 32], [28, 86, 168]]
                .map(|colour| Matter::glossy(Bands::of_srgb(colour), 0.45))
                .into(),
        }
    }
}

/// What fills the air from the ground up, in the open and in houses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Filled {
    None,
    /// Up to the knees.
    Ground,
    Fog,
    Dust,
    Smoke,
}

impl Filled {
    pub const ALL: [Self; 5] = [Self::None, Self::Ground, Self::Fog, Self::Dust, Self::Smoke];

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Ground => "On the ground",
            Self::Fog => "Fog",
            Self::Dust => "Dust",
            Self::Smoke => "Smoke",
        }
    }

    /// How far one can see in it at first, in metres.
    pub fn usual(self) -> f32 {
        match self {
            Self::None | Self::Fog => 100.0,
            Self::Ground => 12.0,
            Self::Dust => 150.0,
            Self::Smoke => 60.0,
        }
    }

    fn haze(self, sight: f32, ground: f32) -> Option<Haze> {
        match self {
            Self::None => None,
            Self::Ground => Some(Haze::fog(sight).up_to(ground + 0.3, 0.3)),
            Self::Fog => Some(Haze::fog(sight).up_to(ground + 20.0, 20.0)),
            Self::Dust => Some(Haze::of(HazeKind::Desert, sight).up_to(ground + 20.0, 20.0)),
            Self::Smoke => Some(Haze::of(HazeKind::City, sight).up_to(ground + 20.0, 20.0)),
        }
    }
}

/// The Sun, the Moon, the stars, the clouds and the fog.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Weather {
    /// The day of the year from 1, and the hour of the day.
    pub day: u32,
    pub hour: f32,
    /// Seconds that are too few to change the hour. Without them, time would go slower or faster.
    rest: f64,
    /// How many seconds of the day go by in one second.
    pub speed: f32,
    /// The part of the sky with clouds.
    pub cover: f32,
    pub haze: HazeKind,
    pub haziness: f32,
    pub fog: Filled,
    /// How far one can see in the fog, in metres.
    pub sight: f32,
}

impl Weather {
    pub fn new(hour: f32) -> Self {
        Self {
            day: DAY,
            hour,
            rest: 0.0,
            speed: 1.0,
            cover: 0.15,
            haze: HazeKind::Usual,
            haziness: 1.0,
            fog: Filled::None,
            sight: Filled::None.usual(),
        }
    }

    /// Seconds since 1970, in universal time.
    fn seconds(&self) -> f64 {
        YEAR + f64::from(self.day - 1) * 86_400.0 + self.of_day() - AHEAD
    }

    fn air(&self) -> AirKind {
        AirKind {
            haze: self.haze,
            haziness: self.haziness,
            ..AirKind::default()
        }
    }

    /// Seconds since midnight.
    fn of_day(&self) -> f64 {
        f64::from(self.hour) * 3600.0 + self.rest
    }

    fn pass(&mut self, dt: f32) {
        let mut now = self.of_day() + f64::from(dt * self.speed);
        while now >= 86_400.0 {
            now -= 86_400.0;
            self.day = self.day % 365 + 1;
        }
        self.hour = (now / 3600.0) as f32;
        self.rest = now - f64::from(self.hour) * 3600.0;
    }
}

/// A model from a file whose parts move.
struct Moves {
    model: Model,
    placed: Placed,
    motion: usize,
    long: f32,
}

/// The two parts of the light of a torch, which has a bright middle and a wide, faint edge. Each with its part
/// of the light, and how narrow it is.
const TORCH: [(f32, f32); 2] = [(0.72, 260.0), (0.28, 14.0)];
/// Lumens.
const TORCH_LIGHT: f32 = 500.0;

/// Clouds that drift by.
#[derive(Clone, Copy)]
struct Wind {
    /// The part of the sky with clouds.
    cover: f32,
    /// From when on they drift, in seconds since 1970.
    since: f64,
}

impl Wind {
    /// Clouds are at the same place at the same time of each day, but they have another shape. If they had drifted for
    /// a whole year, a single `f32` would only know their place to 16 metres, and they would look like blocks.
    fn new(seconds: f64, cover: f32) -> Self {
        let days = libm::floor((seconds - YEAR + AHEAD) / 86_400.0);
        Self {
            cover,
            since: YEAR - AHEAD + days * 86_400.0,
        }
    }

    fn clouds(&self, seconds: f64) -> Clouds {
        let hours = (seconds - self.since) / 3600.0;
        let day = (self.since - YEAR + AHEAD) / 86_400.0;
        Clouds {
            cover: self.cover,
            // Eight metres per second from the west.
            drift: Vec2::new((28_800.0 * hours) as f32, (5_000.0 * hours) as f32),
            age: (2.0 * (hours + 24.0 * day.rem_euclid(7.0))) as f32,
            ..Clouds::default()
        }
    }

    fn sky(&self, air: &Air, seconds: f64) -> Sky {
        let clouds = (self.cover > 0.0).then(|| self.clouds(seconds));
        air.sky_with(&Moment::at(&HERE, seconds), 0.0, clouds.as_ref())
    }
}

/// The sky goes over from one moment to the next one. In between, light and clouds change in each picture.
struct Glide {
    /// When the first one is, in seconds since 1970.
    since: f64,
    clouds: Wind,
    from: Arc<Sky>,
    to: Option<Arc<Sky>>,
    /// The one after that.
    next: Worker<Sky>,
}

impl Glide {
    /// Seconds from one to the next. The Sun moves by its own width in two minutes, and clouds by 16 metres in this time.
    const LONG: f64 = 2.0;

    fn new(since: f64, cover: f32, air: &Air) -> Self {
        let clouds = Wind::new(since, cover);
        Self {
            since,
            clouds,
            from: Arc::new(clouds.sky(air, since)),
            to: None,
            next: Worker::default(),
        }
    }

    /// Go on to a moment. Returns whether it is one of the next few seconds.
    fn go_to(&mut self, now: f64, air: &Arc<Air>) -> Result<bool> {
        if !(0.0..2.0 * Self::LONG).contains(&(now - self.since)) {
            return Ok(false);
        }
        while self.to.is_none() || now - self.since >= Self::LONG {
            if let Some(to) = self.to.take() {
                self.from = to;
                self.since += Self::LONG;
            }
            // Another thread has had two seconds for it, unless this is the first time.
            let [to, after] = [1.0, 2.0].map(|times| self.since + times * Self::LONG);
            let ready = self.next.take(true)?;
            self.to = Some(Arc::new(ready.unwrap_or_else(|| self.clouds.sky(air, to))));
            let (air, clouds) = (air.clone(), self.clouds);
            self.next = Worker::new(move || Ok(clouds.sky(&air, after)));
        }
        Ok(true)
    }
}

/// Someone in a place.
pub struct Visit {
    pub place: Place,
    pub person: Person,
    pub weather: Weather,
    pub ball: Ball,
    solids: Solids,
    air: Arc<Air>,
    new_air: Worker<Air>,
    glide: Option<Glide>,
    /// The height of the lowest ground.
    lowest: Option<f32>,
    /// How the parts were at first, and how they will be.
    first: Vec<f32>,
    goals: Vec<f32>,
    torch: Option<[ThingId; 2]>,
    torches: [(MeshId, MatterId); 2],
    balls: Vec<(MeshId, Vec<MatterId>)>,
    thrown: u32,
    wood: Wood,
    camp: Option<Camp>,
    /// Fires that were lit, and when the last one found no room.
    fires: u32,
    refused: Option<f32>,
    moves: Option<Moves>,
    /// Seconds since the visit began, and those that weren't enough for a step yet.
    seconds: f32,
    owed: f32,
    /// Grows with everything that someone does.
    pub changes: u64,
}

/// A place from a glTF file, with something to stand on if there is nothing.
fn of_file(path: &Path) -> Result<(Place, Option<Moves>)> {
    let model = Model::open(path, &Reading::default())
        .with_context(|| format!("open {}", path.display()))?;
    for note in model.notes() {
        log::warn!("{}: {note}", path.display());
    }
    let rest = model.rest();
    let (low, high) = model
        .bounds(&rest, Affine3A::IDENTITY)
        .context("there is nothing in the file")?;
    let (middle, size) = ((low + high) / 2.0, high - low);
    let mut world = World::new();
    let placed = model.put(&mut world, Affine3A::IDENTITY)?;
    let is_small = size.x.max(size.z) < 6.0;
    if is_small {
        let ground = Mesh::block(Vec3::new(40.0, 1.0, 40.0), 1.0);
        world.add(
            ground,
            Matter::matte(Bands([0.32; 4])),
            Affine3A::from_translation(Vec3::new(middle.x, low.y - 0.5, middle.z)),
        )?;
    }
    let eye = match model.eyes(&rest, Affine3A::IDENTITY).first() {
        Some((_, eye)) => *eye,
        None if is_small => {
            let far = size.length().max(1.0) * 1.1;
            let from = middle + Vec3::new(0.35, 0.0, 0.94) * far;
            Eye::towards(Vec3::new(from.x, low.y + 1.6, from.z), middle)
        }
        None => {
            let from = Vec3::new(middle.x, low.y + 0.1 * size.y + 1.6, middle.z);
            Eye::towards(from, from + Vec3::X)
        }
    };
    let motions = model.motions();
    let long = motions
        .first()
        .map_or(0.0, |motion: &Motion| motion.seconds);
    let moves = (long > 0.0).then_some(Moves {
        model,
        placed,
        motion: 0,
        long,
    });
    Ok((Place::of_world(world, eye, 2_000.0), moves))
}

impl Visit {
    /// Make a place and everything around it. That takes some seconds for a large one.
    pub fn new(goal: &Goal, weather: Weather) -> Result<Self> {
        let (made, air) = std::thread::scope(|scope| {
            let air = scope.spawn(|| Air::new(weather.air()));
            let made = match goal {
                Goal::House => house(Hour::Day, 1),
                Goal::Church => hall(Hour::Day, 1),
                Goal::Street => street(1),
                Goal::Room => room(),
                Goal::File(path) => return (of_file(path), air.join()),
            };
            let made = made.map(|place| (place, None)).map_err(Into::into);
            (made, air.join())
        });
        let (mut place, moves) = made?;
        let air = air.map_err(|_| anyhow::anyhow!("the air can't be made"))?;
        let mut balls = vec![];
        for ball in Ball::ALL {
            let mesh = place.world.add_mesh(Mesh::ball(ball.body().0, 48))?;
            let matters = ball.matters().into_iter();
            balls.push((mesh, matters.map(|m| place.world.add_matter(m)).collect()));
        }
        let glass = 0.036;
        let side = Mesh::floor(Vec2::splat(glass), 1.0);
        let mesh = place.world.add_mesh(side)?;
        let torches = TORCH.map(|(part, beam)| {
            let light = Bands::of_heat(5_200.0);
            let lens = Matter::beaming(light, TORCH_LIGHT * part, glass * glass, beam);
            (mesh, place.world.add_matter(lens))
        });
        let wood = Wood::new(&mut place.world)?;
        let first: Vec<f32> = place.parts.iter().map(|part| part.amount).collect();
        let solids = Solids::new(&place);
        let person = Person::new(place.eye);
        let mut visit = Self {
            solids,
            person,
            weather,
            ball: Ball::Glowing,
            air: Arc::new(air),
            new_air: Worker::default(),
            glide: None,
            lowest: place.world.lowest(),
            goals: first.clone(),
            first,
            torch: None,
            torches,
            balls,
            thrown: 0,
            wood,
            camp: None,
            fires: 0,
            refused: None,
            moves,
            seconds: 0.0,
            owed: 0.0,
            changes: 0,
            place,
        };
        visit.follow_sky()?;
        Ok(visit)
    }

    /// Put everything back to how it was.
    pub fn reset(&mut self, weather: Weather) {
        while let Some(ball) = self.solids.take_away() {
            self.place.world.remove_thing(ball);
        }
        self.solids.reset(&mut self.place.world);
        for (part, amount) in self.first.clone().into_iter().enumerate() {
            self.goals[part] = amount;
            self.place.set(part, amount);
            self.solids.follow(&self.place, part, true);
        }
        if self.torch.is_some() {
            self.switch_torch();
        }
        self.put_out();
        self.weather = weather;
        self.thrown = 0;
        self.person.go(self.place.eye);
        self.changes += 1;
    }

    /// Go to a good place for a picture.
    pub fn go_to(&mut self, name: &str) {
        if let Some((_, eye)) = self.place.views.iter().find(|(view, _)| *view == name) {
            self.person.go(*eye);
            self.changes += 1;
        }
    }

    /// Make the air anew if it should be another one. If it is `patient`, it waits.
    pub fn follow_air(&mut self, patient: bool) -> Result<()> {
        if let Some(air) = self.new_air.take(patient)? {
            self.air = Arc::new(air);
            self.glide = None;
        }
        let wanted = self.weather.air();
        if *self.air.kind() != wanted && !self.new_air.is_busy() {
            self.new_air = Worker::new(move || Ok(Air::new(wanted)));
        }
        Ok(())
    }

    /// Bring the sky to the time, and fill the air with fog.
    pub fn follow_sky(&mut self) -> Result<()> {
        let now = self.weather;
        let ground = self.place.eye.at.y - 1.6;
        let haze = now.fog.haze(now.sight, ground).map(|haze| Haze {
            bottom: self.lowest,
            ..haze
        });
        if self.place.world.haze() != haze.as_ref() {
            self.place.world.set_haze(haze);
            self.changes += 1;
        }
        let seconds = now.seconds();
        let world = &mut self.place.world;
        match &mut self.glide {
            Some(glide) if glide.clouds.cover == now.cover => {
                if glide.since == seconds && glide.to.is_none() {
                    // Time stands still.
                    return Ok(());
                }
                if glide.go_to(seconds, &self.air)?
                    && let Some(to) = &glide.to
                {
                    let share = (seconds - glide.since) / Glide::LONG;
                    world.set_sky_between(&glide.from, to, share as f32);
                    return Ok(());
                }
            }
            _ => {}
        }
        let glide = Glide::new(seconds, now.cover, &self.air);
        world.set_sky((*glide.from).clone());
        self.glide = Some(glide);
        self.changes += 1;
        Ok(())
    }

    /// Let time pass.
    pub fn step(&mut self, dt: f32, wants: Wants) -> Result<()> {
        self.weather.pass(dt);
        self.follow_sky()?;
        self.owed += dt;
        let count = (self.owed / STEP) as u32;
        self.owed -= count as f32 * STEP;
        // On a slow computer, time goes slower instead of everything getting even later.
        for _ in 0..count.min(12) {
            self.seconds += STEP;
            if let Some(camp) = &mut self.camp {
                camp.seconds += STEP;
            }
            self.move_parts();
            self.person.step(&self.solids, wants);
            let eye = self.person.eye();
            let hands = eye.at + self.person.ahead() * 0.75 - Vec3::Y * 0.12;
            let water = self.place.water.as_ref();
            self.solids.step(
                &mut self.place.world,
                water.map(|water| (water, self.seconds)),
                self.person.feet,
                hands,
            );
        }
        if let Some(water) = self.place.water.clone() {
            water.flow(&mut self.place.world, self.seconds)?;
        }
        if let Some(moves) = &mut self.moves {
            let pose = moves.model.pose(moves.motion, self.seconds % moves.long);
            moves
                .placed
                .set(&mut self.place.world, &moves.model, &pose)?;
        }
        self.aim_torch();
        Ok(())
    }

    /// Doors turn slowly, and lamps get bright almost at once. A door stops where someone stands.
    fn move_parts(&mut self) {
        for (part, goal) in self.goals.iter().enumerate() {
            let (now, kind) = (self.place.parts[part].amount, self.place.parts[part].kind);
            if now == *goal {
                continue;
            }
            // Parts of the whole way per second.
            let speed = match kind {
                Kind::Lamp => 12.0,
                Kind::Slats => 1.6,
                _ => 0.9,
            };
            let step = speed * STEP;
            let next = now + (goal - now).clamp(-step, step);
            self.place.set(part, next);
            if kind == Kind::Lamp {
                continue;
            }
            let (feet, tall) = (self.person.feet, self.person.tall());
            if self.solids.is_in_the_way(&self.place, feet, tall) {
                self.place.set(part, now);
            } else {
                self.solids.follow(&self.place, part, false);
            }
        }
    }

    /// What someone looks at and can reach.
    pub fn seen(&self) -> Option<Seen> {
        let eye = self.person.eye();
        let seen = self.solids.look(eye.at, self.person.ahead(), FAR)?;
        let kind = seen.part.map(|part| self.place.parts[part].kind);
        (seen.far <= REACH || kind == Some(Kind::Lamp)).then_some(seen)
    }

    /// What using that would do.
    pub fn offer(&self, seen: &Seen) -> Option<String> {
        let part = seen.part?;
        let it = &self.place.parts[part];
        let is_on = self.goals[part] > 0.5;
        let what = match it.kind {
            Kind::Loose => "take",
            Kind::Lamp if is_on => "switch off",
            Kind::Lamp => "switch on",
            Kind::Slats if is_on => "open",
            Kind::Blind if is_on => "let down",
            Kind::Blind => "pull up",
            Kind::Slats => "close",
            _ if is_on => "close",
            _ => "open",
        };
        Some(format!("{}: {what}", it.name))
    }

    /// Switch, open or take what someone looks at, or put down what they hold.
    pub fn use_it(&mut self) {
        self.changes += 1;
        if self.solids.holds() {
            self.solids.let_go(None);
            return;
        }
        let Some(seen) = self.seen() else {
            return;
        };
        if let Some(body) = seen.loose {
            self.solids.take(body);
        } else if let Some(part) = seen.part {
            self.goals[part] = if self.goals[part] > 0.5 { 0.0 } else { 1.0 };
        }
    }

    /// Set all parts of a kind.
    pub fn set_all(&mut self, kinds: &[Kind], amount: f32) {
        self.changes += 1;
        for (goal, part) in self.goals.iter_mut().zip(&self.place.parts) {
            if kinds.contains(&part.kind) {
                *goal = amount;
            }
        }
    }

    /// The parts of these kinds that are open or on, and all of them.
    pub fn count(&self, kinds: &[Kind]) -> [usize; 2] {
        let goals = self.goals.iter().zip(&self.place.parts);
        let some = goals.filter(|(_, part)| kinds.contains(&part.kind));
        some.fold([0, 0], |[on, all], (goal, _)| {
            [on + usize::from(*goal > 0.5), all + 1]
        })
    }

    /// Throw what is in the hands, or a ball.
    pub fn throw(&mut self) {
        self.changes += 1;
        let ahead = self.person.ahead();
        // Somewhat up, as one throws.
        let along = (ahead + Vec3::Y * 0.12).normalize();
        if self.solids.holds() {
            self.solids.let_go(Some(along));
            return;
        }
        if self.solids.balls() >= MOST_BALLS
            && let Some(oldest) = self.solids.take_away()
        {
            self.place.world.remove_thing(oldest);
        }
        let number = Ball::ALL.iter().position(|ball| *ball == self.ball);
        let (mesh, matters) = &self.balls[number.unwrap_or(0)];
        let matter = matters[self.thrown as usize % matters.len()];
        self.thrown += 1;
        let body = self.ball.body();
        // From beside the head, but not from inside a wall.
        let eye = self.person.eye().at;
        let from = eye + self.person.right() * 0.12 - Vec3::Y * 0.1;
        let free = self
            .solids
            .look(from, ahead, 0.45)
            .map_or(0.45, |seen| seen.far);
        let at = from + ahead * (free - body.0 - 0.02).max(0.0);
        let thing = self.place.world.add_thing(Thing {
            mesh: *mesh,
            matter,
            place: Affine3A::from_translation(at),
        });
        let speed = if body.1 > 1.0 { 6.0 } else { 8.5 };
        self.solids.throw(thing, body, at, along * speed);
    }

    /// Whether the torch is on.
    pub fn has_torch(&self) -> bool {
        self.torch.is_some()
    }

    pub fn switch_torch(&mut self) {
        self.changes += 1;
        self.torch = match self.torch.take() {
            Some(torch) => {
                for thing in torch {
                    self.place.world.remove_thing(thing);
                }
                None
            }
            None => {
                let places = self.torch_places();
                let mut things = self
                    .torches
                    .iter()
                    .zip(places)
                    .map(|((mesh, matter), place)| {
                        self.place.world.add_thing(Thing {
                            mesh: *mesh,
                            matter: *matter,
                            place,
                        })
                    });
                things.next().zip(things.next()).map(|(a, b)| [a, b])
            }
        };
    }

    /// The fire that burns.
    pub fn camp(&self) -> Option<&Camp> {
        self.camp.as_ref()
    }

    /// Light a fire where someone looks, if there is room, or put it out.
    pub fn switch_fire(&mut self) {
        if self.camp.is_some() {
            self.put_out();
            return;
        }
        let look = (self.person.eye().at, self.person.ahead());
        self.fires += 1;
        let world = &mut self.place.world;
        self.camp = Camp::light(world, &mut self.solids, &self.wood, look, self.fires);
        self.refused = self.camp.is_none().then_some(self.seconds);
        self.changes += 1;
    }

    /// Whether someone just wanted a fire where there is no room for one.
    pub fn has_no_room(&self) -> bool {
        (self.refused).is_some_and(|then| self.seconds - then < 2.0)
    }

    /// Fill the air with the smoke of the fire, if the graphics card has it.
    pub fn follow_fire(&mut self, is_there: bool) {
        let smoke = (self.camp.as_ref().filter(|_| is_there)).map(|camp| &camp.smoke);
        if self.place.world.smoke() != smoke {
            self.place.world.set_smoke(smoke.cloned());
        }
    }

    fn put_out(&mut self) {
        if let Some(camp) = self.camp.take() {
            camp.put_out(&mut self.place.world, &mut self.solids);
            self.changes += 1;
        }
    }

    fn aim_torch(&mut self) {
        let places = self.torch_places();
        for (thing, place) in self.torch.iter().flatten().zip(places) {
            self.place.world.move_thing(*thing, place);
        }
    }

    /// In the right hand, and aimed at what one looks at.
    fn torch_places(&self) -> [Affine3A; 2] {
        let eye = self.person.eye().at;
        let (ahead, right) = (self.person.ahead(), self.person.right());
        let up = right.cross(ahead);
        let hand = eye + right * 0.17 - up * 0.2 + ahead * 0.05;
        let to = eye
            + ahead
                * self
                    .solids
                    .look(eye, ahead, 8.0)
                    .map_or(8.0, |seen| seen.far);
        let along = (to - hand).normalize_or(ahead);
        // The front of a sheet is up.
        let side = along.cross(up).normalize_or(right);
        let turn = Mat3A::from_cols(side.into(), along.into(), side.cross(along).into());
        [0.0, 0.0005].map(|further| Affine3A {
            matrix3: turn,
            translation: (hand + along * further).into(),
        })
    }

    /// Say where everything is, for tests.
    pub fn dump(&self) -> Vec<String> {
        let eye = self.person.eye();
        let mut lines = vec![
            format!("eye: {:.3} looks {:.3}", eye.at, self.person.ahead()),
            format!(
                "time: day {} hour {:.4} after {:.3} s, {} times as fast",
                self.weather.day, self.weather.hour, self.seconds, self.weather.speed
            ),
            format!(
                "clouds: {:.3} fog: {:?} up to {:.1} m",
                self.weather.cover, self.weather.fog, self.weather.sight
            ),
            format!(
                "hands: torch {} holds {} balls {}",
                self.has_torch(),
                self.solids.holds(),
                self.solids.balls()
            ),
        ];
        if let Some(camp) = &self.camp {
            lines.push(format!("camp fire: {camp}"));
        } else if self.has_no_room() {
            lines.push("camp fire: no room".to_owned());
        }
        for part in self
            .place
            .parts
            .iter()
            .filter(|part| part.kind != Kind::Loose)
        {
            lines.push(format!("{}: {:.3}", part.name, part.amount));
        }
        for (part, at) in self.solids.places() {
            let name = part.map_or("ball", |part| &self.place.parts[part].name);
            lines.push(format!("{name}: at {at:.3}"));
        }
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_minute_has_sixty_seconds() {
        for hour in [0.1, 12.0, 23.995] {
            let mut weather = Weather::new(hour);
            let before = weather.seconds();
            for _ in 0..3600 {
                weather.pass(1.0 / 60.0);
            }
            let gone = weather.seconds() - before;
            assert!((gone - 60.0).abs() < 1e-3, "{gone} s from {hour} on");
        }
    }

    /// Everything in the sky moves a little in each picture. It jumped every two seconds before.
    #[test]
    fn the_sky_glides() {
        let air = Arc::new(Air::new(AirKind {
            side: 16,
            ..AirKind::default()
        }));
        // The edge of a cloud comes by.
        let start = Weather::new(14.0).seconds();
        let mut glide = Glide::new(start, 0.4, &air);
        let mut last: Option<Sky> = None;
        let (mut low, mut high, mut most) = (f32::MAX, 0.0_f32, 0.0_f32);
        for i in 0..600 {
            let now = start + f64::from(i) / 60.0;
            assert!(glide.go_to(now, &air).unwrap());
            let to = glide.to.as_ref().unwrap();
            let sky = glide
                .from
                .mix(to, ((now - glide.since) / Glide::LONG) as f32);
            let light = |sky: &Sky| sky.sun.map_or(0.0, |sun| sun.light.luminance());
            if let Some(last) = &last {
                most = most.max((light(&sky) - light(last)).abs());
            }
            low = low.min(light(&sky));
            high = high.max(light(&sky));
            last = Some(sky);
        }
        println!("the Sun has {low} to {high} lx, and changes by up to {most} in a picture");
        assert!(high > 1.05 * low && most < 0.011 * high);
        assert!(!glide.go_to(start - 60.0, &air).unwrap(), "back in time");
        assert!(!glide.go_to(start + 60.0, &air).unwrap(), "a leap ahead");
    }

    /// Small clouds are a few metres wide, and move by 13 cm in a picture.
    #[test]
    fn clouds_know_their_place() {
        for day in [1, 200, 365] {
            let seconds = Weather {
                day,
                ..Weather::new(23.9)
            }
            .seconds();
            let wind = Wind::new(seconds, 0.4);
            let gone = wind.clouds(seconds + 1.0 / 60.0).drift.x - wind.clouds(seconds).drift.x;
            assert!((gone - 0.133).abs() < 0.07, "{gone} m on day {day}");
        }
    }
}
