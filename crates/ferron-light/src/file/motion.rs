//! Where the nodes of a glTF file are, and how they move.

use glam::{Affine3A, Quat, Vec3};

use super::data::Data;
use super::json::{Animation, Node, Root};
use super::{Found, NodeId, Notes, broken};

/// How a node lies in its parent.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Step {
    at: Vec3,
    turn: Quat,
    scale: Vec3,
    /// Instead of all that.
    whole: Option<Affine3A>,
}

impl Step {
    fn place(&self) -> Affine3A {
        self.whole.unwrap_or_else(|| {
            Affine3A::from_scale_rotation_translation(self.scale, self.turn, self.at)
        })
    }

    fn mix(&self, other: &Self, share: f32) -> Self {
        if self.whole.is_some() || other.whole.is_some() {
            return if share < 0.5 { *self } else { *other };
        }
        Self {
            at: self.at.lerp(other.at, share),
            turn: self.turn.slerp(other.turn, share),
            scale: self.scale.lerp(other.scale, share),
            whole: None,
        }
    }
}

/// Where everything in a [`Model`](super::Model) is at some moment.
#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    steps: Vec<Step>,
    /// How much each target of a shape counts, for each node.
    weights: Vec<Vec<f32>>,
}

impl Pose {
    pub(super) fn new(root: &Root) -> Found<Self> {
        let mut steps = Vec::new();
        let mut weights = Vec::new();
        for (i, node) in root.nodes.iter().enumerate() {
            steps.push(step(node, &format!("node {i}"))?);
            let of_mesh = node.mesh.and_then(|mesh| root.meshes.get(mesh));
            weights.push(match (&node.weights, of_mesh) {
                (Some(weights), _) => weights.clone(),
                (None, Some(mesh)) => mesh.weights.clone(),
                _ => Vec::new(),
            });
        }
        Ok(Self { steps, weights })
    }

    /// How a node lies in its parent.
    pub fn place(&self, node: NodeId) -> Affine3A {
        self.steps[node.0 as usize].place()
    }

    /// Put a node somewhere else in its parent, for example to open a door.
    pub fn set_place(&mut self, node: NodeId, place: Affine3A) {
        self.steps[node.0 as usize].whole = Some(place);
    }

    /// How much each target of the shape at a node counts.
    pub fn weights(&self, node: NodeId) -> &[f32] {
        &self.weights[node.0 as usize]
    }

    /// Change how much each target counts.
    pub fn set_weights(&mut self, node: NodeId, weights: &[f32]) {
        self.weights[node.0 as usize] = weights.to_vec();
    }

    /// Something between this and another pose of the same model: this for 0, the other for 1. With it, one motion
    /// goes over into the next.
    pub fn mix(&self, other: &Self, share: f32) -> Self {
        Self {
            steps: self
                .steps
                .iter()
                .zip(&other.steps)
                .map(|(a, b)| a.mix(b, share))
                .collect(),
            weights: self
                .weights
                .iter()
                .zip(&other.weights)
                .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a + (b - a) * share).collect())
                .collect(),
        }
    }

    pub(super) fn weights_of(&self, node: usize) -> &[f32] {
        &self.weights[node]
    }

    pub(super) fn step_of(&self, node: usize) -> Affine3A {
        self.steps[node].place()
    }
}

fn step(node: &Node, place: &str) -> Found<Step> {
    let at = Vec3::from(node.translation.unwrap_or([0.0; 3]));
    let turn = Quat::from_array(node.rotation.unwrap_or([0.0, 0.0, 0.0, 1.0]));
    let scale = Vec3::from(node.scale.unwrap_or([1.0; 3]));
    let whole = node.matrix.map(|m| {
        Affine3A::from_cols(
            Vec3::new(m[0], m[1], m[2]).into(),
            Vec3::new(m[4], m[5], m[6]).into(),
            Vec3::new(m[8], m[9], m[10]).into(),
            Vec3::new(m[12], m[13], m[14]).into(),
        )
    });
    let finite = at.is_finite()
        && turn.is_finite()
        && scale.is_finite()
        && whole.is_none_or(|whole| whole.is_finite());
    if !finite {
        return broken(place, "its place isn't a number");
    }
    Ok(Step {
        at,
        turn: if turn.length_squared() > 0.0 {
            turn.normalize()
        } else {
            Quat::IDENTITY
        },
        scale,
        whole,
    })
}

/// What a track changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum What {
    At,
    Turn,
    Scale,
    Weights,
}

/// How it goes from one key to the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Between {
    Step,
    Line,
    Curve,
}

/// How one thing about one node changes.
#[derive(Clone, Debug)]
struct Track {
    node: usize,
    what: What,
    between: Between,
    times: Vec<f32>,
    values: Vec<f32>,
    wide: usize,
}

/// A motion in a [`Model`](super::Model).
#[derive(Clone, Debug)]
pub struct Motion {
    /// Its name in the file.
    pub name: String,
    /// When it ends.
    pub seconds: f32,
    tracks: Vec<Track>,
}

/// Read a motion.
pub fn read(
    root: &Root,
    data: &Data,
    index: usize,
    animation: &Animation,
    notes: &mut Notes,
) -> Found<Motion> {
    let mut tracks = Vec::new();
    let mut seconds = 0.0_f32;
    for (i, channel) in animation.channels.iter().enumerate() {
        let place = format!("motion {index}, channel {i}");
        let what = match channel.target.path.as_str() {
            "translation" => What::At,
            "rotation" => What::Turn,
            "scale" => What::Scale,
            "weights" => What::Weights,
            other => {
                let other: String = other.chars().take(40).collect();
                notes.add(format!("{place}: it moves {other:?}, which is left out"));
                continue;
            }
        };
        let Some(node) = channel.target.node else {
            continue;
        };
        let Some(moved) = root.nodes.get(node) else {
            return broken(&place, format!("there is no node {node}"));
        };
        if moved.matrix.is_some() && what != What::Weights {
            return broken(
                &place,
                format!("node {node} has a matrix, so it can't move"),
            );
        }
        let Some(keys) = animation.samplers.get(channel.sampler) else {
            return broken(&place, format!("there is no sampler {}", channel.sampler));
        };
        let between = match keys.interpolation.as_deref() {
            None | Some("LINEAR") => Between::Line,
            Some("STEP") => Between::Step,
            Some("CUBICSPLINE") => Between::Curve,
            Some(other) => {
                let other: String = other.chars().take(40).collect();
                return broken(&place, format!("there is no way {other:?} between keys"));
            }
        };
        let times = data.numbers::<1>(root, keys.input, &place)?;
        let times: Vec<f32> = times.into_iter().map(|[time]| time).collect();
        if times[0] < 0.0 || times.windows(2).any(|w| w[0] >= w[1]) {
            return broken(&place, "its times don't grow");
        }
        let (columns, values) = data.any(root, keys.output, &place)?;
        let each = if between == Between::Curve { 3 } else { 1 };
        let wide = match what {
            What::At | What::Scale => 3,
            What::Turn => 4,
            What::Weights => values.len() / (each * times.len()),
        };
        let columns_fit = columns == if what == What::Weights { 1 } else { wide };
        if !columns_fit || wide == 0 || values.len() != wide * each * times.len() {
            return broken(
                &place,
                format!("{} numbers don't fit {} keys", values.len(), times.len()),
            );
        }
        seconds = times.iter().copied().fold(seconds, f32::max);
        tracks.push(Track {
            node,
            what,
            between,
            times,
            values,
            wide,
        });
    }
    Ok(Motion {
        name: animation.name.clone(),
        seconds,
        tracks,
    })
}

impl Track {
    /// The numbers at a time.
    fn at(&self, time: f32, found: &mut Vec<f32>) {
        found.clear();
        let after = self.times.partition_point(|key| *key <= time);
        let last = self.times.len() - 1;
        let curve = self.between == Between::Curve;
        // A curve has the slope before a key, the key, and the slope after it.
        let (each, middle) = if curve { (3, 1) } else { (1, 0) };
        let key =
            |i: usize, part: usize| &self.values[(i * each + part) * self.wide..][..self.wide];
        if after == 0 || after > last || self.between == Between::Step {
            found.extend(key(after.saturating_sub(1).min(last), middle));
            return;
        }
        let before = after - 1;
        let long = self.times[after] - self.times[before];
        let share = (time - self.times[before]) / long;
        let (a, b) = (key(before, middle), key(after, middle));
        if self.what == What::Turn && !curve {
            let turn = |v: &[f32]| {
                let turn = Quat::from_slice(v);
                if turn.length_squared() > 0.0 {
                    turn.normalize()
                } else {
                    Quat::IDENTITY
                }
            };
            found.extend(turn(a).slerp(turn(b), share).to_array());
        } else if curve {
            let (s, s2, s3) = (share, share * share, share * share * share);
            let (out, into) = (key(before, 2), key(after, 0));
            found.extend((0..self.wide).map(|i| {
                (2.0 * s3 - 3.0 * s2 + 1.0) * a[i]
                    + long * (s3 - 2.0 * s2 + s) * out[i]
                    + (3.0 * s2 - 2.0 * s3) * b[i]
                    + long * (s3 - s2) * into[i]
            }));
        } else {
            found.extend(a.iter().zip(b).map(|(a, b)| a + (b - a) * share));
        }
    }
}

impl Motion {
    /// Change what this motion moves. Before its start and after its end, everything stays.
    pub(super) fn apply(&self, seconds: f32, pose: &mut Pose) {
        let seconds = if seconds.is_nan() { 0.0 } else { seconds };
        let mut found = Vec::new();
        for track in &self.tracks {
            track.at(seconds, &mut found);
            let step = &mut pose.steps[track.node];
            match track.what {
                What::At => step.at = Vec3::from_slice(&found),
                What::Scale => step.scale = Vec3::from_slice(&found),
                What::Turn => {
                    let turn = Quat::from_slice(&found);
                    if turn.length_squared() > 0.0 {
                        step.turn = turn.normalize();
                    }
                }
                What::Weights => pose.weights[track.node].clone_from(&found),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(between: Between, values: &[f32]) -> Track {
        Track {
            node: 0,
            what: What::Weights,
            between,
            times: vec![1.0, 3.0],
            values: values.to_vec(),
            wide: 1,
        }
    }

    #[test]
    fn keys_are_joined_as_they_say() {
        let line = track(Between::Line, &[2.0, 6.0]);
        let step = track(Between::Step, &[2.0, 6.0]);
        // A curve through 2 and 6 that starts flat and ends with a slope of 3.
        let curve = track(Between::Curve, &[0.0, 2.0, 0.0, 3.0, 6.0, 0.0]);
        for (time, want) in [
            (0.0, [2.0, 2.0, 2.0]),
            (1.0, [2.0, 2.0, 2.0]),
            (2.0, [4.0, 2.0, 4.0 - 0.25 * 3.0 * 1.0]),
            (3.0, [6.0, 6.0, 6.0]),
            (9.0, [6.0, 6.0, 6.0]),
        ] {
            let found = [&line, &step, &curve].map(|track| {
                let mut found = Vec::new();
                track.at(time, &mut found);
                found[0]
            });
            for (found, want) in found.iter().zip(want) {
                assert!((found - want).abs() < 1e-6, "{time}: {found} for {want}");
            }
        }
    }
}
