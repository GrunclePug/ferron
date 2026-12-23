//! What the pipeline draws: a plain description of one picture, which any program can fill in.

use crate::scene::{GpuEmitter, OptCircle, OptSegment, PhysicsKind};

/// A black hole that bends light in an otherwise flat scene.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lens {
    /// Position in world units.
    pub pos: [f32; 2],
    /// Mass in world units (half the Schwarzschild radius).
    pub mass: f32,
}

/// One picture for [`PhotonPipeline`](crate::gpu_sim::PhotonPipeline) to draw.
#[derive(Debug, Clone)]
pub struct PhotonFrame {
    /// How light travels between surfaces.
    pub physics: PhysicsKind,
    /// World position at the middle of the picture.
    pub view_center: [f32; 2],
    /// World distance from the middle to the top edge.
    pub view_half_height: f32,
    /// Light sources. Only the first [`MAX_EMITTERS`](crate::scene::MAX_EMITTERS) are used.
    pub emitters: Vec<GpuEmitter>,
    /// Straight surfaces.
    pub segments: Vec<OptSegment>,
    /// Round surfaces.
    pub circles: Vec<OptCircle>,
    /// Black hole bending light on its way.
    pub lens: Option<Lens>,
    /// Spin of the central black hole, for [`PhysicsKind::Kerr`].
    pub spin: f32,
    /// Strength of the graded-index field.
    pub grin_strength: f32,
    /// Multiplier on how much glass spreads colours.
    pub dispersion_scale: f32,
    /// Multiplier on the distance light moves per substep, so it crosses scenes of different
    /// sizes at a similar visual speed.
    pub step_scale: f32,
    /// Mean distance in pixels between the points where a light path is drawn once a still
    /// picture has settled. Smaller is smoother and slower.
    pub splat_stride: f32,
    /// Brightness when light builds up over many frames.
    pub steady_gain: f32,
    /// Brightness when a pulse of light flies through.
    pub pulse_gain: f32,
}
