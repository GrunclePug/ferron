//! GPU two-pass cached Ray-Buffer Kerr black hole pipeline + Pass 3 AgX presentation.
//!
//! - Pass 1 (`kerr_trace.wgsl`): Outgoing Cartesian KS RK4 -> split 4K-safe SoA Ray Buffers
//!   (`ray_hits`: 16 B/px + `ray_skies`: 16 B/px).
//! - Pass 2 (`kerr_shade.wgsl`): Page-Thorne disk LUT + log-XYZ CIE blackbody LUT +
//!   Jacobian-filtered sky -> `Rgba16Float` linear HDR target. Then more rays for the pixels on
//!   edges (`kerr_fine.wgsl`): images that went around the hole once more are thinner than a pixel.
//! - Pass 3 (`post_agx.wgsl`): Exposure + AgX tone mapping + debug overlays -> target texture.

use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use ferron_gpu::{GpuContext, GpuError, GpuTimers, read_buffer, read_rgba8_texture};

use crate::disk::{
    BLACKBODY_LUT_LEN, BLACKBODY_T_MAX, BLACKBODY_T_MIN, BlackbodyLut, DISK_LUT_LEN,
    build_disk_temp_lut,
};
use crate::kerr::{Camera, KerrParams};
use crate::kerr_fine::{FineGroups, KerrFine, Room};
use crate::oracle::RayStatus;

/// What the black hole renderer draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum DebugView {
    /// Physical beauty render (Exposure + AgX tone mapping).
    #[default]
    Beauty = 0,
    /// RK4 integration step-count heatmap (turbo colormap).
    StepHeatmap = 1,
    /// Relativistic redshift `g`-factor map (blue = blueshift, red = redshift).
    Redshift = 2,
    /// 4-way ray hit classification (black=Captured, gold/cyan/white=DiskHit n=0/1/2, blue=Escaped, magenta=BudgetExhausted).
    HitClass = 3,
}

/// GPU uniform block for `post_agx.wgsl` (`struct PostUniforms`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PostUniforms {
    /// x = exposure multiplier, y = max_steps_scale (for heatmap), z = reserved, w = reserved.
    params: [f32; 4],
    /// x = width, y = height, z = debug_mode, w = reserved.
    dims: [u32; 4],
}

// Layout must match the WGSL struct byte for byte.
const _: () = {
    assert!(std::mem::size_of::<PostUniforms>() == 32);
    assert!(std::mem::offset_of!(PostUniforms, params) == 0);
    assert!(std::mem::offset_of!(PostUniforms, dims) == 16);
};

/// Matches `struct TraceUniforms` in `src/shaders/kerr_rays.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct TraceUniforms {
    pub cam_pos: [f32; 4],
    pub tet_et: [f32; 4],
    pub tet_er: [f32; 4],
    pub tet_eth: [f32; 4],
    pub tet_ephi: [f32; 4],
    pub params0: [f32; 4],
    pub params1: [f32; 4],
    pub dims: [u32; 4],
}

// Layout must match the WGSL struct byte for byte.
const _: () = {
    assert!(std::mem::size_of::<TraceUniforms>() == 128);
    assert!(std::mem::offset_of!(TraceUniforms, cam_pos) == 0);
    assert!(std::mem::offset_of!(TraceUniforms, tet_et) == 16);
    assert!(std::mem::offset_of!(TraceUniforms, tet_er) == 32);
    assert!(std::mem::offset_of!(TraceUniforms, tet_eth) == 48);
    assert!(std::mem::offset_of!(TraceUniforms, tet_ephi) == 64);
    assert!(std::mem::offset_of!(TraceUniforms, params0) == 80);
    assert!(std::mem::offset_of!(TraceUniforms, params1) == 96);
    assert!(std::mem::offset_of!(TraceUniforms, dims) == 112);
};

/// Matches `struct RayHit` in `src/shaders/kerr_hit.wgsl` (16 bytes, native `u32` flags).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuRayHit {
    pub r_hit: f32,
    pub phi_hit: f32,
    pub redshift_g: f32,
    pub flags: u32,
}

/// Bytes per pixel in each of the two ray buffers.
const RAY_BYTES: u64 = size_of::<GpuRayHit>() as u64;

// Layout must match the WGSL struct byte for byte.
const _: () = {
    assert!(std::mem::size_of::<GpuRayHit>() == 16);
    assert!(std::mem::offset_of!(GpuRayHit, r_hit) == 0);
    assert!(std::mem::offset_of!(GpuRayHit, phi_hit) == 4);
    assert!(std::mem::offset_of!(GpuRayHit, redshift_g) == 8);
    assert!(std::mem::offset_of!(GpuRayHit, flags) == 12);
};

impl GpuRayHit {
    pub fn status(self) -> RayStatus {
        match self.flags & 3 {
            0 => RayStatus::Captured,
            1 => RayStatus::DiskHit,
            2 => RayStatus::Escaped,
            _ => RayStatus::BudgetExhausted,
        }
    }

    pub fn order(self) -> u32 {
        (self.flags >> 2) & 3
    }

    pub fn steps(self) -> u32 {
        self.flags >> 4
    }
}

/// Matches `struct ShadeUniforms` in `src/shaders/kerr_light.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ShadeUniforms {
    pub disk_params: [f32; 4],
    pub lut_params: [f32; 4],
    pub dims: [u32; 4],
}

// Layout must match the WGSL struct byte for byte.
const _: () = {
    assert!(std::mem::size_of::<ShadeUniforms>() == 48);
    assert!(std::mem::offset_of!(ShadeUniforms, disk_params) == 0);
    assert!(std::mem::offset_of!(ShadeUniforms, lut_params) == 16);
    assert!(std::mem::offset_of!(ShadeUniforms, dims) == 32);
};

/// Integrator and rendering settings for the black hole tracer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderSettings {
    /// Near-field radial step factor `eta_near` (inside `r <= 5M`).
    pub eta_near: f32,
    /// Far-field radial step factor `eta_far` (outside `r >= 16M`).
    pub eta_far: f32,
    /// Hard RK4 step budget per ray.
    pub max_steps: u32,
    /// Enable the equatorial Page-Thorne accretion disk.
    pub disk_enabled: bool,
    /// Peak accretion disk temperature scale in Kelvin (visible-band rendering parameter).
    pub disk_peak_temp_k: f32,
    /// Radiance exposure multiplier for Pass 2 & Pass 3.
    pub exposure: f32,
    /// Sky brightness scale.
    pub sky_intensity: f32,
    /// Active output / debug view mode.
    pub debug_view: DebugView,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            eta_near: 0.008,
            eta_far: 0.075,
            max_steps: 2048,
            disk_enabled: true,
            disk_peak_temp_k: 5_500.0,
            exposure: 1.8,
            sky_intensity: 0.35,
            debug_view: DebugView::Beauty,
        }
    }
}

/// Cache key tracking when Pass 1 (geodesic trace) must be re-dispatched.
#[derive(Debug, Clone, Copy, PartialEq)]
struct TraceCacheKey {
    width: u32,
    height: u32,
    radius_bits: u64,
    inclination_bits: u64,
    azimuth_bits: u64,
    vfov_bits: u64,
    spin_bits: u64,
    disk_outer_bits: u64,
    r_escape_bits: u64,
    eta_near_bits: u32,
    eta_far_bits: u32,
    max_steps: u32,
    disk_enabled: bool,
}

impl TraceCacheKey {
    fn from_state(
        width: u32,
        height: u32,
        camera: &Camera,
        params: &KerrParams,
        settings: &RenderSettings,
    ) -> Self {
        Self {
            width,
            height,
            radius_bits: camera.radius.to_bits(),
            inclination_bits: camera.inclination.to_bits(),
            azimuth_bits: camera.azimuth.to_bits(),
            vfov_bits: camera.vfov.to_bits(),
            spin_bits: params.spin.to_bits(),
            disk_outer_bits: params.disk_outer.to_bits(),
            r_escape_bits: params.r_escape.to_bits(),
            eta_near_bits: settings.eta_near.to_bits(),
            eta_far_bits: settings.eta_far.to_bits(),
            max_steps: settings.max_steps,
            disk_enabled: settings.disk_enabled,
        }
    }
}

/// Timing and ray statistics returned by a trace/render or benchmark run.
#[derive(Debug, Clone)]
pub struct FrameTelemetry {
    pub width: u32,
    pub height: u32,
    pub pass1_trace_ms: Option<f64>,
    pub pass2_shade_ms: Option<f64>,
    pub pass3_post_ms: Option<f64>,
    pub wall_ms: f64,
    pub rays_per_sec: f64,
    pub mean_steps: f64,
    pub p95_steps: u32,
    pub max_steps_seen: u32,
    pub simt_efficiency: f64,
    pub captured_count: u64,
    pub disk_hit_count: u64,
    pub escaped_count: u64,
    pub budget_exhausted_count: u64,
}

/// Resolution-dependent GPU buffers & bind groups (rebuilt on resize).
struct SizedResources {
    width: u32,
    height: u32,
    ray_hits_buf: wgpu::Buffer,
    ray_skies_buf: wgpu::Buffer,
    hdr_tex: wgpu::Texture,
    trace_bg: wgpu::BindGroup,
    shade_bg: wgpu::BindGroup,
    post_bg: wgpu::BindGroup,
    fine: FineGroups,
}

/// Per-frame scene parameters passed to [`BlackHolePipeline::encode_frame`].
#[derive(Debug, Clone, Copy)]
pub struct FrameView<'a> {
    pub camera: &'a Camera,
    pub params: &'a KerrParams,
    pub settings: &'a RenderSettings,
    pub display_aspect: f64,
}

/// Complete 3-pass Kerr black hole GPU pipeline.
pub struct BlackHolePipeline {
    trace_pipeline: wgpu::ComputePipeline,
    shade_pipeline: wgpu::ComputePipeline,
    post_pipeline: wgpu::RenderPipeline,
    fine: KerrFine,
    trace_bgl: wgpu::BindGroupLayout,
    shade_bgl: wgpu::BindGroupLayout,
    post_bgl: wgpu::BindGroupLayout,
    trace_uniform_buf: wgpu::Buffer,
    shade_uniform_buf: wgpu::Buffer,
    post_uniform_buf: wgpu::Buffer,
    disk_lut_buf: wgpu::Buffer,
    blackbody_lut_buf: wgpu::Buffer,
    hdr_sampler: wgpu::Sampler,
    sized: SizedResources,
    timers: Option<GpuTimers>,
    last_trace_key: Option<TraceCacheKey>,
    /// Temperature, exposure and sky of the light in the HDR target.
    last_shade_key: Option<[u32; 3]>,
    last_disk_lut_key: Option<(u64, u64)>,
}

/// What a device must support to draw `width` x `height` pixels.
///
/// To create a device for several simulations, merge their limits with
/// [`wgpu::Limits::or_better_values_from`].
pub fn required_limits(width: u32, height: u32) -> wgpu::Limits {
    let base = wgpu::Limits::downlevel_defaults();
    let largest = u64::from(width) * u64::from(height) * RAY_BYTES;
    wgpu::Limits {
        max_texture_dimension_2d: base.max_texture_dimension_2d.max(width).max(height),
        max_buffer_size: base.max_buffer_size.max(largest),
        max_storage_buffer_binding_size: base.max_storage_buffer_binding_size.max(largest),
        ..base
    }
}

impl BlackHolePipeline {
    /// Create all pipelines, static LUT buffers, and initial resolution resources.
    ///
    /// Fails if the device doesn't meet [`required_limits`].
    pub fn new(
        gpu: &GpuContext,
        width: u32,
        height: u32,
        target_format: wgpu::TextureFormat,
    ) -> Result<Self, GpuError> {
        gpu.require_limits(&required_limits(width, height))?;
        let trace_shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("kerr_trace.wgsl"),
                source: wgpu::ShaderSource::Wgsl(
                    concat!(
                        include_str!("shaders/kerr_hit.wgsl"),
                        include_str!("shaders/kerr_rays.wgsl"),
                        include_str!("shaders/kerr_trace.wgsl"),
                    )
                    .into(),
                ),
            });
        let shade_shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("kerr_shade.wgsl"),
                source: wgpu::ShaderSource::Wgsl(
                    concat!(
                        include_str!("shaders/kerr_hit.wgsl"),
                        include_str!("shaders/kerr_light.wgsl"),
                        include_str!("shaders/kerr_shade.wgsl"),
                    )
                    .into(),
                ),
            });
        let post_shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("post_agx.wgsl"),
                source: wgpu::ShaderSource::Wgsl(include_str!("shaders/post_agx.wgsl").into()),
            });

        let trace_bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("kerr-trace-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let shade_bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("kerr-shade-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });

        let post_bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("post-agx-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let trace_layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("kerr-trace-layout"),
                bind_group_layouts: &[Some(&trace_bgl)],
                immediate_size: 0,
            });
        let trace_pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("kerr-trace-pipeline"),
                layout: Some(&trace_layout),
                module: &trace_shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let shade_layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("kerr-shade-layout"),
                bind_group_layouts: &[Some(&shade_bgl)],
                immediate_size: 0,
            });
        let shade_pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("kerr-shade-pipeline"),
                layout: Some(&shade_layout),
                module: &shade_shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let post_layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("post-agx-layout"),
                bind_group_layouts: &[Some(&post_bgl)],
                immediate_size: 0,
            });
        let post_pipeline = gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("post-agx-pipeline"),
                layout: Some(&post_layout),
                vertex: wgpu::VertexState {
                    module: &post_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &post_shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });

        let trace_uniform_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trace-uniforms"),
            size: std::mem::size_of::<TraceUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shade_uniform_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shade-uniforms"),
            size: std::mem::size_of::<ShadeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let post_uniform_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("post-uniforms"),
            size: std::mem::size_of::<PostUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let init_disk_lut = vec![0.0_f32; DISK_LUT_LEN];
        let disk_lut_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("page-thorne-lut"),
                contents: bytemuck::cast_slice(&init_disk_lut),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });

        let bb_lut = BlackbodyLut::build();
        let blackbody_lut_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cie-blackbody-lut"),
                contents: bytemuck::cast_slice(&bb_lut.entries),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let hdr_sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("hdr-linear-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let fine = KerrFine::new(gpu);
        let sized = Self::create_sized(
            gpu,
            &fine,
            width.max(1),
            height.max(1),
            &trace_bgl,
            &shade_bgl,
            &post_bgl,
            &trace_uniform_buf,
            &shade_uniform_buf,
            &post_uniform_buf,
            &disk_lut_buf,
            &blackbody_lut_buf,
            &hdr_sampler,
        );
        let timers = GpuTimers::new(gpu);

        Ok(Self {
            trace_pipeline,
            shade_pipeline,
            post_pipeline,
            fine,
            trace_bgl,
            shade_bgl,
            post_bgl,
            trace_uniform_buf,
            shade_uniform_buf,
            post_uniform_buf,
            disk_lut_buf,
            blackbody_lut_buf,
            hdr_sampler,
            sized,
            timers,
            last_trace_key: None,
            last_shade_key: None,
            last_disk_lut_key: None,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper constructing resolution-dependent bind groups once"
    )]
    fn create_sized(
        gpu: &GpuContext,
        fine: &KerrFine,
        width: u32,
        height: u32,
        trace_bgl: &wgpu::BindGroupLayout,
        shade_bgl: &wgpu::BindGroupLayout,
        post_bgl: &wgpu::BindGroupLayout,
        trace_uniform_buf: &wgpu::Buffer,
        shade_uniform_buf: &wgpu::Buffer,
        post_uniform_buf: &wgpu::Buffer,
        disk_lut_buf: &wgpu::Buffer,
        blackbody_lut_buf: &wgpu::Buffer,
        hdr_sampler: &wgpu::Sampler,
    ) -> SizedResources {
        let num_pixels = u64::from(width) * u64::from(height);
        let ray_bytes = num_pixels * RAY_BYTES;

        let ray_hits_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ray-hits-soa"),
            size: ray_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let ray_skies_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ray-skies-soa"),
            size: ray_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let hdr_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hdr-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let trace_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("kerr-trace-bg"),
            layout: trace_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: trace_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ray_hits_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ray_skies_buf.as_entire_binding(),
                },
            ],
        });

        let shade_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("kerr-shade-bg"),
            layout: shade_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: shade_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ray_hits_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ray_skies_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: disk_lut_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: blackbody_lut_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&hdr_view),
                },
            ],
        });

        let post_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post-agx-bg"),
            layout: post_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: post_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(hdr_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ray_hits_buf.as_entire_binding(),
                },
            ],
        });

        let room = Room {
            trace_uniforms: trace_uniform_buf,
            shade_uniforms: shade_uniform_buf,
            ray_hits: &ray_hits_buf,
            disk_lut: disk_lut_buf,
            blackbody_lut: blackbody_lut_buf,
            hdr: &hdr_view,
        };
        let fine = fine.groups(gpu, [width, height], &room);

        SizedResources {
            width,
            height,
            ray_hits_buf,
            ray_skies_buf,
            hdr_tex,
            trace_bg,
            shade_bg,
            post_bg,
            fine,
        }
    }

    /// Resize the internal Ray Buffers and HDR texture if dimensions changed.
    ///
    /// Fails, and keeps the old size, if the device doesn't meet [`required_limits`].
    pub fn ensure_size(
        &mut self,
        gpu: &GpuContext,
        width: u32,
        height: u32,
    ) -> Result<(), GpuError> {
        let w = width.max(1);
        let h = height.max(1);
        if self.sized.width == w && self.sized.height == h {
            return Ok(());
        }
        gpu.require_limits(&required_limits(w, h))?;
        self.sized = Self::create_sized(
            gpu,
            &self.fine,
            w,
            h,
            &self.trace_bgl,
            &self.shade_bgl,
            &self.post_bgl,
            &self.trace_uniform_buf,
            &self.shade_uniform_buf,
            &self.post_uniform_buf,
            &self.disk_lut_buf,
            &self.blackbody_lut_buf,
            &self.hdr_sampler,
        );
        self.last_trace_key = None;
        Ok(())
    }

    /// The light of the last frame before Pass 3: linear Rec. 709 without an upper end, as
    /// `Rgba16Float`. It can be copied from.
    pub fn light(&self) -> &wgpu::Texture {
        &self.sized.hdr_tex
    }

    /// Force Pass 1 to re-run on the next render call.
    pub fn invalidate_cache(&mut self) {
        self.last_trace_key = None;
    }

    /// Upload Page-Thorne LUT if spin or outer disk radius changed.
    fn sync_disk_lut(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        params: &KerrParams,
    ) {
        let key = (params.spin.to_bits(), params.disk_outer.to_bits());
        if self.last_disk_lut_key == Some(key) {
            return;
        }
        let lut = build_disk_temp_lut(params.spin, params.disk_outer);
        gpu.record_write(encoder, &self.disk_lut_buf, &lut);
        self.last_disk_lut_key = Some(key);
    }

    fn write_uniforms(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        params: &KerrParams,
        settings: &RenderSettings,
        display_aspect: f64,
    ) {
        let tet = camera.zamo_tetrad(params.spin);
        let trace_u = TraceUniforms {
            cam_pos: [
                tet.pos.x as f32,
                tet.pos.y as f32,
                tet.pos.z as f32,
                params.spin as f32,
            ],
            tet_et: [
                tet.e_t.x as f32,
                tet.e_t.y as f32,
                tet.e_t.z as f32,
                tet.e_t.w as f32,
            ],
            tet_er: [
                tet.e_r.x as f32,
                tet.e_r.y as f32,
                tet.e_r.z as f32,
                tet.e_r.w as f32,
            ],
            tet_eth: [
                tet.e_theta.x as f32,
                tet.e_theta.y as f32,
                tet.e_theta.z as f32,
                tet.e_theta.w as f32,
            ],
            tet_ephi: [
                tet.e_phi.x as f32,
                tet.e_phi.y as f32,
                tet.e_phi.z as f32,
                tet.e_phi.w as f32,
            ],
            params0: [
                params.r_plus() as f32,
                params.r_isco() as f32,
                params.disk_outer as f32,
                params.r_escape as f32,
            ],
            params1: [
                libm::tan(0.5 * camera.vfov) as f32,
                display_aspect as f32,
                settings.eta_near,
                settings.eta_far,
            ],
            dims: [
                self.sized.width,
                self.sized.height,
                settings.max_steps,
                u32::from(settings.disk_enabled),
            ],
        };
        gpu.record_write(encoder, &self.trace_uniform_buf, &[trace_u]);

        let shade_u = ShadeUniforms {
            disk_params: [
                params.r_isco() as f32,
                params.disk_outer as f32,
                settings.disk_peak_temp_k,
                settings.exposure,
            ],
            lut_params: [
                libm::log(BLACKBODY_T_MIN) as f32,
                libm::log(BLACKBODY_T_MAX) as f32,
                BLACKBODY_T_MIN as f32,
                settings.sky_intensity,
            ],
            dims: [
                self.sized.width,
                self.sized.height,
                DISK_LUT_LEN as u32,
                BLACKBODY_LUT_LEN as u32,
            ],
        };
        gpu.record_write(encoder, &self.shade_uniform_buf, &[shade_u]);

        let post_u = PostUniforms {
            params: [1.0, (settings.max_steps as f32) * 0.5, 0.0, 0.0],
            dims: [
                self.sized.width,
                self.sized.height,
                settings.debug_view as u32,
                0,
            ],
        };
        gpu.record_write(encoder, &self.post_uniform_buf, &[post_u]);
    }

    /// Encode Pass 1 (only when cache invalidated), Pass 2 (shading, only when its light
    /// changed), and Pass 3 (post -> `target_view`).
    ///
    /// Returns `true` if Pass 1 (geodesic trace) was dispatched on this frame.
    pub fn encode_frame(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        view: FrameView<'_>,
        record_timestamps: bool,
    ) -> bool {
        self.sync_disk_lut(gpu, encoder, view.params);
        self.write_uniforms(
            gpu,
            encoder,
            view.camera,
            view.params,
            view.settings,
            view.display_aspect,
        );

        let key = TraceCacheKey::from_state(
            self.sized.width,
            self.sized.height,
            view.camera,
            view.params,
            view.settings,
        );
        let need_trace = self.last_trace_key != Some(key);
        let wg_x = self.sized.width.div_ceil(8);
        let wg_y = self.sized.height.div_ceil(8);

        if need_trace {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass1-kerr-trace"),
                timestamp_writes: if record_timestamps {
                    self.timers.as_ref().map(|t| t.compute_writes(0))
                } else {
                    None
                },
            });
            pass.set_pipeline(&self.trace_pipeline);
            pass.set_bind_group(0, &self.sized.trace_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
            self.last_trace_key = Some(key);
        }

        // The same light again would only cost time.
        let settings = view.settings;
        let shade_key = [
            settings.disk_peak_temp_k,
            settings.exposure,
            settings.sky_intensity,
        ]
        .map(f32::to_bits);
        if need_trace || self.last_shade_key != Some(shade_key) {
            self.last_shade_key = Some(shade_key);
            self.fine.prepare(gpu, encoder, &self.sized.fine);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass2-kerr-shade"),
                timestamp_writes: if record_timestamps {
                    self.timers.as_ref().map(|t| t.compute_writes(1))
                } else {
                    None
                },
            });
            pass.set_pipeline(&self.shade_pipeline);
            pass.set_bind_group(0, &self.sized.shade_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
            self.fine.draw(&mut pass, &self.sized.fine);
        }

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pass3-post-agx"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: if record_timestamps {
                    self.timers.as_ref().map(|t| t.render_writes(2))
                } else {
                    None
                },
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.post_pipeline);
            pass.set_bind_group(0, &self.sized.post_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        if record_timestamps && let Some(timers) = &self.timers {
            timers.resolve(encoder, GpuTimers::SLOTS);
        }

        need_trace
    }

    /// Run Pass 1 headlessly and read back the linear `ray_hits` and `ray_skies` buffers
    /// for cross-formulation physics verification against the CPU `f64` oracle.
    pub fn trace_and_readback(
        &mut self,
        gpu: &GpuContext,
        camera: &Camera,
        params: &KerrParams,
        settings: &RenderSettings,
    ) -> Result<(Vec<GpuRayHit>, Vec<[f32; 4]>), GpuError> {
        let aspect = f64::from(self.sized.width) / f64::from(self.sized.height);
        self.last_trace_key = None;

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("trace-readback-encoder"),
            });
        self.write_uniforms(gpu, &mut encoder, camera, params, settings, aspect);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass1-verify"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.trace_pipeline);
            pass.set_bind_group(0, &self.sized.trace_bg, &[]);
            pass.dispatch_workgroups(
                self.sized.width.div_ceil(8),
                self.sized.height.div_ceil(8),
                1,
            );
        }
        gpu.queue.submit(Some(encoder.finish()));

        let hits = self.read_ray_hits(gpu)?;
        let skies = read_buffer(gpu, &self.sized.ray_skies_buf, hits.len())?;
        Ok((hits, skies))
    }

    fn read_ray_hits(&self, gpu: &GpuContext) -> Result<Vec<GpuRayHit>, GpuError> {
        let pixels = self.sized.width as usize * self.sized.height as usize;
        read_buffer(gpu, &self.sized.ray_hits_buf, pixels)
    }

    /// Render a complete headless frame (Pass 1 + Pass 2 + Pass 3), returning RGBA8 pixels
    /// and GPU/ray telemetry.
    #[expect(
        clippy::disallowed_methods,
        reason = "wall-clock frame timing for benchmark telemetry; never feeds simulation state"
    )]
    pub fn render_headless(
        &mut self,
        gpu: &GpuContext,
        camera: &Camera,
        params: &KerrParams,
        settings: &RenderSettings,
        collect_ray_stats: bool,
    ) -> Result<(Vec<u8>, FrameTelemetry), GpuError> {
        let w = self.sized.width;
        let h = self.sized.height;
        let aspect = f64::from(w) / f64::from(h);

        let out_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("headless-out-rgba8"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        self.invalidate_cache();
        let start = Instant::now();
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("headless-frame-encoder"),
            });
        self.encode_frame(
            gpu,
            &mut encoder,
            &out_view,
            FrameView {
                camera,
                params,
                settings,
                display_aspect: aspect,
            },
            true,
        );
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle()?;
        let wall_ms = start.elapsed().as_secs_f64() * 1000.0;

        let pass_ms = if let Some(timers) = &self.timers {
            Some(timers.read_pass_ms(gpu, 3)?)
        } else {
            None
        };

        let rgba = read_rgba8_texture(gpu, &out_tex, w, h)?;

        let (mean_steps, p95_steps, max_steps_seen, simt_eff, counts) = if collect_ray_stats {
            let hits = self.read_ray_hits(gpu)?;
            compute_ray_stats(&hits, w, h)
        } else {
            (0.0, 0, 0, 0.0, [0; 4])
        };

        let pass1_ms = pass_ms.as_ref().map(|v| v[0]);
        let trace_sec = pass1_ms.unwrap_or(wall_ms) * 1e-3;
        let rays_per_sec = if trace_sec > 0.0 {
            (f64::from(w) * f64::from(h)) / trace_sec
        } else {
            0.0
        };

        let telemetry = FrameTelemetry {
            width: w,
            height: h,
            pass1_trace_ms: pass1_ms,
            pass2_shade_ms: pass_ms.as_ref().map(|v| v[1]),
            pass3_post_ms: pass_ms.as_ref().map(|v| v[2]),
            wall_ms,
            rays_per_sec,
            mean_steps,
            p95_steps,
            max_steps_seen,
            simt_efficiency: simt_eff,
            captured_count: counts[0],
            disk_hit_count: counts[1],
            escaped_count: counts[2],
            budget_exhausted_count: counts[3],
        };

        Ok((rgba, telemetry))
    }

    /// Run a multi-iteration headless GPU benchmark (Pass 1 + Pass 2 + Pass 3), returning
    /// median pass timings plus exact ray statistics.
    #[expect(
        clippy::disallowed_methods,
        reason = "wall-clock frame timing for benchmark telemetry; never feeds simulation state"
    )]
    pub fn benchmark(
        &mut self,
        gpu: &GpuContext,
        camera: &Camera,
        params: &KerrParams,
        settings: &RenderSettings,
        warmup_iters: usize,
        measure_iters: usize,
    ) -> Result<FrameTelemetry, GpuError> {
        let w = self.sized.width;
        let h = self.sized.height;
        let aspect = f64::from(w) / f64::from(h);

        let out_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bench-out-rgba8"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        for _ in 0..warmup_iters {
            self.invalidate_cache();
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("bench-warmup"),
                });
            self.encode_frame(
                gpu,
                &mut enc,
                &out_view,
                FrameView {
                    camera,
                    params,
                    settings,
                    display_aspect: aspect,
                },
                false,
            );
            gpu.queue.submit(Some(enc.finish()));
            gpu.wait_idle()?;
        }

        let mut p1_samples = Vec::with_capacity(measure_iters);
        let mut p2_samples = Vec::with_capacity(measure_iters);
        let mut p3_samples = Vec::with_capacity(measure_iters);
        let mut wall_samples = Vec::with_capacity(measure_iters);

        for _ in 0..measure_iters.max(1) {
            self.invalidate_cache();
            let start = Instant::now();
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("bench-measure"),
                });
            self.encode_frame(
                gpu,
                &mut enc,
                &out_view,
                FrameView {
                    camera,
                    params,
                    settings,
                    display_aspect: aspect,
                },
                true,
            );
            gpu.queue.submit(Some(enc.finish()));
            gpu.wait_idle()?;
            wall_samples.push(start.elapsed().as_secs_f64() * 1000.0);

            if let Some(timers) = &self.timers {
                let ms = timers.read_pass_ms(gpu, 3)?;
                p1_samples.push(ms[0]);
                p2_samples.push(ms[1]);
                p3_samples.push(ms[2]);
            }
        }

        // Read back ray hits once for step & classification telemetry.
        let hits = self.read_ray_hits(gpu)?;
        let (mean_steps, p95_steps, max_steps_seen, simt_eff, counts) =
            compute_ray_stats(&hits, w, h);

        let med_wall = median(&mut wall_samples);
        let med_p1 = (!p1_samples.is_empty()).then(|| median(&mut p1_samples));
        let med_p2 = (!p2_samples.is_empty()).then(|| median(&mut p2_samples));
        let med_p3 = (!p3_samples.is_empty()).then(|| median(&mut p3_samples));
        let trace_sec = med_p1.unwrap_or(med_wall) * 1e-3;

        Ok(FrameTelemetry {
            width: w,
            height: h,
            pass1_trace_ms: med_p1,
            pass2_shade_ms: med_p2,
            pass3_post_ms: med_p3,
            wall_ms: med_wall,
            rays_per_sec: if trace_sec > 0.0 {
                (f64::from(w) * f64::from(h)) / trace_sec
            } else {
                0.0
            },
            mean_steps,
            p95_steps,
            max_steps_seen,
            simt_efficiency: simt_eff,
            captured_count: counts[0],
            disk_hit_count: counts[1],
            escaped_count: counts[2],
            budget_exhausted_count: counts[3],
        })
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    }
}

fn compute_ray_stats(
    hits: &[GpuRayHit],
    width: u32,
    height: u32,
) -> (f64, u32, u32, f64, [u64; 4]) {
    let mut counts = [0_u64; 4];
    let mut steps_vec = Vec::with_capacity(hits.len());
    let mut sum_steps = 0_u64;
    let mut max_steps = 0_u32;

    for hit in hits {
        let s = hit.steps();
        sum_steps += u64::from(s);
        max_steps = max_steps.max(s);
        steps_vec.push(s);
        counts[(hit.flags & 3) as usize] += 1;
    }

    steps_vec.sort_unstable();
    let p95 = steps_vec
        .get(((steps_vec.len() as f64) * 0.95) as usize)
        .copied()
        .unwrap_or(0);
    let mean_steps = if hits.is_empty() {
        0.0
    } else {
        (sum_steps as f64) / (hits.len() as f64)
    };

    // Estimate 8x8 tile SIMT efficiency: sum(steps) / sum(tile_size * tile_max_steps).
    let w = width as usize;
    let h = height as usize;
    let mut tile_work_denom = 0_u64;
    for ty in (0..h).step_by(8) {
        let y_end = (ty + 8).min(h);
        for tx in (0..w).step_by(8) {
            let x_end = (tx + 8).min(w);
            let mut tile_max = 0_u32;
            let mut tile_px = 0_u64;
            for y in ty..y_end {
                for x in tx..x_end {
                    tile_max = tile_max.max(hits[y * w + x].steps());
                    tile_px += 1;
                }
            }
            tile_work_denom += tile_px * u64::from(tile_max);
        }
    }
    let simt_eff = if tile_work_denom > 0 {
        (sum_steps as f64) / (tile_work_denom as f64)
    } else {
        0.0
    };

    (mean_steps, p95, max_steps, simt_eff, counts)
}

#[cfg(test)]
mod tests {
    use ferron_gpu::read_float_texture;

    use super::*;

    /// All light of a picture without stars, in linear light.
    fn light(gpu: &GpuContext, spin: f64, size: [u32; 2]) -> (Vec<f64>, Vec<GpuRayHit>) {
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let mut pipeline =
            BlackHolePipeline::new(gpu, size[0], size[1], format).expect("the size is fine");
        let settings = RenderSettings {
            sky_intensity: 0.0,
            ..RenderSettings::default()
        };
        let params = KerrParams::new(spin, 16.0, 1000.0);
        pipeline
            .render_headless(gpu, &Camera::default(), &params, &settings, false)
            .expect("the device works");
        let light = read_float_texture(gpu, pipeline.light()).expect("the device works");
        let hits = pipeline.read_ray_hits(gpu).expect("the device works");
        (
            light.iter().map(|pixel| f64::from(pixel[1])).collect(),
            hits,
        )
    }

    /// Pixels on the edge of the shadow have the light that a picture with 64 times the pixels has
    /// there: the ring of light that went around once more has no gaps, and no bright dots. With one
    /// ray for each pixel they would be off by 1.3e-2 without spin, and the worst by a quarter.
    #[test]
    fn the_thin_ring_is_closed() {
        const FINER: usize = 8;
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        for spin in [0.9, 0.0] {
            let [width, height] = [480, 272];
            let (light, hits) = light(&gpu, spin, [width, height]);
            let fine = [width, height].map(|side| side * FINER as u32);
            let (reference, _) = self::light(&gpu, spin, fine);
            let [width, height] = [width, height].map(|side| side as usize);
            let mean = |x: usize, y: usize| -> f64 {
                let rows = FINER * y..FINER * (y + 1);
                let row = |row: usize| FINER * (row * width + x)..FINER * (row * width + x + 1);
                let sum: f64 = rows.flat_map(row).map(|index| reference[index]).sum();
                sum / (FINER * FINER) as f64
            };
            let dark = |x: usize, y: usize| hits[y * width + x].status() == RayStatus::Captured;
            let most = reference.iter().copied().fold(0.0, f64::max);
            let (mut pixels, mut off, mut worst) = (0, 0.0, 0.0_f64);
            for y in 1..height - 1 {
                for x in 1..width - 1 {
                    let around = [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)];
                    if around
                        .iter()
                        .all(|&(near, row)| dark(near, row) == dark(x, y))
                    {
                        continue;
                    }
                    let apart = (light[y * width + x] - mean(x, y)).abs() / most;
                    pixels += 1;
                    off += apart;
                    worst = worst.max(apart);
                }
            }
            let off = off / f64::from(pixels);
            println!("spin {spin}: {pixels} pixels are off by {off:.1e}, the worst by {worst:.1e}");
            assert!(pixels > 400 && off < 2e-3 && worst < 0.02);
        }
    }
}
