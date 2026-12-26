//! A device whose ray tracing hardware is turned on.
//!
//! `wgpu` counts ray queries as an experiment, and hands out the token that turns experiments on only
//! to `unsafe` code. ferron has none. `khal`, which comes with the bodies on the graphics card, makes
//! devices with that token in a safe function, so this asks it. It takes the token for shaders in
//! SPIR-V, not for rays, so a newer version may stop doing that. Then this returns an error, and
//! everything still works with [`Way::Tree`](crate::Way::Tree).

use std::process::Command;
use std::sync::PoisonError;

use khal::backend::WebGpu;

use crate::context::GPU_INIT_LOCK;
use crate::{GpuContext, GpuError, Rays, block_on};

impl GpuContext {
    /// Create a device without a window, with everything that [`Way::Hardware`](crate::Way::Hardware)
    /// needs.
    ///
    /// `khal` chooses the graphics card, and prefers fast ones. To get lavapipe instead, start the
    /// program with `VK_LOADER_DRIVERS_SELECT=*lvp*` and without OpenGL.
    ///
    /// # Errors
    ///
    /// If there is no graphics card with such hardware.
    pub fn new_headless_with_rays() -> Result<Self, GpuError> {
        let _guard = GPU_INIT_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        let limits = Rays::hardware_limits(wgpu::Limits {
            max_buffer_size: 1 << 30,
            max_storage_buffer_binding_size: 1 << 30,
            max_storage_buffers_per_shader_stage: 21,
            max_sampled_textures_per_shader_stage: 24,
            max_storage_textures_per_shader_stage: 8,
            ..Default::default()
        });
        // lavapipe takes only 128 MiB for one binding.
        let smaller = Rays::hardware_limits(wgpu::Limits {
            max_storage_buffers_per_shader_stage: 21,
            max_sampled_textures_per_shader_stage: 24,
            max_storage_textures_per_shader_stage: 8,
            ..Default::default()
        });
        let made = block_on(WebGpu::new(
            Rays::FEATURES
                | wgpu::Features::TIMESTAMP_QUERY
                | wgpu::Features::TEXTURE_COMPRESSION_BC,
            limits,
        ))
        .or_else(|_| block_on(WebGpu::new(Rays::FEATURES, smaller)))
        .map_err(|error| GpuError::Unsupported(error.to_string()))?;
        let (device, queue) = (made.device().clone(), made.queue().clone());
        // `khal` keeps its instance and adapter to itself. This finds the same card once more, to know
        // its name and formats.
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(descriptor);
        let wanted = device.adapter_info();
        let adapter = block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN))
            .into_iter()
            .find(|adapter| {
                let info = adapter.get_info();
                (info.name, info.vendor, info.device)
                    == (wanted.name.clone(), wanted.vendor, wanted.device)
            })
            .ok_or_else(|| {
                GpuError::Unsupported(format!("{} is not a Vulkan device", wanted.name))
            })?;
        Ok(Self::from_wgpu(instance, adapter, device, queue))
    }
}

/// For tests of [`GpuContext::new_headless_with_rays`], which can't be told to use lavapipe. Say
/// whether the test called `name` runs in a process that sees no other driver. If it doesn't, run it
/// again in such a process.
///
/// # Panics
///
/// If the test fails there.
pub fn on_lavapipe_alone(name: &str) -> bool {
    const ALONE: &str = "FERRON_ON_LAVAPIPE_ALONE";
    if std::env::var_os(ALONE).is_some() {
        return true;
    }
    let program = std::env::current_exe().expect("a test knows its program");
    let result = Command::new(program)
        .args([name, "--exact", "--nocapture"])
        .env(ALONE, "1")
        .env("VK_LOADER_DRIVERS_SELECT", "*lvp*")
        // Drivers for OpenGL have no such switch, and `khal` likes a real card with OpenGL better than
        // lavapipe.
        .env("__EGL_VENDOR_LIBRARY_FILENAMES", "/dev/null")
        .status()
        .expect("the test starts again");
    assert!(result.success(), "{name} failed on lavapipe");
    false
}
