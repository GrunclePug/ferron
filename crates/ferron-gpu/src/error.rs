use thiserror::Error;

/// Anything that can go wrong while setting up or reading from the GPU.
#[derive(Debug, Error)]
pub enum GpuError {
    /// Lavapipe was asked for but isn't installed, or can't draw to the given window.
    #[error("software Vulkan adapter (Mesa lavapipe) not found; found: [{found}]")]
    NoSoftwareAdapter {
        /// The adapters that are present.
        found: String,
    },
    /// No Vulkan adapter is available.
    #[error("no Vulkan GPU found")]
    Adapter(#[from] wgpu::RequestAdapterError),
    /// The driver refused to create a device.
    #[error("create GPU device")]
    Device(#[from] wgpu::RequestDeviceError),
    /// The device was created without something a simulation needs.
    #[error("GPU device doesn't meet a requirement: {0}")]
    Unsupported(String),
    /// Waiting for submitted work failed.
    #[error("wait for the GPU")]
    Wait(#[from] wgpu::PollError),
    /// Copying results back to the CPU failed.
    #[error("read GPU memory: {0}")]
    Read(String),
}
