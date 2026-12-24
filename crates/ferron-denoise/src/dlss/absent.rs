//! Without NVIDIA's library.

use std::convert::Infallible;

use ferron_gpu::{GpuContext, GpuError, plain_device};

use super::{Colours, Quality};
use crate::Frame;

/// An instance on the way to a device.
pub struct Opening {
    instance: wgpu::Instance,
}

impl Opening {
    /// Make the instance.
    pub fn new(descriptor: wgpu::InstanceDescriptor) -> Self {
        Self {
            instance: wgpu::Instance::new(descriptor),
        }
    }

    /// To make a surface with.
    pub fn instance(&self) -> &wgpu::Instance {
        &self.instance
    }

    /// Choose a graphics card and make a device. The second value is always `None`, because this
    /// was built without the feature `dlss`.
    ///
    /// # Errors
    ///
    /// The same as for [`GpuContext::new_for_surface`].
    pub fn open(
        self,
        surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<(GpuContext, Option<Dlss>), GpuError> {
        let gpu = GpuContext::new_with_device(self.instance, surface, plain_device)?;
        Ok((gpu, None))
    }
}

/// NVIDIA's library at work on a device. There is none without the feature `dlss`.
#[derive(Clone)]
pub struct Dlss(Infallible);

/// Turns noisy pictures into clear ones with DLSS. There is none without the feature `dlss`.
pub struct RayReconstruction(Infallible);

impl RayReconstruction {
    /// Prepare for pictures of `output` pixels.
    ///
    /// # Errors
    ///
    /// None, because it can't be called.
    pub fn new(
        _: &GpuContext,
        dlss: &Dlss,
        _: Colours,
        _: Quality,
        _: [u32; 2],
    ) -> Result<Self, GpuError> {
        match dlss.0 {}
    }

    /// Pixels that come in, and that go out.
    pub fn sizes(&self) -> [[u32; 2]; 2] {
        match self.0 {}
    }

    /// Forget the pictures so far.
    pub fn cut(&mut self) {
        match self.0 {}
    }

    /// The clear picture.
    pub fn picture(&self) -> &wgpu::Texture {
        match self.0 {}
    }

    /// Make the next picture.
    ///
    /// # Errors
    ///
    /// None, because it can't be called.
    pub fn run(
        &mut self,
        _: &GpuContext,
        _: &mut wgpu::CommandEncoder,
        _: &Frame,
    ) -> Result<(), GpuError> {
        match self.0 {}
    }
}
