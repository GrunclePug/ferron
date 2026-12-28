//! Creating a GPU device, or wrapping one that already exists.

use std::future::Future;
use std::ops::Range;
use std::pin::pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};
use std::time::Duration;

use bytemuck::Pod;
use wgpu::util::DeviceExt as _;

use crate::{GpuError, Rays};

/// Serializes Vulkan instance, adapter, and device creation across the process.
///
/// Vulkan drivers (lavapipe included) are not robust against concurrent instance and
/// device creation, which parallel `cargo test` threads would otherwise perform.
/// `Mutex::new` is `const`, so a plain `static` needs no `LazyLock`.
pub(crate) static GPU_INIT_LOCK: Mutex<()> = Mutex::new(());

/// How long [`GpuContext::wait_idle`] waits for a graphics card before it reports an error.
///
/// For a processor that draws in place of one, it is three times as long. That can't get lost, but it translates shaders
/// while something waits for it. The ones for light in fog and near fire take 7 minutes if four programs do that at once on
/// two cores.
pub const LONGEST_WAIT: Duration = Duration::from_secs(600);

/// Substring of the Mesa lavapipe adapter name (`llvmpipe (LLVM ...)`).
const SOFTWARE_ADAPTER_NAME: &str = "llvmpipe";

/// Minimal zero-dependency `block_on` for synchronous `wgpu` initialization.
pub fn block_on<F: Future>(future: F) -> F::Output {
    struct ThreadWaker(Thread);
    impl Wake for ThreadWaker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }

    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(future);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => return out,
            Poll::Pending => thread::park(),
        }
    }
}

/// A device as `wgpu` makes it.
pub fn plain_device(
    adapter: &wgpu::Adapter,
    descriptor: &wgpu::DeviceDescriptor<'_>,
) -> Result<(wgpu::Device, wgpu::Queue), GpuError> {
    Ok(block_on(adapter.request_device(descriptor))?)
}

/// What `wgpu` wants to see before it gives out ray tracing hardware, which it still counts as an
/// experiment. The only other `unsafe` code of ferron is in [`GpuContext::shader`].
#[expect(unsafe_code, reason = "wgpu has no other way to ray tracing hardware")]
fn experiments() -> wgpu::ExperimentalFeatures {
    // SAFETY: This only says that one knows that experiments may have mistakes. The only one that ferron asks
    // for is `Rays::FEATURES`. Its rays are checked against trying every triangle, and its structures are built
    // from buffers whose sizes and numbers `Rays` has checked.
    unsafe { wgpu::ExperimentalFeatures::enabled() }
}

/// Shared GPU device, queue, and adapter capability metadata. Clones share all of it.
#[derive(Clone)]
pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_info: wgpu::AdapterInfo,
    pub has_timestamps: bool,
    pub timestamp_period_ns: f32,
}

impl GpuContext {
    /// Create a headless Vulkan `wgpu` context.
    ///
    /// When `force_fallback` is `true`, selects the Mesa lavapipe (`llvmpipe`) software
    /// adapter explicitly and fails if it is not installed. Its rays go through the tree of
    /// [`Way::Tree`](crate::Way::Tree), as on a card without hardware for them.
    pub fn new_headless(force_fallback: bool) -> Result<Self, GpuError> {
        Self::headless(force_fallback, !force_fallback)
    }

    /// The same, but fail if the device can't have [`Way::Hardware`](crate::Way::Hardware). lavapipe can.
    pub fn new_headless_with_rays(force_fallback: bool) -> Result<Self, GpuError> {
        let gpu = Self::headless(force_fallback, true)?;
        if gpu.device.features().contains(Rays::FEATURES) {
            Ok(gpu)
        } else {
            let name = gpu.adapter_info.name;
            Err(GpuError::Unsupported(format!("{name} can't trace rays")))
        }
    }

    fn headless(force_fallback: bool, rays: bool) -> Result<Self, GpuError> {
        let _guard = GPU_INIT_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::VULKAN;
        // Without a window, no debugger shows the names of command buffers. For each of them, the Vulkan loader looks
        // through the devices of all threads, and version 1.4.341 (Ubuntu 26.04) crashes if another thread drops its
        // own meanwhile, as tests do. KhronosGroup/Vulkan-Loader#1866 fixed that.
        desc.flags.remove(wgpu::InstanceFlags::DEBUG);
        let instance = wgpu::Instance::new(desc);
        Self::from_instance(instance, None, force_fallback, rays, plain_device)
    }

    /// Create a Vulkan `wgpu` context compatible with an existing window surface.
    ///
    /// When `force_fallback` is `true`, selects the lavapipe software adapter as in
    /// [`GpuContext::new_headless`].
    pub fn new_for_surface(
        instance: wgpu::Instance,
        surface: &wgpu::Surface<'_>,
        force_fallback: bool,
    ) -> Result<Self, GpuError> {
        let _guard = GPU_INIT_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        let rays = !force_fallback;
        Self::from_instance(instance, Some(surface), force_fallback, rays, plain_device)
    }

    /// The same with a device that `request` makes from the description, for libraries that turn on
    /// more of the driver than `wgpu` does. If the card has ray tracing hardware, the description asks
    /// for it. Without a `surface` it can't draw to windows.
    pub fn new_with_device(
        instance: wgpu::Instance,
        surface: Option<&wgpu::Surface<'_>>,
        request: impl FnOnce(
            &wgpu::Adapter,
            &wgpu::DeviceDescriptor<'_>,
        ) -> Result<(wgpu::Device, wgpu::Queue), GpuError>,
    ) -> Result<Self, GpuError> {
        let _guard = GPU_INIT_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        Self::from_instance(instance, surface, false, true, request)
    }

    /// Pick the Mesa lavapipe adapter by name, log its Mesa version, and fail if absent.
    fn software_adapter(
        instance: &wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<wgpu::Adapter, GpuError> {
        let adapters = block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
        let mut seen = Vec::with_capacity(adapters.len());
        for adapter in adapters {
            let info = adapter.get_info();
            let supported = compatible_surface.is_none_or(|s| adapter.is_surface_supported(s));
            if info.device_type == wgpu::DeviceType::Cpu
                && info.name.contains(SOFTWARE_ADAPTER_NAME)
                && supported
            {
                log::info!(
                    "software adapter: {} (driver {}, {})",
                    info.name,
                    info.driver,
                    info.driver_info
                );
                return Ok(adapter);
            }
            seen.push(format!("{} ({:?})", info.name, info.device_type));
        }
        Err(GpuError::NoSoftwareAdapter {
            found: seen.join(", "),
        })
    }

    fn from_instance(
        instance: wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
        force_fallback: bool,
        rays: bool,
        request: impl FnOnce(
            &wgpu::Adapter,
            &wgpu::DeviceDescriptor<'_>,
        ) -> Result<(wgpu::Device, wgpu::Queue), GpuError>,
    ) -> Result<Self, GpuError> {
        let adapter = if force_fallback {
            Self::software_adapter(&instance, compatible_surface)?
        } else {
            block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface,
                apply_limit_buckets: false,
            }))?
        };

        // Timestamps are only used for profiling, rays also work without hardware, and pictures without
        // being packed, so take them if they're there.
        let mut wanted = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TEXTURE_COMPRESSION_BC;
        if rays {
            wanted |= Rays::FEATURES;
        }
        let required_features = adapter.features() & wanted;

        // Up to 1 GiB, for the rays of a picture in 4K and the contacts of 50,000 bodies.
        const LARGEST: u64 = 1 << 30;
        // For light in games, which comes with 25 buffers, and pictures in fifteen sizes and formats.
        const BUFFERS: u32 = 25;
        const PICTURES: u32 = 25;
        let adapter_limits = adapter.limits();
        let required_limits = wgpu::Limits {
            max_buffer_size: adapter_limits.max_buffer_size.min(LARGEST),
            max_storage_buffer_binding_size: adapter_limits
                .max_storage_buffer_binding_size
                .min(LARGEST),
            max_texture_dimension_2d: adapter_limits.max_texture_dimension_2d.min(8192),
            max_storage_buffers_per_shader_stage: adapter_limits
                .max_storage_buffers_per_shader_stage
                .min(BUFFERS),
            max_sampled_textures_per_shader_stage: adapter_limits
                .max_sampled_textures_per_shader_stage
                .min(PICTURES),
            max_storage_textures_per_shader_stage: adapter_limits
                .max_storage_textures_per_shader_stage
                .min(8),
            ..Default::default()
        };
        let (required_limits, experimental_features) = if required_features.contains(Rays::FEATURES)
        {
            (Rays::hardware_limits(required_limits), experiments())
        } else {
            (required_limits, wgpu::ExperimentalFeatures::disabled())
        };

        let descriptor = wgpu::DeviceDescriptor {
            label: Some("ferron-device"),
            required_features,
            required_limits,
            experimental_features,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        };
        let (device, queue) = request(&adapter, &descriptor)?;

        let gpu = Self::from_wgpu(instance, adapter, device, queue);
        log::info!(
            "GPU adapter: {} ({:?}, {:?}), timestamps={}",
            gpu.adapter_info.name,
            gpu.adapter_info.device_type,
            gpu.adapter_info.backend,
            gpu.has_timestamps
        );
        Ok(gpu)
    }

    /// Use a device that another program created.
    ///
    /// The handles are reference counted, so the program keeps using its own. Only features
    /// that were enabled on `device` are used, whatever else `adapter` supports.
    pub fn from_wgpu(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> Self {
        Self {
            adapter_info: adapter.get_info(),
            has_timestamps: device.features().contains(wgpu::Features::TIMESTAMP_QUERY),
            timestamp_period_ns: queue.get_timestamp_period(),
            instance,
            adapter,
            device,
            queue,
        }
    }

    /// Check that the device was created with at least `limits`.
    pub fn require_limits(&self, limits: &wgpu::Limits) -> Result<(), GpuError> {
        let mut missing = Vec::new();
        limits.check_limits_with_fail_fn(&self.device.limits(), false, |name, need, have| {
            missing.push(format!("{name} is {have}, needs {need}"));
        });
        if missing.is_empty() {
            Ok(())
        } else {
            Err(GpuError::Unsupported(missing.join("; ")))
        }
    }

    /// Record a copy of `data` into `target`, so work recorded after it in `encoder` sees the
    /// new contents.
    ///
    /// `Queue::write_buffer` takes effect before the whole submission instead, so of two writes
    /// to one buffer only the last would ever be seen. `target` needs `COPY_DST`.
    pub fn record_write<T: Pod>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::Buffer,
        data: &[T],
    ) {
        self.record_write_at(encoder, target, 0, data);
    }

    /// The same as [`GpuContext::record_write`], but into the part of `target` that starts after
    /// `first` values.
    pub fn record_write_at<T: Pod>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::Buffer,
        first: usize,
        data: &[T],
    ) {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        if bytes.is_empty() {
            return;
        }
        let upload = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("upload"),
                contents: bytes,
                usage: wgpu::BufferUsages::COPY_SRC,
            });
        let start = (first * size_of::<T>()) as u64;
        encoder.copy_buffer_to_buffer(&upload, 0, target, start, bytes.len() as u64);
    }

    /// Record that some of the values in `target` get what `all` has at the same places. `changed` has
    /// the numbers of these, in any order. Those that are close to each other go in one piece, so a few
    /// changes among many values stay cheap.
    ///
    /// # Panics
    ///
    /// If `all` doesn't have one of them.
    pub fn record_write_some<T: Pod>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::Buffer,
        all: &[T],
        changed: &mut Vec<u32>,
    ) {
        /// A copy costs about as much time as so many bytes.
        const GAP: usize = 4096;
        changed.sort_unstable();
        changed.dedup();
        let gap = (GAP / size_of::<T>()).max(1);
        let mut pieces: Vec<Range<usize>> = vec![];
        for &number in changed.iter() {
            let number = number as usize;
            match pieces.last_mut() {
                Some(last) if number < last.end + gap => last.end = number + 1,
                _ => pieces.push(number..number + 1),
            }
        }
        let count: usize = pieces.iter().map(Range::len).sum();
        if count == 0 {
            return;
        }
        let upload = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("upload"),
            size: (count * size_of::<T>()) as u64,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        let mut from = 0;
        {
            let mut bytes = upload
                .slice(..)
                .get_mapped_range_mut()
                .expect("it was made mapped");
            for piece in &pieces {
                let part: &[u8] = bytemuck::cast_slice(&all[piece.clone()]);
                bytes.slice(from..from + part.len()).copy_from_slice(part);
                from += part.len();
            }
        }
        upload.unmap();
        from = 0;
        for piece in pieces {
            let length = piece.len() * size_of::<T>();
            encoder.copy_buffer_to_buffer(
                &upload,
                from as u64,
                target,
                (piece.start * size_of::<T>()) as u64,
                length as u64,
            );
            from += length;
        }
    }

    /// Make room for `bytes` in a storage buffer. If it is too small, this records a copy into a new one
    /// that takes its place, and returns `true`: bind groups with the old one have to be made again. The
    /// buffer needs `COPY_SRC` and `COPY_DST`.
    ///
    /// # Errors
    ///
    /// If shaders on this device can't use so many bytes at once.
    pub fn make_room(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        buffer: &mut wgpu::Buffer,
        bytes: u64,
    ) -> Result<bool, GpuError> {
        if bytes <= buffer.size() {
            return Ok(false);
        }
        let limits = self.device.limits();
        let most = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if bytes > most {
            return Err(GpuError::Unsupported(format!(
                "a buffer needs {bytes} bytes, but its shaders can use up to {most}"
            )));
        }
        // Some more, so that this doesn't happen again soon.
        let new = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("larger"),
            size: (bytes + bytes / 2).next_multiple_of(256).min(most / 4 * 4),
            usage: buffer.usage(),
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(buffer, 0, &new, 0, buffer.size());
        *buffer = new;
        Ok(true)
    }

    /// Block until all submitted GPU work on this device has finished.
    ///
    /// Gives up with [`GpuError::Wait`] after [`LONGEST_WAIT`], because a driver that lost the
    /// graphics card doesn't always say so.
    pub fn wait_idle(&self) -> Result<(), GpuError> {
        let is_card = self.adapter.get_info().device_type != wgpu::DeviceType::Cpu;
        self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(LONGEST_WAIT * if is_card { 1 } else { 3 }),
        })?;
        Ok(())
    }
}
