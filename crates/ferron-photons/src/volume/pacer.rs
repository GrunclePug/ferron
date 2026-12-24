//! Cuts the work of a [`Tracer`] into pieces that take a set time.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use ferron_gpu::{GpuContext, GpuError, read_mapped};

use super::tracer::{Slice, Tracer};

/// Paths in the first piece, before anything is known about the speed.
const FIRST: u32 = 2048;
/// Paths in every piece on a device without time stamps.
const BLIND: u32 = 8192;

/// Records as many paths at a time as the graphics card follows in a set time.
///
/// While a graphics card works on one submission, nothing else can use it, and it drives the
/// desktop too. If one takes seconds, the driver stops the program. So this starts with few
/// paths, measures with the clock of the graphics card how long they take, and goes up by at
/// most a factor of two each time.
pub struct Pacer {
    milliseconds: f64,
    clock: Option<Clock>,
    /// Paths in the next piece, from the lamps and from the eye.
    paths: [u32; 2],
    /// Longest piece so far, in milliseconds.
    longest: f64,
}

/// Time stamps before and after a piece.
struct Clock {
    queries: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    readable: wgpu::Buffer,
    state: State,
    period: f64,
}

/// What happens to the time stamps of a piece.
enum State {
    /// Ready for the next piece.
    Free,
    /// Recorded. The commands have to be submitted before they can be read.
    Recorded(Slice),
    /// On their way back.
    Asked(Slice, Arc<AtomicU8>),
}

const WAITING: u8 = 0;
const READABLE: u8 = 1;
const FAILED: u8 = 2;

impl Pacer {
    /// Aim for pieces that take this many milliseconds. 10 keeps a desktop smooth.
    pub fn new(gpu: &GpuContext, milliseconds: f64) -> Self {
        let clock = gpu.has_timestamps.then(|| Clock::new(gpu));
        let paths = if clock.is_some() { FIRST } else { BLIND };
        Self {
            milliseconds,
            clock,
            paths: [paths; 2],
            longest: 0.0,
        }
    }

    /// Go back to small pieces, because the next ones may take longer: for another scene, for
    /// example.
    pub fn slow_down(&mut self) {
        if self.clock.is_some() {
            self.paths = self.paths.map(|paths| (paths / 8).max(FIRST));
        }
    }

    /// Longest piece so far in milliseconds, or 0 on a device without time stamps.
    pub fn longest(&self) -> f64 {
        self.longest
    }

    /// Record the next piece. Submit the commands before the next call.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        tracer: &mut Tracer,
    ) -> Slice {
        self.collect();
        let timed = self
            .clock
            .as_ref()
            .is_some_and(|clock| matches!(clock.state, State::Free));
        if timed && let Some(clock) = &self.clock {
            clock.mark(encoder, 0);
        }
        let paths = self.paths[usize::from(tracer.is_at_eye())];
        let slice = tracer.encode_slice(gpu, encoder, paths);
        if timed && let Some(clock) = &mut self.clock {
            clock.mark(encoder, 1);
            clock.state = State::Recorded(slice);
        }
        slice
    }

    /// Follow light for one whole pass, and wait for each piece. Returns the time that they took
    /// together, in milliseconds.
    ///
    /// # Errors
    ///
    /// If the GPU can't be waited for or read.
    pub fn pass(&mut self, gpu: &GpuContext, tracer: &mut Tracer) -> Result<f64, GpuError> {
        let mut total = 0.0;
        loop {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let slice = self.encode(gpu, &mut encoder, tracer);
            gpu.queue.submit(Some(encoder.finish()));
            gpu.wait_idle()?;
            if let Some(clock) = &mut self.clock
                && let State::Recorded(slice) = clock.state
            {
                let stamps = read_mapped(gpu, &clock.readable)?;
                clock.state = State::Free;
                let took = clock.between(&stamps);
                total += took;
                self.learn(slice, took);
            }
            if slice.whole {
                return Ok(total);
            }
        }
    }

    /// Look whether the last time stamps have arrived, without waiting.
    fn collect(&mut self) {
        let Some(clock) = &mut self.clock else {
            return;
        };
        match &clock.state {
            State::Free => {}
            State::Recorded(slice) => {
                let done = Arc::new(AtomicU8::new(WAITING));
                let sender = Arc::clone(&done);
                clock
                    .readable
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        let state = if result.is_ok() { READABLE } else { FAILED };
                        sender.store(state, Ordering::Release);
                    });
                clock.state = State::Asked(*slice, done);
            }
            State::Asked(slice, done) => {
                let slice = *slice;
                match done.load(Ordering::Acquire) {
                    WAITING => {}
                    READABLE => {
                        let took = clock
                            .readable
                            .slice(..)
                            .get_mapped_range()
                            .map(|view| clock.between(bytemuck::cast_slice(&view)));
                        clock.readable.unmap();
                        clock.state = State::Free;
                        if let Ok(took) = took {
                            self.learn(slice, took);
                        }
                    }
                    _ => clock.state = State::Free,
                }
            }
        }
    }

    fn learn(&mut self, slice: Slice, took: f64) {
        self.longest = self.longest.max(took);
        if slice.paths == 0 || took <= 0.0 {
            return;
        }
        let paths = &mut self.paths[usize::from(slice.from_eye)];
        let wanted = f64::from(slice.paths) * self.milliseconds / took;
        // The last piece of a pass can be small, so its size isn't the one to grow from.
        let most = f64::from(*paths) * 2.0;
        *paths = wanted.min(most).max(64.0) as u32;
    }
}

impl Clock {
    fn new(gpu: &GpuContext) -> Self {
        let buffer = |label, usage| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 16,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            queries: gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("volume-clock"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            }),
            resolved: buffer(
                "volume-clock",
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            ),
            readable: buffer(
                "volume-clock-readable",
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            ),
            state: State::Free,
            period: f64::from(gpu.timestamp_period_ns),
        }
    }

    /// An empty pass that writes the time.
    fn mark(&self, encoder: &mut wgpu::CommandEncoder, index: u32) {
        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("volume-clock"),
            timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                query_set: &self.queries,
                beginning_of_pass_write_index: Some(index),
                end_of_pass_write_index: None,
            }),
        });
        if index == 1 {
            encoder.resolve_query_set(&self.queries, 0..2, &self.resolved, 0);
            encoder.copy_buffer_to_buffer(&self.resolved, 0, &self.readable, 0, 16);
        }
    }

    /// Milliseconds between the two time stamps.
    fn between(&self, stamps: &[u64]) -> f64 {
        match stamps {
            [from, to] => to.saturating_sub(*from) as f64 * self.period * 1e-6,
            _ => 0.0,
        }
    }
}
