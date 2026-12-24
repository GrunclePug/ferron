//! Finds out how much work the graphics card does in a set time.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::{GpuContext, GpuError, read_mapped};

/// Tells how large the next piece of work may be, so that it takes a set time.
///
/// While a graphics card works on one submission, nothing else can use it, and it drives the
/// desktop too. If one takes seconds, the driver stops the program. So this starts with small
/// pieces, measures with the clock of the graphics card how long they take, and goes up by at
/// most a factor of two each time.
///
/// Work can be of several kinds that take different times, such as the two ends of a path.
pub struct Pace {
    milliseconds: f64,
    clock: Option<Clock>,
    /// Size of the next piece of each kind.
    sizes: Vec<u32>,
    first: u32,
    longest: f64,
    last: Option<f64>,
}

/// A piece of work: its kind and size.
#[derive(Clone, Copy)]
struct Piece {
    kind: usize,
    size: u32,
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
    /// The first time stamp is recorded.
    Started,
    /// Recorded. The commands have to be submitted before the stamps can be read.
    Recorded(Piece),
    /// On their way back.
    Asked(Piece, Arc<AtomicU8>),
}

const WAITING: u8 = 0;
const READABLE: u8 = 1;
const FAILED: u8 = 2;

impl Pace {
    /// Aim for pieces that take this many milliseconds. 10 keeps a desktop smooth.
    ///
    /// The first piece of each kind has the size `first`. On a device without time stamps all of
    /// them have the size `blind`.
    pub fn new(gpu: &GpuContext, milliseconds: f64, kinds: usize, first: u32, blind: u32) -> Self {
        let clock = gpu.has_timestamps.then(|| Clock::new(gpu));
        let size = if clock.is_some() { first } else { blind };
        Self {
            milliseconds,
            clock,
            sizes: vec![size; kinds],
            first,
            longest: 0.0,
            last: None,
        }
    }

    /// How large the next piece of a kind may be.
    pub fn size(&self, kind: usize) -> u32 {
        self.sizes[kind]
    }

    /// Go back to small pieces, because the next ones may take longer.
    pub fn slow_down(&mut self) {
        if self.clock.is_some() {
            for size in &mut self.sizes {
                *size = (*size / 8).max(self.first);
            }
        }
    }

    /// Longest piece so far in milliseconds, or 0 on a device without time stamps.
    pub fn longest(&self) -> f64 {
        self.longest
    }

    /// Milliseconds that the last piece took, once one has been measured.
    pub fn last(&self) -> Option<f64> {
        self.last
    }

    /// Call before recording a piece.
    pub fn start(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.collect();
        if let Some(clock) = &mut self.clock
            && matches!(clock.state, State::Free)
        {
            clock.mark(encoder, 0);
            clock.state = State::Started;
        }
    }

    /// Call after recording a piece, with its kind and size. Then submit the commands before the
    /// next piece.
    pub fn stop(&mut self, encoder: &mut wgpu::CommandEncoder, kind: usize, size: u32) {
        if let Some(clock) = &mut self.clock
            && matches!(clock.state, State::Started)
        {
            clock.mark(encoder, 1);
            clock.state = State::Recorded(Piece { kind, size });
        }
    }

    /// Wait for the piece that was just submitted, and say how many milliseconds it took: 0 on a
    /// device without time stamps.
    ///
    /// # Errors
    ///
    /// If the GPU can't be waited for or read.
    pub fn wait(&mut self, gpu: &GpuContext) -> Result<f64, GpuError> {
        gpu.wait_idle()?;
        let Some(clock) = &mut self.clock else {
            return Ok(0.0);
        };
        let State::Recorded(piece) = clock.state else {
            return Ok(0.0);
        };
        let stamps = read_mapped(gpu, &clock.readable)?;
        clock.state = State::Free;
        let took = clock.between(&stamps);
        self.learn(piece, took);
        Ok(took)
    }

    /// Look whether the last time stamps have arrived, without waiting.
    fn collect(&mut self) {
        let Some(clock) = &mut self.clock else {
            return;
        };
        match &clock.state {
            State::Free | State::Started => {}
            State::Recorded(piece) => {
                let done = Arc::new(AtomicU8::new(WAITING));
                let sender = Arc::clone(&done);
                clock
                    .readable
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        let state = if result.is_ok() { READABLE } else { FAILED };
                        sender.store(state, Ordering::Release);
                    });
                clock.state = State::Asked(*piece, done);
            }
            State::Asked(piece, done) => {
                let piece = *piece;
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
                            self.learn(piece, took);
                        }
                    }
                    _ => clock.state = State::Free,
                }
            }
        }
    }

    fn learn(&mut self, piece: Piece, took: f64) {
        self.longest = self.longest.max(took);
        self.last = Some(took);
        if piece.size == 0 || took <= 0.0 {
            return;
        }
        let size = &mut self.sizes[piece.kind];
        *size = next_size(*size, piece.size, took, self.milliseconds);
    }
}

/// The size of the next piece, after one of the size `done` took so long.
fn next_size(size: u32, done: u32, took: f64, wanted: f64) -> u32 {
    let fitting = f64::from(done) * wanted / took;
    // The last piece of something can be small, so its size isn't the one to grow from.
    fitting.min(f64::from(size) * 2.0).max(64.0) as u32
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
                label: Some("pace"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            }),
            resolved: buffer(
                "pace",
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            ),
            readable: buffer(
                "pace-readable",
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            ),
            state: State::Free,
            period: f64::from(gpu.timestamp_period_ns),
        }
    }

    /// An empty pass that writes the time.
    fn mark(&self, encoder: &mut wgpu::CommandEncoder, index: u32) {
        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("pace"),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_grow_slowly_and_shrink_at_once() {
        for (size, done, took, next) in [
            // Four times faster than wanted, but only twice as large.
            (1000, 1000, 2.5, 2000),
            (1000, 1000, 8.0, 1250),
            // Far too slow.
            (1000, 1000, 100.0, 100),
            (1000, 1000, 1e6, 64),
            // A small rest that was fast says little.
            (1000, 10, 0.01, 2000),
        ] {
            assert_eq!(next_size(size, done, took, 10.0), next, "{size} {took}");
        }
    }

    #[test]
    fn pieces_are_measured() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let mut pace = Pace::new(&gpu, 10.0, 2, 256, 512);
        assert_eq!(pace.size(1), if gpu.has_timestamps { 256 } else { 512 });
        for _ in 0..3 {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            pace.start(&mut encoder);
            pace.stop(&mut encoder, 1, 256);
            gpu.queue.submit(Some(encoder.finish()));
            let took = pace.wait(&gpu).expect("the device works");
            assert!((0.0..1000.0).contains(&took));
        }
        assert_eq!(pace.size(0), if gpu.has_timestamps { 256 } else { 512 });
    }
}
