//! Copying small buffers back to the CPU without waiting for the GPU, for numbers next to a
//! picture.

use std::marker::PhantomData;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use bytemuck::Pod;

use crate::{GpuContext, GpuError};

/// The contents of a buffer, some frames later.
///
/// In each frame, ask [`Later::take`] for what has arrived, and then let [`Later::encode`] copy the
/// next contents into the commands of the frame. Submit those before the next call.
#[derive(Debug, Default)]
pub struct Later<T> {
    staging: Option<wgpu::Buffer>,
    state: State,
    contents: PhantomData<T>,
}

#[derive(Debug, Default)]
enum State {
    #[default]
    Idle,
    /// The copy is in commands that may not be submitted yet.
    Encoded,
    /// It arrives here when the GPU is done.
    Mapping(Receiver<Result<(), wgpu::BufferAsyncError>>),
}

impl<T: Pod> Later<T> {
    /// Nothing is on its way yet.
    pub fn new() -> Self {
        Self {
            staging: None,
            state: State::Idle,
            contents: PhantomData,
        }
    }

    /// Record a copy of `len` elements of `buffer` (created with `COPY_SRC`), beginning with
    /// element `first`. Does nothing while an earlier copy is still on its way, and says whether
    /// it did something.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        buffer: &wgpu::Buffer,
        first: usize,
        len: usize,
    ) -> bool {
        if !matches!(self.state, State::Idle) || len == 0 {
            return false;
        }
        let bytes = |count: usize| (count * size_of::<T>()) as u64;
        if self
            .staging
            .as_ref()
            .is_some_and(|old| old.size() != bytes(len))
        {
            self.staging = None;
        }
        let staging = self.staging.get_or_insert_with(|| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("later"),
                size: bytes(len),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        encoder.copy_buffer_to_buffer(buffer, bytes(first), staging, 0, bytes(len));
        self.state = State::Encoded;
        true
    }

    /// What has arrived since the last call, if anything has.
    ///
    /// With `patient`, it waits for a copy that is on its way, so that the same frames always get
    /// the same contents.
    pub fn take(&mut self, gpu: &GpuContext, patient: bool) -> Result<Option<Vec<T>>, GpuError> {
        let Some(staging) = &self.staging else {
            return Ok(None);
        };
        if matches!(self.state, State::Encoded) {
            let (sender, receiver) = channel();
            staging.map_async(wgpu::MapMode::Read, .., move |result| {
                // Nobody waits any more if this fails.
                let _ = sender.send(result);
            });
            self.state = State::Mapping(receiver);
        }
        let State::Mapping(receiver) = &self.state else {
            return Ok(None);
        };
        if patient {
            gpu.wait_idle()?;
        } else {
            gpu.device
                .poll(wgpu::PollType::Poll)
                .map_err(|e| GpuError::Read(e.to_string()))?;
        }
        let arrived = match receiver.try_recv() {
            Err(TryRecvError::Empty) => return Ok(None),
            Err(TryRecvError::Disconnected) => {
                Err(GpuError::Read("the buffer was never mapped".to_owned()))
            }
            Ok(result) => result.map_err(|e| GpuError::Read(e.to_string())),
        };
        self.state = State::Idle;
        arrived?;
        let view = staging
            .get_mapped_range(..)
            .map_err(|e| GpuError::Read(e.to_string()))?;
        let contents = bytemuck::cast_slice::<u8, T>(&view).to_vec();
        drop(view);
        staging.unmap();
        Ok(Some(contents))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contents_arrive_in_order() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let buffer = gpu.storage_buffer("numbers", 8);
        let mut later = Later::<u32>::new();
        for patient in [true, false] {
            for frame in 1..5_u32 {
                let numbers: Vec<u32> = (0..8).map(|i| 100 * frame + i).collect();
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                gpu.record_write(&mut encoder, &buffer, &numbers);
                assert!(later.encode(&gpu, &mut encoder, &buffer, 2, 3));
                // One at a time.
                assert!(!later.encode(&gpu, &mut encoder, &buffer, 0, 3));
                gpu.queue.submit(Some(encoder.finish()));
                let mut got = later.take(&gpu, patient).expect("the device works");
                assert!(!patient || got.is_some());
                while got.is_none() {
                    got = later.take(&gpu, patient).expect("the device works");
                }
                assert_eq!(got.as_deref(), Some(&numbers[2..5]));
                assert_eq!(later.take(&gpu, patient).expect("the device works"), None);
            }
        }
    }
}
