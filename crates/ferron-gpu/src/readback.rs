//! Copying buffers and textures back to the CPU. These wait for the GPU, so they are meant for
//! tests, screenshots and statistics, not for every frame.

use bytemuck::Pod;

use crate::{GpuContext, GpuError};

/// Map `staging` (created with `MAP_READ`), wait for the GPU, and copy its contents out.
pub fn read_mapped<T: Pod>(gpu: &GpuContext, staging: &wgpu::Buffer) -> Result<Vec<T>, GpuError> {
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    gpu.wait_idle()?;
    rx.recv()
        .map_err(|_| GpuError::Read("the buffer was never mapped".to_owned()))?
        .map_err(|e| GpuError::Read(e.to_string()))?;
    let view = slice
        .get_mapped_range()
        .map_err(|e| GpuError::Read(e.to_string()))?;
    let out = bytemuck::cast_slice::<u8, T>(&view).to_vec();
    drop(view);
    staging.unmap();
    Ok(out)
}

/// Copy the first `len` elements of `buffer` (created with `COPY_SRC`) back to the CPU.
pub fn read_buffer<T: Pod>(
    gpu: &GpuContext,
    buffer: &wgpu::Buffer,
    len: usize,
) -> Result<Vec<T>, GpuError> {
    let size = (len * std::mem::size_of::<T>()) as u64;
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("buffer-readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("buffer-readback"),
        });
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size);
    gpu.queue.submit(Some(encoder.finish()));
    read_mapped(gpu, &staging)
}

/// Copy a texture with four 8-bit channels back as tightly packed RGBA rows, whether it stores
/// them as RGBA or as BGRA like most windows do.
pub fn read_rgba8_texture(
    gpu: &GpuContext,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, GpuError> {
    let unpadded_bpr = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;

    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("texture-readback"),
        size: u64::from(padded_bpr) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("texture-readback"),
        });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit(Some(encoder.finish()));

    let padded: Vec<u8> = read_mapped(gpu, &staging)?;
    let mut out = Vec::with_capacity(unpadded_bpr as usize * height as usize);
    for row in padded.chunks_exact(padded_bpr as usize) {
        out.extend_from_slice(&row[..unpadded_bpr as usize]);
    }
    if matches!(
        texture.format(),
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
    ) {
        for pixel in out.as_chunks_mut::<4>().0 {
            pixel.swap(0, 2);
        }
    }
    Ok(out)
}
