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
    let mut out = read_rows(gpu, texture, [width, height], 4)?;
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

/// Copy a texture with four channels of 16 or 32 bits back, row by row from the top.
///
/// # Errors
///
/// If the texture has another format, or the GPU can't be read.
pub fn read_float_texture(
    gpu: &GpuContext,
    texture: &wgpu::Texture,
) -> Result<Vec<[f32; 4]>, GpuError> {
    let size = [texture.width(), texture.height()];
    match texture.format() {
        wgpu::TextureFormat::Rgba16Float => {
            let bytes = read_rows(gpu, texture, size, 8)?;
            let halves = bytes.as_chunks::<8>().0.iter();
            Ok(halves
                .map(|pixel| {
                    std::array::from_fn(|i| {
                        from_half(u16::from_le_bytes([pixel[2 * i], pixel[2 * i + 1]]))
                    })
                })
                .collect())
        }
        wgpu::TextureFormat::Rgba32Float => {
            let bytes = read_rows(gpu, texture, size, 16)?;
            Ok(bytemuck::pod_collect_to_vec(&bytes))
        }
        other => Err(GpuError::Unsupported(format!(
            "{other:?} doesn't have four channels of 16 or 32 bits"
        ))),
    }
}

/// The rows of a texture without gaps between them.
fn read_rows(
    gpu: &GpuContext,
    texture: &wgpu::Texture,
    [width, height]: [u32; 2],
    pixel: u32,
) -> Result<Vec<u8>, GpuError> {
    let unpadded_bpr = width * pixel;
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
    Ok(out)
}

/// A number of 16 bits. All of them fit into 32.
fn from_half(bits: u16) -> f32 {
    let (exponent, mantissa) = (u32::from(bits >> 10 & 31), f32::from(bits & 1023));
    let size = match (exponent, bits & 1023) {
        (0, _) => mantissa * f32::from_bits((127 - 24) << 23),
        (31, 0) => f32::INFINITY,
        (31, _) => f32::NAN,
        _ => (1024.0 + mantissa) * f32::from_bits((exponent + 127 - 25) << 23),
    };
    if bits >> 15 == 1 { -size } else { size }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_become_the_same_numbers() {
        for (bits, number) in [
            (0x0000, 0.0),
            (0x0001, 1.0 / 16_777_216.0),
            (0x03ff, 1023.0 / 16_777_216.0),
            (0x0400, 1.0 / 16_384.0),
            (0x3555, 0.333_251_95),
            (0x3c00, 1.0),
            (0xc000, -2.0),
            (0x7bff, 65_504.0),
            (0xfc00, f32::NEG_INFINITY),
        ] {
            assert_eq!(from_half(bits), number, "{bits:#x}");
        }
        assert!(from_half(0x7e00).is_nan());
    }

    #[test]
    fn float_textures_come_back() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        // Rows that don't fill the 256 bytes that a copy needs.
        let (width, height) = (5, 3);
        let texture = |format| {
            gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let write = |texture: &wgpu::Texture, bytes: &[u8]| {
            gpu.queue.write_texture(
                texture.as_image_copy(),
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes.len() as u32 / height),
                    rows_per_image: None,
                },
                texture.size(),
            );
        };
        let numbers: Vec<[f32; 4]> = (0..15).map(|i| [i as f32, 0.5, -1.0, 1.0]).collect();
        let wide = texture(wgpu::TextureFormat::Rgba32Float);
        write(&wide, bytemuck::cast_slice(&numbers));
        assert_eq!(read_float_texture(&gpu, &wide).expect("reads it"), numbers);

        let halves: Vec<[u16; 4]> = (0..15)
            .map(|i| [0x3c00 + (i << 5), 0x3800, 0xbc00, 0x3c00])
            .collect();
        let numbers: Vec<[f32; 4]> = (0..15)
            .map(|i| [1.0 + i as f32 / 32.0, 0.5, -1.0, 1.0])
            .collect();
        let half = texture(wgpu::TextureFormat::Rgba16Float);
        write(&half, bytemuck::cast_slice(&halves));
        assert_eq!(read_float_texture(&gpu, &half).expect("reads it"), numbers);

        let bytes = texture(wgpu::TextureFormat::Rgba8Unorm);
        assert!(read_float_texture(&gpu, &bytes).is_err());
    }
}
