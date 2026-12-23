//! Pictures wrapped around round surfaces and stretched across rings.

use ferron_gpu::GpuContext;

/// One picture with its smaller copies, stored as sRGB with four 8-bit channels.
#[derive(Debug, Clone)]
pub struct SurfaceImage {
    width: u32,
    height: u32,
    mips: Vec<Vec<u8>>,
}

impl SurfaceImage {
    /// Take tightly packed sRGB pixels with three 8-bit channels and make the smaller copies.
    ///
    /// Averages are taken in linear light, so distant surfaces keep their brightness.
    ///
    /// # Panics
    ///
    /// Panics if `rgb` doesn't hold exactly `width * height` pixels.
    pub fn from_srgb8(width: u32, height: u32, rgb: &[u8]) -> Self {
        let (mut cw, mut ch) = (width as usize, height as usize);
        assert_eq!(rgb.len(), cw * ch * 3, "pixel data doesn't match the size");
        let srgb_lut = srgb_to_linear_lut();
        let mut base = Vec::with_capacity(cw * ch * 4);
        let mut linear = Vec::with_capacity(cw * ch * 3);
        for &[r, g, b] in rgb.as_chunks::<3>().0 {
            base.extend_from_slice(&[r, g, b, 255]);
            linear.push(srgb_lut[usize::from(r)]);
            linear.push(srgb_lut[usize::from(g)]);
            linear.push(srgb_lut[usize::from(b)]);
        }

        let mut mips = vec![base];
        while cw > 1 && ch > 1 {
            let nw = cw / 2;
            let nh = ch / 2;
            let mut next_linear = Vec::with_capacity(nw * nh * 3);
            let mut next = Vec::with_capacity(nw * nh * 4);
            for y in 0..nh {
                let y0 = y * 2;
                let y1 = y0 + 1;
                for x in 0..nw {
                    let x0 = x * 2;
                    let x1 = x0 + 1;
                    let i00 = (y0 * cw + x0) * 3;
                    let i10 = (y0 * cw + x1) * 3;
                    let i01 = (y1 * cw + x0) * 3;
                    let i11 = (y1 * cw + x1) * 3;
                    for c in 0..3 {
                        let mean = 0.25
                            * (linear[i00 + c]
                                + linear[i10 + c]
                                + linear[i01 + c]
                                + linear[i11 + c]);
                        next_linear.push(mean);
                        next.push(linear_to_srgb_u8(mean));
                    }
                    next.push(255);
                }
            }
            mips.push(next);
            linear = next_linear;
            cw = nw;
            ch = nh;
        }

        Self {
            width,
            height,
            mips,
        }
    }

    /// Width and height in pixels.
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// The full-size picture followed by its smaller copies.
    pub fn mips(&self) -> &[Vec<u8>] {
        &self.mips
    }
}

/// The set of pictures a pipeline can use. Surfaces refer to them by their place in the list.
#[derive(Debug, Clone)]
pub struct SurfaceImages {
    layers: Vec<SurfaceImage>,
    ring: Vec<[u8; 4]>,
}

impl SurfaceImages {
    /// Combine `layers`, which wrap around spheres, with the colours of a ring from its inner
    /// to its outer edge.
    ///
    /// # Panics
    ///
    /// Panics if there are no layers, the layers differ in size, or `ring` is empty.
    pub fn new(layers: Vec<SurfaceImage>, ring: Vec<[u8; 4]>) -> Self {
        let size = layers.first().expect("at least one layer").size();
        assert!(
            layers.iter().all(|l| l.size() == size),
            "layers must share one size"
        );
        assert!(!ring.is_empty(), "the ring needs at least one pixel");
        Self { layers, ring }
    }

    /// The pictures that wrap around spheres.
    pub fn layers(&self) -> &[SurfaceImage] {
        &self.layers
    }

    /// The colours of a ring from its inner to its outer edge.
    pub fn ring(&self) -> &[[u8; 4]] {
        &self.ring
    }
}

/// [`SurfaceImages`] on the GPU.
pub(crate) struct SurfaceTextures {
    pub(crate) layers: wgpu::TextureView,
    pub(crate) ring: wgpu::TextureView,
    pub(crate) sampler: wgpu::Sampler,
}

impl SurfaceTextures {
    /// Upload `images`, or a single white pixel each if there are none.
    pub(crate) fn new(gpu: &GpuContext, images: Option<&SurfaceImages>) -> Self {
        let blank;
        let images = match images {
            Some(images) => images,
            None => {
                blank = SurfaceImages::new(
                    vec![SurfaceImage::from_srgb8(1, 1, &[255; 3])],
                    vec![[255; 4]],
                );
                &blank
            }
        };

        let (width, height) = images.layers[0].size();
        let layers = texture(
            gpu,
            "surface-images",
            [width, height, images.layers.len() as u32],
            images.layers[0].mips.len() as u32,
        );
        for (z, layer) in images.layers.iter().enumerate() {
            for (level, pixels) in layer.mips.iter().enumerate() {
                write(
                    gpu,
                    &layers,
                    level as u32,
                    z as u32,
                    [width >> level, height >> level],
                    pixels,
                );
            }
        }
        let ring_width = images.ring.len() as u32;
        let ring = texture(gpu, "ring-image", [ring_width, 1, 1], 1);
        write(
            gpu,
            &ring,
            0,
            0,
            [ring_width, 1],
            images.ring.as_flattened(),
        );

        Self {
            layers: layers.create_view(&wgpu::TextureViewDescriptor {
                label: Some("surface-images"),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            }),
            ring: ring.create_view(&wgpu::TextureViewDescriptor::default()),
            sampler: gpu.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("surface-images"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            }),
        }
    }
}

fn texture(
    gpu: &GpuContext,
    label: &str,
    [width, height, layers]: [u32; 3],
    mip_level_count: u32,
) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: layers,
        },
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn write(
    gpu: &GpuContext,
    texture: &wgpu::Texture,
    mip_level: u32,
    layer: u32,
    [width, height]: [u32; 2],
    rgba: &[u8],
) {
    gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level,
            origin: wgpu::Origin3d {
                x: 0,
                y: 0,
                z: layer,
            },
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

fn srgb_to_linear_lut() -> [f32; 256] {
    let mut lut = [0.0_f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let c = (i as f32) / 255.0;
        *slot = if c <= 0.04045 {
            c / 12.92
        } else {
            libm::powf((c + 0.055) / 1.055, 2.4)
        };
    }
    lut
}

fn linear_to_srgb_u8(x: f32) -> u8 {
    let c = x.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * libm::powf(c, 1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smaller_copies_average_linear_light() {
        // Half black, half white: the mean of the light is 50%, which is 188 in sRGB.
        let image = SurfaceImage::from_srgb8(4, 2, &[[0; 6], [255; 6]].as_flattened().repeat(2));
        assert_eq!(image.size(), (4, 2));
        assert_eq!(image.mips().len(), 2);
        assert_eq!(image.mips()[1], [0, 0, 0, 255, 255, 255, 255, 255]);

        let checker =
            SurfaceImage::from_srgb8(2, 2, &[0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0]);
        assert_eq!(checker.mips()[1], [188, 188, 188, 255]);
    }
}
