//! Cameras for flat worlds and for space, and the pictures they take.

// `wgpu` has the clip space of DirectX.
use ferron_core::glam::camera::rh::proj::directx;
use ferron_core::glam::{Mat4, Vec2, Vec3};
use ferron_gpu::GpuContext;

/// Nearer is larger, which spreads the precision of floats evenly over distances.
pub(crate) const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Samples of each pixel in a [`Samples`].
pub(crate) const SAMPLES: u32 = 4;

/// Where to look from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Camera {
    /// Straight at a flat world.
    Flat {
        /// What is in the middle of the picture.
        centre: Vec2,
        /// How much of the world fits in the picture from top to bottom.
        height: f32,
    },
    /// From a point on a sphere around the target, with y up.
    Orbit {
        /// What is in the middle of the picture.
        target: Vec3,
        /// How far away the camera is.
        distance: f32,
        /// The way around the target in radians, 0 on the side of z.
        azimuth: f32,
        /// The angle above the horizon in radians, between -pi/2 and pi/2.
        elevation: f32,
        /// The angle that fits in the picture from top to bottom, in radians.
        fov: f32,
    },
}

impl Camera {
    /// From the world to the camera, which looks along -z.
    pub fn view(&self) -> Mat4 {
        match *self {
            Self::Flat { centre, .. } => Mat4::from_translation(-centre.extend(0.0)),
            Self::Orbit {
                target,
                distance,
                azimuth,
                elevation,
                ..
            } => {
                Mat4::from_translation(Vec3::new(0.0, 0.0, -distance))
                    * Mat4::from_rotation_x(elevation)
                    * Mat4::from_rotation_y(-azimuth)
                    * Mat4::from_translation(-target)
            }
        }
    }

    /// From the camera to the picture, for a width of `aspect` times the height. In 3D
    /// the nearest things have a depth of 1 and the furthest 0.
    pub fn projection(&self, aspect: f32) -> Mat4 {
        match *self {
            Self::Flat { height, .. } => {
                let half = Vec2::new(height * aspect, height) / 2.0;
                directx::orthographic(-half.x, half.x, -half.y, half.y, -1.0, 1.0)
            }
            Self::Orbit { distance, fov, .. } => {
                directx::perspective_infinite_reverse(fov, aspect, distance * 1e-3)
            }
        }
    }
}

/// The picture to draw to.
#[derive(Clone, Copy, Debug)]
pub struct Picture<'a> {
    /// All of it is covered.
    pub view: &'a wgpu::TextureView,
    /// Its width in pixels.
    pub width: u32,
    /// Its height in pixels.
    pub height: u32,
}

/// Several samples of colour and depth for each pixel, for smooth edges.
#[derive(Debug, Default)]
pub(crate) struct Samples(Option<[wgpu::Texture; 2]>);

impl Samples {
    /// Views of the colour and the depth, made again if the size changed.
    pub(crate) fn views(
        &mut self,
        gpu: &GpuContext,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> [wgpu::TextureView; 2] {
        if let Some([colour, _]) = &self.0
            && (colour.width(), colour.height()) != (width, height)
        {
            self.0 = None;
        }
        self.0
            .get_or_insert_with(|| {
                [("samples-colour", format), ("samples-depth", DEPTH)].map(|(label, format)| {
                    gpu.device.create_texture(&wgpu::TextureDescriptor {
                        label: Some(label),
                        size: wgpu::Extent3d {
                            width,
                            height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: SAMPLES,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                        view_formats: &[],
                    })
                })
            })
            .each_ref()
            .map(|texture| texture.create_view(&wgpu::TextureViewDescriptor::default()))
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_2;

    use super::*;

    /// Where a point ends up in the picture: x and y from -1 to 1, y up.
    fn on_screen(camera: &Camera, aspect: f32, point: Vec3) -> Vec2 {
        (camera.projection(aspect) * camera.view())
            .project_point3(point)
            .truncate()
    }

    #[test]
    fn cameras_put_points_where_they_belong() {
        let flat = Camera::Flat {
            centre: Vec2::new(3.0, 5.0),
            height: 4.0,
        };
        let orbit = |azimuth, elevation| Camera::Orbit {
            target: Vec3::new(1.0, 2.0, 3.0),
            distance: 10.0,
            azimuth,
            elevation,
            fov: FRAC_PI_2,
        };
        for (camera, point, expected) in [
            (flat, Vec3::new(3.0, 5.0, 0.0), Vec2::ZERO),
            (flat, Vec3::new(3.0, 7.0, 0.0), Vec2::Y),
            (flat, Vec3::new(7.0, 5.0, 0.0), Vec2::X),
            (orbit(0.7, 0.3), Vec3::new(1.0, 2.0, 3.0), Vec2::ZERO),
            // From the side of z, x points right and y up.
            (orbit(0.0, 0.0), Vec3::new(1.0, 12.0, 3.0), Vec2::Y),
            (orbit(0.0, 0.0), Vec3::new(21.0, 2.0, 3.0), Vec2::X),
            // From the side of x, z points left.
            (orbit(FRAC_PI_2, 0.0), Vec3::new(1.0, 2.0, 23.0), -Vec2::X),
            // From above, z points down.
            (orbit(0.0, FRAC_PI_2), Vec3::new(1.0, 2.0, 13.0), -Vec2::Y),
        ] {
            let got = on_screen(&camera, 2.0, point);
            assert!(got.distance(expected) < 1e-5, "{camera:?}: {got}");
        }
    }
}
