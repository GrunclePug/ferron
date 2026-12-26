//! Makes pictures and writes them.

use std::path::Path;

use ferron_gpu::GpuContext;
use ferron_light::glam::{Mat3, Vec3};
use ferron_light::{Bands, Eye, Reference, Stage, daylight};

use super::Failed;

/// Pixels.
pub type Size = [u32; 2];

/// The exact picture.
pub fn exact(
    gpu: &GpuContext,
    stage: &Stage,
    size: Size,
    eye: Eye,
    passes: u32,
) -> Result<Vec<Bands>, Failed> {
    let mut reference = Reference::new(gpu, stage, size, eye, 1)?;
    reference.run(gpu, stage, passes)?;
    Ok(reference.read(gpu)?)
}

/// The luminance in cd/m² that looks white to an eye that has got used to the picture: of white paper
/// where a middle grey is as bright as the picture is on the whole.
pub fn white(film: &[Bands]) -> f32 {
    white_of(film.iter().map(|light| light.luminance()))
}

/// The same from luminances. At night the picture stays a bit darker, as it does for our eyes.
pub fn white_of(film: impl Iterator<Item = f32>) -> f32 {
    let logs: Vec<f32> = film.map(|light| libm::log2f(light.max(1e-6))).collect();
    // Without the darkest and the brightest tenth.
    let mut sorted = logs;
    sorted.sort_by(f32::total_cmp);
    let some = &sorted[sorted.len() / 10..sorted.len() * 9 / 10];
    let mean = some.iter().sum::<f32>() / some.len() as f32;
    let night = libm::powf(1_000.0 / libm::exp2f(mean).max(0.1), 0.07).max(1.0);
    libm::exp2f(mean) * night / 0.16
}

/// What a screen shows, with the curve of `agx.wgsl` in `ferron-view`.
pub fn shown(film: &[Bands], white: f32, tint: Bands) -> Vec<u8> {
    shown_of(film.iter().map(|light| light.to_xyz()), white, tint)
}

/// The same from CIE XYZ.
///
/// Light with the colour of `tint` looks white, by the method of von Kries with the primaries of
/// Bradford.
pub fn shown_of(film: impl Iterator<Item = [f32; 3]>, white: f32, tint: Bands) -> Vec<u8> {
    let cones = Mat3::from_cols(
        Vec3::new(0.8951, -0.7502, 0.0389),
        Vec3::new(0.2664, 1.7135, -0.0685),
        Vec3::new(-0.1614, 0.0367, 1.0296),
    );
    let day = cones * Vec3::from(Bands::of_light(daylight).to_xyz());
    let own = cones * Vec3::from((tint * (1.0 / tint.luminance())).to_xyz());
    let adapt = cones.inverse() * Mat3::from_diagonal(day / own) * cones;
    let into = Mat3::from_cols(
        Vec3::new(0.842_479, 0.042_328_2, 0.042_375_7),
        Vec3::new(0.078_433_6, 0.878_468_6, 0.078_433_6),
        Vec3::new(0.079_223_7, 0.079_166_1, 0.879_143),
    );
    let back = Mat3::from_cols(
        Vec3::new(1.196_879, -0.052_896_9, -0.052_971_6),
        Vec3::new(-0.098_020_9, 1.151_903_1, -0.098_043_5),
        Vec3::new(-0.099_029_7, -0.098_961_2, 1.151_073_7),
    );
    let each = |v: Vec3, f: fn(f32) -> f32| Vec3::from(v.to_array().map(f));
    film.flat_map(|light| {
        let [x, y, z] = (adapt * (Vec3::from(light) / white)).to_array();
        let rgb = Vec3::new(
            3.2404542 * x - 1.5371385 * y - 0.4985314 * z,
            -0.969266 * x + 1.8760108 * y + 0.041556 * z,
            0.0556434 * x - 0.2040259 * y + 1.0572252 * z,
        );
        let v = into * rgb.max(Vec3::splat(1e-10));
        let v = each(v, |v| {
            let x = ((libm::log2f(v) + 12.47393) / 16.5).clamp(0.0, 1.0);
            let (x2, x4) = (x * x, x * x * x * x);
            15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x
                - 0.00232
        });
        let v = (back * v).clamp(Vec3::ZERO, Vec3::ONE);
        let luma = v.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        let v = each(v, |v| libm::powf(v, 1.28));
        let v = Vec3::splat(luma).lerp(v, 1.32).clamp(Vec3::ZERO, Vec3::ONE);
        let v = each(v, |v| libm::powf(v, 2.2));
        let [r, g, b] = v.to_array().map(|v| {
            let v = if v < 0.003_130_8 {
                12.92 * v
            } else {
                1.055 * libm::powf(v, 1.0 / 2.4) - 0.055
            };
            (v * 255.0 + 0.5) as u8
        });
        [r, g, b, 255]
    })
    .collect()
}

pub fn write(path: &Path, size: Size, bytes: &[u8]) -> Result<(), Failed> {
    Ok(ferron_view::image::write_rgba8_png(
        path, size[0], size[1], bytes,
    )?)
}
