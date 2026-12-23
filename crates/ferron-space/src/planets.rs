//! Pictures of the Sun, the planets, three moons and Saturn's rings, built into the binary.
//!
//! See `assets/planets/CREDITS.md` for their sources and licences.

use std::io::Cursor;
use std::sync::OnceLock;

use ferron_photons::images::{SurfaceImage, SurfaceImages};
use zune_jpeg::JpegDecoder;

use crate::solar::{BODY_EARTH, BODY_MARS, BODY_MOON, BODY_NEPTUNE, BODY_SATURN, BODY_URANUS};

/// One JPEG per body, in the order of `solar::BODY_SUN..=solar::BODY_NEPTUNE`.
const PLANET_JPEGS: [&[u8]; 12] = [
    include_bytes!("../assets/planets/sun.jpg"),
    include_bytes!("../assets/planets/mercury.jpg"),
    include_bytes!("../assets/planets/venus.jpg"),
    include_bytes!("../assets/planets/earth.jpg"),
    include_bytes!("../assets/planets/moon.jpg"),
    include_bytes!("../assets/planets/mars.jpg"),
    include_bytes!("../assets/planets/jupiter.jpg"),
    include_bytes!("../assets/planets/io.jpg"),
    include_bytes!("../assets/planets/europa.jpg"),
    include_bytes!("../assets/planets/saturn.jpg"),
    include_bytes!("../assets/planets/uranus.jpg"),
    include_bytes!("../assets/planets/neptune.jpg"),
];

const SATURN_RING_PNG: &[u8] = include_bytes!("../assets/planets/saturn_ring.png");

static IMAGES: OnceLock<SurfaceImages> = OnceLock::new();

/// The built-in pictures, in the order of the `solar::BODY_*` constants.
///
/// They are decoded in parallel on the first call and kept for the life of the program.
pub fn images() -> &'static SurfaceImages {
    IMAGES.get_or_init(|| {
        let layers = std::thread::scope(|scope| {
            let handles: Vec<_> = PLANET_JPEGS
                .iter()
                .map(|jpeg| scope.spawn(|| decode_planet(jpeg)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("planet decode thread panicked"))
                .collect()
        });
        SurfaceImages::new(layers, decode_saturn_ring())
    })
}

/// The picture that suits a made-up planet best.
///
/// `albedo` is its colour, `atmosphere` the thickness of its air in planet radii, and `ringed`
/// whether it has rings.
pub fn closest_image(albedo: [f32; 3], atmosphere: f32, ringed: bool) -> u32 {
    let body = if ringed {
        BODY_SATURN
    } else if albedo[0] > 0.55 && albedo[2] < 0.30 {
        BODY_MARS
    } else if atmosphere <= 0.02 {
        BODY_MOON
    } else if albedo[2] <= albedo[0] {
        BODY_NEPTUNE
    } else if albedo[1] > 0.65 {
        BODY_URANUS
    } else {
        BODY_EARTH
    };
    body as u32
}

fn decode_planet(jpeg: &[u8]) -> SurfaceImage {
    let mut decoder = JpegDecoder::new(Cursor::new(jpeg));
    let rgb = decoder.decode().expect("built-in planet JPEG is valid");
    let info = decoder.info().expect("a decoded JPEG has a header");
    SurfaceImage::from_srgb8(u32::from(info.width), u32::from(info.height), &rgb)
}

fn decode_saturn_ring() -> Vec<[u8; 4]> {
    let mut reader = png::Decoder::new(Cursor::new(SATURN_RING_PNG))
        .read_info()
        .expect("built-in ring PNG is valid");
    let size = reader
        .output_buffer_size()
        .expect("built-in ring PNG is small");
    let mut pixels = vec![0; size];
    let info = reader
        .next_frame(&mut pixels)
        .expect("built-in ring PNG is valid");
    pixels[..info.buffer_size()].as_chunks::<4>().0.to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solar::SolarSystem;

    #[test]
    fn every_body_has_a_picture() {
        let images = images();
        assert_eq!(images.layers().len(), SolarSystem::new().bodies.len());
        for (i, layer) in images.layers().iter().enumerate() {
            assert_eq!(layer.size(), (2048, 1024), "layer {i}");
            assert_eq!(layer.mips().len(), 11, "layer {i}");
            assert_eq!(layer.mips()[10].len(), 2 * 4, "layer {i}");
        }
        assert_eq!(images.ring().len(), 256);
    }
}
