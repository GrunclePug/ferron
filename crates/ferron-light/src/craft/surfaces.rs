//! Surfaces of real things, made from a seed.
//!
//! Each function says how much light its surface reflects, and [`Canvas::reflecting`] makes that true.
//! The numbers are from tables of measurements: the handbook of ERCO (Ganslandt and Hofmann 1992) for
//! what is indoors and for walls, and the Lawrence Berkeley National Laboratory for asphalt.

pub(crate) mod cloth;
pub(crate) mod glass;
pub(crate) mod ground;
pub(crate) mod metal;
pub(crate) mod paper;
pub(crate) mod stone;
pub(crate) mod wood;

pub use cloth::{Rug, cloth, leather, rug};
pub use glass::{ROSE, Window, leaded};
pub use ground::{Asphalt, Cover, asphalt, bark, country, earth, foliage, gravel, lawn, petals};
pub use metal::{beaded, brocade, brushed, enamel, hammered, polished, rust, starry};
pub(crate) use paper::BOOKS;
pub use paper::{GLASS, Scene, Word, books, globe_map, painting, paper, printed, stained, writing};
pub use stone::{
    Marble, Stone, Tiles, ashlar, bricks, concrete, marble, plaster, roof, star_pattern, stone,
    terrazzo, tiles,
};
pub use wood::{Wood, boards, parquet, planks, varnished};

/// The number for one pattern among several that come from the same seed.
pub(crate) fn sub(seed: u32, number: u32) -> u32 {
    crate::craft::noise::hash(seed, number as i32, 4242)
}
