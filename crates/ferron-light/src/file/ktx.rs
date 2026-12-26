//! Pictures in files of kind KTX 2.0, as `KHR_texture_basisu` allows them: blocks of kind ETC1S that are packed with
//! BasisLZ, or blocks of kind UASTC, which may be packed with Zstandard. The smaller copies in them aren't used.

mod etc1s;
mod uastc;

use super::bytes::{Bytes, ENDS, Unpacked};
use super::zstd;
use crate::Picture;

pub const MAGIC: [u8; 12] = *b"\xabKTX 20\xbb\r\n\x1a\n";

const UNKNOWN: &str = "its KTX2 file isn't one that glTF allows";

/// The start of a file.
struct Head {
    size: [u32; 2],
    levels: u32,
    packing: u32,
    /// Where the description of the pixels, and what all levels share, begin and how long they are.
    format: [u64; 2],
    shared: [u64; 2],
    /// The same for the largest level, and its size when it is unpacked.
    level: [u64; 3],
}

impl Head {
    fn read(file: &[u8]) -> Unpacked<Self> {
        let mut bytes = Bytes(file);
        if bytes.take(12)? != MAGIC {
            return Err(UNKNOWN);
        }
        let format = bytes.u32()?;
        let _wide = bytes.u32()?;
        let size = [bytes.u32()?, bytes.u32()?];
        let [depth, layers, faces, levels, packing] = [
            bytes.u32()?,
            bytes.u32()?,
            bytes.u32()?,
            bytes.u32()?,
            bytes.u32()?,
        ];
        let is_flat = depth == 0 && layers == 0 && faces == 1;
        if format != 0 || !is_flat || size.contains(&0) || levels > 32 {
            return Err(UNKNOWN);
        }
        let format = [bytes.u32()?, bytes.u32()?].map(u64::from);
        // Words that somebody wrote about it.
        bytes.take(8)?;
        Ok(Self {
            size,
            levels: levels.max(1),
            packing,
            format,
            shared: [bytes.number(8)?, bytes.number(8)?],
            level: [bytes.number(8)?, bytes.number(8)?, bytes.number(8)?],
        })
    }
}

/// Some bytes of a file.
fn part(file: &[u8], [from, count]: [u64; 2]) -> Unpacked<&[u8]> {
    let end = from.checked_add(count).ok_or(ENDS)?;
    let range = usize::try_from(from).map_err(|_| ENDS)?..usize::try_from(end).map_err(|_| ENDS)?;
    file.get(range).ok_or(ENDS)
}

/// How many pixels it has on its sides.
pub fn size(file: &[u8]) -> Unpacked<[u32; 2]> {
    Ok(Head::read(file)?.size)
}

/// How the pixels are described.
struct Format {
    model: u32,
    is_srgb: bool,
    /// What the blocks are for, and the second ones if there are two.
    channels: [Option<u32>; 2],
}

impl Format {
    fn read(part: &[u8]) -> Unpacked<Self> {
        let mut bytes = Bytes(part);
        // Its size, and that of its only block.
        let (_, kind, size) = (bytes.u32()?, bytes.u32()?, bytes.u32()? >> 16);
        if kind != 0 {
            return Err(UNKNOWN);
        }
        let model = bytes.u32()?;
        bytes.take(12)?;
        let mut channels = [None; 2];
        for channel in channels
            .iter_mut()
            .take(size.saturating_sub(24) as usize / 16)
        {
            *channel = Some(bytes.u32()? >> 24 & 15);
            bytes.take(12)?;
        }
        Ok(Self {
            model: model & 255,
            is_srgb: model >> 16 & 255 == 2,
            channels,
        })
    }
}

/// The largest level of a file.
pub fn read(file: &[u8]) -> Unpacked<Picture> {
    let head = Head::read(file)?;
    let format = Format::read(part(file, head.format)?)?;
    let [from, count, plain] = head.level;
    let level = part(file, [from, count])?;
    let blocks = head.size.map(|side| side.div_ceil(4) as usize);
    match (format.model, head.packing) {
        (163, 1) => {
            let mut shared = Bytes(part(file, head.shared)?);
            let book = etc1s::Book::read(&mut shared, head.levels)?;
            let first = book.slice(part(level, book.first)?, blocks)?;
            let mut picture = Picture {
                size: head.size,
                pixels: vec![[0, 0, 0, 255]; head.size[0] as usize * head.size[1] as usize],
            };
            fill(&mut picture, |i, pixel, at| {
                pixel[..3].copy_from_slice(&book.colour(first[i], at));
            });
            // The second blocks are for one number, which is the same in all of their channels.
            let channel = match format.channels[1] {
                None => return Ok(picture),
                Some(4) => 1,
                Some(15) => 3,
                _ => return Err(UNKNOWN),
            };
            let second = book.slice(part(level, book.second)?, blocks)?;
            fill(&mut picture, |i, pixel, at| {
                if channel == 1 {
                    pixel[2] = 0;
                }
                pixel[channel] = book.colour(second[i], at)[1];
            });
            Ok(picture)
        }
        (166, 0 | 2) => {
            let size = 16 * blocks[0] * blocks[1];
            let unpacked;
            let level = if head.packing == 0 {
                level
            } else if plain == size as u64 {
                unpacked = zstd::unpack(level, size)?;
                &unpacked
            } else {
                return Err("its largest level has a wrong size");
            };
            let blocks = level.as_chunks::<16>().0;
            if level.len() != size {
                return Err("its largest level has a wrong size");
            }
            // For two numbers, the second may be where alpha is.
            let second_is_last = format.channels[0] == Some(5);
            let mut picture = Picture {
                size: head.size,
                pixels: vec![[0; 4]; head.size[0] as usize * head.size[1] as usize],
            };
            let mut now = (usize::MAX, [[0; 4]; 16]);
            fill(&mut picture, |i, pixel, at| {
                if now.0 != i {
                    now = (i, uastc::unpack(blocks[i], format.is_srgb));
                }
                *pixel = now.1[at];
                if second_is_last {
                    *pixel = [pixel[0], pixel[3], 0, 255];
                }
            });
            Ok(picture)
        }
        _ => Err(UNKNOWN),
    }
}

/// Go through all pixels, block by block, with the number of the block and the place in it. What lies beyond the
/// picture is left out.
fn fill(picture: &mut Picture, mut paint: impl FnMut(usize, &mut [u8; 4], usize)) {
    let [wide, high] = picture.size.map(|side| side as usize);
    let mut block = 0;
    for top in (0..high).step_by(4) {
        for left in (0..wide).step_by(4) {
            for y in 0..4.min(high - top) {
                let row = &mut picture.pixels[(top + y) * wide + left..][..4.min(wide - left)];
                for (x, pixel) in row.iter_mut().enumerate() {
                    paint(block, pixel, 4 * y + x);
                }
            }
            block += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILES: [&[u8]; 2] = [
        include_bytes!("../../tests/files/uastc.ktx2"),
        include_bytes!("../../tests/files/etc1s.ktx2"),
    ];

    #[test]
    fn broken_files_are_refused() {
        for file in FILES {
            let whole = read(file).expect("it is fine");
            // The largest level is the last one in the file.
            for end in 0..file.len() {
                assert!(read(&file[..end]).is_err(), "it opens with {end} bytes");
            }
            let (mut refused, mut other) = (0, 0);
            for i in 0..file.len() {
                for change in [1, 0x40, 0xff] {
                    let mut broken = file.to_vec();
                    broken[i] ^= change;
                    // Its size is looked at before it is read.
                    if size(&broken).is_ok_and(|size| size == whole.size) {
                        match read(&broken) {
                            Ok(made) => other += u32::from(made.pixels != whole.pixels),
                            Err(_) => refused += 1,
                        }
                    }
                }
            }
            println!("{refused} refused, {other} with another picture");
            assert!(refused > 100 && other > 100);
        }
    }

    #[test]
    fn other_kinds_are_refused() {
        for file in FILES {
            // Another format, a depth, layers, six sides and another way to pack.
            for (at, value) in [(12, 37), (28, 2), (32, 3), (36, 6), (44, 3)] {
                let mut other = file.to_vec();
                other[at] = value;
                assert_eq!(read(&other).err(), Some(UNKNOWN), "byte {at}");
            }
        }
    }

    /// Ends of colours from bits and shared numbers, as in the tables of the specification.
    #[test]
    fn small_numbers_become_colours() {
        for (shared, count, part, bits, want) in [
            (uastc::Shared::Three, 2, 1, 2, 92),
            (uastc::Shared::Three, 4, 2, 5, 212),
            (uastc::Shared::Three, 6, 2, 63, 129),
            (uastc::Shared::Five, 3, 4, 2, 58),
            (uastc::Shared::Five, 5, 3, 30, 124),
            (uastc::Shared::None, 5, 0, 0b10110, 0b1011_0101),
        ] {
            assert_eq!(uastc::end(bits, count, shared, part), want);
        }
    }
}
