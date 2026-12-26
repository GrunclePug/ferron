//! Unpacks tables of numbers from the extensions `KHR_meshopt_compression` and `EXT_meshopt_compression`,
//! after their texts.

use super::bytes::{Bytes, ENDS, LONGER, Unpacked};
use super::json::{Filter, Meshopt, Mode};

/// A number in pieces of 7 bits, the lowest first.
fn number(bytes: &mut Bytes<'_>) -> Unpacked<u32> {
    let mut number = 0;
    for i in 0..5 {
        let byte = bytes.byte()?;
        number |= u32::from(byte & 127) << (7 * i);
        if byte < 128 {
            return Ok(number);
        }
    }
    Err("a number in it has too many bytes")
}

/// The bytes of a table. `most` is how many it may have.
pub fn unpack(view: &Meshopt, packed: &[u8], most: u64) -> Unpacked<Vec<u8>> {
    let stride = view.byte_stride;
    let size = view.count.checked_mul(stride);
    if size.is_none_or(|size| size > most) {
        return Err("it is too large");
    }
    let (count, stride) = (view.count as usize, stride as usize);
    let small = stride == 2 || stride == 4;
    match view.mode {
        Mode::Attributes => {
            if stride == 0 || stride > 256 || !stride.is_multiple_of(4) {
                return Err("its elements have a size that can't be");
            }
            let mut table = attributes(packed, count, stride)?;
            filter(view.filter, &mut table, stride)?;
            Ok(table)
        }
        Mode::Triangles if small && count.is_multiple_of(3) => triangles(packed, count / 3, stride),
        Mode::Indices if small => indices(packed, count, stride),
        _ => Err("its elements have a size that can't be"),
    }
}

/// Undoes `(v << 1) ^ (v >> 7)`, which gives small numbers for those near 0 on both sides.
fn signed(v: u32) -> u32 {
    (v >> 1) ^ (v & 1).wrapping_neg()
}

/// Mode 0: how each byte differs from the element before.
fn attributes(packed: &[u8], count: usize, stride: usize) -> Unpacked<Vec<u8>> {
    let is_new = match packed.first() {
        Some(0xa0) => false,
        Some(0xa1) => true,
        _ => return Err("it is packed in an unknown way"),
    };
    let channels = if is_new { stride / 4 } else { 0 };
    // The first element, and how the others differ, are at the end.
    let tail = (stride + channels).max(if is_new { 24 } else { 32 });
    let Some(body) = packed.len().checked_sub(tail).filter(|end| *end >= 1) else {
        return Err(ENDS);
    };
    let last = &packed[packed.len() - stride - channels..];
    let (first, modes) = last.split_at(stride);
    if modes.iter().any(|mode| match mode & 15 {
        0 | 1 => *mode > 15,
        2 => false,
        _ => true,
    }) {
        return Err("it is packed in an unknown way");
    }
    let mut before = first.to_vec();
    let mut bytes = Bytes(&packed[1..body]);
    let block = ((8192 / stride) & !15).min(256);
    let mut table = Vec::new();
    // For each byte of an element, how it changes in the elements of a block.
    let mut changes = vec![0_u8; 256 * stride];
    while table.len() < count * stride {
        let some = (count - table.len() / stride).min(block);
        let groups = some.div_ceil(16);
        let controls = bytes.take(channels)?;
        for (k, changes) in changes.as_chunks_mut::<256>().0.iter_mut().enumerate() {
            let changes = &mut changes[..16 * groups];
            // How many bits a change can have, for the two bits of each group.
            let bits = if is_new {
                match controls[k / 4] >> (2 * (k % 4)) & 3 {
                    0 => [0, 1, 2, 4],
                    1 => [1, 2, 4, 8],
                    2 => {
                        changes.fill(0);
                        continue;
                    }
                    _ => {
                        // These aren't filled up to a whole group.
                        changes[..some].copy_from_slice(bytes.take(some)?);
                        continue;
                    }
                }
            } else {
                [0, 2, 4, 8]
            };
            let headers = bytes.take(groups.div_ceil(4))?;
            for (i, group) in changes.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                let bits = bits[usize::from(headers[i / 4] >> (2 * (i % 4)) & 3)];
                self::group(&mut bytes, bits, group)?;
            }
        }
        for i in 0..some {
            let change = |k: usize| u32::from(changes[256 * k + i]);
            for (c, before) in before.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                match modes.get(c).map_or(0, |mode| mode & 15) {
                    0 => {
                        for (k, before) in before.iter_mut().enumerate() {
                            *before = before.wrapping_add(signed(change(4 * c + k)) as u8);
                        }
                    }
                    1 => {
                        for (k, before) in before.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                            let at = 4 * c + 2 * k;
                            let more = signed(change(at) | change(at + 1) << 8) as u16;
                            let old = u16::from_le_bytes(*before);
                            *before = old.wrapping_add(more).to_le_bytes();
                        }
                    }
                    _ => {
                        let at = 4 * c;
                        let turned = (0..4).fold(0, |all, k| all | change(at + k) << (8 * k));
                        // They were turned to the left to pack them.
                        let flips = turned.rotate_right(u32::from(modes[c] >> 4)).to_le_bytes();
                        for (before, flips) in before.iter_mut().zip(flips) {
                            *before ^= flips;
                        }
                    }
                }
            }
            table.extend_from_slice(&before);
        }
    }
    // What fills up the end is empty.
    if bytes.0.is_empty() {
        Ok(table)
    } else {
        Err(LONGER)
    }
}

/// 16 changes with so many bits. One with all bits set comes later as a whole byte.
fn group(bytes: &mut Bytes<'_>, bits: usize, group: &mut [u8; 16]) -> Unpacked<()> {
    match bits {
        0 => group.fill(0),
        8 => group.copy_from_slice(bytes.take(16)?),
        _ => {
            let short = bytes.take(2 * bits)?;
            let all = (1_u8 << bits) - 1;
            for (i, change) in group.iter_mut().enumerate() {
                let at = i * bits % 8;
                // Only single bits begin with the lowest.
                let shift = if bits == 1 { at } else { 8 - bits - at };
                *change = short[i * bits / 8] >> shift & all;
                if *change == all {
                    *change = bytes.byte()?;
                }
            }
        }
    }
    Ok(())
}

/// The last 16 of something. The newest has number 0.
struct Recent<T> {
    ring: [Option<T>; 16],
    next: usize,
}

impl<T: Copy> Recent<T> {
    fn new() -> Self {
        Self {
            ring: [None; 16],
            next: 0,
        }
    }

    fn push(&mut self, value: T) {
        self.ring[self.next] = Some(value);
        self.next = (self.next + 1) % 16;
    }

    fn get(&self, number: u8) -> Unpacked<T> {
        self.ring[(self.next + 15 - usize::from(number)) % 16]
            .ok_or("it uses a corner before it has any")
    }
}

/// Corners of triangles that have to be found again.
struct Corners<'a> {
    bytes: Bytes<'a>,
    /// The next one that no triangle had yet.
    fresh: u32,
    /// The last that was given by its number.
    last: u32,
    corners: Recent<u32>,
    edges: Recent<[u32; 2]>,
}

impl Corners<'_> {
    fn fresh(&mut self) -> u32 {
        let corner = self.fresh;
        self.fresh = corner.wrapping_add(1);
        corner
    }

    fn told(&mut self) -> Unpacked<u32> {
        self.last = self.last.wrapping_add(signed(number(&mut self.bytes)?));
        Ok(self.last)
    }

    /// A corner for a number of 4 bits, and whether it goes to the recent ones.
    fn corner(&mut self, how: u8) -> Unpacked<(u32, bool)> {
        Ok(match how {
            0 => (self.fresh(), true),
            15 => (self.told()?, true),
            _ => (self.corners.get(how - 1)?, false),
        })
    }

    fn triangle(&mut self, code: u8, table: &[u8; 16]) -> Unpacked<[u32; 3]> {
        let (high, low) = (code >> 4, code & 15);
        if high < 15 {
            let [a, b] = self.edges.get(high)?;
            let (c, is_new) = match low {
                13 | 14 => {
                    let step = if low == 13 { u32::MAX } else { 1 };
                    self.last = self.last.wrapping_add(step);
                    (self.last, true)
                }
                0 | 15 => self.corner(low)?,
                // Here, the recent ones count from 0, but that is the end of the edge.
                _ => (self.corners.get(low)?, false),
            };
            self.edges.push([c, b]);
            self.edges.push([a, c]);
            if is_new {
                self.corners.push(c);
            }
            return Ok([a, b, c]);
        }
        let (a, pair) = if low < 14 {
            (self.fresh(), table[usize::from(low)])
        } else {
            let pair = self.bytes.byte()?;
            if pair == 0 {
                self.fresh = 0;
            }
            let a = if low == 14 {
                self.fresh()
            } else {
                self.told()?
            };
            (a, pair)
        };
        let (b, b_new) = self.corner(pair >> 4)?;
        let (c, c_new) = self.corner(pair & 15)?;
        self.edges.push([b, a]);
        self.edges.push([c, b]);
        self.edges.push([a, c]);
        self.corners.push(a);
        if b_new {
            self.corners.push(b);
        }
        if c_new {
            self.corners.push(c);
        }
        Ok([a, b, c])
    }
}

/// Mode 1: a byte for most triangles, because they share edges with others nearby.
fn triangles(packed: &[u8], count: usize, stride: usize) -> Unpacked<Vec<u8>> {
    let mut bytes = Bytes(packed);
    if bytes.byte()? != 0xe1 {
        return Err("it is packed in an unknown way");
    }
    let codes = bytes.take(count)?;
    let (rest, table) = bytes.0.split_last_chunk::<16>().ok_or(ENDS)?;
    if table[14..] != [0, 0] || table.iter().any(|pair| pair >> 4 == 15 || pair & 15 == 15) {
        return Err("its table of pairs is wrong");
    }
    let mut corners = Corners {
        bytes: Bytes(rest),
        fresh: 0,
        last: 0,
        corners: Recent::new(),
        edges: Recent::new(),
    };
    let mut made = Vec::with_capacity(3 * count * stride);
    for code in codes {
        for corner in corners.triangle(*code, table)? {
            made.extend_from_slice(&corner.to_le_bytes()[..stride]);
        }
    }
    if corners.bytes.0.is_empty() {
        Ok(made)
    } else {
        Err(LONGER)
    }
}

/// Mode 2: how each number differs from one of the two before.
fn indices(packed: &[u8], count: usize, stride: usize) -> Unpacked<Vec<u8>> {
    let mut bytes = Bytes(packed);
    if bytes.byte()? != 0xd1 {
        return Err("it is packed in an unknown way");
    }
    let end = bytes.0.len().checked_sub(4).ok_or(ENDS)?;
    let mut bytes = Bytes(&bytes.0[..end]);
    // Each needs a byte at least.
    if count > end {
        return Err(ENDS);
    }
    let mut last = [0_u32; 2];
    let mut made = Vec::with_capacity(count * stride);
    for _ in 0..count {
        let number = number(&mut bytes)?;
        let last = &mut last[number as usize & 1];
        *last = last.wrapping_add(signed(number >> 1));
        made.extend_from_slice(&last.to_le_bytes()[..stride]);
    }
    if bytes.0.is_empty() {
        Ok(made)
    } else {
        Err(LONGER)
    }
}

fn filter(filter: Filter, table: &mut [u8], stride: usize) -> Unpacked<()> {
    let wrong = Err("its elements have a size that doesn't fit its filter");
    match filter {
        Filter::None => {}
        Filter::Octahedral if stride == 4 => {
            for element in table.as_chunks_mut::<4>().0 {
                let [x, y, one, _] = element.map(|v| f32::from(v as i8));
                let way = octahedral(x, y, one).map(|v| nearest(v * 127.0) as i8 as u8);
                element[..3].copy_from_slice(&way);
            }
        }
        Filter::Octahedral if stride == 8 => {
            for element in table.as_chunks_mut::<8>().0 {
                let [x, y, one, _] = shorts(element).map(f32::from);
                for (i, v) in octahedral(x, y, one).into_iter().enumerate() {
                    let v = nearest(v * 32767.0) as i16;
                    element[2 * i..][..2].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        Filter::Quaternion if stride == 8 => {
            for element in table.as_chunks_mut::<8>().0 {
                let [x, y, z, last] = shorts(element);
                let one = f32::from(last | 3);
                let part = |v: i16| f32::from(v) / one * std::f32::consts::FRAC_1_SQRT_2;
                let [x, y, z] = [x, y, z].map(part);
                let w = libm::sqrtf((1.0 - x * x - y * y - z * z).max(0.0));
                for (i, v) in [w, x, y, z].into_iter().enumerate() {
                    let at = 2 * ((usize::from(last as u16) + i) % 4);
                    let v = nearest(v * 32767.0) as i16;
                    element[at..at + 2].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        Filter::Exponential => {
            for number in table.as_chunks_mut::<4>().0 {
                let v = i32::from_le_bytes(*number);
                let size = (v << 8 >> 8) as f32;
                *number = libm::ldexpf(size, v >> 24).to_le_bytes();
            }
        }
        Filter::Color if stride == 4 => {
            for element in table.as_chunks_mut::<4>().0 {
                let [y, orange, green, alpha] = *element;
                let chroma = [orange, green].map(|v| i32::from(v as i8));
                *element = colour(y.into(), chroma, alpha.into(), 255.0).map(|v| v as u8);
            }
        }
        Filter::Color if stride == 8 => {
            for element in table.as_chunks_mut::<8>().0 {
                let [y, orange, green, alpha] = shorts(element);
                let chroma = [orange, green].map(i32::from);
                let [y, alpha] = [y, alpha].map(|v| u32::from(v as u16));
                let made = colour(y, chroma, alpha, 65535.0);
                for (i, v) in made.into_iter().enumerate() {
                    element[2 * i..][..2].copy_from_slice(&(v as u16).to_le_bytes());
                }
            }
        }
        _ => return wrong,
    }
    Ok(())
}

fn shorts(element: &[u8; 8]) -> [i16; 4] {
    std::array::from_fn(|i| i16::from_le_bytes([element[2 * i], element[2 * i + 1]]))
}

/// The nearest whole number, and away from 0 in the middle of two.
fn nearest(v: f32) -> f32 {
    libm::roundf(v)
}

/// A direction from its place on an octahedron that was unfolded.
fn octahedral(x: f32, y: f32, one: f32) -> [f32; 3] {
    let (x, y) = (x / one, y / one);
    let z = 1.0 - x.abs() - y.abs();
    let under = z.min(0.0);
    let (x, y) = (x - under.copysign(x), y - under.copysign(y));
    glam::Vec3::new(x, y, z).normalize_or(glam::Vec3::Z).into()
}

/// Red, green, blue and alpha from brightness and two differences. The highest bit of `alpha` says how many bits
/// they all have.
fn colour(y: u32, [orange, green]: [i32; 2], alpha: u32, most: f32) -> [f32; 4] {
    let all = u32::MAX.checked_shr(alpha.leading_zeros()).unwrap_or(0);
    let y = y as i32;
    let rest = alpha & all >> 1;
    let rgb = [y + orange - green, y + green, y - orange - green];
    let parts = [rgb[0], rgb[1], rgb[2], (rest << 1 | rest & 1) as i32];
    parts.map(|v| nearest(v as f32 * most / all.max(1) as f32).clamp(0.0, most))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A packed table, and what it should be.
    struct Case {
        name: &'static str,
        view: Meshopt,
        packed: Vec<u8>,
        /// How many bytes a number has.
        wide: usize,
        numbers: Vec<u32>,
    }

    /// The tables that meshoptimizer tests itself with.
    fn cases() -> Vec<Case> {
        let text = include_str!("../../tests/files/meshopt.txt");
        let lines: Vec<&str> = text
            .lines()
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .collect();
        let case = |lines: &[&'static str; 4]| {
            let [name, head, packed, numbers] = *lines;
            let head: Vec<&str> = head.split(' ').collect();
            let json = format!(
                r#"{{"buffer": 0, "byteLength": {}, "mode": "{}", "filter": "{}", "count": {}, "byteStride": {}}}"#,
                packed.len() / 2,
                head[1],
                head[2],
                head[3],
                head[4]
            );
            let hex = |i| u8::from_str_radix(&packed[i..i + 2], 16).unwrap();
            Case {
                name,
                view: serde_json::from_str(&json).unwrap(),
                packed: (0..packed.len()).step_by(2).map(hex).collect(),
                wide: head[0].parse().unwrap(),
                numbers: numbers.split(' ').map(|n| n.parse().unwrap()).collect(),
            }
        };
        lines.as_chunks::<4>().0.iter().map(case).collect()
    }

    #[test]
    fn tables_come_out_as_they_went_in() {
        let cases = cases();
        assert_eq!(cases.len(), 17);
        for case in cases {
            let table = unpack(&case.view, &case.packed, 1 << 20)
                .unwrap_or_else(|why| panic!("{}: {why}", case.name));
            let numbers: Vec<u32> = table
                .chunks_exact(case.wide)
                .map(|bytes| {
                    let part = |all, byte: &u8| all << 8 | u32::from(*byte);
                    bytes.iter().rev().fold(0, part)
                })
                .collect();
            assert_eq!(numbers, case.numbers, "{}", case.name);
        }
    }

    #[test]
    fn broken_tables_are_refused() {
        for case in cases() {
            let size = (case.view.count * case.view.byte_stride) as usize;
            assert!(unpack(&case.view, &case.packed, size as u64 - 1).is_err());
            for end in 0..case.packed.len() {
                let cut = unpack(&case.view, &case.packed[..end], 1 << 20);
                assert!(cut.is_err(), "{} opens with {end} bytes", case.name);
            }
            let mut refused = 0;
            for i in 0..case.packed.len() {
                for other in 0..=255 {
                    let mut packed = case.packed.clone();
                    packed[i] = other;
                    match unpack(&case.view, &packed, 1 << 20) {
                        Ok(table) => assert_eq!(table.len(), size),
                        Err(_) => refused += 1,
                    }
                }
            }
            assert!(refused >= 254, "{}: only {refused} refused", case.name);
            // Any other size for the same bytes.
            for count in [0, 1, 3, 15, 17, 4096, 1 << 40, u64::MAX] {
                for byte_stride in [0, 1, 2, 4, 6, 8, 12, 252, 256, 260, u64::MAX] {
                    let view = Meshopt {
                        buffer: 0,
                        byte_offset: 0,
                        byte_length: case.view.byte_length,
                        byte_stride,
                        count,
                        mode: case.view.mode,
                        filter: case.view.filter,
                    };
                    if let Ok(table) = unpack(&view, &case.packed, 1 << 20) {
                        assert_eq!(table.len() as u64, count * byte_stride);
                    }
                }
            }
        }
    }
}
