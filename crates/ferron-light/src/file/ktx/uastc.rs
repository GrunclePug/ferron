//! Unpacks blocks of kind UASTC, after section 25 of the Khronos Data Format Specification.

/// What a block shows that can't be.
const WRONG: [[u8; 4]; 16] = [[255, 0, 255, 255]; 16];

/// Which two of its colours each pixel is between, for two pairs: a bit for each pixel.
const PAIRS: [u16; 30] = [
    0xcccc, 0x8888, 0x1111, 0xecc8, 0x377f, 0xfeec, 0x0137, 0x137f, 0xc800, 0x0013, 0xfe80, 0x17ff,
    0x0017, 0x00ff, 0xfff0, 0x0fff, 0xff71, 0x8eff, 0x08ce, 0x008c, 0x7310, 0xceff, 0x7331, 0x088c,
    0xceef, 0x6666, 0xf00f, 0x5555, 0x0f0f, 0x36c9,
];

/// The same for mode 7.
const OTHER_PAIRS: [u16; 19] = [
    0x00f0, 0x4444, 0x0133, 0xcc80, 0xf0ff, 0x2222, 0xffc8, 0xccce, 0x3c03, 0x00ee, 0x7700, 0x3003,
    0x00ce, 0xff80, 0x6fff, 0x1333, 0x11ff, 0x136c, 0x00ef,
];

/// The same for three pairs: two bits for each pixel.
const TRIPLES: [u32; 11] = [
    0xa5a5_0000,
    0xaa00_5555,
    0xaa00_0055,
    0x0000_aa55,
    0x2525_2525,
    0x9494_9494,
    0x5858_5858,
    0x5656_0202,
    0x9292_9292,
    0x55aa_0055,
    0xa050_50a0,
];

/// Small numbers that several ends of colours share.
#[derive(Clone, Copy, PartialEq)]
pub enum Shared {
    None,
    /// From 0 to 2: up to 5 of them in 8 bits.
    Three,
    /// From 0 to 4: up to 3 of them in 7 bits.
    Five,
}

struct Mode {
    /// Hints that only matter for other formats, after the bits of the mode.
    hints: u32,
    /// How many numbers each colour has.
    channels: usize,
    /// How many pairs of colours there are.
    pairs: usize,
    has_two_planes: bool,
    /// Bits for each end of a colour, and for each weight.
    end_bits: u32,
    weight_bits: u32,
    shared: Shared,
}

/// How many bits say the mode, and which one it is.
fn mode(first: u8) -> Option<(u32, u8)> {
    Some(match first & 31 {
        0x00 | 0x04 | 0x08 | 0x0c | 0x10 | 0x14 | 0x18 | 0x1c => (2, 11),
        0x02 | 0x0a | 0x12 | 0x1a => (3, 10),
        0x06 | 0x0e | 0x16 | 0x1e => (3, 12),
        0x01 | 0x11 => (4, 0),
        0x09 | 0x19 => (4, 18),
        0x03 => (5, 3),
        0x07 => (5, 7),
        0x0b => (5, 5),
        0x0d => (5, 14),
        0x0f => (5, 9),
        0x13 => (5, 4),
        0x17 => (5, 8),
        0x1b => (5, 6),
        0x1d => (5, 2),
        0x1f => (5, 13),
        _ => match first & 127 {
            0x15 | 0x55 => (6, 16),
            0x25 | 0x65 => (6, 17),
            0x35 | 0x75 => (6, 1),
            0x05 => (7, 15),
            _ => return None,
        },
    })
}

impl Mode {
    fn new(number: u8) -> Self {
        let i = usize::from(number);
        let shared = match number {
            0 | 3 | 10..=12 => Shared::Three,
            4 | 6 | 7 => Shared::Five,
            _ => Shared::None,
        };
        Self {
            hints: match number {
                0..=8 | 18 => 15,
                10..=12 => 17,
                _ => 23,
            },
            channels: match number {
                0..=8 | 18 => 3,
                9..=14 => 4,
                _ => 2,
            },
            pairs: match number {
                3 => 3,
                2 | 4 | 7 | 9 | 16 => 2,
                _ => 1,
            },
            has_two_planes: matches!(number, 6 | 11 | 13 | 17),
            end_bits: [6, 8, 4, 2, 3, 8, 5, 3, 0, 4, 4, 4, 6, 8, 8, 8, 8, 8, 5][i],
            weight_bits: [4, 2, 3, 2, 2, 3, 2, 2, 0, 2, 4, 2, 3, 1, 2, 4, 2, 2, 5][i],
            shared,
        }
    }
}

/// The bits of a block, from the lowest on.
struct Bits(u128);

impl Bits {
    fn take(&mut self, count: u32) -> u32 {
        let some = self.0 as u32 & ((1 << count) - 1);
        self.0 >>= count;
        some
    }
}

/// An end of a colour as a number up to 255, from its bits and its part of a shared number, as in ASTC.
pub fn end(bits: u32, count: u32, shared: Shared, part: u32) -> u32 {
    let high = bits >> 1;
    let (step, more) = match (shared, count) {
        (Shared::None, 4) => return bits << 4 | bits,
        (Shared::None, 5) => return bits << 3 | bits >> 2,
        (Shared::None, _) => return bits,
        (Shared::Three, 2) => (93, high * 0b1_0001_0110),
        (Shared::Three, 4) => (22, high << 6 | high),
        (Shared::Three, _) => (5, high << 4 | high >> 4),
        (Shared::Five, 3) => (26, high << 7 | high << 1 | high >> 1),
        (Shared::Five, _) => (6, high << 5 | high >> 3),
    };
    let turn = if bits & 1 == 1 { 511 } else { 0 };
    let number = (part * step + more) ^ turn;
    turn & 128 | number >> 2
}

/// A weight as a number up to 64.
fn weight(bits: u32, count: u32) -> u32 {
    let six = match count {
        1 => bits * 63,
        2 => bits * 21,
        3 => bits * 9,
        4 => bits << 2 | bits >> 2,
        _ => bits << 1 | bits >> 4,
    };
    six + u32::from(six > 32)
}

/// The pixels of a block, row by row.
pub fn unpack(block: [u8; 16], is_srgb: bool) -> [[u8; 4]; 16] {
    let Some((mode_bits, number)) = mode(block[0]) else {
        return WRONG;
    };
    let mut bits = Bits(u128::from_le_bytes(block));
    bits.take(mode_bits);
    if number == 8 {
        return [std::array::from_fn(|_| bits.take(8) as u8); 16];
    }
    let mode = Mode::new(number);
    bits.take(mode.hints);

    // For each pixel, which pair it uses.
    let pattern = match mode.pairs {
        2 if number == 7 => OTHER_PAIRS.get(bits.take(5) as usize).copied().map(wide),
        2 => PAIRS.get(bits.take(5) as usize).copied().map(wide),
        3 => TRIPLES.get(bits.take(4) as usize).copied(),
        _ => Some(0),
    };
    let Some(pattern) = pattern else {
        return WRONG;
    };
    let pair = |i: usize| (pattern >> (2 * i) & 3) as usize;
    // The channel with weights of its own.
    let apart = match number {
        6 | 11 | 13 => bits.take(2) as usize,
        17 => 3,
        _ => 4,
    };

    let count = 2 * mode.channels * mode.pairs;
    let mut parts = [0; 18];
    let (base, together) = match mode.shared {
        Shared::None => (1, count),
        Shared::Three => (3, 5),
        Shared::Five => (5, 3),
    };
    if mode.shared != Shared::None {
        for parts in parts[..count].chunks_mut(together) {
            let mut packed = bits.take(match (mode.shared, parts.len()) {
                (Shared::Five, _) => 7,
                (_, 1) => 2,
                (_, 3) => 5,
                _ => 8,
            });
            for part in parts {
                *part = packed % base;
                packed /= base;
            }
        }
    }
    // The low and high end of each channel, for each pair, with 16 bits.
    let full = |value: u32| value << 8 | if is_srgb { 128 } else { value };
    let mut ends = [[[full(255); 4]; 2]; 3];
    for (i, part) in parts[..count].iter().enumerate() {
        let bits = bits.take(mode.end_bits);
        let value = full(end(bits, mode.end_bits, mode.shared, *part));
        let (pair, channel, side) = (i / 2 / mode.channels, i / 2 % mode.channels, i % 2);
        let ends = &mut ends[pair][side];
        match (mode.channels, channel) {
            (2, 0) => ends[..3].fill(value),
            (2, _) => ends[3] = value,
            _ => ends[channel] = value,
        }
    }

    let mut seen = [false; 3];
    std::array::from_fn(|i| {
        let pair = pair(i);
        // The first pixel of each pair has a bit less, which is 0.
        let count = mode.weight_bits - u32::from(!seen[pair]);
        seen[pair] = true;
        let mut read = || weight(bits.take(count), mode.weight_bits);
        let first = read();
        let second = if mode.has_two_planes { read() } else { first };
        let [low, high] = ends[pair];
        std::array::from_fn(|c| {
            let weight = if c == apart { second } else { first };
            let sum = low[c] * (64 - weight) + high[c] * weight + 32;
            (sum >> 14) as u8
        })
    })
}

/// Two bits for each pixel, from one.
fn wide(pattern: u16) -> u32 {
    (0..16).fold(0, |all, i| all | u32::from(pattern >> i & 1) << (2 * i))
}
