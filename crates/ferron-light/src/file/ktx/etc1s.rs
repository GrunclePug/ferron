//! Unpacks blocks of kind ETC1S that are packed with BasisLZ, after appendices C and D of the KTX 2.0 specification.
//! All blocks of a file choose from the same list of colours and the same list of patterns.

use super::super::bytes::{Bytes, Unpacked};

const BROKEN: &str = "its BasisLZ data is broken";

/// How far the four colours of a block lie from the middle one (ETC1's table): the inner two, and the outer two.
const STEPS: [[i32; 2]; 8] = [
    [2, 8],
    [5, 17],
    [9, 29],
    [13, 42],
    [18, 60],
    [24, 80],
    [33, 106],
    [47, 183],
];

/// Bits from the lowest of each byte on.
struct Bits<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Bits<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    /// The next bits, 17 at least, with zeros after the last.
    fn next(&self) -> u32 {
        let rest = &self.bytes[self.at / 8..];
        let three = match rest.first_chunk::<3>() {
            Some(three) => *three,
            None => std::array::from_fn(|i| rest.get(i).copied().unwrap_or(0)),
        };
        u32::from_le_bytes([three[0], three[1], three[2], 0]) >> (self.at % 8)
    }

    fn skip(&mut self, count: usize) -> Unpacked<()> {
        self.at += count;
        if self.at > 8 * self.bytes.len() {
            return Err("its BasisLZ data ends too early");
        }
        Ok(())
    }

    fn take(&mut self, count: u32) -> Unpacked<u32> {
        let some = self.next() & ((1 << count) - 1);
        self.skip(count as usize)?;
        Ok(some)
    }

    /// A number in pieces of some bits, the lowest first. A bit after each says whether another one comes.
    fn number(&mut self, piece: u32) -> Unpacked<usize> {
        let (mut number, mut at) = (0, 0);
        while at < 32 {
            let some = self.take(piece + 1)?;
            number |= (some & ((1 << piece) - 1)) << at;
            if some >> piece == 0 {
                return Ok(number as usize);
            }
            at += piece;
        }
        Err(BROKEN)
    }
}

/// Huffman's codes as in Deflate (RFC 1951): for the next bits, the symbol and how many of them it takes.
struct Letters {
    log: u32,
    codes: Vec<(u16, u8)>,
}

impl Letters {
    /// From how many bits each symbol has.
    fn new(sizes: &[u8]) -> Unpacked<Self> {
        let log = u32::from(sizes.iter().copied().max().unwrap_or(0));
        // The codes in the order of their size fill all numbers with the most bits.
        let mut next = [0_u32; 18];
        for size in sizes.iter().filter(|size| **size > 0) {
            next[usize::from(*size) + 1] += 1 << (log - u32::from(*size));
        }
        for i in 1..next.len() {
            next[i] += next[i - 1];
        }
        let is_full = next[17] == 1 << log;
        let is_single = sizes.iter().filter(|size| **size > 0).count() == 1;
        if log > 0 && !is_full && !is_single {
            return Err(BROKEN);
        }
        let mut codes = vec![(0, 0); 1 << log];
        for (symbol, size) in sizes.iter().enumerate().filter(|(_, size)| **size > 0) {
            let next = &mut next[usize::from(*size)];
            // The first bit of a code comes first, so it is the lowest here.
            let code = *next << (32 - log);
            for code in codes[code.reverse_bits() as usize..]
                .iter_mut()
                .step_by(1 << size)
            {
                *code = (symbol as u16, *size);
            }
            *next += 1 << (log - u32::from(*size));
        }
        Ok(Self { log, codes })
    }

    fn read(bits: &mut Bits<'_>) -> Unpacked<Self> {
        const ORDER: [u8; 21] = [
            17, 18, 19, 20, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15, 16,
        ];
        let count = bits.take(14)? as usize;
        let small = bits.take(5)? as usize;
        let mut sizes = [0; 21];
        for i in ORDER.get(..small).ok_or(BROKEN)? {
            sizes[usize::from(*i)] = bits.take(3)? as u8;
        }
        let small = Self::new(&sizes)?;
        let mut sizes = Vec::with_capacity(count);
        while sizes.len() < count {
            let symbol = small.next(bits)?;
            let last = sizes.last().copied().unwrap_or(0);
            let (size, times) = match symbol {
                0..=16 => (symbol as u8, 1),
                17 => (0, 3 + bits.take(3)?),
                18 => (0, 11 + bits.take(7)?),
                19 => (last, 3 + bits.take(2)?),
                _ => (last, 7 + bits.take(7)?),
            };
            if symbol > 18 && last == 0 {
                return Err(BROKEN);
            }
            sizes.resize(sizes.len() + times as usize, size);
        }
        if sizes.len() > count {
            return Err(BROKEN);
        }
        Self::new(&sizes)
    }

    fn next(&self, bits: &mut Bits<'_>) -> Unpacked<usize> {
        let (symbol, size) = self.codes[(bits.next() & ((1 << self.log) - 1)) as usize];
        if size == 0 {
            return Err(BROKEN);
        }
        bits.skip(size.into())?;
        Ok(symbol.into())
    }
}

/// What all blocks of a file share.
pub struct Book {
    /// Where the blocks of the first picture lie in its level, and those of its other numbers.
    pub first: [u64; 2],
    pub second: [u64; 2],
    /// Lists of four colours.
    colours: Vec<[[u8; 3]; 4]>,
    /// Which of the four each pixel has: two bits for each, row by row.
    patterns: Vec<u32>,
    /// How to read which colours a block has (from one nearby, or how far on in the list) and which pattern (from
    /// the list, or one of the last, or the last one some times).
    nearby: Letters,
    further: Letters,
    pattern: Letters,
    times: Letters,
    /// How many of the last patterns are kept.
    recent: usize,
}

/// The number of the colours of a block, and that of its pattern.
pub type Block = [u16; 2];

impl Book {
    pub fn read(shared: &mut Bytes<'_>, pictures: u32) -> Unpacked<Self> {
        let counts = [shared.number(2)? as usize, shared.number(2)? as usize];
        let sizes = [shared.u32()?, shared.u32()?, shared.u32()?];
        shared.take(4)?;
        // The first picture is the largest.
        let is_film = shared.u32()? & 2 != 0;
        let mut place = || Ok::<_, &str>([u64::from(shared.u32()?), u64::from(shared.u32()?)]);
        let (first, second) = (place()?, place()?);
        shared.take(20 * (pictures as usize - 1))?;
        let mut part = |i: usize| shared.take(sizes[i] as usize).map(Bits::new);
        let (mut colours, mut patterns, mut tables) = (part(0)?, part(1)?, part(2)?);
        if is_film {
            return Err("it is a part of a film");
        }
        if counts.contains(&0) {
            return Err(BROKEN);
        }
        Ok(Self {
            first,
            second,
            colours: read_colours(&mut colours, counts[0])?,
            patterns: read_patterns(&mut patterns, counts[1])?,
            nearby: Letters::read(&mut tables)?,
            further: Letters::read(&mut tables)?,
            pattern: Letters::read(&mut tables)?,
            times: Letters::read(&mut tables)?,
            recent: tables.take(13)? as usize,
        })
    }

    /// A pixel of a block.
    pub fn colour(&self, [colours, pattern]: Block, at: usize) -> [u8; 3] {
        let which = self.patterns[usize::from(pattern)] >> (2 * at) & 3;
        self.colours[usize::from(colours)][which as usize]
    }

    /// The blocks of a picture, row by row.
    pub fn slice(&self, packed: &[u8], [wide, high]: [usize; 2]) -> Unpacked<Vec<Block>> {
        /// This many patterns at least are said by one symbol, and the largest one says that a number follows.
        const LEAST: usize = 3;
        const MANY: usize = 63;
        /// The symbol that repeats the last one for blocks nearby.
        const AGAIN: usize = 256;

        let mut bits = Bits::new(packed);
        let mut blocks: Vec<Block> = Vec::with_capacity(wide * high);
        // For 2x2 blocks: where each has its colours from, with two bits for each.
        let (mut last, mut repeats) = (0, 0);
        let mut below = vec![0; wide.div_ceil(2)];
        let mut recent = Recent::new(self.recent);
        let mut same = 0_usize;
        let mut colours = 0;
        for y in 0..high {
            let mut nearby = 0;
            for x in 0..wide {
                if x % 2 == 0 && y % 2 == 0 {
                    if repeats > 0 {
                        repeats -= 1;
                    } else {
                        let symbol = self.nearby.next(&mut bits)?;
                        if symbol == AGAIN {
                            repeats = bits.number(4)?.saturating_add(LEAST - 1);
                        } else {
                            last = symbol;
                        }
                    }
                    nearby = last;
                    below[x / 2] = last >> 4;
                } else if x % 2 == 0 {
                    nearby = below[x / 2];
                }
                let above = |back: usize| {
                    let at = (y * wide + x).checked_sub(wide + back);
                    at.and_then(|at| blocks.get(at)).ok_or(BROKEN)
                };
                colours = match nearby & 3 {
                    0 if x > 0 => colours,
                    1 => usize::from(above(0)?[0]),
                    2 if x > 0 => usize::from(above(1)?[0]),
                    3 => {
                        let on = colours + self.further.next(&mut bits)?;
                        on.checked_sub(self.colours.len()).unwrap_or(on)
                    }
                    _ => return Err(BROKEN),
                };
                nearby >>= 2;

                let count = self.patterns.len();
                let symbol = if same > 0 {
                    same -= 1;
                    count
                } else {
                    let symbol = self.pattern.next(&mut bits)?;
                    if symbol == count + self.recent {
                        same = match self.times.next(&mut bits)? {
                            MANY => bits.number(7)?.saturating_add(LEAST - 1),
                            few => few + LEAST - 1,
                        };
                        count
                    } else {
                        symbol
                    }
                };
                let pattern = if symbol < count {
                    recent.add(symbol);
                    symbol
                } else {
                    recent.take(symbol - count).ok_or(BROKEN)?
                };
                if colours >= self.colours.len() {
                    return Err(BROKEN);
                }
                blocks.push([colours as u16, pattern as u16]);
            }
        }
        Ok(blocks)
    }
}

/// The last patterns, with those that are used often near the front.
struct Recent {
    patterns: Vec<usize>,
    next: usize,
}

impl Recent {
    fn new(count: usize) -> Self {
        Self {
            patterns: vec![0; count],
            next: count / 2,
        }
    }

    fn add(&mut self, pattern: usize) {
        if let Some(place) = self.patterns.get_mut(self.next) {
            *place = pattern;
            self.next += 1;
            if self.next == self.patterns.len() {
                self.next /= 2;
            }
        }
    }

    fn take(&mut self, number: usize) -> Option<usize> {
        let pattern = *self.patterns.get(number)?;
        self.patterns.swap(number, number / 2);
        Some(pattern)
    }
}

fn read_colours(bits: &mut Bits<'_>, count: usize) -> Unpacked<Vec<[[u8; 3]; 4]>> {
    let further = [
        Letters::read(bits)?,
        Letters::read(bits)?,
        Letters::read(bits)?,
    ];
    let steps = Letters::read(bits)?;
    let is_grey = bits.take(1)? == 1;
    let mut step = 0;
    let mut middle = [16_usize; 3];
    let mut colours = Vec::with_capacity(count);
    for _ in 0..count {
        step = (step + steps.next(bits)?) & 7;
        for channel in middle.iter_mut().take(if is_grey { 1 } else { 3 }) {
            let letters = match *channel {
                0..=9 => &further[0],
                10..=21 => &further[1],
                _ => &further[2],
            };
            *channel = (*channel + letters.next(bits)?) & 31;
        }
        if is_grey {
            middle = [middle[0]; 3];
        }
        let [inner, outer] = STEPS[step];
        colours.push([-outer, -inner, inner, outer].map(|more| {
            middle.map(|v| {
                let v = (v << 3 | v >> 2) as i32;
                (v + more).clamp(0, 255) as u8
            })
        }));
    }
    Ok(colours)
}

fn read_patterns(bits: &mut Bits<'_>, count: usize) -> Unpacked<Vec<u32>> {
    if bits.take(2)? != 0 {
        return Err(BROKEN);
    }
    let is_plain = bits.take(1)? == 1;
    let changes = if is_plain {
        None
    } else {
        Some(Letters::read(bits)?)
    };
    let mut patterns = Vec::with_capacity(count);
    let mut last = [0_u8; 4];
    for i in 0..count {
        for row in &mut last {
            *row = match &changes {
                Some(changes) if i > 0 => *row ^ changes.next(bits)? as u8,
                _ => bits.take(8)? as u8,
            };
        }
        patterns.push(u32::from_le_bytes(last));
    }
    Ok(patterns)
}
