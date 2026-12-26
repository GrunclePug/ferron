//! Unpacks Zstandard, after RFC 8878. Dictionaries aren't known, and checksums aren't compared.

use super::bytes::{Bytes, ENDS, LONGER, Unpacked};

/// The most bytes that a block can become.
const MOST_IN_BLOCK: usize = 128 << 10;

const BROKEN: &str = "its Zstandard data is broken";

/// Unpack some frames that have to become so many bytes.
pub fn unpack(packed: &[u8], size: usize) -> Unpacked<Vec<u8>> {
    let mut bytes = Bytes(packed);
    let mut made = Vec::new();
    while !bytes.0.is_empty() {
        match bytes.u32()? {
            0xfd2f_b528 => frame(&mut bytes, &mut made, size)?,
            0x184d_2a50..=0x184d_2a5f => {
                let count = bytes.u32()?;
                bytes.take(count as usize)?;
            }
            _ => return Err("it isn't Zstandard data"),
        }
    }
    if made.len() == size {
        Ok(made)
    } else {
        Err("its Zstandard data has another size than it says")
    }
}

/// What blocks know from those before.
struct Known {
    literals: Option<Letters>,
    /// For lengths of literals, distances and lengths of copies.
    tables: [Option<Table>; 3],
    distances: [usize; 3],
}

fn frame(bytes: &mut Bytes<'_>, made: &mut Vec<u8>, most: usize) -> Unpacked<()> {
    let head = bytes.byte()?;
    let is_whole = head & 32 != 0;
    if head & 8 != 0 {
        return Err(BROKEN);
    }
    if !is_whole {
        // How much of what was made has to be kept. Here, all of it is.
        bytes.byte()?;
    }
    if bytes.number([0, 1, 2, 4][usize::from(head & 3)])? != 0 {
        return Err("its Zstandard data needs a dictionary");
    }
    // The size of what comes out isn't needed.
    let wide = [usize::from(is_whole), 2, 4, 8];
    bytes.take(wide[usize::from(head >> 6)])?;
    let start = made.len();
    let mut known = Known {
        literals: None,
        tables: [None, None, None],
        distances: [1, 4, 8],
    };
    loop {
        let head = bytes.number(3)? as usize;
        let size = head >> 3;
        let room = MOST_IN_BLOCK.min(most - made.len());
        match head >> 1 & 3 {
            0 | 1 if size > room => return Err(BROKEN),
            0 => made.extend_from_slice(bytes.take(size)?),
            1 => {
                let byte = bytes.byte()?;
                made.resize(made.len() + size, byte);
            }
            2 => {
                let mut block = Bytes(bytes.take(size)?);
                let literals = literals(&mut block, &mut known.literals)?;
                sequences(block, &literals, &mut known, made, start, room)?;
            }
            _ => return Err(BROKEN),
        }
        if head & 1 != 0 {
            break;
        }
    }
    if head & 4 != 0 {
        bytes.take(4)?;
    }
    Ok(())
}

/// Bits that are read from the end.
struct Backward<'a> {
    bytes: &'a [u8],
    left: usize,
}

impl<'a> Backward<'a> {
    fn new(bytes: &'a [u8]) -> Unpacked<Self> {
        // The highest bit that is set only says where the others begin.
        match bytes.last() {
            Some(last) if *last != 0 => Ok(Self {
                bytes,
                left: 8 * bytes.len() - 1 - last.leading_zeros() as usize,
            }),
            _ => Err(BROKEN),
        }
    }

    /// The next bits, from the highest bit down: 57 at least, with zeros after the last.
    fn next(&self) -> u64 {
        let end = self.left.div_ceil(8);
        let eight = match self.bytes[..end].last_chunk() {
            Some(eight) => *eight,
            None => {
                let mut eight = [0; 8];
                eight[8 - end..].copy_from_slice(&self.bytes[..end]);
                eight
            }
        };
        u64::from_le_bytes(eight) << (8 * end - self.left)
    }

    fn read(&mut self, count: u32) -> Unpacked<usize> {
        let some = self.next() >> 1 >> (63 - count);
        self.left = self.left.checked_sub(count as usize).ok_or(BROKEN)?;
        Ok(some as usize)
    }
}

/// What a state of a table means: a symbol, and where the next state is found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct State {
    symbol: u8,
    bits: u8,
    base: u16,
}

/// Turns states into symbols (finite state entropy).
struct Table {
    /// It has two to the power of this many states.
    log: u32,
    states: Vec<State>,
}

impl Table {
    /// From how many states each symbol has. -1 is for less than one.
    fn new(shares: &[i16], log: u32) -> Self {
        let size = 1_usize << log;
        let mut states = vec![State::default(); size];
        let mut end = size;
        for (symbol, share) in shares.iter().enumerate() {
            if *share < 0 {
                end -= 1;
                states[end].symbol = symbol as u8;
            }
        }
        let mut at = 0;
        for (symbol, share) in shares.iter().enumerate() {
            for _ in 0..*share {
                states[at].symbol = symbol as u8;
                loop {
                    at = (at + (size >> 1) + (size >> 3) + 3) & (size - 1);
                    if at < end {
                        break;
                    }
                }
            }
        }
        let mut next = [0_u32; 256];
        for (next, share) in next.iter_mut().zip(shares) {
            *next = u32::from(share.unsigned_abs());
        }
        for state in &mut states {
            let next = &mut next[usize::from(state.symbol)];
            let bits = log - next.ilog2();
            state.bits = bits as u8;
            state.base = ((*next << bits) - size as u32) as u16;
            *next += 1;
        }
        Self { log, states }
    }

    /// Always the same symbol.
    fn single(symbol: u8) -> Self {
        let state = State {
            symbol,
            ..State::default()
        };
        Self {
            log: 0,
            states: vec![state],
        }
    }

    /// From its description.
    fn read(bytes: &mut Bytes<'_>, most_log: u32, most_symbols: usize) -> Unpacked<Self> {
        let mut used = 0;
        let mut bits = |count: u32| {
            let at = used / 8;
            let end = (at + 4).min(bytes.0.len());
            let some = bytes.0.get(at..end)?;
            let four = some.iter().rev().fold(0, |all, b| all << 8 | u32::from(*b));
            let value = four >> (used % 8) & ((1 << count) - 1);
            used += count as usize;
            (used <= 8 * bytes.0.len()).then_some(value)
        };
        let log = bits(4).ok_or(ENDS)? + 5;
        if log > most_log {
            return Err(BROKEN);
        }
        let mut left = 1_u32 << log;
        let mut shares = Vec::new();
        while left > 0 {
            // A number from 0 to `most`. The small ones have a bit less.
            let most = left + 1;
            let wide = most.ilog2() + 1;
            let short = (1 << wide) - 1 - most;
            let mut value = bits(wide - 1).ok_or(ENDS)?;
            if value >= short {
                value |= bits(1).ok_or(ENDS)? << (wide - 1);
                if value >= 1 << (wide - 1) {
                    value -= short;
                }
            }
            let share = value as i16 - 1;
            left -= u32::from(share.unsigned_abs());
            shares.push(share);
            // After a zero comes how many more there are, again and again while it is as many as fit.
            let mut more = if share == 0 { 3 } else { 0 };
            while more == 3 {
                more = bits(2).ok_or(ENDS)?;
                shares.resize(shares.len() + more as usize, 0);
            }
            if shares.len() > most_symbols {
                return Err(BROKEN);
            }
        }
        bytes.take(used.div_ceil(8))?;
        Ok(Self::new(&shares, log))
    }

    fn start(&self, bits: &mut Backward<'_>) -> Unpacked<State> {
        Ok(self.states[bits.read(self.log)?])
    }

    fn step(&self, state: State, bits: &mut Backward<'_>) -> Unpacked<State> {
        let more = bits.read(state.bits.into())?;
        Ok(self.states[usize::from(state.base) + more])
    }
}

/// Turns bits into bytes with Huffman's codes: for the next bits, the byte and how many of them it takes.
struct Letters {
    log: u32,
    codes: Vec<(u8, u8)>,
}

impl Letters {
    fn read(bytes: &mut Bytes<'_>) -> Unpacked<Self> {
        let head = usize::from(bytes.byte()?);
        let mut weights = Vec::new();
        if head >= 128 {
            let count = head - 127;
            let pairs = bytes.take(count.div_ceil(2))?;
            weights.extend(pairs.iter().flat_map(|pair| [pair >> 4, pair & 15]));
            weights.truncate(count);
        } else {
            let mut part = Bytes(bytes.take(head)?);
            let table = Table::read(&mut part, 6, 256)?;
            let mut bits = Backward::new(part.0)?;
            let mut now = table.start(&mut bits)?;
            let mut other = table.start(&mut bits)?;
            // Two states take turns until one has no bits left to go on.
            loop {
                weights.push(now.symbol);
                if weights.len() > 254 {
                    return Err(BROKEN);
                }
                if usize::from(now.bits) > bits.left {
                    weights.push(other.symbol);
                    break;
                }
                now = table.step(now, &mut bits)?;
                std::mem::swap(&mut now, &mut other);
            }
        }
        if weights.iter().any(|weight| *weight > 11) {
            return Err(BROKEN);
        }
        // The last one isn't written: it fills up to a power of two.
        let sum: u32 = weights.iter().map(|weight| 1 << weight >> 1).sum();
        if sum == 0 {
            return Err(BROKEN);
        }
        let log = sum.ilog2() + 1;
        let rest = (1 << log) - sum;
        if log > 11 || !rest.is_power_of_two() {
            return Err(BROKEN);
        }
        weights.push(rest.ilog2() as u8 + 1);
        let mut codes = Vec::with_capacity(1 << log);
        for weight in 1..=log as u8 {
            for (byte, _) in weights.iter().enumerate().filter(|(_, w)| **w == weight) {
                let code = (byte as u8, log as u8 + 1 - weight);
                codes.resize(codes.len() + (1 << (weight - 1)), code);
            }
        }
        Ok(Self { log, codes })
    }

    fn unpack(&self, packed: &[u8], made: &mut [u8]) -> Unpacked<()> {
        let mut bits = Backward::new(packed)?;
        // As many as surely fit into what is looked at.
        for some in made.chunks_mut(5) {
            let mut next = bits.next();
            let mut used = 0;
            for byte in some {
                let (letter, wide) = self.codes[(next >> (64 - self.log)) as usize];
                *byte = letter;
                next <<= wide;
                used += usize::from(wide);
            }
            bits.left = bits.left.checked_sub(used).ok_or(BROKEN)?;
        }
        if bits.left == 0 { Ok(()) } else { Err(BROKEN) }
    }
}

/// The bytes of a block that aren't copied from before.
fn literals(block: &mut Bytes<'_>, known: &mut Option<Letters>) -> Unpacked<Vec<u8>> {
    let first = *block.0.first().ok_or(ENDS)?;
    let how = first >> 2 & 3;
    if first & 3 < 2 {
        let size = match how {
            1 => block.number(2)? >> 4,
            3 => block.number(3)? >> 4,
            _ => block.number(1)? >> 3,
        } as usize;
        if size > MOST_IN_BLOCK {
            return Err(BROKEN);
        }
        return if first & 3 == 0 {
            Ok(block.take(size)?.to_vec())
        } else {
            Ok(vec![block.byte()?; size])
        };
    }
    let (head, wide) = match how {
        0 | 1 => (3, 10),
        2 => (4, 14),
        _ => (5, 18),
    };
    let head = block.number(head)? >> 4;
    let size = (head & ((1 << wide) - 1)) as usize;
    if size > MOST_IN_BLOCK {
        return Err(BROKEN);
    }
    let mut packed = Bytes(block.take((head >> wide) as usize)?);
    if first & 3 == 2 {
        *known = Some(Letters::read(&mut packed)?);
    }
    let letters = known.as_ref().ok_or(BROKEN)?;
    let mut made = vec![0; size];
    if how == 0 {
        letters.unpack(packed.0, &mut made)?;
        return Ok(made);
    }
    let sizes = [packed.number(2)?, packed.number(2)?, packed.number(2)?];
    let mut rest = &mut made[..];
    for packed_size in sizes {
        let some = rest.split_off_mut(..size.div_ceil(4)).ok_or(BROKEN)?;
        letters.unpack(packed.take(packed_size as usize)?, some)?;
    }
    letters.unpack(packed.0, rest)?;
    Ok(made)
}

/// The smallest length for a code from 16 on, and how many bits are added to it.
const LITERALS: [(u32, u8); 20] = [
    (16, 1),
    (18, 1),
    (20, 1),
    (22, 1),
    (24, 2),
    (28, 2),
    (32, 3),
    (40, 3),
    (48, 4),
    (64, 6),
    (128, 7),
    (256, 8),
    (512, 9),
    (1024, 10),
    (2048, 11),
    (4096, 12),
    (8192, 13),
    (16384, 14),
    (32768, 15),
    (65536, 16),
];

/// The same for copies, from code 32 on.
const COPIES: [(u32, u8); 21] = [
    (35, 1),
    (37, 1),
    (39, 1),
    (41, 1),
    (43, 2),
    (47, 2),
    (51, 3),
    (59, 3),
    (67, 4),
    (83, 4),
    (99, 5),
    (131, 7),
    (259, 8),
    (515, 9),
    (1027, 10),
    (2051, 11),
    (4099, 12),
    (8195, 13),
    (16387, 14),
    (32771, 15),
    (65539, 16),
];

/// How often each code is used if a block doesn't say it, for lengths of literals, distances and copies.
const USUAL: [(&[i16], u32); 3] = [
    (
        &[
            4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1,
            1, 1, 1, -1, -1, -1, -1,
        ],
        6,
    ),
    (
        &[
            1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1,
            -1,
        ],
        5,
    ),
    (
        &[
            1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
        ],
        6,
    ),
];

/// For each of [`USUAL`], the largest `log` and how many codes there are.
const LIMITS: [(u32, usize); 3] = [(9, 36), (8, 32), (9, 53)];

/// Put a block together from its own bytes and copies of what came before.
fn sequences(
    mut block: Bytes<'_>,
    mut literals: &[u8],
    known: &mut Known,
    made: &mut Vec<u8>,
    start: usize,
    room: usize,
) -> Unpacked<()> {
    let end = made.len() + room;
    let count = match block.byte()? {
        few @ 0..128 => usize::from(few),
        255 => block.number(2)? as usize + 0x7f00,
        many => (usize::from(many) - 128) << 8 | usize::from(block.byte()?),
    };
    if count > 0 {
        let modes = block.byte()?;
        if modes & 3 != 0 {
            return Err(BROKEN);
        }
        for (i, table) in known.tables.iter_mut().enumerate() {
            let (most_log, codes) = LIMITS[i];
            match modes >> (6 - 2 * i) & 3 {
                0 => *table = Some(Table::new(USUAL[i].0, USUAL[i].1)),
                1 => {
                    let code = block.byte()?;
                    if usize::from(code) >= codes {
                        return Err(BROKEN);
                    }
                    *table = Some(Table::single(code));
                }
                2 => *table = Some(Table::read(&mut block, most_log, codes)?),
                _ => {}
            }
        }
        let [Some(own), Some(far), Some(copy)] = &known.tables else {
            return Err(BROKEN);
        };
        let mut bits = Backward::new(block.0)?;
        let mut states = [
            own.start(&mut bits)?,
            far.start(&mut bits)?,
            copy.start(&mut bits)?,
        ];
        for i in 0..count {
            let [own_code, far_code, copy_code] = states.map(|state| state.symbol);
            let far_value = (1 << far_code) + bits.read(far_code.into())?;
            let copy_long = match copy_code {
                0..32 => usize::from(copy_code) + 3,
                _ => {
                    let (base, wide) = COPIES[usize::from(copy_code) - 32];
                    base as usize + bits.read(wide.into())?
                }
            };
            let own_long = match own_code {
                0..16 => usize::from(own_code),
                _ => {
                    let (base, wide) = LITERALS[usize::from(own_code) - 16];
                    base as usize + bits.read(wide.into())?
                }
            };
            if i + 1 < count {
                states[0] = own.step(states[0], &mut bits)?;
                states[2] = copy.step(states[2], &mut bits)?;
                states[1] = far.step(states[1], &mut bits)?;
            }
            // The first three mean one of the last distances. Without own bytes, the last one makes no sense.
            let [a, b, c] = known.distances;
            let recent = far_value + usize::from(own_long == 0);
            let distance = match recent {
                _ if far_value > 3 => far_value - 3,
                1 => a,
                2 => b,
                3 => c,
                _ => a - 1,
            };
            known.distances = match recent {
                1 => [a, b, c],
                2 => [b, a, c],
                _ => [distance, a, b],
            };
            let own = literals.split_off(..own_long).ok_or(BROKEN)?;
            if made.len() + own_long + copy_long > end {
                return Err(BROKEN);
            }
            made.extend_from_slice(own);
            if distance == 0 || distance > made.len() - start {
                return Err(BROKEN);
            }
            let from = made.len() - distance;
            if distance >= copy_long {
                made.extend_from_within(from..from + copy_long);
            } else {
                // It copies what it writes.
                for i in from..from + copy_long {
                    made.push(made[i]);
                }
            }
        }
        if bits.left != 0 {
            return Err(BROKEN);
        }
    } else if !block.0.is_empty() {
        return Err(LONGER);
    }
    if made.len() + literals.len() > end {
        return Err(BROKEN);
    }
    made.extend_from_slice(literals);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two frames with one between them that isn't data, by the program `zstd`.
    const PACKED: &[u8] = include_bytes!("../../tests/files/words.zst");

    /// What went into them.
    fn plain() -> Vec<u8> {
        let mut seed = 1_u32;
        let mut random = |below: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % below
        };
        let words = |count, random: &mut dyn FnMut(u32) -> u32| {
            let mut text = Vec::new();
            for _ in 0..count {
                let word = random(60).min(random(60));
                text.extend((0..2 + word % 7).map(|i| (97 + (word * 7 + i * i * word) % 26) as u8));
                text.push(b' ');
            }
            text
        };
        let text = words(2500, &mut random);
        let mut plain = text.clone();
        plain.resize(plain.len() + 200_000, 0);
        plain.extend((0..600).map(|_| random(256) as u8));
        let start = plain.len();
        plain.extend(text.repeat(12));
        for _ in 0..300 {
            let at = random((plain.len() - start) as u32) as usize;
            plain[start + at] = random(256) as u8;
        }
        plain.extend(words(400, &mut random));
        plain
    }

    #[test]
    fn frames_come_out_as_they_went_in() {
        let plain = plain();
        let made = unpack(PACKED, plain.len()).expect("it is fine");
        assert!(made == plain);
        assert!(unpack(PACKED, plain.len() - 1).is_err());
        assert!(unpack(PACKED, plain.len() + 1).is_err());
    }

    /// The first and last states of the usual tables, and one in the middle, as in the RFC's appendix.
    #[test]
    fn tables_are_built_as_they_should() {
        let known = [
            [(0, 0, 4, 0), (25, 4, 5, 32), (63, 32, 6, 0)],
            [(0, 0, 5, 0), (15, 7, 4, 16), (31, 24, 5, 0)],
            [(0, 0, 6, 0), (44, 1, 4, 48), (63, 46, 6, 0)],
        ];
        for ((shares, log), known) in USUAL.iter().zip(known) {
            let table = Table::new(shares, *log);
            for (at, symbol, bits, base) in known {
                assert_eq!(table.states[at], State { symbol, bits, base });
            }
        }
    }

    #[test]
    fn broken_frames_are_refused() {
        let size = plain().len();
        for end in 0..PACKED.len() {
            assert!(unpack(&PACKED[..end], size).is_err(), "{end} bytes");
        }
        let mut refused = 0;
        for i in 0..PACKED.len() {
            let mut packed = PACKED.to_vec();
            packed[i] ^= 1 << (i % 8);
            refused += u32::from(unpack(&packed, size).is_err());
        }
        println!("{refused} of {} refused", PACKED.len());
    }
}
