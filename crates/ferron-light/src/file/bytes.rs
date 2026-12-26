//! Reads packed bytes from the front, and says why something can't be unpacked.

/// Why something can't be unpacked.
pub type Unpacked<T> = Result<T, &'static str>;

pub const ENDS: &str = "its packed bytes end too early";
pub const LONGER: &str = "it has packed bytes that nothing needs";

/// Bytes that are read from the front.
#[derive(Clone, Copy)]
pub struct Bytes<'a>(pub &'a [u8]);

impl<'a> Bytes<'a> {
    pub fn take(&mut self, count: usize) -> Unpacked<&'a [u8]> {
        let (some, rest) = self.0.split_at_checked(count).ok_or(ENDS)?;
        self.0 = rest;
        Ok(some)
    }

    pub fn byte(&mut self) -> Unpacked<u8> {
        Ok(self.take(1)?[0])
    }

    /// A number with up to 8 bytes, the lowest first.
    pub fn number(&mut self, count: usize) -> Unpacked<u64> {
        let bytes = self.take(count)?;
        Ok(bytes
            .iter()
            .rev()
            .fold(0, |all, byte| all << 8 | u64::from(*byte)))
    }

    pub fn u32(&mut self) -> Unpacked<u32> {
        let (four, rest) = self.0.split_first_chunk().ok_or(ENDS)?;
        self.0 = rest;
        Ok(u32::from_le_bytes(*four))
    }
}
