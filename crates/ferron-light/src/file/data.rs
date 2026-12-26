//! The numbers in a glTF file: its container, the files beside it, and tables of numbers with every offset
//! checked.

use std::io::Read;
use std::ops::Range;
use std::path::{Component, Path, PathBuf};

use super::json::{Accessor, Root};
use super::{FileError, Found, broken, meshopt};

/// The most bytes that a file and those beside it may have together.
const MOST_BYTES: u64 = 2 << 30;
/// The most numbers in all tables together. Tables without bytes in the file are full of zeros, so a small
/// file could ask for any amount of memory.
const MOST_NUMBERS: u64 = 400_000_000;

/// The bytes of a file.
pub struct Data {
    buffers: Vec<Vec<u8>>,
    /// The bytes of views that were packed.
    unpacked: Vec<Option<Vec<u8>>>,
    /// Bytes and numbers that may still come.
    bytes_left: u64,
    numbers_left: std::cell::Cell<u64>,
    folder: Option<PathBuf>,
}

/// Read all of a file, unless it is too large.
pub fn read(path: &Path, most: u64) -> Found<Vec<u8>> {
    let failed = |why| FileError::Read {
        path: path.to_owned(),
        why,
    };
    let file = std::fs::File::open(path).map_err(failed)?;
    if !file.metadata().map_err(failed)?.is_file() {
        return Err(failed(std::io::Error::other("it isn't a file")));
    }
    let mut bytes = Vec::new();
    file.take(most + 1)
        .read_to_end(&mut bytes)
        .map_err(failed)?;
    if bytes.len() as u64 > most {
        return Err(FileError::TooLarge(format!(
            "{} has more than {} MiB",
            path.display(),
            most >> 20
        )));
    }
    Ok(bytes)
}

/// Read a file that a game may open.
pub fn read_first(path: &Path) -> Found<Vec<u8>> {
    read(path, MOST_BYTES)
}

/// The text of a file, and the bytes that come with it in a `.glb`.
pub fn split(bytes: &[u8]) -> Found<(&[u8], Option<&[u8]>)> {
    if !bytes.starts_with(b"glTF") {
        return Ok((bytes, None));
    }
    let wrong = |what: &str| Err(FileError::Format(what.to_owned()));
    let number = |at: usize| {
        let four = bytes.get(at..at + 4)?;
        Some(u32::from_le_bytes([four[0], four[1], four[2], four[3]]))
    };
    let (Some(version), Some(length)) = (number(4), number(8)) else {
        return wrong("it ends within its header");
    };
    if version != 2 {
        return wrong(&format!("it has version {version}, and only 2 can be read"));
    }
    let length = length as usize;
    if length > bytes.len() {
        return wrong(&format!(
            "it should have {length} bytes, but has {}",
            bytes.len()
        ));
    }
    let (mut text, mut binary) = (None, None);
    let mut at = 12;
    while at < length {
        let (Some(size), Some(kind)) = (number(at), number(at + 4)) else {
            return wrong("it ends within the header of a chunk");
        };
        let from = at + 8;
        let Some(to) = from.checked_add(size as usize).filter(|to| *to <= length) else {
            return wrong(&format!("a chunk of {size} bytes goes over its end"));
        };
        match kind {
            0x4E4F_534A if text.is_none() => text = Some(&bytes[from..to]),
            0x004E_4942 if binary.is_none() => binary = Some(&bytes[from..to]),
            // The standard says to skip others.
            _ => {}
        }
        at = to;
    }
    match text {
        Some(text) => Ok((text, binary)),
        None => wrong("it has no text"),
    }
}

/// A file named in another one: only below the folder of that one, and with `%20` for a space.
fn beside(uri: &str) -> Option<PathBuf> {
    let mut bytes = Vec::with_capacity(uri.len());
    let mut rest = uri.bytes();
    while let Some(byte) = rest.next() {
        if byte == b'%' {
            let mut digit = || char::from(rest.next()?).to_digit(16);
            let (high, low) = (digit()?, digit()?);
            bytes.push((high * 16 + low) as u8);
        } else {
            bytes.push(byte);
        }
    }
    let path = PathBuf::from(String::from_utf8(bytes).ok()?);
    let inside = path
        .components()
        .all(|part| matches!(part, Component::Normal(_) | Component::CurDir));
    // A scheme such as `https:` isn't a folder either.
    let has_scheme = uri.split('/').next().is_some_and(|part| part.contains(':'));
    (inside && !has_scheme && !path.as_os_str().is_empty()).then_some(path)
}

/// Bytes written as text (RFC 4648). Line ends and spaces aren't allowed.
fn from_base64(text: &str) -> Option<Vec<u8>> {
    let text = text.trim_end_matches('=');
    let mut bytes = Vec::with_capacity(text.len() * 3 / 4);
    let (mut bits, mut count) = (0_u32, 0);
    for byte in text.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        };
        bits = bits << 6 | u32::from(value);
        count += 6;
        if count >= 8 {
            count -= 8;
            bytes.push((bits >> count & 0xff) as u8);
        }
    }
    Some(bytes)
}

/// How many numbers there are in one element of a table, and how many bytes in each number.
fn sizes(accessor: &Accessor, place: &str) -> Found<(usize, usize)> {
    let wide = match accessor.kind.as_str() {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        "MAT4" => 16,
        other => return broken(place, format!("a table of {other:?} isn't expected here")),
    };
    Ok((wide, bytes_of(accessor.component_type, place)?))
}

fn bytes_of(kind: u32, place: &str) -> Found<usize> {
    match kind {
        BYTE | UBYTE => Ok(1),
        SHORT | USHORT => Ok(2),
        UINT | FLOAT => Ok(4),
        _ => broken(place, format!("there are no numbers of kind {kind}")),
    }
}

const BYTE: u32 = 5120;
const UBYTE: u32 = 5121;
const SHORT: u32 = 5122;
const USHORT: u32 = 5123;
const UINT: u32 = 5125;
const FLOAT: u32 = 5126;

fn as_f32(kind: u32, normalized: bool, b: &[u8]) -> f32 {
    let (value, most) = match kind {
        BYTE => (f32::from(b[0] as i8), 127.0),
        UBYTE => (f32::from(b[0]), 255.0),
        SHORT => (f32::from(i16::from_le_bytes([b[0], b[1]])), 32767.0),
        USHORT => (f32::from(u16::from_le_bytes([b[0], b[1]])), 65535.0),
        UINT => (u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32, 1.0),
        _ => return f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
    };
    if normalized {
        (value / most).max(-1.0)
    } else {
        value
    }
}

fn as_u32(kind: u32, b: &[u8]) -> u32 {
    match kind {
        UBYTE => u32::from(b[0]),
        USHORT => u32::from(u16::from_le_bytes([b[0], b[1]])),
        _ => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
    }
}

impl Data {
    pub fn new(folder: Option<PathBuf>, first: u64) -> Self {
        Self {
            buffers: Vec::new(),
            unpacked: Vec::new(),
            bytes_left: MOST_BYTES.saturating_sub(first),
            numbers_left: std::cell::Cell::new(MOST_NUMBERS),
            folder,
        }
    }

    /// Get all buffers.
    pub fn load(&mut self, root: &Root, binary: Option<&[u8]>) -> Found<()> {
        for (i, buffer) in root.buffers.iter().enumerate() {
            let place = format!("buffer {i}");
            let mut bytes = match (&buffer.uri, binary) {
                (Some(uri), _) => self.fetch(uri, &place)?,
                (None, Some(binary)) if i == 0 => binary.to_vec(),
                // It may belong to an extension that has another way to say the same.
                (None, _) => Vec::new(),
            };
            if bytes.is_empty() && buffer.uri.is_none() {
                self.buffers.push(bytes);
                continue;
            }
            if (bytes.len() as u64) < buffer.byte_length {
                return broken(
                    &place,
                    format!(
                        "it should have {} bytes, but has {}",
                        buffer.byte_length,
                        bytes.len()
                    ),
                );
            }
            bytes.truncate(buffer.byte_length as usize);
            self.buffers.push(bytes);
        }
        self.unpack(root)
    }

    /// Unpack the views that have no other bytes.
    fn unpack(&mut self, root: &Root) -> Found<()> {
        for (i, view) in root.buffer_views.iter().enumerate() {
            let packed = view.extensions.meshopt.as_ref().filter(|_| {
                let buffer = self.buffers.get(view.buffer);
                buffer.is_none_or(Vec::is_empty)
            });
            let Some(packed) = packed else {
                self.unpacked.push(None);
                continue;
            };
            let place = format!("view {i}");
            let (offset, length) = (packed.byte_offset, packed.byte_length);
            let bytes = self.part(packed.buffer, offset, length, &place)?;
            match meshopt::unpack(packed, bytes, self.bytes_left) {
                Ok(bytes) if bytes.len() as u64 == view.byte_length => {
                    self.bytes_left -= view.byte_length;
                    self.unpacked.push(Some(bytes));
                }
                Ok(bytes) => {
                    let (want, have) = (view.byte_length, bytes.len());
                    return broken(&place, format!("it has {have} bytes instead of {want}"));
                }
                Err(what) => return broken(&place, what),
            }
        }
        Ok(())
    }

    /// What a link in the file means: bytes in the link itself, or a file beside it.
    pub fn fetch(&mut self, uri: &str, place: &str) -> Found<Vec<u8>> {
        let bytes = if let Some(rest) = uri.strip_prefix("data:") {
            let Some((_, text)) = rest.split_once(";base64,") else {
                return broken(place, "its link has data that isn't in base64");
            };
            match from_base64(text) {
                Some(bytes) => bytes,
                None => return broken(place, "its link has letters that aren't base64"),
            }
        } else {
            let shown: String = uri.chars().take(80).collect();
            let Some(path) = beside(uri) else {
                return broken(
                    place,
                    format!("{shown:?} isn't a file in the folder of this one"),
                );
            };
            let Some(folder) = &self.folder else {
                return broken(
                    place,
                    format!("it is in the file {shown:?}, and there is no folder to look in"),
                );
            };
            read(&folder.join(path), self.bytes_left)?
        };
        self.bytes_left = self.bytes_left.saturating_sub(bytes.len() as u64);
        Ok(bytes)
    }

    /// The bytes of a view.
    pub fn view(&self, root: &Root, view: usize, place: &str) -> Found<&[u8]> {
        let Some(found) = root.buffer_views.get(view) else {
            return broken(place, format!("there is no view {view}"));
        };
        if let Some(Some(bytes)) = self.unpacked.get(view) {
            return Ok(bytes);
        }
        let place = format!("{place}, view {view}");
        self.part(found.buffer, found.byte_offset, found.byte_length, &place)
    }

    /// Some bytes of a buffer.
    fn part(&self, buffer: usize, offset: u64, length: u64, place: &str) -> Found<&[u8]> {
        let range = offset
            .checked_add(length)
            .and_then(|end| Some(usize::try_from(offset).ok()?..usize::try_from(end).ok()?));
        let bytes = self
            .buffers
            .get(buffer)
            .zip(range)
            .and_then(|(buffer, range)| buffer.get(range));
        match bytes {
            Some(bytes) => Ok(bytes),
            None => broken(
                place,
                format!("it goes over the end of buffer {buffer}, or there is no such buffer"),
            ),
        }
    }

    /// Where the elements of a table are in a view: the first byte, and the bytes from one to the next.
    fn elements(
        bytes: &[u8],
        offset: u64,
        stride: Option<u64>,
        size: usize,
        count: usize,
        place: &str,
    ) -> Found<impl Iterator<Item = Range<usize>> + use<>> {
        let step = stride.unwrap_or(size as u64);
        if step < size as u64 || step > 4096 {
            return broken(place, format!("{step} bytes from one element to the next"));
        }
        let last = (count as u64 - 1)
            .checked_mul(step)
            .and_then(|at| at.checked_add(offset))
            .and_then(|at| at.checked_add(size as u64));
        if last.is_none_or(|last| last > bytes.len() as u64) {
            return broken(
                place,
                format!(
                    "{count} elements from byte {offset} don't fit into {} bytes",
                    bytes.len()
                ),
            );
        }
        let (offset, step) = (offset as usize, step as usize);
        Ok((0..count).map(move |i| offset + i * step..offset + i * step + size))
    }

    /// Read a table. `each` gets the bytes of a number, and makes the number.
    fn table<T: Copy + Default>(
        &self,
        root: &Root,
        index: usize,
        place: &str,
        each: impl Fn(&Accessor, &[u8]) -> T,
    ) -> Found<(usize, Vec<T>)> {
        let Some(accessor) = root.accessors.get(index) else {
            return broken(place, format!("there is no accessor {index}"));
        };
        let place = &format!("{place}, accessor {index}");
        let (wide, bytes) = sizes(accessor, place)?;
        let numbers = accessor.count.checked_mul(wide as u64);
        let left = self.numbers_left.get();
        let Some(numbers) = numbers.filter(|n| *n <= left) else {
            return Err(FileError::TooLarge(format!(
                "{place}: its tables have more than {MOST_NUMBERS} numbers"
            )));
        };
        self.numbers_left.set(left - numbers);
        let count = accessor.count as usize;
        if count == 0 {
            return broken(place, "it has no elements");
        }
        let mut found = vec![T::default(); numbers as usize];
        if let Some(view) = accessor.buffer_view {
            let from = self.view(root, view, place)?;
            let stride = root.buffer_views[view].byte_stride;
            let ranges = Self::elements(
                from,
                accessor.byte_offset,
                stride,
                wide * bytes,
                count,
                place,
            )?;
            for (range, found) in ranges.zip(found.chunks_exact_mut(wide)) {
                for (b, found) in from[range].chunks_exact(bytes).zip(found) {
                    *found = each(accessor, b);
                }
            }
        }
        if let Some(sparse) = &accessor.sparse {
            // Some elements are written anew.
            if sparse.count > accessor.count {
                return broken(place, "it changes more elements than it has");
            }
            if sparse.count == 0 {
                return Ok((wide, found));
            }
            let many = sparse.count as usize;
            let kind = sparse.indices.component_type;
            if !matches!(kind, UBYTE | USHORT | UINT) {
                return broken(place, format!("indices can't be of kind {kind}"));
            }
            let size = bytes_of(kind, place)?;
            let which = self.view(root, sparse.indices.buffer_view, place)?;
            let values = self.view(root, sparse.values.buffer_view, place)?;
            let indices =
                Self::elements(which, sparse.indices.byte_offset, None, size, many, place)?;
            let changes = Self::elements(
                values,
                sparse.values.byte_offset,
                None,
                wide * bytes,
                many,
                place,
            )?;
            for (index, change) in indices.zip(changes) {
                let index = as_u32(kind, &which[index]) as usize;
                if index >= count {
                    return broken(place, format!("it changes element {index} of {count}"));
                }
                let found = &mut found[index * wide..][..wide];
                for (b, found) in values[change].chunks_exact(bytes).zip(found) {
                    *found = each(accessor, b);
                }
            }
        }
        Ok((wide, found))
    }

    /// A table of finite numbers, `N` for each element.
    pub fn numbers<const N: usize>(
        &self,
        root: &Root,
        index: usize,
        place: &str,
    ) -> Found<Vec<[f32; N]>> {
        let (wide, found) = self.table(root, index, place, |accessor, b| {
            as_f32(accessor.component_type, accessor.normalized, b)
        })?;
        if wide != N {
            return broken(
                place,
                format!("accessor {index} has {wide} numbers in each element instead of {N}"),
            );
        }
        if let Some(at) = found.iter().position(|v| !v.is_finite()) {
            return broken(
                place,
                format!("element {} of accessor {index} isn't a number", at / N),
            );
        }
        Ok(found.as_chunks::<N>().0.to_vec())
    }

    /// The same with any amount of numbers in each element.
    pub fn any(&self, root: &Root, index: usize, place: &str) -> Found<(usize, Vec<f32>)> {
        let (wide, found) = self.table(root, index, place, |accessor, b| {
            as_f32(accessor.component_type, accessor.normalized, b)
        })?;
        if found.iter().any(|v| !v.is_finite()) {
            return broken(
                place,
                format!("accessor {index} has something that isn't a number"),
            );
        }
        Ok((wide, found))
    }

    /// A table of whole numbers.
    pub fn whole(&self, root: &Root, index: usize, place: &str) -> Found<(usize, Vec<u32>)> {
        if let Some(accessor) = root.accessors.get(index)
            && !matches!(accessor.component_type, UBYTE | USHORT | UINT)
        {
            return broken(place, format!("accessor {index} has no whole numbers"));
        }
        self.table(root, index, place, |accessor, b| {
            as_u32(accessor.component_type, b)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_files_beside_are_opened() {
        for (uri, want) in [
            ("a.bin", Some("a.bin")),
            ("textures/my%20wood.png", Some("textures/my wood.png")),
            ("./a.bin", Some("./a.bin")),
            ("../a.bin", None),
            ("a/../../b", None),
            ("%2e%2e/a.bin", None),
            ("/etc/passwd", None),
            ("%2Fetc/passwd", None),
            ("https://example.com/a.bin", None),
            ("file:a.bin", None),
            ("a%2", None),
            ("a%zz", None),
            ("", None),
        ] {
            assert_eq!(beside(uri), want.map(PathBuf::from), "{uri}");
        }
    }

    #[test]
    fn text_becomes_bytes() {
        for (text, want) in [
            ("", Some(&b""[..])),
            ("Zg==", Some(b"f")),
            ("Zm8=", Some(b"fo")),
            ("Zm9v", Some(b"foo")),
            ("Zm9vYmFy", Some(b"foobar")),
            ("Zm 9v", None),
            ("Zm9$", None),
        ] {
            assert_eq!(from_base64(text).as_deref(), want, "{text}");
        }
    }
}
