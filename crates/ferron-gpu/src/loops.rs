//! Writing short loops of a shader out.

/// Loops with more rounds than this stay as they are.
const MOST_ROUNDS: usize = 8;

/// Repeat the body of each short loop, once for every value of its variable.
///
/// wgpu counts the rounds of loops, to stop one that never ends, unless [`Doubts`](crate::Doubts) has none. A driver
/// can't write such a loop out by itself, and it doesn't do so with every other one. What the loop indexes then stays
/// in memory instead of registers. For loops over the axes, or over the corners of a cell, that costs more than the
/// work inside. So this turns
///
/// ```wgsl
/// for (var axis = 0u; axis < DIM; axis++) {
///     sum += at[axis];
/// }
/// ```
///
/// into this, where `DIM` is a constant of the shader:
///
/// ```wgsl
/// { let axis = 0u; sum += at[axis]; }
/// { let axis = 1u; sum += at[axis]; }
/// ```
///
/// The rounds do the same in the same order. Loops of more than 8 rounds don't change, and neither
/// do loops that end in other ways, or whose first and last round aren't known yet. The result has
/// no comments. It is longer, so drivers need more time to translate it. Measure if it pays off.
pub fn write_out_loops(source: &str) -> String {
    let mut code = String::with_capacity(source.len());
    for line in source.lines() {
        code.push_str(line.split_once("//").map_or(line, |(code, _)| code));
        code.push('\n');
    }
    let mut made = String::with_capacity(2 * code.len());
    let shader = Shader { code: &code };
    shader.write(&code, &mut Vec::new(), &mut made);
    made
}

/// A number, and if it is a `u32` instead of an `i32`.
type Number = (i64, bool);

struct Shader<'a> {
    code: &'a str,
}

impl<'a> Shader<'a> {
    /// Copy `part` of the shader without its short loops. `names` are the variables of the loops
    /// around it, with their values.
    fn write(&self, part: &'a str, names: &mut Vec<(&'a str, Number)>, made: &mut String) {
        let mut rest = part;
        while let Some(at) = word(rest, "for") {
            made.push_str(&rest[..at]);
            rest = &rest[at..];
            let (Some(head), Some(body)) = (inside(rest, '(', ')'), inside(rest, '{', '}')) else {
                break;
            };
            let end = place_in(rest, body) + body.len() + 1;
            match self.rounds(head, names) {
                Some((name, values)) if !leaves(body) => {
                    for value in values {
                        let kind = if value.1 { 'u' } else { 'i' };
                        made.push_str(&format!("{{ let {name} = {}{kind};", value.0));
                        names.push((name, value));
                        self.write(body, names, made);
                        names.pop();
                        made.push_str("}\n");
                    }
                }
                _ => {
                    made.push_str(&rest[..place_in(rest, body)]);
                    self.write(body, names, made);
                    made.push('}');
                }
            }
            rest = &rest[end..];
        }
        made.push_str(rest);
    }

    /// The variable of a loop and all its values, if they are few.
    fn rounds(&self, head: &'a str, names: &[(&'a str, Number)]) -> Option<(&'a str, Vec<Number>)> {
        let mut parts = head.split(';').map(str::trim);
        let (first, check, step) = (parts.next()?, parts.next()?, parts.next()?);
        let (name, first) = first.strip_prefix("var ")?.split_once('=')?;
        let name = name.split(':').next()?.trim();
        let check = check.strip_prefix(name)?.trim_start();
        let step: String = step
            .strip_prefix(name)?
            .split_whitespace()
            .collect::<Vec<_>>()
            .concat();
        let up = match step.as_str() {
            "++" => true,
            "--" => false,
            other if other == format!("={name}+1u") || other == format!("={name}+1") => true,
            _ => return None,
        };
        let (mut now, unsigned) = self.number(first, names)?;
        let (with_end, end) = match (check.strip_prefix("<="), check.strip_prefix(">=")) {
            (Some(end), _) if up => (true, end),
            (_, Some(end)) if !up => (true, end),
            _ => (false, check.strip_prefix(if up { '<' } else { '>' })?),
        };
        let end = self.number(end, names)?.0;
        let mut values = Vec::new();
        while now == end && with_end || now < end && up || now > end && !up {
            if values.len() == MOST_ROUNDS {
                return None;
            }
            values.push((now, unsigned));
            now += if up { 1 } else { -1 };
        }
        Some((name, values))
    }

    /// The value of an expression of numbers, constants and the variables of loops.
    fn number(&self, text: &'a str, names: &[(&'a str, Number)]) -> Option<Number> {
        let mut left = text;
        let value = self.shift(&mut left, names)?;
        left.trim().is_empty().then_some(value)
    }

    fn shift(&self, left: &mut &'a str, names: &[(&'a str, Number)]) -> Option<Number> {
        let mut value = self.sum(left, names)?;
        while take(left, "<<") {
            let by = u32::try_from(self.sum(left, names)?.0).ok()?;
            value.0 = value.0.checked_shl(by)?;
        }
        Some(value)
    }

    fn sum(&self, left: &mut &'a str, names: &[(&'a str, Number)]) -> Option<Number> {
        let mut value = self.product(left, names)?;
        loop {
            let sign = match (take(left, "+"), take(left, "-")) {
                (true, _) => 1,
                (_, true) => -1,
                _ => return Some(value),
            };
            value.0 += sign * self.product(left, names)?.0;
        }
    }

    fn product(&self, left: &mut &'a str, names: &[(&'a str, Number)]) -> Option<Number> {
        let mut value = self.one(left, names)?;
        while take(left, "*") {
            value.0 = value.0.checked_mul(self.one(left, names)?.0)?;
        }
        Some(value)
    }

    fn one(&self, left: &mut &'a str, names: &[(&'a str, Number)]) -> Option<Number> {
        if take(left, "(") {
            let value = self.shift(left, names)?;
            return take(left, ")").then_some(value);
        }
        if take(left, "-") {
            let (value, unsigned) = self.one(left, names)?;
            return Some((-value, unsigned));
        }
        let text = left.trim_start();
        let end = text.find(|c| !is_of_name(c)).unwrap_or(text.len());
        let (what, after) = text.split_at(end);
        *left = after;
        if what.starts_with(|c: char| c.is_ascii_digit()) {
            let digits = what.trim_end_matches(['u', 'i']);
            return Some((digits.parse().ok()?, what.ends_with('u')));
        }
        if let Some((_, value)) = names.iter().rev().find(|(name, _)| *name == what) {
            return Some(*value);
        }
        self.constant(what)
    }

    /// The value of a constant of the shader.
    fn constant(&self, name: &str) -> Option<Number> {
        let mut rest = self.code;
        while let Some(at) = word(rest, "const") {
            rest = &rest[at + "const".len()..];
            let (declared, value) = rest.split_once(';')?.0.split_once('=')?;
            let (this, kind) = declared.split_once(':').unwrap_or((declared, ""));
            if this.trim() == name {
                let (value, unsigned) = self.number(value, &[])?;
                return match kind.trim() {
                    "" => Some((value, unsigned)),
                    "u32" => Some((value, true)),
                    "i32" => Some((value, false)),
                    _ => None,
                };
            }
        }
        None
    }
}

fn is_of_name(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Where a word starts for the first time.
fn word(text: &str, word: &str) -> Option<usize> {
    let mut from = 0;
    loop {
        let at = from + text[from..].find(word)?;
        let end = at + word.len();
        if !text[..at].ends_with(is_of_name) && !text[end..].starts_with(is_of_name) {
            return Some(at);
        }
        from = end;
    }
}

/// Skip `what` if it comes next.
fn take(left: &mut &str, what: &str) -> bool {
    let after = left.trim_start().strip_prefix(what);
    *left = after.unwrap_or(left);
    after.is_some()
}

/// What is between the first bracket and the one that closes it.
fn inside(text: &str, open: char, close: char) -> Option<&str> {
    let start = text.find(open)? + 1;
    let mut deep = 1;
    for (at, c) in text[start..].char_indices() {
        deep += i32::from(c == open) - i32::from(c == close);
        if deep == 0 {
            return Some(&text[start..start + at]);
        }
    }
    None
}

/// Where a part of a text starts.
fn place_in(text: &str, part: &str) -> usize {
    part.as_ptr().addr() - text.as_ptr().addr()
}

/// If the body of a loop has a `break` or `continue` of its own.
fn leaves(body: &str) -> bool {
    let mut rest = body;
    loop {
        // The next block that has its own, if there is one before the next of these words.
        let block = ["for", "while", "loop", "switch"]
            .iter()
            .filter_map(|name| word(rest, name))
            .min()
            .unwrap_or(rest.len());
        let leave = ["break", "continue"]
            .iter()
            .filter_map(|name| word(rest, name))
            .min();
        let Some(leave) = leave else {
            return false;
        };
        if leave < block {
            return true;
        }
        let inner = &rest[block..];
        let Some(own) = inside(inner, '{', '}') else {
            return true;
        };
        // A `switch` takes only `break`.
        if word(inner, "switch") == Some(0) && word(own, "continue").is_some() {
            return true;
        }
        rest = &inner[place_in(inner, own) + own.len() + 1..];
    }
}

#[cfg(test)]
mod tests {
    use super::write_out_loops;

    /// Without the spaces, which don't matter.
    fn tight(text: &str) -> String {
        text.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn short_loops_are_written_out() {
        let cases = [
            // Constants, and names that only start like one.
            (
                "const DIM: u32 = 2u; for (var axis = 0u; axis < DIM; axis++) { a(axis); }",
                "const DIM: u32 = 2u; { let axis = 0u; a(axis); } { let axis = 1u; a(axis); }",
            ),
            (
                "const AXES = 1u; const WAYS = 1u << AXES; \
                 for (var way = 0u; way < WAYS; way = way + 1u) { fort(); }",
                "const AXES = 1u; const WAYS = 1u << AXES; \
                 { let way = 0u; fort(); } { let way = 1u; fort(); }",
            ),
            // Down, and with the end.
            (
                "for (var i = 2u; i > 0u; i--) { a[i - 1u] = 0; }",
                "{ let i = 2u; a[i - 1u] = 0; } { let i = 1u; a[i - 1u] = 0; }",
            ),
            (
                "for (var x = -1; x <= 1; x++) { a(x); }",
                "{ let x = -1i; a(x); } { let x = 0i; a(x); } { let x = 1i; a(x); }",
            ),
            // The inner one starts where the outer one is.
            (
                "for (var a = 0u; a < 2u; a++) { for (var b = a + 1u; b < 3u; b++) { m(a, b); } }",
                "{ let a = 0u; { let b = 1u; m(a, b); } { let b = 2u; m(a, b); } } \
                 { let a = 1u; { let b = 2u; m(a, b); } }",
            ),
            // A `break` that belongs to something inside.
            (
                "for (var i = 0u; i < 1u; i++) { loop { break; } switch i { default: { break; } } }",
                "{ let i = 0u; loop { break; } switch i { default: { break; } } }",
            ),
            // Comments may hold anything.
            (
                "for (var i = 0u; i < 1u; i++) { // for }\n a(); }",
                "{ let i = 0u; a(); }",
            ),
        ];
        for (source, wanted) in cases {
            assert_eq!(tight(&write_out_loops(source)), tight(wanted), "{source}");
        }
    }

    #[test]
    fn other_loops_stay() {
        let cases = [
            "for (var i = 0u; i < 9u; i++) { a(i); }",
            "for (var i = 0u; i < count; i++) { a(i); }",
            "for (var i = 0u; i < 4u && more; i++) { a(i); }",
            "for (var i = 0u; i < 64u; i += 16u) { a(i); }",
            "for (var i = 0u; i < 2u; i++) { if a(i) { break; } }",
            "for (var i = 0u; i < 2u; i++) { switch i { default: { continue; } } }",
        ];
        for source in cases {
            assert_eq!(tight(&write_out_loops(source)), tight(source), "{source}");
        }
        // But what is inside changes.
        assert_eq!(
            tight(&write_out_loops(
                "while more() { for (var i = 0u; i < 1u; i++) { a(i); } }"
            )),
            "while more() { { let i = 0u; a(i); } }"
        );
    }
}
