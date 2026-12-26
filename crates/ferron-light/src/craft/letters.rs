//! Letters made of lines: for signs of neon tubes, book spines and whatever else has words on it.

use glam::Vec2;

/// The lines of a letter in a box that is 1 high, and how wide it is. `y` goes up.
pub(crate) fn letter(c: char) -> (f32, Vec<Vec<Vec2>>) {
    // Points on a grid of 4 x 6, as two digits each. A slash begins a new line, and a bow through three
    // points is written with a tilde between its ends.
    let (wide, lines) = match c.to_ascii_uppercase() {
        'A' => (4, "00 26 40/12 32"),
        'B' => (4, "00 06 26~45~23 03/23~43~42 41~40~20 00"),
        'C' => (4, "45 46~26 26~06~04 02~00~20 20~40~41"),
        'D' => (4, "00 06 16~46~43 43~40~10 00"),
        'E' => (3, "36 06 00 30/03 23"),
        'F' => (3, "36 06 00/03 23"),
        'G' => (4, "45 46~26 26~06~04 02~00~20 20~40~42 43 23"),
        'H' => (4, "00 06/40 46/03 43"),
        'I' => (1, "00 06"),
        'J' => (3, "36 32 32~30~10 10~00~01"),
        'K' => (4, "00 06/46 03 40"),
        'L' => (3, "06 00 30"),
        'M' => (4, "00 06 23 46 40"),
        'N' => (4, "00 06 40 46"),
        'O' => (4, "26~46~43 43~40~20 20~00~03 03~06~26"),
        'P' => (4, "00 06 26~46~44 44~43~23 03"),
        'Q' => (4, "26~46~43 43~40~20 20~00~03 03~06~26/22 40"),
        'R' => (4, "00 06 26~46~44 44~43~23 03/23 40"),
        'S' => (4, "45~46~26 26~06~05 05~03~23 23~43~41 41~40~20 20~00~01"),
        'T' => (4, "20 26/06 46"),
        'U' => (4, "06 02 02~00~20 20~40~42 46"),
        'V' => (4, "06 20 46"),
        'W' => (4, "06 10 24 30 46"),
        'X' => (4, "00 46/06 40"),
        'Y' => (4, "06 23 46/23 20"),
        'Z' => (4, "06 46 00 40"),
        '0' => (4, "26~46~43 43~40~20 20~00~03 03~06~26"),
        '1' => (2, "05 16 10"),
        '2' => (4, "05 05~06~26 26~46~44 00 40"),
        '3' => (4, "05~06~26 26~46~45 45~43~23 23~43~41 41~40~20 20~00~01"),
        '4' => (4, "30 36 02 42"),
        '5' => (4, "46 06 03 23~43~41 41~40~20 20~00~01"),
        '6' => (4, "45~46~26 26~06~02 02~00~20 20~40~42 42~43~23 03"),
        '7' => (4, "06 46 10"),
        '8' => (
            4,
            "23~03~05 05~06~26 26~46~45 45~43~23 23~43~41 41~40~20 20~00~01 01~03~23",
        ),
        '9' => (
            4,
            "43 23 23~03~04 04~06~26 26~46~44 44 42 42~40~20 20~00~01",
        ),
        '&' => (4, "40 05 05~06~16 16~36~25 02 02~00~20 20~40~42"),
        '.' => (1, "00 01"),
        '-' => (2, "03 23"),
        '\'' => (1, "06 05"),
        '!' => (1, "06 02/00 01"),
        _ => (3, ""),
    };
    let point = |s: &str| {
        let digit = |i: usize| f32::from(s.as_bytes()[i] - b'0');
        Vec2::new(digit(0), digit(1)) / 6.0
    };
    let lines = lines
        .split('/')
        .filter(|line| !line.is_empty())
        .map(|line| {
            let mut points: Vec<Vec2> = vec![];
            let mut add = |p: Vec2| {
                if points.last().is_none_or(|last| last.distance(p) > 1e-4) {
                    points.push(p);
                }
            };
            for part in line.split(' ') {
                let bow: Vec<Vec2> = part.split('~').map(point).collect();
                match bow[..] {
                    [a, b, c] => {
                        // A quarter of an ellipse around the corner `b`.
                        for i in 0..=6 {
                            let (sin, cos) =
                                libm::sincosf(i as f32 / 6.0 * std::f32::consts::FRAC_PI_2);
                            add(b + (a - b) * (1.0 - sin) + (c - b) * (1.0 - cos));
                        }
                    }
                    _ => add(bow[0]),
                }
            }
            points
        })
        .collect();
    (wide as f32 / 6.0, lines)
}

/// The lines of some words, 1 high, with the start at the origin. Also returns how wide they are.
pub(crate) fn words(text: &str, space: f32) -> (f32, Vec<Vec<Vec2>>) {
    let mut at = 0.0;
    let mut all = vec![];
    for c in text.chars() {
        let (wide, lines) = letter(c);
        all.extend(
            lines
                .into_iter()
                .map(|line| line.into_iter().map(|p| p + Vec2::new(at, 0.0)).collect()),
        );
        at += wide + space;
    }
    ((at - space).max(0.0), all)
}

/// The distance from a point to a line between two others.
pub(crate) fn to_line(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let along = b - a;
    let t = ((p - a).dot(along) / along.length_squared().max(1e-12)).clamp(0.0, 1.0);
    p.distance(a + along * t)
}

/// The distance from a point to some lines.
pub(crate) fn to_lines(p: Vec2, lines: &[Vec<Vec2>]) -> f32 {
    lines
        .iter()
        .flat_map(|line| line.windows(2))
        .fold(f32::INFINITY, |far, w| far.min(to_line(p, w[0], w[1])))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letters_fit_into_their_boxes() {
        for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789&.-'!".chars() {
            let (wide, lines) = letter(c);
            assert!(!lines.is_empty(), "{c} has no lines");
            for p in lines.iter().flatten() {
                assert!((-1e-3..=wide + 1e-3).contains(&p.x), "{c} at {p}");
                assert!((-1e-3..=1.001).contains(&p.y), "{c} at {p}");
            }
        }
        let (wide, lines) = words("I I", 0.2);
        assert_eq!(lines.len(), 2);
        assert!(wide > 0.7);
    }
}
