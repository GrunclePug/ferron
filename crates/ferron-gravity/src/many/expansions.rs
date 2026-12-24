//! Writes the WGSL that adds up multipoles, with every loop unrolled.
//!
//! The potential of a node is a Taylor series with all products of the axes up to some order, as
//! in Stücker and Foldal 2026. To keep `f32` from running out of range where bodies are very
//! close or far apart, all lengths are divided by the size of their node, or by the distance
//! between two nodes. With `n!` for the product of the factorials of each part of `n`:
//!
//! * `moment[n]` is the sum of `mass * (place / size)^n / n!` over the bodies of a node, with
//!   places seen from its centre.
//! * `local[k]` is what others do to a node: the potential at a place in it is the sum of
//!   `local[k] * (place / size)^k / k!`.

use std::fmt::{self, Write as _};

use ferron_core::Dim;

/// How often a term is multiplied with each axis. The third is 0 in 2D.
type Powers = [u32; 3];

const NAMES: [&str; 3] = ["x", "y", "z"];

/// The terms of a series.
pub struct Series {
    axes: usize,
    order: u32,
    terms: Vec<Powers>,
}

/// How many axes are multiplied.
fn degree(term: Powers) -> u32 {
    term.iter().sum()
}

/// `a - b`, unless some part would be below 0.
fn minus(a: Powers, b: Powers) -> Option<Powers> {
    let mut left = a;
    for (left, b) in left.iter_mut().zip(b) {
        *left = left.checked_sub(b)?;
    }
    Some(left)
}

fn plus(a: Powers, b: Powers) -> Powers {
    std::array::from_fn(|axis| a[axis] + b[axis])
}

fn one(axis: usize) -> Powers {
    std::array::from_fn(|other| u32::from(other == axis))
}

/// The digits of a term, for names.
fn name(term: Powers) -> String {
    term.iter().map(u32::to_string).collect()
}

/// A sum of products, or 0.
fn sum(parts: &[String]) -> String {
    if parts.is_empty() {
        "0.0".to_owned()
    } else {
        parts.join(" + ")
    }
}

fn line(out: &mut String, text: fmt::Arguments<'_>) {
    // Writing to a `String` cannot fail.
    let _ = writeln!(out, "{text}");
}

impl Series {
    pub fn new<D: Dim>(order: u32) -> Self {
        let mut terms = Vec::new();
        for total in 0..=order {
            for x in (0..=total).rev() {
                for y in (0..=total - x).rev() {
                    let z = total - x - y;
                    if D::AXES == 3 || z == 0 {
                        terms.push([x, y, z]);
                    }
                }
            }
        }
        Self {
            axes: D::AXES,
            order,
            terms,
        }
    }

    /// How many terms there are.
    pub fn len(&self) -> usize {
        self.terms.len()
    }

    /// `let name0 = 1`, `name1 = value`, `name2 = value^2` and so on.
    fn powers_of(&self, out: &mut String, name: &str, value: &str) {
        line(
            out,
            format_args!("    let {name}0 = 1.0;\n    let {name}1 = {value};"),
        );
        for i in 2..=self.order {
            line(
                out,
                format_args!("    let {name}{i} = {name}{} * {name}1;", i - 1),
            );
        }
    }

    /// `let p... = r^n / n!` for every term `n`.
    fn powers_of_place(&self, out: &mut String) {
        for &term in &self.terms {
            // Take one away from the last axis that has any.
            match (0..self.axes).rev().find(|&axis| term[axis] > 0) {
                None => {
                    line(out, format_args!("    let p{} = 1.0;", name(term)));
                }
                Some(axis) => {
                    let less = minus(term, one(axis)).expect("that axis has some");
                    let part = 1.0 / f64::from(term[axis]);
                    line(
                        out,
                        format_args!(
                            "    let p{} = p{} * r.{} * {part:?};",
                            name(term),
                            name(less),
                            NAMES[axis]
                        ),
                    );
                }
            }
        }
    }

    /// All functions. They need the buffers `moments` and `locals`, `settings.softening_squared`,
    /// and the names of [`ferron_gpu::prelude`].
    pub fn wgsl(&self) -> String {
        let mut out = format!(
            "const TERMS: u32 = {}u;\n\
             var<private> moment: array<f32, TERMS>;\n\
             var<private> local: array<f32, TERMS>;\n",
            self.len()
        );
        self.add_body(&mut out);
        self.add_child(&mut out);
        self.attract(&mut out);
        self.inherit(&mut out);
        self.feel(&mut out);
        out
    }

    /// Add a body to `moment`. `r` is its place seen from the centre, by the size of the node.
    fn add_body(&self, out: &mut String) {
        line(out, format_args!("fn add_body(r: Vec, mass: f32) {{"));
        self.powers_of_place(out);
        for (i, &term) in self.terms.iter().enumerate() {
            line(
                out,
                format_args!("    moment[{i}] += mass * p{};", name(term)),
            );
        }
        line(out, format_args!("}}"));
    }

    /// Add the moments of a child to `moment`. `r` is its centre as above, and `ratio` its size
    /// by that of the node.
    fn add_child(&self, out: &mut String) {
        line(
            out,
            format_args!("fn add_child(child: u32, r: Vec, ratio: f32) {{"),
        );
        self.powers_of_place(out);
        self.powers_of(out, "s", "ratio");
        for (i, &term) in self.terms.iter().enumerate() {
            line(
                out,
                format_args!(
                    "    let m{i} = moments[child * TERMS + {i}u] * s{};",
                    degree(term)
                ),
            );
        }
        for (i, &term) in self.terms.iter().enumerate() {
            let parts: Vec<_> = self
                .terms
                .iter()
                .enumerate()
                .filter_map(|(k, &from)| {
                    minus(term, from).map(|left| format!("p{} * m{k}", name(left)))
                })
                .collect();
            line(out, format_args!("    moment[{i}] += {};", sum(&parts)));
        }
        line(out, format_args!("}}"));
    }

    /// Add what node `other` does to `local`. `away` leads to its centre from that of the node
    /// itself, `size` is that of the node, and `other_size` that of the other.
    fn attract(&self, out: &mut String) {
        line(
            out,
            format_args!(
                "fn attract(other: u32, away: Vec, size: f32, other_size: f32) {{\n    \
             let near = inverseSqrt(dot(away, away) + settings.softening_squared);\n    \
             let r = away * near;"
            ),
        );
        self.powers_of(out, "s", "other_size * near");
        for (i, &term) in self.terms.iter().enumerate() {
            line(
                out,
                format_args!(
                    "    let m{i} = moments[other * TERMS + {i}u] * s{};",
                    degree(term)
                ),
            );
        }
        self.derivatives(out);
        self.powers_of(out, "t", "-size * near");
        for (k, &term) in self.terms.iter().enumerate() {
            let parts: Vec<_> = self
                .terms
                .iter()
                .enumerate()
                .filter(|&(_, &from)| degree(from) + degree(term) <= self.order)
                .map(|(n, &from)| format!("d0_{} * m{n}", name(plus(term, from))))
                .collect();
            line(
                out,
                format_args!(
                    "    local[{k}] += near * t{} * ({});",
                    degree(term),
                    sum(&parts)
                ),
            );
        }
        line(out, format_args!("}}"));
    }

    /// The derivatives of one over the softened distance, times the distance to the power of the
    /// degree plus one, as `d0_...`.
    ///
    /// The recurrence is that of Tausch 2003. `d1_...` are those of the function that comes from
    /// deriving by the distance and dividing by it once, and so on. Lengths are divided by the
    /// softened distance, so all of them stay near 1.
    fn derivatives(&self, out: &mut String) {
        for total in 0..=self.order {
            for level in (0..=self.order - total).rev() {
                if total == 0 {
                    // -1, 1 * 3, -1 * 3 * 5 and so on.
                    let value: f64 = (1..=level).map(|i| -f64::from(2 * i - 1)).product();
                    line(out, format_args!("    let d{level}_000 = {value:?};"));
                    continue;
                }
                for &term in self.terms.iter().filter(|&&term| degree(term) == total) {
                    let axis = (0..self.axes)
                        .rev()
                        .find(|&axis| term[axis] > 0)
                        .expect("the degree is above 0");
                    let less = minus(term, one(axis)).expect("that axis has some");
                    let up = level + 1;
                    let mut value = format!("r.{} * d{up}_{}", NAMES[axis], name(less));
                    if let Some(fewer) = minus(less, one(axis)) {
                        let _ = write!(value, " + {}.0 * d{up}_{}", less[axis], name(fewer));
                    }
                    line(
                        out,
                        format_args!("    let d{level}_{} = {value};", name(term)),
                    );
                }
            }
        }
    }

    /// Set `local` to what others do to the parent. `r` leads from its centre to that of the
    /// node, by the size of the parent, and `ratio` is the size of the node by that.
    fn inherit(&self, out: &mut String) {
        line(
            out,
            format_args!("fn inherit(parent: u32, r: Vec, ratio: f32) {{"),
        );
        self.powers_of_place(out);
        self.powers_of(out, "s", "ratio");
        for i in 0..self.len() {
            line(
                out,
                format_args!("    let l{i} = locals[parent * TERMS + {i}u];"),
            );
        }
        for (i, &term) in self.terms.iter().enumerate() {
            let parts = self.derived(term);
            line(
                out,
                format_args!("    local[{i}] = s{} * ({});", degree(term), sum(&parts)),
            );
        }
        line(out, format_args!("}}"));
    }

    /// The parts of the series `l...`, derived by the axes in `term`, at the place of `p...`.
    fn derived(&self, term: Powers) -> Vec<String> {
        self.terms
            .iter()
            .enumerate()
            .filter_map(|(k, &from)| {
                minus(from, term).map(|left| format!("l{k} * p{}", name(left)))
            })
            .collect()
    }

    /// The acceleration of a body, and the potential, without the constant of gravity. `r` is its
    /// place seen from the centre, by the size of the node.
    fn feel(&self, out: &mut String) {
        line(
            out,
            format_args!("fn feel(node: u32, r: Vec, size: f32) -> vec4<f32> {{"),
        );
        self.powers_of_place(out);
        for i in 0..self.len() {
            line(
                out,
                format_args!("    let l{i} = locals[node * TERMS + {i}u];"),
            );
        }
        let mut values: Vec<_> = (0..3)
            .map(|axis| {
                if axis < self.axes {
                    format!("({}) / size", sum(&self.derived(one(axis))))
                } else {
                    "0.0".to_owned()
                }
            })
            .collect();
        values.push(sum(&self.derived([0; 3])));
        line(
            out,
            format_args!("    return vec4({});\n}}", values.join(", ")),
        );
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::{D2, D3};

    use super::*;

    #[test]
    fn terms_are_counted_right() {
        // (order + axes)! / (order! * axes!)
        for (order, flat, solid) in [(0, 1, 1), (1, 3, 4), (3, 10, 20), (5, 21, 56), (6, 28, 84)] {
            let (d2, d3) = (Series::new::<D2>(order), Series::new::<D3>(order));
            assert_eq!((d2.len(), d3.len()), (flat, solid), "order {order}");
        }
    }
}
