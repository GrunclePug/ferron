//! What `wgpu` needn't check in a shader, because it can't happen.
//!
//! `wgpu` puts checks into shaders, so that not even a hostile one from a website can do harm. Most cost nothing.
//! Two do: one counts the rounds of each loop, in case it never ends, and one watches every ray. Here is what shows
//! that a shader needs neither. What can't be shown stays checked, so a mistake makes a shader slower but not unsafe.

use std::ops::Range;

use wgpu::naga::{
    BinaryOperator, Block, Expression, Function, Handle, Literal, LocalVariable, MathFunction,
    Module, Statement, front::wgsl,
};

/// The text that searches with ray tracing hardware among triangles. It keeps the rules for that by itself.
pub(crate) const HARDWARE: &str = include_str!("shaders/rays_hardware.wgsl");

/// How everything in WGSL begins that searches with the hardware.
const SEARCHES: &str = "rayQuery";

/// Why `wgpu` has to check a shader, for each check that one could do without.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Doubts {
    /// A loop that may not end.
    pub loops: Option<String>,
    /// Rays that may break the rules of the hardware.
    pub rays: Option<String>,
}

impl Doubts {
    /// Look through a shader in WGSL.
    ///
    /// A loop ends for sure if each round begins with the question whether a whole number is less than something, and
    /// ends by adding to that number, which nothing else changes. `for (var i = 0u; i < count; i++)` is one, whatever
    /// happens to `count`, and `for (var i = count; i > 0u; i--)` is another. Loops that wait for something else can
    /// count as well:
    ///
    /// ```wgsl
    /// for (var round = 0u; round < 32u && low < high; round++) {
    /// ```
    ///
    /// `<=` and steps of more than one could jump over the largest number and start again. So they need a limit that
    /// is known, such as `min(count, 64u)`.
    ///
    /// Rays are fine if all come from [`Rays::source`](crate::Rays::source) and meet only triangles.
    pub fn about(source: &str) -> Self {
        let known = source.matches(HARDWARE).count() * HARDWARE.matches(SEARCHES).count();
        let rays = (source.matches(SEARCHES).count() != known)
            .then(|| "it has ray queries of its own".to_owned());
        let loops = match wgsl::parse_str(source) {
            Ok(module) => endless(&module, source),
            // `wgpu` has a better message.
            Err(_) => Some("it isn't WGSL".to_owned()),
        };
        Self { loops, rays }
    }
}

/// The first loop that may not end. Functions can't call themselves, so everything ends if all loops do.
fn endless(module: &Module, source: &str) -> Option<String> {
    let entries = module.entry_points.iter().map(|entry| &entry.function);
    (module.functions.iter().map(|(_, own)| own))
        .chain(entries)
        .find_map(|function| endless_in(module, function, &function.body))
        .map(|span| {
            let line = source[span].lines().next().unwrap_or_default();
            format!("`{line}` may not end")
        })
}

fn endless_in(module: &Module, function: &Function, block: &Block) -> Option<Range<usize>> {
    block
        .span_iter()
        .find_map(|(statement, span)| match statement {
            Statement::Loop {
                body, continuing, ..
            } if ends(module, function, body, continuing) => endless_in(module, function, body),
            Statement::Loop { .. } => Some(span.to_range().unwrap_or_default()),
            _ => blocks(statement).find_map(|own| endless_in(module, function, own)),
        })
}

/// The blocks in a statement, except those of a loop.
fn blocks(statement: &Statement) -> impl Iterator<Item = &Block> {
    let (some, cases): (Vec<&Block>, _) = match statement {
        Statement::Block(block) => (vec![block], None),
        Statement::If { accept, reject, .. } => (vec![accept, reject], None),
        Statement::Switch { cases, .. } => (vec![], Some(cases)),
        _ => (vec![], None),
    };
    let cases = cases.into_iter().flatten().map(|case| &case.body);
    some.into_iter().chain(cases)
}

/// Whether a loop counts up or down to something.
fn ends(module: &Module, function: &Function, body: &Block, continuing: &Block) -> bool {
    let Some(question) = question(function, body) else {
        return false;
    };
    let Some((way, step)) = step(module, function, question.counter, continuing) else {
        return false;
    };
    let has_room = match (question.is, way) {
        // Between any two numbers is room for one step.
        (BinaryOperator::Less, BinaryOperator::Add)
        | (BinaryOperator::Greater, BinaryOperator::Subtract)
            if step == 1 =>
        {
            true
        }
        // This could jump over the largest number and start again.
        (BinaryOperator::Less | BinaryOperator::LessEqual, BinaryOperator::Add) => {
            most(module, function, question.limit)
                .zip((i32::MAX as u32).checked_sub(step))
                .is_some_and(|(limit, room)| limit <= room)
        }
        _ => false,
    };
    has_room && !changes(function, body, question.counter)
}

/// What each round asks before it does anything: if the counter still is less than the limit, for example.
#[derive(Clone, Copy)]
struct Question {
    counter: Handle<LocalVariable>,
    is: BinaryOperator,
    limit: Handle<Expression>,
}

/// The question that a loop asks in each round, and that ends it if the answer is no.
fn question(function: &Function, body: &Block) -> Option<Question> {
    // Only what is read in this round is new.
    let mut new = vec![];
    // Variables that can only be true if the answer was yes, with how much was new before them.
    let mut answers: Vec<(Handle<LocalVariable>, usize, Question)> = vec![];
    for statement in body {
        match statement {
            Statement::Emit(range) => new.extend(range.clone()),
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                let question = match function.expressions[*condition] {
                    Expression::Binary { op, left, right }
                        if new.contains(condition) && new.contains(&left) =>
                    {
                        Question {
                            counter: loaded(function, left)?,
                            is: op,
                            limit: right,
                        }
                    }
                    Expression::Load { pointer } => {
                        let which = variable(function, pointer)?;
                        let (_, before, question) =
                            answers.iter().find(|(answer, ..)| *answer == which)?;
                        new[*before..].contains(condition).then_some(*question)?
                    }
                    _ => return None,
                };
                match reject[..] {
                    [Statement::Break] if accept.is_empty() => return Some(question),
                    // `a && b` is `if a { both = b; } else { both = false; }`.
                    [Statement::Store { pointer, value }] => {
                        let no = Expression::Literal(Literal::Bool(false));
                        let answer = variable(function, pointer)
                            .filter(|_| function.expressions[value] == no)?;
                        answers
                            .retain(|(old, ..)| *old != answer && !changes(function, accept, *old));
                        answers.push((answer, new.len(), question));
                    }
                    _ => return None,
                }
            }
            _ => return None,
        }
    }
    None
}

/// How much is added to the counter or taken from it at the end of each round, if that is all that happens there.
fn step(
    module: &Module,
    function: &Function,
    counter: Handle<LocalVariable>,
    continuing: &Block,
) -> Option<(BinaryOperator, u32)> {
    let mut new = vec![];
    let mut step = None;
    for statement in continuing {
        match statement {
            Statement::Emit(range) => new.extend(range.clone()),
            Statement::Store { pointer, value } if step.is_none() => {
                let Expression::Binary { op, left, right } = function.expressions[*value] else {
                    return None;
                };
                let is_ours = variable(function, *pointer) == Some(counter)
                    && loaded(function, left) == Some(counter);
                if !is_ours || !new.contains(value) || !new.contains(&left) {
                    return None;
                }
                let size = number(module, function, right).filter(|size| *size > 0)?;
                step = Some((op, size));
            }
            _ => return None,
        }
    }
    step
}

/// Whether anything in a block could change a variable.
fn changes(function: &Function, block: &Block, which: Handle<LocalVariable>) -> bool {
    let is_it = |pointer: &Handle<Expression>| variable(function, *pointer) == Some(which);
    block.iter().any(|statement| match statement {
        Statement::Store { pointer, .. } => is_it(pointer),
        Statement::Call { arguments, .. } => arguments.iter().any(is_it),
        Statement::Loop {
            body, continuing, ..
        } => changes(function, body, which) || changes(function, continuing, which),
        Statement::Block(_) | Statement::If { .. } | Statement::Switch { .. } => {
            blocks(statement).any(|own| changes(function, own, which))
        }
        // These have no pointers to variables of a function, or none to a whole number.
        Statement::Emit(_)
        | Statement::Break
        | Statement::Continue
        | Statement::Return { .. }
        | Statement::Kill
        | Statement::ControlBarrier(_)
        | Statement::MemoryBarrier(_)
        | Statement::ImageStore { .. }
        | Statement::Atomic { .. }
        | Statement::ImageAtomic { .. }
        | Statement::WorkGroupUniformLoad { .. }
        | Statement::RayQuery { .. }
        | Statement::SubgroupBallot { .. }
        | Statement::SubgroupGather { .. }
        | Statement::SubgroupCollectiveOperation { .. } => false,
        _ => true,
    })
}

fn variable(function: &Function, pointer: Handle<Expression>) -> Option<Handle<LocalVariable>> {
    match function.expressions[pointer] {
        Expression::LocalVariable(which) => Some(which),
        _ => None,
    }
}

fn loaded(function: &Function, value: Handle<Expression>) -> Option<Handle<LocalVariable>> {
    match function.expressions[value] {
        Expression::Load { pointer } => variable(function, pointer),
        _ => None,
    }
}

/// What a whole number is at most, if that is known and not less than 0.
fn most(module: &Module, function: &Function, value: Handle<Expression>) -> Option<u32> {
    match function.expressions[value] {
        Expression::Math {
            fun: MathFunction::Min,
            arg,
            arg1: Some(other),
            ..
        } => [arg, other]
            .into_iter()
            .find_map(|one| most(module, function, one)),
        _ => number(module, function, value),
    }
}

/// A whole number that is known, and not less than 0.
fn number(module: &Module, function: &Function, value: Handle<Expression>) -> Option<u32> {
    let literal = match function.expressions[value] {
        Expression::Constant(constant) => {
            &module.global_expressions[module.constants[constant].init]
        }
        ref own => own,
    };
    match *literal {
        Expression::Literal(Literal::U32(number)) => Some(number),
        Expression::Literal(Literal::I32(number)) => u32::try_from(number).ok(),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loops(body: &str) -> Option<String> {
        let source = format!(
            "const FOUR = 4u;\n\
             @group(0) @binding(0) var<storage, read_write> a: array<u32>;\n\
             fn change(i: ptr<function, u32>) {{ *i = 0u; }}\n\
             fn next(i: u32) -> bool {{ a[i] += 1u; return a[i] < 9u; }}\n\
             @compute @workgroup_size(1) fn main() {{\n{body}\n}}"
        );
        wgsl::parse_str(&source).unwrap_or_else(|error| panic!("{body}: {error}"));
        Doubts::about(&source).loops
    }

    #[test]
    fn loops_that_count_end() {
        for body in [
            "for (var i = 0u; i < 4u; i++) { a[i] = i; }",
            "for (var i = -3; i < i32(a[0]); i++) { a[1] += 1u; }",
            // Whatever happens to the limit.
            "for (var i = 0u; i < a[0]; i++) { a[0] += 2u; }",
            "for (var i = 0u; i < 64u; i += FOUR) { if a[i] == 1u { continue; } a[i] = 1u; }",
            "for (var i = 0u; i < 4u; i++) { for (var j = i; j < a[i]; j++) { if a[j] == 0u { break; } } }",
            "for (var i = 0u; i < 9u; i++) { switch a[i] { case 1u: { a[i] = 2u; } default: { return; } } }",
            // Down to anything, and up to something known.
            "for (var i = a[0]; i > 0u; i--) { a[i] = i; }",
            "for (var i = i32(a[0]); i > i32(a[1]); i--) { a[2] += 1u; }",
            "for (var i = -1; i <= 1; i++) { a[0] += u32(i + 1); }",
            "for (var i = 0u; i <= min(a[0], 64u); i++) { a[i] = i; }",
            "for (var i = 0u; i < min(FOUR, a[0]); i += 4u) { a[i] = i; }",
            // With other questions after the first.
            "for (var i = 0u; i < 4u && a[i] != 0u; i++) { a[i] = 0u; }",
            "for (var i = 0u; i < 4u && a[i] != 0u && next(i); i++) { a[i] = 0u; }",
            "for (var i = 0u; i < 4u && (a[i] != 0u || next(i)); i++) { a[i] = 0u; }",
            // As a counter of its own, next to something else that ends it.
            "var left = a[0]; for (var i = 0u; i < 32u; i++) { if left == 0u { break; } left /= 2u; }",
        ] {
            assert_eq!(loops(body), None, "{body}");
        }
    }

    #[test]
    fn other_loops_stay_checked() {
        for body in [
            "loop { if a[0] == 1u { break; } }",
            "while a[0] < 4u { a[1] += 1u; }",
            // Nothing counts, or something counts back.
            "for (var i = 0u; i < 4u; ) { a[i] = 1u; }",
            "for (var i = 0u; i < 4u; i++) { if a[i] == 1u { i--; } }",
            "for (var i = 0u; i < 4u; i++) { change(&i); }",
            "for (var i = 0u; i < 4u; i++) { let p = &i; *p = 0u; }",
            "for (var i = 0u; i < 4u; i++) { for (var j = 0u; j < 4u; j++) { i = j; } }",
            "for (var i = 0u; i < 4u; i++) { for (var j = 0u; j < 4u; i = 0u) { j++; } }",
            "for (var i = 0u; i < 4u; i += 0u) { a[0] = i; }",
            "for (var i = 0u; i < 4u; i += a[0]) { a[1] = i; }",
            "for (var i = 9u; i < 10u; i--) { a[0] = i; }",
            // Another one counts.
            "var j = 0u; for (var i = 0u; i < 4u; j++) { a[i] = j; }",
            "var j = 0u; for (var i = 0u; i < 4u; i = j + 1u) { a[i] = j; }",
            // It asks about what the counter was before the loop.
            "var i = 0u; let old = i; for (; old < 4u; i++) { a[i] = 1u; }",
            "for (var i = 0u; i < 4u; i -= 1u) { a[0] = i; }",
            "for (var i = 9u; i > 4u; i++) { a[0] = i; }",
            "for (var i = 9u; i >= 0u; i--) { a[0] = i; }",
            "for (var i = 9u; i > 0u; i -= 2u) { a[0] = i; }",
            "for (var i = 9u; i != 0u; i--) { a[0] = i; }",
            // The largest number isn't less than itself, but all are at most as large.
            "for (var i = 0u; i <= a[0]; i++) { a[1] = i; }",
            // Steps that can jump over the end.
            "for (var i = 0u; i < a[0]; i += 4u) { a[1] = i; }",
            "for (var i = 0u; i < 0xfffffffeu; i += 4u) { a[1] = i; }",
            "for (var i = 0u; i < 4u; i += 0xfffffffcu) { a[1] = i; }",
            "for (var i = 0u; i <= max(a[0], 64u); i++) { a[1] = i; }",
            "for (var i = 0; i <= min(i32(a[0]), i32(a[1])); i++) { a[1] = 1u; }",
            // Steps that become too small to change a sum.
            "for (var x = 0.0; x < 1e9; x += 1.0) { a[0] += 1u; }",
            // The question isn't asked in each round.
            "for (var i = 0u; ; i++) { if a[0] == 1u { continue; } if i >= 4u { break; } }",
            "for (var i = 0u; i < 4u || next(i); i++) { a[0] += i; }",
            "for (var i = 0u; next(i) && i < 4u; i++) { a[0] += i; }",
            "for (var i = 0u; (i < 4u && next(i)) || next(0u); i++) { a[0] += i; }",
            "for (var i = 0u; !(i < 4u && next(i)); i++) { a[0] += i; }",
            // Something else changes the answer.
            "var on = true; for (var i = 0u; ; i++) { if i < 4u { on = next(i); } else { on = true; } if !on { break; } }",
            "var on = true; for (var i = 0u; ; i++) { if i < 4u { on = next(i); } else { on = false; } on = true; if on {} else { break; } }",
            "var on = true; var too = true; for (var i = 0u; ; i++) { if i < 4u { on = next(i); } else { on = false; } \
             if i < 9u { too = next(i); on = true; } else { too = false; } if on {} else { break; } }",
            "var on = true; for (var i = 0u; ; i++) { let old = on; if i < 4u { on = next(i); } else { on = false; } \
             if old {} else { break; } }",
            // The counter changes between the questions.
            "for (var i = 0u; i < 4u && next(i); i++) { i -= 1u; }",
            // One that ends holds one that may not.
            "for (var i = 0u; i < 4u; i++) { loop { if a[0] == 1u { break; } } }",
            "if a[0] == 1u { switch a[1] { case 2u: { loop { if a[0] == 2u { break; } } } default: {} } }",
        ] {
            assert!(loops(body).is_some(), "{body}");
        }
    }

    #[test]
    fn a_doubt_shows_the_loop() {
        let doubt = loops("for (var i = 0u; i < 4u; i++) {\n    while a[i] == i {\n    }\n}");
        assert_eq!(doubt.as_deref(), Some("`while a[i] == i {` may not end"));
    }

    #[test]
    fn only_rays_of_ferron_are_known() {
        let scene = "enable wgpu_ray_query;\n\
            @group(0) @binding(4) var rays_scene: acceleration_structure;\n\
            struct Met { distance: f32, placed: u32, part: u32, at: vec2<f32> }\n";
        let own = "fn own() { var query: ray_query; rayQueryTerminate(&query); }\n";
        let plain = "fn main() -> f32 { return 1.0; }\n".to_owned();
        for (source, is_known) in [
            (plain.clone(), true),
            (format!("{scene}{HARDWARE}{plain}"), true),
            (format!("{scene}{HARDWARE}{own}"), false),
            (format!("{scene}{own}"), false),
            // Without its question whether a ray is broken.
            (
                format!("{scene}{}", HARDWARE.replace("nearest <= furthest", "true")),
                false,
            ),
        ] {
            let doubts = Doubts::about(&source);
            assert_eq!(doubts.rays.is_none(), is_known, "{source}");
            assert_eq!(doubts.loops, None, "{source}");
        }
    }
}
