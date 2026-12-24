//! Repeats lines of a shader.
//!
//! wgpu counts the rounds of every loop, to stop one that never ends. The driver can't unroll such a
//! loop, and what it indexes stays in memory instead of registers. For the innermost loops, that costs
//! ten times more than the work itself. So these are written as
//!
//! ```wgsl
//! //# for i in 0..WIDE
//! sum += weight_$i * light_$(2*i+1);
//! //# end
//! ```
//!
//! and repeated here. `WIDE` is a constant of the shader, and a name has only one letter.

/// Repeat what is between the marks, also within each other.
pub(crate) fn unroll(source: &str) -> String {
    let mut made = String::with_capacity(4 * source.len());
    let lines: Vec<&str> = source.lines().collect();
    repeat(source, &lines, &mut Vec::new(), &mut made);
    made
}

fn repeat(source: &str, lines: &[&str], names: &mut Vec<(char, u32)>, made: &mut String) {
    let mut at = 0;
    while let Some(line) = lines.get(at) {
        at += 1;
        let Some(mark) = line.trim_start().strip_prefix("//# for ") else {
            fill(source, line, names, made);
            made.push('\n');
            continue;
        };
        let (name, range) = mark.split_once(" in ").expect("a mark has a range");
        let name = name.chars().next().expect("a mark has a name");
        let (first, end) = range.split_once("..").expect("a range has an end");
        // The end that belongs to this mark.
        let mut deep = 1;
        let mut last = at;
        while deep > 0 {
            let inner = lines[last].trim_start();
            deep += i32::from(inner.starts_with("//# for ")) - i32::from(inner == "//# end");
            last += 1;
        }
        for number in value(source, first, names)..value(source, end, names) {
            names.push((name, number));
            repeat(source, &lines[at..last - 1], names, made);
            names.pop();
        }
        at = last;
    }
}

/// Put numbers in place of names.
fn fill(source: &str, line: &str, names: &[(char, u32)], made: &mut String) {
    let mut rest = line;
    while let Some((before, after)) = rest.split_once('$') {
        made.push_str(before);
        let (what, next) = match after.strip_prefix('(') {
            Some(inside) => inside.split_once(')').expect("every bracket closes"),
            None => after.split_at(1),
        };
        made.push_str(&value(source, what, names).to_string());
        rest = next;
    }
    made.push_str(rest);
}

/// A sum of products of numbers, names and constants.
fn value(source: &str, sum: &str, names: &[(char, u32)]) -> u32 {
    let one = |what: &str| {
        let what = what.trim();
        if let Ok(number) = what.parse() {
            return number;
        }
        if let Some((_, number)) = names
            .iter()
            .rev()
            .find(|(name, _)| what == name.to_string())
        {
            return *number;
        }
        let start = format!("const {what}: u32 = ");
        let (_, after) = source.split_once(&start).expect("the constant exists");
        let (number, _) = after.split_once(';').expect("the constant ends");
        number.parse().expect("the constant is a number")
    };
    let product = |product: &str| product.split('*').map(one).product::<u32>();
    sum.split('+').map(product).sum()
}

#[cfg(test)]
mod tests {
    use super::unroll;

    #[test]
    fn repeats_with_numbers_for_names() {
        let source = "const N: u32 = 2;\n\
                      //# for y in 0..N\n\
                      {\n\
                      //# for x in 1..3\n\
                      a_$y$x = b[$(N*y+x+4)];\n\
                      //# end\n\
                      }\n\
                      //# end\n\
                      //# for n in 0..0\n\
                      never;\n\
                      //# end\n\
                      last;";
        let wanted = "const N: u32 = 2;\n{\na_01 = b[5];\na_02 = b[6];\n}\n\
                      {\na_11 = b[7];\na_12 = b[8];\n}\nlast;\n";
        assert_eq!(unroll(source), wanted);
    }
}
