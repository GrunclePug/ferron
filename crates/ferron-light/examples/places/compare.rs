//! How well `Live` agrees with `Reference` in whole places, and how long both take.

use ferron_denoise::halton;
use ferron_gpu::{GpuContext, read_float_texture};
use ferron_light::{Effort, Eye, Live, Reference, Stage, Way};

use super::film::Size;
use super::walks::{chosen, fill, number};
use super::{Failed, now, since};

/// The picture that games would let `Live` count.
const SIZE: Size = [960, 540];
/// Pixels of a block whose mean light is compared.
const BLOCK: usize = 60;

/// The mean luminance of each block.
fn blocks(light: impl Fn(usize) -> f32) -> Vec<f32> {
    let [wide, high] = SIZE.map(|side| side as usize);
    let mut all = vec![];
    for y in (0..high).step_by(BLOCK) {
        for x in (0..wide).step_by(BLOCK) {
            let sum: f32 = (0..BLOCK * BLOCK)
                .map(|i| light((y + i / BLOCK) * wide + x + i % BLOCK))
                .sum();
            all.push(sum / (BLOCK * BLOCK) as f32);
        }
    }
    all
}

/// By how much two lists differ: on the whole, in the middle block, and in the one that is worse than nine
/// of ten.
fn differ(one: &[f32], right: &[f32]) -> [f32; 3] {
    let sum = |list: &[f32]| list.iter().sum::<f32>();
    let mut each: Vec<f32> = one
        .iter()
        .zip(right)
        .map(|(a, b)| (a / b.max(1e-6) - 1.0).abs())
        .collect();
    each.sort_by(f32::total_cmp);
    [
        sum(one) / sum(right) - 1.0,
        each[each.len() / 2],
        each[each.len() * 9 / 10],
    ]
    .map(|part| 100.0 * part)
}

/// The mean of many pictures of `Live` for an eye that rests and is used to that much light, and the
/// milliseconds that each took: the middle one, and the one that was slower than 19 of 20.
fn live(
    gpu: &GpuContext,
    stage: &Stage,
    eye: Eye,
    white: f32,
) -> Result<(Vec<f32>, [f64; 2]), Failed> {
    let effort = Effort {
        cells: 1 << 21,
        ..Effort::default()
    };
    let mut live = Live::new(gpu, stage, SIZE, effort)?;
    let pictures = number("PICTURES", 300);
    let mut sum = vec![0.0; (SIZE[0] * SIZE[1]) as usize];
    let (mut times, mut count) = (vec![], 0.0);
    for picture in 0..pictures {
        let start = now();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        live.encode(gpu, &mut encoder, stage, eye, halton(picture), 1.0 / white)?;
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle()?;
        times.push(since(start));
        // Reading takes longer than making them. Every fifth, because every second or third would see only
        // some parts of each pixel, and miss the wires of bulbs.
        if picture >= pictures / 3 && picture % 5 == 0 {
            count += 1.0;
            for (all, one) in sum.iter_mut().zip(read_float_texture(gpu, live.light())?) {
                *all += one[1];
            }
        }
    }
    times.sort_by(f64::total_cmp);
    let at = |part: usize| times[times.len() * part / 20];
    Ok((blocks(|i| sum[i] / count), [at(10), at(19)]))
}

/// Prints a table with a row for each view.
pub fn print(gpu: &GpuContext, passes: u32, names: &[String]) -> Result<(), Failed> {
    let (name, make, chosen) = chosen(names)?;
    let is_named = |name: &str| chosen.iter().any(|n| n == name);
    println!(
        "| View | Light in cd/m² | `Live` on the whole | Middle block | 9 of 10 blocks | Noise of `Reference` | `Live` in ms |"
    );
    println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: |");
    let mut place = make(1)?;
    fill(&mut place.world);
    let stage = Stage::new(gpu, &mut place.world, Way::best(gpu))?;
    let some = place.views.iter().any(|(view, _)| is_named(view));
    for (view, eye) in &place.views {
        if some && !is_named(view) {
            continue;
        }
        let mut reference = Reference::new(gpu, &stage, SIZE, *eye, 1)?;
        let mut read = |passes| -> Result<Vec<f32>, Failed> {
            reference.run(gpu, &stage, passes)?;
            let film = reference.read(gpu)?;
            Ok(blocks(|i| film[i].luminance()))
        };
        let half = read(passes / 2)?;
        let right = read(passes - passes / 2)?;
        // Half of the picture is in both, so they differ as much as the whole does from the truth.
        let [_, noise, _] = differ(&half, &right);
        let mean = right.iter().sum::<f32>() / right.len() as f32;
        let (seen, [usual, slow]) = live(gpu, &stage, *eye, place.white)?;
        let [whole, middle, most] = differ(&seen, &right);
        println!(
            "| {name}: {view} | {mean:.3} | {whole:+.1}% | {middle:.1}% | {most:.1}% | {noise:.1}% | {usual:.1} to {slow:.1} |"
        );
    }
    Ok(())
}
