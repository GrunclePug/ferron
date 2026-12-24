//! Matter against what is known about it, larger than in the tests. `make materials-answers` runs
//! it. `--software` uses lavapipe instead of the graphics card.

use ferron_core::{D2, D3};
use ferron_gpu::GpuContext;
use ferron_materials::{Contact, Law, Material};

#[path = "../tests/matter/experiments.rs"]
#[expect(dead_code, reason = "some of it is only for the tests")]
mod experiments;

use experiments::{channel, collapse, slide, swing, wave_speed};

fn sand(degrees: f32) -> Material {
    Material {
        density: 1600.0,
        law: Law::Sand {
            stiffness: 1.0e6,
            squeeze: 0.3,
            friction: degrees.to_radians(),
            cohesion: 0.0,
        },
    }
}

fn main() {
    let only: Vec<String> = std::env::args().skip(1).collect();
    let wants =
        |name: &str| only.iter().all(|a| a.starts_with("--")) || only.iter().any(|a| a == name);
    let gpu =
        &GpuContext::new_headless(only.iter().any(|a| a == "--software")).expect("a Vulkan device");
    println!("Adapter: {}", gpu.adapter_info.name);

    if wants("wave") {
        println!("\nSpeed of a pressure wave by the known one:\n");
        println!("| Cells in a wave | Jelly 2D | Jelly 3D | Mud 3D |\n| --- | --- | --- | --- |");
        for cells in [16, 32, 64] {
            println!(
                "| {cells} | {:.4} | {:.4} | {:.4} |",
                wave_speed::<D2>(gpu, Material::JELLY, cells),
                wave_speed::<D3>(gpu, Material::JELLY, cells),
                wave_speed::<D3>(gpu, Material::MUD, cells),
            );
        }
    }
    if wants("beam") {
        println!("\nA bar that is held at one end, by the known period and sag:\n");
        println!("| | Cells across | Period | Sag | Second swing by the first |");
        println!("| --- | --- | --- | --- | --- |");
        for cells in [2, 4, 8] {
            for (name, swing) in [
                ("2D", swing::<D2>(gpu, cells)),
                ("3D", swing::<D3>(gpu, cells)),
            ] {
                println!(
                    "| {name} | {cells} | {:.4} | {:.4} | {:.3} |",
                    swing.period, swing.sag, swing.left
                );
            }
        }
    }
    if wants("slope") {
        println!("\nA layer of sand on a rough slope, 20 cells thick. It holds up to the angle");
        println!("whose tangent is the sine of its friction. The drag is the force of the floor");
        println!("along the slope by the one across it:\n");
        println!("| Friction | Holds up to | Slope | Gets faster by | Drag 2D | Drag 3D | Known |");
        println!("| --- | --- | --- | --- | --- | --- | --- |");
        for friction in [20.0_f32, 33.0, 40.0] {
            let sine = libm::sinf(friction.to_radians());
            let holds = libm::atanf(sine).to_degrees();
            for more in [-2.0, 2.0, 6.0] {
                let slope = holds + more;
                let plane = slide::<D2>(gpu, sand(friction), Contact::Stick, slope, 20, 0.1);
                let space = slide::<D3>(gpu, sand(friction), Contact::Stick, slope, 20, 0.1);
                println!(
                    "| {friction}° | {holds:.1}° | {slope:.1}° | {:.4} g | {:.3} | {:.3} | {:.3} |",
                    plane.gain,
                    plane.drag,
                    space.drag,
                    sine.min(libm::tanf(slope.to_radians()))
                );
            }
        }
    }
    if wants("channel") {
        println!("\nMud between two walls, by the known speed in the middle:\n");
        println!("| Exponent | Cells across | Pull | Middle | Largest difference |");
        println!("| --- | --- | --- | --- | --- |");
        for (exponent, cells, pull) in [
            (1.0, 8, 2.0),
            (1.0, 16, 2.0),
            (1.0, 32, 2.0),
            (1.0, 64, 2.0),
            (0.6, 16, 2.0),
            (0.6, 32, 2.0),
            (1.5, 32, 2.0),
            (1.0, 32, 0.9),
        ] {
            let flow = channel::<D2>(gpu, exponent, cells, pull);
            println!(
                "| {exponent} | {cells} | {pull} | {:.5} | {:.4} |",
                flow.middle, flow.off
            );
        }
    }
    for (name, round) in [("plane", false), ("round", true)] {
        if !wants(name) {
            continue;
        }
        println!("\nA {name} column of sand (33°) that collapses:\n");
        println!(
            "| Height by radius | Cells | Run-out | Known | Height | Known | Packing | Slope |"
        );
        println!("| --- | --- | --- | --- | --- | --- | --- | --- |");
        for (aspect, cells) in [
            (0.5_f32, 16),
            (1.0, 16),
            (1.0, 32),
            (2.0, 16),
            (4.0, 16),
            (4.0, 24),
            (8.0, 16),
        ] {
            let heap = if round {
                collapse::<D3>(gpu, sand(33.0), aspect, cells)
            } else {
                collapse::<D2>(gpu, sand(33.0), aspect, 2 * cells)
            };
            let known = match (round, aspect) {
                (true, a) if a < 1.7 => 1.24 * a,
                (true, a) => 1.6 * libm::sqrtf(a),
                (false, a) if a < 2.3 => 1.2 * a,
                (false, a) => 1.9 * libm::powf(a, 2.0 / 3.0),
            };
            let height = match (round, aspect) {
                (true, a) => a.min(0.88 * libm::powf(a, 1.0 / 6.0)),
                (false, a) => a.min(libm::powf(a, 0.4)),
            };
            println!(
                "| {aspect} | {} | {:.2} | {known:.2} | {:.2} | {height:.2} | {:.3} | {:.1}° |",
                if round { cells } else { 2 * cells },
                heap.run_out,
                heap.height,
                heap.packing,
                heap.slope
            );
        }
    }
}
