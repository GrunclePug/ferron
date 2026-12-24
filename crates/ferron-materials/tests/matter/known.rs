//! Matter against formulas and measurements. Every test prints what it found.

use ferron_core::{D2, D3, Dim};
use ferron_materials::{Contact, Law, Material};

use crate::common::gpu;
use crate::experiments::{channel, collapse, rubber, slide, swing, wave};

fn sand(degrees: f32) -> Material {
    Material {
        density: 1600.0,
        law: Law::Sand {
            stiffness: 5.0e5,
            squeeze: 0.3,
            friction: degrees.to_radians(),
            cohesion: 0.0,
        },
    }
}

/// Pressure waves travel at their speed, and the error falls with the square of the cell.
fn waves<D: Dim>(cells: [u32; 2]) {
    let gpu = gpu();
    for (name, material) in [("jelly", Material::JELLY), ("mud", Material::MUD)] {
        let [coarse, fine] = cells.map(|cells| 1.0 - wave::<D>(&gpu, material, cells, 1.0).speed);
        println!(
            "{}D {name}: slower by {:.3}% with {} cells, {:.3}% with {}",
            D::AXES,
            coarse * 100.0,
            cells[0],
            fine * 100.0,
            cells[1]
        );
        assert!((0.0..0.02).contains(&coarse));
        let ratio = coarse / fine;
        assert!((3.0..5.5).contains(&ratio), "half the cells gave 1/{ratio}");
    }
}

#[test]
fn pressure_waves_have_the_right_speed_in_2d() {
    waves::<D2>([16, 32]);
}

#[test]
fn pressure_waves_have_the_right_speed_in_3d() {
    waves::<D3>([16, 32]);
}

/// The error in the speed that the steps cause falls with the square of their length. Each step
/// also takes a little out of a wave on its way through the grid, so with shorter ones less of its
/// height is left.
#[test]
fn half_the_step_gives_a_quarter_of_its_error() {
    let gpu = gpu();
    let [whole, half, quarter] =
        [1.0, 0.5, 0.25].map(|part| wave::<D2>(&gpu, Material::JELLY, 32, part));
    let ratio = (whole.speed - half.speed) / (half.speed - quarter.speed);
    println!("{whole:?}, {half:?}, {quarter:?}: 1/{ratio:.2}");
    assert!((3.5..4.5).contains(&ratio));
    assert!((whole.left - 1.0).abs() < 0.002 && quarter.left > 0.99);
}

#[test]
fn a_bar_swings_and_sags_as_it_should_in_2d() {
    let gpu = gpu();
    let mut off = [0.0; 2];
    for (off, across) in off.iter_mut().zip([2, 4]) {
        let bar = swing::<D2>(&gpu, across);
        println!("2D, {across} cells across: {bar:?}");
        *off = bar.period - 1.0;
        assert!((bar.sag - 1.0).abs() < 0.06 && bar.left > 0.9);
    }
    assert!(off[0] < 0.06 && off[1] < 0.025 && off[1] < 0.5 * off[0]);
}

#[test]
fn a_bar_swings_and_sags_as_it_should_in_3d() {
    let bar = swing::<D3>(&gpu(), 2);
    println!("3D, 2 cells across: {bar:?}");
    assert!((bar.period - 1.0).abs() < 0.06);
    assert!((bar.sag - 1.0).abs() < 0.06 && bar.left > 0.9);
}

/// Sand holds up to some slope and slides beyond it, and the floor holds it back by the sine of
/// the angle of friction.
fn slopes<D: Dim>() {
    let gpu = gpu();
    for friction in [20.0_f32, 33.0] {
        let sine = f64::from(libm::sinf(friction.to_radians()));
        let holds = libm::atan(sine).to_degrees() as f32;
        let below = slide::<D>(&gpu, sand(friction), Contact::Stick, holds - 2.0, 10, 0.3);
        let above = slide::<D>(&gpu, sand(friction), Contact::Stick, holds + 3.0, 10, 0.1);
        println!(
            "{}D, friction {friction}°: at {:.1}° {below:?}, at {:.1}° {above:?}, sine {sine:.4}",
            D::AXES,
            holds - 2.0,
            holds + 3.0
        );
        assert!(below.speed.abs() < 2.0e-3, "a gentle slope slides");
        if D::AXES == 2 {
            // Finer layers creep until the slope is gentler. `docs/design.md` says why.
            let fine = slide::<D>(&gpu, sand(friction), Contact::Stick, holds - 4.0, 20, 0.3);
            assert!(fine.speed.abs() < 2.0e-3, "{fine:?}");
        }
        assert!(above.speed > 0.05, "a steep slope holds");
        assert!((above.drag / sine - 1.0).abs() < 0.06);
    }
}

#[test]
fn sand_slides_at_its_angle_in_2d() {
    slopes::<D2>();
}

#[test]
fn sand_slides_at_its_angle_in_3d() {
    slopes::<D3>();
}

#[test]
fn a_block_slides_down_as_coulomb_says() {
    let gpu = gpu();
    let block = rubber(1000.0, 1.0e6, 0.3);
    for (friction, degrees) in [(0.0_f32, 10.0_f32), (0.3, 25.0), (0.3, 10.0)] {
        let tilt = degrees.to_radians();
        let known = (libm::sinf(tilt) - friction * libm::cosf(tilt)).max(0.0);
        let slide = slide::<D2>(&gpu, block, Contact::Slide { friction }, degrees, 5, 1.0);
        println!("friction {friction} at {degrees}°: {slide:?}, known {known:.4}");
        assert!((slide.gain - f64::from(known)).abs() < 1.5e-3);
    }
}

#[test]
fn mud_flows_through_a_channel_as_its_law_says() {
    let gpu = gpu();
    let coarse = channel::<D2>(&gpu, 1.0, 16, 2.0);
    let fine = channel::<D2>(&gpu, 1.0, 32, 2.0);
    let thin = channel::<D2>(&gpu, 0.6, 16, 2.0);
    println!("exponent 1: {coarse:?} with 16 cells, {fine:?} with 32; exponent 0.6: {thin:?}");
    assert!(coarse.off < 0.07 && fine.off < 0.055 && thin.off < 0.07);
    assert!(fine.off < coarse.off);
}

#[test]
fn mud_rests_below_its_yield_stress() {
    let gpu = gpu();
    for pull in [0.5, 0.95] {
        let plane = channel::<D2>(&gpu, 1.0, 16, pull);
        println!(
            "pulled with {pull} of what moves it: gives way by {:.1e} m",
            plane.middle
        );
        // How far an elastic layer gives way. A sudden pull swings to twice that, and the mud may
        // yield until the swing is over. At twice the pull it moves a thousand times as far.
        let bends = f64::from(pull) * 50.0 * 0.05 / (2.0 * 1.0e5 / 2.6);
        assert!(plane.middle < 4.0 * bends);
    }
}

#[test]
fn a_flat_column_of_sand_collapses_like_measured_ones() {
    let gpu = gpu();
    for (aspect, least, most) in [(0.5, 0.45, 0.75), (1.0, 1.0, 1.7)] {
        // Lube and others (2005) measured 1.2 times the aspect between glass walls, which slow
        // the sand. Staron and Hinch (2005) found 2.5 times without those, for round grains.
        let heap = collapse::<D2>(&gpu, sand(33.0), aspect, 20);
        println!("2D, aspect {aspect}: {heap:?}");
        assert!((least..most).contains(&heap.run_out));
        assert!((0.95..1.05).contains(&heap.packing));
        assert!(heap.slope < 28.6);
    }
}

#[test]
fn a_round_column_of_sand_collapses_like_measured_ones() {
    // Lube and others (2004) measured 1.24 times the aspect. Coarse cells give less.
    let heap = collapse::<D3>(&gpu(), sand(33.0), 1.0, 10);
    println!("3D, aspect 1: {heap:?}");
    assert!((0.75..1.35).contains(&heap.run_out));
    assert!((0.6..0.9).contains(&heap.height));
    assert!((0.95..1.05).contains(&heap.packing));
}
