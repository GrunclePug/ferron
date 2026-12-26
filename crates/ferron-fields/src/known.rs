//! Formulas for things that are known, to compare a simulation with.

use std::f64::consts::{PI, TAU};

mod fluid;
mod strong;

pub use fluid::{Fluid, Waterfall, Whirls, beam_width, collapse};
pub use strong::{
    Doubling, FlatWaves, Laser, Lasing, Uneven, atoms_permittivity, ball_push, gain, metal_rod,
    rod_push, sheet_soliton, time_change, time_crystal, time_jump,
};

/// What part of the power a flat surface sends back, for light in a material with index `from`
/// that falls on one with index `to` (Fresnel). `sine` is that of the angle between the light and
/// a line straight out of the surface.
///
/// The first is for an electric field along the surface, and the second for one that lies in the
/// plane of the light and the straight line.
pub fn fresnel(from: f64, to: f64, sine: f64) -> [f64; 2] {
    let beyond = snell(from, to, sine);
    if beyond >= 1.0 {
        return [1.0, 1.0];
    }
    let cosine = libm::sqrt(1.0 - sine * sine);
    let beyond = libm::sqrt(1.0 - beyond * beyond);
    let part = |a: f64, b: f64| {
        let back = (a - b) / (a + b);
        back * back
    };
    [
        part(from * cosine, to * beyond),
        part(to * cosine, from * beyond),
    ]
}

/// The sine of the angle at which light goes on in the material with index `to` (Snell). If it
/// is above 1, all light comes back.
pub fn snell(from: f64, to: f64, sine: f64) -> f64 {
    sine * from / to
}

/// What parts of the power a film in empty space sends back and lets through, for an electric field
/// along its surface (Airy).
///
/// `permittivity` is as [`Matter::permittivity`](crate::Matter::permittivity) gives it, `thick` is
/// in waves outside of the film, and `sine` as in [`fresnel`].
pub fn film(permittivity: [f64; 2], thick: f64, sine: f64) -> [f64; 2] {
    let outside = libm::sqrt(1.0 - sine * sine);
    // The root of permittivity - sine^2 with which waves fade away in the film.
    let [real, imaginary] = [permittivity[0] - sine * sine, permittivity[1]];
    let size = libm::hypot(real, imaginary);
    let inside = [
        libm::sqrt(0.5 * (size + real).max(0.0)),
        libm::sqrt(0.5 * (size - real).max(0.0)),
    ];
    let times = |a: [f64; 2], b: [f64; 2]| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
    let square = |a: [f64; 2]| a[0] * a[0] + a[1] * a[1];
    let less = |a: [f64; 2]| [1.0 - a[0], -a[1]];
    // What the first surface sends back, and what is left after going through once.
    let sum = [outside + inside[0], inside[1]];
    let back = times([outside - inside[0], -inside[1]], [sum[0], -sum[1]]);
    let back = back.map(|part| part / square(sum));
    let fade = libm::exp(-TAU * thick * inside[1]);
    let (sin, cos) = libm::sincos(TAU * thick * inside[0]);
    let once = [fade * cos, fade * sin];
    let (twice, both) = (times(once, once), times(back, back));
    let below = square(less(times(both, twice)));
    [
        square(times(back, less(twice))) / below,
        square(times(less(both), once)) / below,
    ]
}

/// The amplitude of the light that comes back from a stack of clear layers in empty space when a wave
/// with an amplitude of 1 falls straight on it, as its size and its phase in radians.
///
/// Each layer has an index and a thickness, and the first is where the light comes in. `frequency` is in
/// turns for the time in which light goes one unit of length. The phase is how far the light that comes
/// back is ahead, so it falls with the frequency, and its slope is how long the light stays inside.
pub fn layers(layers: &[[f64; 2]], frequency: f64) -> [f64; 2] {
    let divided = |a: [f64; 2], b: [f64; 2]| {
        let size = b[0] * b[0] + b[1] * b[1];
        [
            (a[0] * b[0] + a[1] * b[1]) / size,
            (a[1] * b[0] - a[0] * b[1]) / size,
        ]
    };
    // How strong the magnetic field is compared with the electric one, from the last surface on.
    let mut both = [1.0, 0.0];
    for [index, thick] in layers.iter().rev() {
        let (sin, cos) = libm::sincos(TAU * frequency * index * thick);
        both = divided(
            [both[0] * cos, both[1] * cos + index * sin],
            [cos - both[1] * sin / index, both[0] * sin / index],
        );
    }
    let back = divided([1.0 - both[0], -both[1]], [1.0 + both[0], both[1]]);
    [libm::hypot(back[0], back[1]), libm::atan2(back[1], back[0])]
}

/// The wave for which light runs around inside the edge of a disc and meets itself in step, as
/// the circumference of the disc in waves outside of it.
///
/// `index` is the index of refraction of the disc, and `around` how many waves go around. The
/// electric field points along the axis. Of all such waves this is the longest. The little light that
/// gets away is left out, so it is exact only for discs that keep light well.
pub fn gallery(index: f64, around: u32) -> f64 {
    let order = around as i32;
    let slope =
        |bessel: fn(i32, f64) -> f64, x| 0.5 * (bessel(order - 1, x) - bessel(order + 1, x));
    // 0 where the field and its slope are the same on both sides of the edge.
    let off = |x: f64| {
        index * slope(libm::jn, index * x) * libm::yn(order, x)
            - libm::jn(order, index * x) * slope(libm::yn, x)
    };
    // Light can't go around faster than it goes in the glass.
    let mut lower = f64::from(around) / index;
    let step = 0.02 / index;
    while off(lower) * off(lower + step) > 0.0 {
        lower += step;
    }
    let mut upper = lower + step;
    for _ in 0..60 {
        let middle = 0.5 * (lower + upper);
        if off(lower) * off(middle) > 0.0 {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    lower
}

/// How bright it is far behind two slits, compared with the middle.
///
/// `sine` is that of the angle from straight ahead, `apart` the distance between the middles of
/// the slits, and `width` how wide each is, both in waves.
pub fn double_slit(sine: f64, apart: f64, width: f64) -> f64 {
    let two = libm::cos(PI * apart * sine);
    let one = PI * width * sine;
    let one = if one.abs() < 1e-9 {
        1.0
    } else {
        libm::sin(one) / one
    };
    two * two * one * one
}

/// The frequency at which waves with this `speed` stand in a closed box, in turns for each unit
/// of time. `halves` says how many half waves fit along each axis, and `size` how long the box is.
pub fn resonance(speed: f64, halves: &[u32], size: &[f64]) -> f64 {
    let square: f64 = halves
        .iter()
        .zip(size)
        .map(|(&many, size)| {
            let part = f64::from(many) / size;
            part * part
        })
        .sum();
    speed / 2.0 * libm::sqrt(square)
}

/// How fast low water waves turn, in radians for each unit of time (Airy, with Kelvin's surface
/// tension). `tension` is by the density, and `wave` the radians for each length.
pub fn water_wave(gravity: f64, tension: f64, depth: f64, wave: f64) -> f64 {
    let square = (gravity + tension * wave * wave) * wave * libm::tanh(wave * depth);
    libm::sqrt(square)
}

/// How fast a group of low water waves goes, with the numbers of [`water_wave`]. In deep water that
/// is half as fast as its crests.
pub fn water_group(gravity: f64, tension: f64, depth: f64, wave: f64) -> f64 {
    let deep = wave * depth;
    // The ground doesn't matter at all if it is this deep.
    let felt = if deep < 300.0 {
        let cosh = libm::cosh(deep);
        deep / (cosh * cosh)
    } else {
        0.0
    };
    let held = tension * wave * wave;
    ((gravity + 3.0 * held) * libm::tanh(deep) + (gravity + held) * felt)
        / (2.0 * water_wave(gravity, tension, depth, wave))
}

/// The angle between the way of a ship and the edge of its wake, in radians (Kelvin 1887, and
/// Havelock 1908 for water that isn't deep). It is that of the waves that get furthest to the side.
pub fn wake_angle(gravity: f64, depth: f64, speed: f64) -> f64 {
    // All waves that stay with the ship are longer or shorter than this by some orders at most.
    let usual = gravity / (speed * speed);
    let side = |power: f64| {
        let wave = usual * libm::exp10(power);
        // Crests stay with the ship if they are as fast as it is in their direction.
        let cosine = water_wave(gravity, 0.0, depth, wave) / wave / speed;
        if cosine >= 1.0 {
            return 0.0;
        }
        let sine = libm::sqrt(1.0 - cosine * cosine);
        let group = water_group(gravity, 0.0, depth, wave);
        group * sine / (speed - group * cosine)
    };
    let steepest = (-4000..4000)
        .map(|i| side(f64::from(i) * 1e-3))
        .fold(0.0, f64::max);
    libm::atan(steepest)
}

/// How high a single wave (a solitary one) runs up a beach above still water, if it doesn't break
/// (Synolakis 1987).
///
/// It is `height` high in water that is `depth` deep, and the beach rises by `slope` for each unit
/// of length. `None` if it breaks on its way up. The theory is for low waves, and high ones get a
/// little higher.
pub fn run_up(depth: f64, height: f64, slope: f64) -> Option<f64> {
    let high = height / depth;
    if high > 0.8183 * libm::pow(slope, 10.0 / 9.0) {
        return None;
    }
    // In units of the depth, and of the time that a wave takes to go as far as that. The wave is a
    // sum of sines, of which the beach makes each higher by a factor of its own.
    let sharp = libm::sqrt(0.75 * high);
    let step = 0.02 * sharp;
    let sines: Vec<[f64; 3]> = (0..1000)
        .map(|i| {
            let wave = (f64::from(i) + 0.5) * step;
            let part = high * wave / (sharp * sharp) / libm::sinh(PI * wave / (2.0 * sharp));
            let far = 2.0 * wave / slope;
            let [real, imaginary] = [libm::j0(far), libm::j1(far)];
            let scale = 2.0 * part * step / (real * real + imaginary * imaginary);
            [wave, scale * real, scale * imaginary]
        })
        .collect();
    let level = |time: f64| -> f64 {
        let part = |&[wave, real, imaginary]: &[f64; 3]| {
            let (sin, cos) = libm::sincos(wave * time);
            real * cos + imaginary * sin
        };
        sines.iter().map(part).sum()
    };
    // The top of the wave is at the foot of the beach at 0, and needs twice as long to the
    // waterline as it would without the beach.
    let highest = (0..400)
        .map(|i| level(2.0 / slope + (f64::from(i) / 100.0 - 1.0) / sharp))
        .fold(0.0, f64::max);
    Some(highest * depth)
}

/// How deep the water is, and how fast it flows, after a dam at 0 has broken. The ground is flat.
///
/// `at` is a place, positive behind the dam, and `time` how long ago it broke. The water was
/// `deep` before the dam and `low` behind it. If that is 0, the solution is that of Ritter
/// (1892), and else that of Stoker (1957), with a front like a wall.
pub fn dam_break(gravity: f64, deep: f64, low: f64, at: f64, time: f64) -> [f64; 2] {
    let wave = libm::sqrt(gravity * deep);
    let at = at / time;
    if at <= -wave {
        return [deep, 0.0];
    }
    // Between the still water and the front, the depth falls smoothly.
    let falling = |at: f64| {
        let part = (2.0 * wave - at) / 3.0;
        [part * part / gravity, 2.0 / 3.0 * (wave + at)]
    };
    if low <= 0.0 {
        return if at >= 2.0 * wave {
            [0.0, 0.0]
        } else {
            falling(at)
        };
    }
    // The depth right behind the front, where the smooth part and the front give the same speed.
    let behind = |depth: f64| 2.0 * (wave - libm::sqrt(gravity * depth));
    let front = |depth: f64| (depth - low) * libm::sqrt(gravity / 2.0 * (1.0 / depth + 1.0 / low));
    let [mut lower, mut upper] = [low, deep];
    for _ in 0..100 {
        let middle = (lower + upper) / 2.0;
        if behind(middle) > front(middle) {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    let depth = lower;
    let speed = behind(depth);
    if at < speed - libm::sqrt(gravity * depth) {
        falling(at)
    } else if at < depth * speed / (depth - low) {
        [depth, speed]
    } else {
        [low, 0.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glass_sends_back_a_twentyfifth() {
        for part in fresnel(1.0, 1.5, 0.0) {
            assert!((part - 0.04).abs() < 1e-12);
        }
        // At Brewster's angle, only one of the two comes back.
        let sine = libm::sin(libm::atan(1.5));
        let [along, within] = fresnel(1.0, 1.5, sine);
        assert!(along > 0.1 && within < 1e-12);
        assert_eq!(fresnel(1.5, 1.0, 0.7), [1.0, 1.0]);
    }

    #[test]
    fn layers_work_like_a_film() {
        // One layer is a film.
        for thick in [0.07, 0.3, 1.1] {
            let [back, _] = layers(&[[1.7, thick]], 0.8);
            let [power, _] = film([1.7 * 1.7, 0.0], thick * 0.8, 0.0);
            assert!((back * back - power).abs() < 1e-12);
        }
        // Layers of a quarter of a wave multiply. The first one is slower, so light turns around.
        let (slow, fast) = ([2.0, 0.125], [1.0, 0.25]);
        let [back, phase] = layers(&[slow, fast, slow, fast, slow], 1.0);
        assert!((back - 63.0 / 65.0).abs() < 1e-12 && (phase.abs() - PI).abs() < 1e-9);
        // In front of a mirror, empty space only makes the way longer.
        let far = layers(&[[1.0, 0.01], slow, fast, slow], 1.0);
        let near = layers(&[slow, fast, slow], 1.0);
        let turned = libm::remainder(far[1] - near[1] + 0.04 * PI, TAU);
        assert!((far[0] - near[0]).abs() < 1e-12 && turned.abs() < 1e-9);
    }

    #[test]
    fn films_work_like_two_surfaces() {
        // The two surfaces help each other at a quarter of a wave, and cancel out at a half.
        let index: f64 = 1.5;
        let [back, through] = film([index * index, 0.0], 0.25 / index, 0.0);
        let strongest = (1.0 - index * index) / (1.0 + index * index);
        assert!(
            (back - strongest * strongest).abs() < 1e-12 && (back + through - 1.0).abs() < 1e-12
        );
        let sine = 0.6;
        let long = 0.5 / libm::sqrt(index * index - sine * sine);
        assert!(film([index * index, 0.0], long, sine)[0] < 1e-12);
        // One that takes in light has only one surface that counts.
        let [back, through] = film([index * index, 0.05], 100.0, sine);
        assert!((back - fresnel(1.0, index, sine)[0]).abs() < 1e-4 && through < 1e-6);
        // Waves slower than the electrons of a metal don't get in.
        let [back, through] = film([-3.0, 0.0], 1.0, 0.0);
        assert!(back > 0.99999 && (back + through - 1.0).abs() < 1e-12);
    }

    #[test]
    fn light_runs_around_a_disc() {
        // A disc with an index of 3.4 and light that goes around it 14 times in step. The angle is
        // flat for large discs, so the circumference in waves nears `around / index`.
        for (around, index) in [(14, 3.4), (30, 2.0), (200, 1.5)] {
            let x = gallery(index, around);
            let least = f64::from(around) / index;
            // The first zero of the Airy function, as Lam, Leung and Young (1992) have it.
            let bend = 1.855_757 * libm::cbrt(f64::from(around)) / index;
            let edge = 1.0 / libm::sqrt(index * index - 1.0);
            let expected = least + bend - edge;
            println!("{around} around {index}: {x:.4}, about {expected:.4}");
            assert!((x / expected - 1.0).abs() < 0.03);
        }
    }

    #[test]
    fn slits_are_dark_where_half_a_wave_is_missing() {
        assert!((double_slit(0.0, 4.0, 1.0) - 1.0).abs() < 1e-12);
        assert!(double_slit(0.125, 4.0, 1.0) < 1e-12);
        assert!(double_slit(0.25, 4.0, 1.0) > 0.8);
    }

    #[test]
    fn groups_go_as_the_slope_of_the_formula_says() {
        for (tension, depth, wave) in [
            (0.0, f64::INFINITY, 0.6),
            (0.0, 0.5, 0.6),
            (7.28e-5, 0.01, 300.0),
            (7.28e-5, 100.0, 300.0),
        ] {
            let turning = |wave| water_wave(9.81, tension, depth, wave);
            let slope = (turning(wave * 1.0001) - turning(wave * 0.9999)) / (2e-4 * wave);
            let group = water_group(9.81, tension, depth, wave);
            assert!((group / slope - 1.0).abs() < 1e-6, "{group} {slope}");
        }
        // Half as fast as the crests, or as fast in very shallow water.
        let crest = water_wave(9.81, 0.0, f64::INFINITY, 0.6) / 0.6;
        let group = water_group(9.81, 0.0, f64::INFINITY, 0.6);
        assert!((group / crest - 0.5).abs() < 1e-12);
        let group = water_group(9.81, 0.0, 0.01, 0.6);
        assert!((group / libm::sqrt(0.0981) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn wakes_are_as_wide_as_kelvin_said() {
        let degrees = |depth, speed| wake_angle(9.81, depth, speed).to_degrees();
        let deep = libm::asin(1.0 / 3.0).to_degrees();
        for speed in [0.5, 6.0, 20.0] {
            assert!((degrees(f64::INFINITY, speed) - deep).abs() < 1e-3);
        }
        // Wider where the ship is almost as fast as the fastest waves, and then like the bang of
        // an aeroplane.
        assert!(degrees(1.0, 0.95 * libm::sqrt(9.81)) > 30.0);
        let fast = degrees(1.0, 2.0 * libm::sqrt(9.81));
        assert!((fast - 30.0).abs() < 0.01, "{fast}");
    }

    #[test]
    fn waves_climb_as_the_short_formula_says() {
        // That is Synolakis's own, for beaches that are much longer than the wave is steep.
        for (height, gentle) in [(0.019, 19.85), (0.01, 30.0)] {
            let high = run_up(2.0, 2.0 * height, 1.0 / gentle).unwrap();
            let short = 2.831 * libm::sqrt(gentle) * libm::pow(height, 1.25) * 2.0;
            assert!((high / short - 1.0).abs() < 0.03, "{high} {short}");
        }
        // A wall throws a wave back at twice its height.
        let high = run_up(1.0, 0.02, 20.0).unwrap();
        assert!((high - 0.04).abs() < 1e-4, "{high}");
        assert_eq!(run_up(1.0, 0.05, 0.05), None);
    }

    #[test]
    fn dams_keep_all_water() {
        for low in [0.0, 0.1, 0.8] {
            let step = 0.001;
            let places = (-10_000..10_000).map(|i| (f64::from(i) + 0.5) * step);
            let (mut volume, mut flow) = (0.0, 0.0);
            for at in places {
                let [depth, speed] = dam_break(1.0, 1.0, low, at, 3.0);
                volume += depth * step;
                flow += depth * speed * step;
            }
            assert!((volume - 10.0 - 10.0 * low).abs() < 2e-3, "{volume}");
            // The weight of the water pushes for three units of time.
            assert!((flow - 1.5 * (1.0 - low * low)).abs() < 2e-3, "{flow}");
        }
    }
}
