//! Metals reflect what was measured.

use ferron_light::{Bands, Matter, Metal};
use ferron_photons::volume::spectrum;

/// How much a metal with the index `n + ik` reflects at an angle with this cosine, for light without
/// polarization (Born and Wolf, 14.2).
fn reflected(n: f64, k: f64, cosine: f64) -> f64 {
    let (c2, s2) = (cosine * cosine, 1.0 - cosine * cosine);
    let p = n * n - k * k - s2;
    let whole = libm::hypot(p, 2.0 * n * k);
    let a = libm::sqrt((whole + p) / 2.0);
    let across = (whole + c2 - 2.0 * a * cosine) / (whole + c2 + 2.0 * a * cosine);
    let along = across * (c2 * whole + s2 * s2 - 2.0 * a * cosine * s2)
        / (c2 * whole + s2 * s2 + 2.0 * a * cosine * s2);
    (across + along) / 2.0
}

#[test]
fn metals_reflect_what_was_measured() {
    use spectrum::Metal as Measured;
    let cases = [
        (Metal::Silver, Measured::Silver),
        (Metal::Aluminium, Measured::Aluminium),
        (Metal::Gold, Measured::Gold),
        (Metal::Copper, Measured::Copper),
    ];
    for (metal, measured) in cases {
        let [n, k] = measured.index();
        let seen = |cosine| Bands::of_surface(|at| reflected(n.at(at), k.at(at), cosine)).0;
        let (straight, grazing) = (seen(1.0), seen(1.0 / 7.0));
        let edge: [f32; 4] = std::array::from_fn(|i| {
            let simple = straight[i] + (1.0 - straight[i]) * libm::powf(6.0 / 7.0, 5.0);
            grazing[i] / simple
        });
        println!("{metal:?}: {straight:.3?}, {edge:.3?}");
        let ours = Matter::metal(metal, 0.0);
        for i in 0..4 {
            assert!((ours.colour.0[i] - straight[i]).abs() < 1e-3);
            assert!((ours.edge.0[i] - edge[i]).abs() < 1e-3);
        }
    }
}
