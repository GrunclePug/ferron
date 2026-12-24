    let split = k20 - k02;
    let trace = k20 + k02 - extra * 2.0 / 3.0;
//# eddies
    w = slowed(w, rho, sqrt(0.5 * (split * split + trace * trace) + 2.0 * k11 * k11));
//# end
    // How the velocity along each axis changes along it. The populations have no room for its
    // third power, and this puts right what is missing.
    let apart = -1.5 * w * split / rho;
    let both = -1.5 * trace / rho;
    let gx = u.x * u.x * 0.5 * (both + apart);
    let gy = u.y * u.y * 0.5 * (both - apart);
    let a = (1.0 - w) * split - 3.0 * rho * (1.0 - 0.5 * w) * (gx - gy);
    let b = -1.5 * rho * (gx + gy);
    let p = 0.5 * (b + a);
    let q = 0.5 * (b - a);
    k20 = extra / 3.0 + p;
    k02 = extra / 3.0 + q;
    k11 = (1.0 - w) * k11;
    // Changing the sign would do the same, but then rounding would add to the speed.
    k10 += rho * push.x;
    k01 += rho * push.y;
    // The third moments get their share of the push, or air at rest would creep along walls.
    k21 = k01 / 3.0;
    k12 = k10 / 3.0;
//# central
    k22 = extra / 9.0;
//# regularized
    k22 = extra / 9.0 + (p + q) / 3.0;
//# cumulants
    k22 = extra / 9.0 + (p + q) / 3.0 + (p * q + 2.0 * k11 * k11) / rho;
//# end
