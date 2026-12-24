    let split = k200 - k020;
    let other = k200 - k002;
    let trace = k200 + k020 + k002 - extra;
//# eddies
    {
        let a = (trace + split + other) / 3.0;
        let b = a - split;
        let c = a - other;
        w = slowed(w, rho, sqrt(a * a + b * b + c * c
            + 2.0 * (k110 * k110 + k101 * k101 + k011 * k011)));
    }
//# end
    // How the velocity along each axis changes along it. The populations have no room for its
    // third power, and this puts right what is missing.
    let dx = (-0.5 * w * (split + other) - 0.5 * trace) / rho;
    let dy = dx + 1.5 * w * split / rho;
    let dz = dx + 1.5 * w * other / rho;
    let gx = u.x * u.x * dx;
    let gy = u.y * u.y * dy;
    let gz = u.z * u.z * dz;
//# sharp
    // What the fourth moments start from depends on the shear, too.
    let shear = vec3(k110, k101, k011) * (-3.0 * w / rho);
//# end
    let a = (1.0 - w) * split - 3.0 * rho * (1.0 - 0.5 * w) * (gx - gy);
    let b = (1.0 - w) * other - 3.0 * rho * (1.0 - 0.5 * w) * (gx - gz);
    let c = -1.5 * rho * (gx + gy + gz);
    let p = (c + a + b) / 3.0;
    let q = p - a;
    let r = p - b;
    k200 = extra / 3.0 + p;
    k020 = extra / 3.0 + q;
    k002 = extra / 3.0 + r;
    k110 = (1.0 - w) * k110;
    k101 = (1.0 - w) * k101;
    k011 = (1.0 - w) * k011;
    // Changing the sign would do the same, but then rounding would add to the speed.
    k100 += rho * push.x;
    k010 += rho * push.y;
    k001 += rho * push.z;
//# blunt
    // The third moments get their share of the push, or air at rest would creep along walls.
    k210 = k010 / 3.0;
    k012 = k010 / 3.0;
    k201 = k001 / 3.0;
    k021 = k001 / 3.0;
    k120 = k100 / 3.0;
    k102 = k100 / 3.0;
    k111 = 0.0;
    k221 = k001 / 9.0;
    k212 = k010 / 9.0;
    k122 = k100 / 9.0;
//# central
    k220 = extra / 9.0;
    k202 = extra / 9.0;
    k022 = extra / 9.0;
    k211 = 0.0;
    k121 = 0.0;
    k112 = 0.0;
    k222 = extra / 27.0;
//# regularized
    k220 = extra / 9.0 + (p + q) / 3.0;
    k202 = extra / 9.0 + (p + r) / 3.0;
    k022 = extra / 9.0 + (q + r) / 3.0;
    k211 = k011 / 3.0;
    k121 = k101 / 3.0;
    k112 = k110 / 3.0;
    k222 = extra / 27.0 + (p + q + r) / 9.0;
//# cumulants
    k220 = extra / 9.0 + (p + q) / 3.0 + (p * q + 2.0 * k110 * k110) / rho;
    k202 = extra / 9.0 + (p + r) / 3.0 + (p * r + 2.0 * k101 * k101) / rho;
    k022 = extra / 9.0 + (q + r) / 3.0 + (q * r + 2.0 * k011 * k011) / rho;
    k211 = k011 / 3.0 + (p * k011 + 2.0 * k110 * k101) / rho;
    k121 = k101 / 3.0 + (q * k101 + 2.0 * k110 * k011) / rho;
    k112 = k110 / 3.0 + (r * k110 + 2.0 * k101 * k011) / rho;
//# blunt_cumulants
    {
        // The sixth moment of a bell curve with these second moments.
        let squares = vec3(k011 * k011, k101 * k101, k110 * k110);
        k222 = extra / 27.0 + (p + q + r) / 9.0
            + ((p * q + p * r + q * r) / 3.0 + 2.0 / 3.0 * (squares.x + squares.y + squares.z)) / rho
            + (p * q * r + 2.0 * dot(vec3(p, q, r), squares) + 8.0 * k110 * k101 * k011) / (rho * rho);
    }
//# sharp
    {
        let odd = higher(w);
        let thick = (1.0 / w - 0.5) * rho;
        k220 -= 2.0 / 3.0 * thick * odd.a * (dx + dy);
        k202 -= 2.0 / 3.0 * thick * odd.a * (dx + dz);
        k022 -= 2.0 / 3.0 * thick * odd.a * (dy + dz);
        k211 -= thick * odd.b / 3.0 * shear.z;
        k121 -= thick * odd.b / 3.0 * shear.y;
        k112 -= thick * odd.b / 3.0 * shear.x;
        // The third moments have a share of the push, which changes its sign as well.
        let part = rho * push / 6.0;
        let first = pair(k120 + part.x, k102 + part.x, odd.w3, odd.w4, rho);
        k120 = first.x;
        k102 = first.y;
        let second = pair(k210 + part.y, k012 + part.y, odd.w3, odd.w4, rho);
        k210 = second.x;
        k012 = second.y;
        let third = pair(k201 + part.z, k021 + part.z, odd.w3, odd.w4, rho);
        k201 = third.x;
        k021 = third.y;
        k111 *= 1.0 - limited(odd.w5, k111, rho);
        let sx = k200 + 1.0 / 3.0;
        let sy = k020 + 1.0 / 3.0;
        let sz = k002 + 1.0 / 3.0;
        k122 = (sz * k120 + sy * k102 + 4.0 * k011 * k111 + 2.0 * (k101 * k021 + k110 * k012)) / rho;
        k212 = (sz * k210 + sx * k012 + 4.0 * k101 * k111 + 2.0 * (k011 * k201 + k110 * k102)) / rho;
        k221 = (sx * k021 + sy * k201 + 4.0 * k110 * k111 + 2.0 * (k101 * k120 + k011 * k210)) / rho;
        k222 = (4.0 * k111 * k111
            + sx * (k022 + 1.0 / 9.0) + sy * (k202 + 1.0 / 9.0) + sz * (k220 + 1.0 / 9.0)
            + 4.0 * (k011 * k211 + k101 * k121 + k110 * k112)
            + 2.0 * (k120 * k102 + k210 * k012 + k201 * k021)) / rho
            - (16.0 * k110 * k101 * k011
            + 4.0 * (k101 * k101 * sy + k011 * k011 * sx + k110 * k110 * sz)
            + 2.0 * sx * sy * sz) / (rho * rho) - 1.0 / 27.0;
        k120 += part.x;
        k102 += part.x;
        k210 += part.y;
        k012 += part.y;
        k201 += part.z;
        k021 += part.z;
        k122 += part.x / 3.0;
        k212 += part.y / 3.0;
        k221 += part.z / 3.0;
    }
//# end
