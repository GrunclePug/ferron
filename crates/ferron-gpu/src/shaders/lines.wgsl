// Fourier's transform of LINES lines of LONG complex numbers in the memory of a work group (Cooley
// and Tukey 1965), two halvings at a time. `there` leaves the waves in another order, which
// `back` expects, so nothing has to be sorted. Call both from all CREW threads of a work group, with
// the number of the thread, and with a barrier before and after.
//
// Before this come LONG, LINES, BITS, the logarithm of LONG, and `turns` for both ways.

const CREW: u32 = 64u;

var<workgroup> lines: array<vec2<f32>, LONG * LINES>;

fn times(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// How many times the wave in this place of a line turns along the line. The shortest one counts as
// going back.
fn wave_in(place: u32) -> i32 {
    let turns = reverseBits(place) >> (32u - BITS);
    return i32(turns) - select(0, i32(LONG), 2u * turns >= LONG);
}

// From places to waves. The first one is the sum.
fn there(k: u32) {
    for (var i = 0u; i < BITS / 2u; i++) {
        let block = LONG >> (2u * i);
        let part = block / 4u;
        let apart = LONG / block;
        for (var n = k; n < LONG * LINES / 4u; n += CREW) {
            let low = n & (part - 1u);
            let first = (n - low) * 4u + low;
            let a = lines[first];
            let b = lines[first + part];
            let c = lines[first + 2u * part];
            let d = lines[first + 3u * part];
            let even = a + c;
            let odd = b + d;
            let across = a - c;
            // Times -i.
            let quarter = vec2(b.y - d.y, d.x - b.x);
            lines[first] = even + odd;
            lines[first + part] = times(even - odd, turns[2u * low * apart].xy);
            lines[first + 2u * part] = times(across + quarter, turns[low * apart].xy);
            lines[first + 3u * part] = times(across - quarter, turns[3u * low * apart].xy);
        }
        workgroupBarrier();
    }
    if BITS % 2u == 1u {
        pairs(k);
    }
}

// The way back. Both together multiply by LONG.
fn back(k: u32) {
    if BITS % 2u == 1u {
        pairs(k);
    }
    for (var i = 0u; i < BITS / 2u; i++) {
        let block = 4u << (BITS % 2u + 2u * i);
        let part = block / 4u;
        let apart = LONG / block;
        for (var n = k; n < LONG * LINES / 4u; n += CREW) {
            let low = n & (part - 1u);
            let first = (n - low) * 4u + low;
            let other = vec2(1.0, -1.0);
            let a = lines[first];
            let b = times(lines[first + part], turns[2u * low * apart].zw * other);
            let c = times(lines[first + 2u * part], turns[low * apart].zw * other);
            let d = times(lines[first + 3u * part], turns[3u * low * apart].zw * other);
            let even = a + b;
            let odd = a - b;
            let across = c + d;
            // Times i.
            let quarter = vec2(d.y - c.y, c.x - d.x);
            lines[first] = even + across;
            lines[first + part] = odd + quarter;
            lines[first + 2u * part] = even - across;
            lines[first + 3u * part] = odd - quarter;
        }
        workgroupBarrier();
    }
}

fn pairs(k: u32) {
    for (var n = k; n < LONG * LINES / 2u; n += CREW) {
        let a = lines[2u * n];
        let b = lines[2u * n + 1u];
        lines[2u * n] = a + b;
        lines[2u * n + 1u] = a - b;
    }
    workgroupBarrier();
}
