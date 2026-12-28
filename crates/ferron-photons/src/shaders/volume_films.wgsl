// Thin films. The same as in `volume/optics/film.rs`, for the four wavelengths at once.

// A complex number for each wavelength.
struct Wave {
    re: Light,
    im: Light,
}

fn times(a: Wave, b: Wave) -> Wave {
    return Wave(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}

fn over(a: Wave, b: Wave) -> Wave {
    let scale = 1.0 / (b.re * b.re + b.im * b.im);
    return Wave((a.re * b.re + a.im * b.im) * scale, (a.im * b.re - a.re * b.im) * scale);
}

fn plus(a: Wave, b: Wave) -> Wave {
    return Wave(a.re + b.re, a.im + b.im);
}

fn minus(a: Wave, b: Wave) -> Wave {
    return Wave(a.re - b.re, a.im - b.im);
}

// The root of `index² - square` that fades: index times cosine in a layer.
fn normal_index(index: Wave, square: Light) -> Wave {
    let re = index.re * index.re - index.im * index.im - square;
    let im = 2.0 * index.re * index.im;
    let long = sqrt(re * re + im * im);
    return Wave(sqrt(max(0.5 * (long + re), Light(0.0))), sqrt(max(0.5 * (long - re), Light(0.0))));
}

// The rows of a film:
//
//     0: kind, layers, how often they follow each other, rows up to the table of `film_mirror` if any
//     1: thickness of each layer in nanometres
//     2: 2 pi over the wavelengths in nanometres
//     3: first row, columns and rows of the map, or zeros
//     4: from here on, the real and the imaginary part of the index of each layer
//
// Light arrives from a medium with the index `front`, under a cosine there. If it comes from below, the
// layers follow each other the other way round.
fn film_change(row: u32, cosine: f32, scale: f32, front: Light, behind: Wave, below: bool) -> Fresnel {
    let count = u32(tables[row].y);
    let all = count * u32(tables[row].z);
    let thick = tables[row + 1u] * scale;
    let turns = tables[row + 2u];
    let square = front * front * (1.0 - cosine * cosine);
    let last = normal_index(behind, square);
    var n2 = behind;
    var q2 = last;
    var once = Wave(Light(1.0), Light(0.0));
    // Reflected and passed on by what is below, for the field across the plane and within it.
    var rs = Wave(Light(0.0), Light(0.0));
    var rp = rs;
    var ts = once;
    var tp = once;
    for (var i = 0u; i < all + 1u; i++) {
        // From the lowest layer up, and then the medium in front.
        var n1 = Wave(front, Light(0.0));
        var thickness = 0.0;
        if i < all {
            let place = select(all - 1u - i, i, below) % count;
            n1 = Wave(tables[row + 4u + 2u * place], tables[row + 5u + 2u * place]);
            thickness = thick[place];
        }
        let q1 = normal_index(n1, square);
        let twice = times(once, once);
        let both = times(n1, n2);
        let pa = times(times(n2, n2), q1);
        let pb = times(times(n1, n1), q2);
        let s_sum = plus(q1, q2);
        let p_sum = plus(pa, pb);
        let s_own = over(minus(q1, q2), s_sum);
        let p_own = over(minus(pa, pb), p_sum);
        let s_back = times(rs, twice);
        let p_back = times(rp, twice);
        var s_under = times(s_own, s_back);
        var p_under = times(p_own, p_back);
        s_under.re += 1.0;
        p_under.re += 1.0;
        ts = over(times(times(Wave(2.0 * q1.re, 2.0 * q1.im), ts), once), times(s_sum, s_under));
        let into = times(both, q1);
        tp = over(times(times(Wave(2.0 * into.re, 2.0 * into.im), tp), once), times(p_sum, p_under));
        rs = over(plus(s_own, s_back), s_under);
        rp = over(plus(p_own, p_back), p_under);
        let angle = q1.re * turns * thickness;
        let fade = exp(-q1.im * turns * thickness);
        once = Wave(fade * cos(angle), fade * sin(angle));
        n2 = n1;
        q2 = q1;
    }
    let flow = last.re / (front * cosine);
    var through = change_of(ts.re, ts.im, tp.re, tp.im);
    through.whole *= flow;
    through.cross *= flow;
    through.keep *= flow;
    through.re *= flow;
    through.im *= flow;
    return Fresnel(change_of(rs.re, rs.im, rp.re, rp.im), through);
}

// The factor for the thickness at a place on a thing.
fn film_scale(thing: u32, row: u32, place: vec3<f32>) -> f32 {
    let map = tables[row + 3u];
    if map.y == 0.0 {
        return 1.0;
    }
    let local = turned_back(scene.things[thing].turn, place - scene.things[thing].place);
    let shape = scene.things[thing].shape;
    let round = shape == BALL;
    var at: vec2<f32>;
    if round {
        let toward = normalize(local);
        at = vec2(atan2(toward.z, toward.x) / (2.0 * PI) + 0.5, acos(clamp(toward.y, -1.0, 1.0)) / PI);
    } else if shape == SHEET {
        at = 0.5 * local.xy / scene.things[thing].size.xy + 0.5;
    } else if shape == DISC {
        at = 0.5 * local.xy / scene.things[thing].size.x + 0.5;
    } else if shape == WATER {
        at = 0.5 * local.xz / scene.things[thing].size.xz + 0.5;
    } else {
        at = 0.5 * local.xz / scene.things[thing].reach + 0.5;
    }
    // Between the middles of four cells.
    let size = vec2<i32>(map.yz);
    let cell = at * map.yz - 0.5;
    let low = vec2<i32>(floor(cell));
    let part = cell - floor(cell);
    var sum = 0.0;
    for (var i = 0; i < 4; i++) {
        let corner = vec2(i & 1, i >> 1u);
        var node = low + corner;
        if round {
            node.x = (node.x + size.x) % size.x;
        }
        node = clamp(node, vec2(0), size - 1);
        let index = u32(node.y * size.x + node.x);
        let share = select(1.0 - part, part, corner == vec2(1));
        sum += share.x * share.y * tables[u32(map.x) + index / 4u][index % 4u];
    }
    return sum;
}

// Steps of the table from grazing light to light straight down.
const MIRROR_STEPS: u32 = 64u;

// What a film on something dark reflects. Rough surfaces ask for this many times for each path, so
// theirs is in a table: `whole`, `cross`, `re` and `im` for each step of the cosine.
fn film_mirror(thing: u32, place: vec3<f32>, cosine: f32, front: Light, behind: Wave) -> Change {
    let row = optic_of(thing);
    if tables[row + 3u].w != 0.0 {
        return varied_mirror(row, clamp(cosine, 0.0, 1.0), film_scale(thing, row, place));
    }
    if tables[row].w == 0.0 {
        return film_at(thing, place, cosine, front, behind, false).reflected;
    }
    let step = clamp(cosine, 0.0, 1.0) * f32(MIRROR_STEPS - 1u);
    let low = min(u32(step), MIRROR_STEPS - 2u);
    let part = step - f32(low);
    let at = row + u32(tables[row].w) + 4u * low;
    let whole = mix(tables[at], tables[at + 4u], part);
    return Change(
        whole,
        mix(tables[at + 1u], tables[at + 5u], part),
        whole,
        mix(tables[at + 2u], tables[at + 6u], part),
        mix(tables[at + 3u], tables[at + 7u], part),
    );
}

// The same for a film with another thickness at each place, from the table that `fill_mirrors` made, which
// has steps for the thickness too. The row after the layers says which.
fn varied_mirror(row: u32, cosine: f32, scale: f32) -> Change {
    let range = tables[row + 4u + 2u * u32(tables[row].y)];
    let step = cosine * f32(MIRROR_STEPS - 1u);
    let low = min(u32(step), MIRROR_STEPS - 2u);
    let up = clamp((scale - range.x) * range.y, 0.0, range.z - 1.0);
    let under = min(u32(up), u32(range.z) - 2u);
    let part = vec2(step - f32(low), up - f32(under));
    let at = u32(tables[row + 3u].w) + 4u * (under * MIRROR_STEPS + low);
    let above = at + 4u * MIRROR_STEPS;
    var sum: array<Light, 4>;
    for (var i = 0u; i < 4u; i++) {
        sum[i] = mix(
            mix(tables[at + i], tables[at + 4u + i], part.x),
            mix(tables[above + i], tables[above + 4u + i], part.x),
            part.y,
        );
    }
    return Change(sum[0], sum[1], sum[0], sum[2], sum[3]);
}

// What a film does to light that arrives at a place on a thing.
fn film_at(thing: u32, place: vec3<f32>, cosine: f32, front: Light, behind: Wave, below: bool) -> Fresnel {
    let row = optic_of(thing);
    return film_change(row, cosine, film_scale(thing, row, place), front, behind, below);
}
