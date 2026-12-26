// Light back through the space around two black holes that move. pair.rs has the formulas, and
// tests compare both.

struct Settings {
    // Where the eye is.
    eye: vec4<f32>,
    // Momentum of light with the frequency 1 at the eye: that of light from nowhere, and what
    // light from the right, from above and from ahead has less. With the index down.
    base: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    ahead: vec4<f32>,
    // Size of a pixel, the middle of the picture in pixels, and how far out paths end.
    view: vec4<f32>,
    // Rows of the history for each unit of time, the part of a row that has passed at the eye,
    // how old the clouds in the disks are, and how long they last.
    time: vec4<f32>,
    // Length of steps against the distance to a hole, how rough the disks are, how little has to
    // be left of light for a path to end, and one over the brightness that is drawn as 1.
    steps: vec4<f32>,
    // When the holes start to become one and when they are, after the time at the eye.
    joining: vec4<f32>,
    // Pixels, the most steps, and the number of rows.
    size: vec4<u32>,
    // The row of the time at the eye, and the number of the clouds of now.
    now: vec4<i32>,
};

@group(0) @binding(0) var<uniform> s: Settings;

/// One hole at one time, four of these for each row and hole: place and mass, speed and the closest
/// that light comes back from, spin and the last stable orbit, the axis of its disk and the edge.
@group(1) @binding(0) var<storage, read> history: array<array<array<vec4<f32>, 4>, 2>>;

struct Hole {
    place: vec4<f32>,
    speed: vec4<f32>,
    spin: vec3<f32>,
    // Of its clocks, and γ² / (γ + 1).
    gamma: f32,
    boost: f32,
};

struct Pair {
    one: Hole,
    two: Hole,
};

/// One hole, the part `t` of the way from a row to the next.
fn hole_at(row: i32, each: u32, t: f32) -> Hole {
    let a = history[row][each][0];
    let b = history[row + 1][each][0];
    let c = history[row][each][1];
    let d = history[row + 1][each][1];
    // The curve with the right speeds at both ends.
    let start_at = c.xyz / s.time.x;
    let to = d.xyz / s.time.x;
    let apart = b.xyz - a.xyz;
    let bend = start_at + to - 2.0 * apart;
    let lean = 3.0 * apart - 2.0 * start_at - to;
    let speed = mix(c, d, t);
    let gamma = 1.0 / sqrt(1.0 - dot(speed.xyz, speed.xyz));
    return Hole(
        vec4<f32>(a.xyz + (start_at + (lean + bend * t) * t) * t, mix(a.w, b.w, t)),
        speed,
        mix(history[row][each][2].xyz, history[row + 1][each][2].xyz, t),
        gamma,
        gamma * gamma / (gamma + 1.0),
    );
}

/// Both holes, `time` after the time at the eye.
fn pair_at(time: f32) -> Pair {
    let row = time * s.time.x + s.time.y;
    let last = i32(s.size.w) - 2;
    let whole = s.now.x + i32(floor(row));
    let index = clamp(whole, 0, last);
    var t = row - floor(row);
    if whole < 0 {
        t = 0.0;
    } else if whole > last {
        t = 1.0;
    }
    return Pair(hole_at(index, 0u, t), hole_at(index, 1u, t));
}

/// The row before a time. Disks change so slowly that nothing between rows is needed.
fn row_of(time: f32) -> i32 {
    return clamp(s.now.x + i32(floor(time * s.time.x + s.time.y)), 0, i32(s.size.w) - 1);
}

/// Longer along the way that the hole flies.
fn stretched(hole: Hole, x: vec3<f32>) -> vec3<f32> {
    return x + hole.speed.xyz * (hole.boost * dot(hole.speed.xyz, x));
}

/// A vector with its index down, for somebody who flies with the hole. Time comes last here.
fn at_rest(hole: Hole, down: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        stretched(hole, down.xyz) + hole.speed.xyz * (hole.gamma * down.w),
        hole.gamma * (down.w + dot(hole.speed.xyz, down.xyz)),
    );
}

fn flying(hole: Hole, down: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        stretched(hole, down.xyz) - hole.speed.xyz * (hole.gamma * down.w),
        hole.gamma * (down.w - dot(hole.speed.xyz, down.xyz)),
    );
}

/// The radius of Boyer and Lindquist.
fn radius_of(spin: vec3<f32>, to: vec3<f32>) -> f32 {
    let along = dot(spin, to);
    let wide = dot(to, to) - dot(spin, spin);
    return sqrt(0.5 * (wide + sqrt(wide * wide + 4.0 * along * along)));
}

/// What one hole adds to flat space at a place.
struct Own {
    // From the hole to the place for somebody who flies with it, and the radius.
    to: vec4<f32>,
    // How the radius changes with the place, and `f`.
    slope: vec4<f32>,
    // `l` at rest and in flight, with its index down.
    still: vec3<f32>,
    way: vec4<f32>,
};

fn own_of(hole: Hole, place: vec3<f32>) -> Own {
    let to = stretched(hole, place - hole.place.xyz);
    let a = hole.spin;
    let r = radius_of(a, to);
    let along = dot(a, to);
    let square = r * r;
    let below = square * square + along * along;
    let wide = dot(to, to) - dot(a, a);
    let still = (to * r - cross(a, to) + a * (along / r)) / (square + dot(a, a));
    return Own(
        vec4<f32>(to, r),
        vec4<f32>(
            (to * square + a * along) / (r * (2.0 * square - wide)),
            2.0 * hole.place.w * square * r / below,
        ),
        still,
        flying(hole, vec4<f32>(still, 1.0)),
    );
}

/// How `f by_f + l·taken` changes with the place at one moment.
fn slope_of(hole: Hole, own: Own, by_f: f32, taken: vec4<f32>) -> vec3<f32> {
    let a = hole.spin;
    let to = own.to.xyz;
    let r = own.to.w;
    let along = dot(a, to);
    let square = r * r;
    let below = square * square + along * along;
    let k = at_rest(hole, taken).xyz;
    let ka = dot(a, k);
    let f = (own.slope.xyz * (3.0 / r - 4.0 * square * r / below) - a * (2.0 * along / below))
        * (own.slope.w * by_f);
    let way = (own.slope.xyz * (dot(to, k) - along * ka / square - 2.0 * r * dot(own.still, k))
        + k * r - cross(k, a) + a * (ka / r)) / (square + dot(a, a));
    return stretched(hole, f + way);
}

/// Move the index of a vector in flat space up or down.
fn flip(four: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(four.xyz, -four.w);
}

struct Rates {
    // Change of the place, and the momentum in time with its index down.
    place: vec4<f32>,
    momentum: vec3<f32>,
    // How much is left of space and time here.
    left: f32,
};

/// How light with this momentum moves.
fn rates_at(pair: Pair, place: vec3<f32>, momentum: vec3<f32>) -> Rates {
    let one = own_of(pair.one, place);
    let two = own_of(pair.two, place);
    let f1 = one.slope.w;
    let f2 = two.slope.w;
    let up1 = flip(one.way);
    let up2 = flip(two.way);
    let s12 = dot(up1, two.way);
    let left = 1.0 - f1 * f2 * s12 * s12;
    let over = 1.0 / left;
    let mixed = f1 * f2 * s12;
    let a1 = dot(up1.xyz, momentum);
    let a2 = dot(up2.xyz, momentum);
    let t1 = up1.w;
    let t2 = up2.w;
    // The momentum in time from g⁻¹(p, p) = 0.
    let tt = -1.0 - (f1 * t1 * t1 + f2 * t2 * t2 - 2.0 * mixed * t1 * t2) * over;
    let ti = -(f1 * t1 * a1 + f2 * t2 * a2 - mixed * (t1 * a2 + t2 * a1)) * over;
    let ii = dot(momentum, momentum) - (f1 * a1 * a1 + f2 * a2 * a2 - 2.0 * mixed * a1 * a2) * over;
    let ahead = sqrt(max(ti * ti - tt * ii, 0.0));
    let energy = (ahead - ti) / tt;
    let a = a1 + t1 * energy;
    let b = a2 + t2 * energy;
    let by_a = (f1 * a - mixed * b) * over;
    let by_b = (f2 * b - mixed * a) * over;
    let way = momentum - up1.xyz * by_a - up2.xyz * by_b;

    let whole = (f1 * a * a + f2 * b * b - 2.0 * mixed * a * b) * over;
    let more = whole * s12 * s12 - 2.0 * s12 * a * b;
    let by_s = 2.0 * f1 * f2 * (whole * s12 - a * b) * over;
    let down = vec4<f32>(momentum, energy);
    let slope = slope_of(pair.one, one, (a * a + f2 * more) * over, 2.0 * by_a * down + by_s * two.way)
        + slope_of(pair.two, two, (b * b + f1 * more) * over, 2.0 * by_b * down + by_s * one.way);
    return Rates(vec4<f32>(way / ahead, energy), slope * (0.5 / ahead), left);
}

/// Where on the sky light comes from that is at `place`, far from both holes. `way` is the opposite
/// of its momentum for an energy of 1.
fn outside(mass: f32, place: vec3<f32>, way: vec3<f32>) -> vec3<f32> {
    let r = length(place);
    let round = cross(place, way);
    let b = length(round);
    let out = place / r;
    if b < 1e-4 * r {
        return out;
    }
    let sine = min(b / r, 1.0);
    let square = sine * sine;
    let cosine = sqrt(1.0 - square);
    // (1 + c²) / c - 2, without the loss of digits.
    let less = 1.0 - cosine;
    let turn = asin(sine) - mass / b * less * less / max(cosine, 1e-3);
    return out * cos(turn) + cross(round / b, out) * sin(turn);
}

/// Red, green, blue and cover of the disk of one hole, where light went through its plane.
fn disk_light(
    pair: Pair,
    hole: Hole,
    each: u32,
    place: vec3<f32>,
    momentum: vec3<f32>,
    time: f32,
) -> vec4<f32> {
    let nearest = row_of(time);
    let spin = history[nearest][each][2];
    let disk = history[nearest][each][3];
    let own = own_of(hole, place);
    let r = own.to.w;
    let inside = smooth01((r / spin.w - 1.0) / 0.2);
    let outside = 1.0 - smooth01((r / disk.w - 0.7) / 0.3);
    if inside * outside <= 0.0 {
        return vec4<f32>(0.0);
    }
    let energy = rates_at(pair, place, momentum).place.w;
    let down = at_rest(hole, vec4<f32>(momentum, energy));
    // Gas on a circle, for somebody who flies with the hole.
    let mass = hole.place.w;
    let part = r / mass;
    let own_spin = dot(hole.spin, disk.xyz) / mass;
    let omega = 1.0 / (mass * (part * sqrt(part) + own_spin));
    let along = vec4<f32>(omega * cross(disk.xyz, own.to.xyz), 1.0);
    let more = dot(own.still, along.xyz) + 1.0;
    let length = 1.0 - dot(along.xyz, along.xyz) - own.slope.w * more * more;
    let share = 1.0 / sqrt(max(length, 1e-4));
    let frequency = -dot(down, along) * share;
    // Flat surfaces are darker from the side (Eddington 1926).
    let up = abs(dot(down.xyz, disk.xyz)) / frequency;

    // Clouds that go around with the gas. New ones fade in before the old ones are wound up too far.
    let some = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(disk.y) > 0.9);
    let one_way = normalize(cross(disk.xyz, some));
    let other = cross(disk.xyz, one_way);
    let around = atan2(dot(own.to.xyz, other), dot(own.to.xyz, one_way)) / (2.0 * PI);
    var rough = 0.0;
    for (var turn = 0; turn < 2; turn++) {
        let at_time = (time + s.time.z) / s.time.w + 0.5 * f32(turn);
        let age = at_time - floor(at_time);
        let seed = u32(s.now.y + i32(floor(at_time)) + 4096) * 4u + u32(turn) * 2u + each;
        let at = around - omega / (2.0 * PI) * (age - 0.5) * s.time.w;
        var size = 1.0;
        var weight = 0.5;
        for (var octave = 0u; octave < 3u; octave++) {
            let period = i32(6.0 * size);
            let where_to = vec3<f32>(7.0 * log(part) * size, at * f32(period), 0.5);
            rough += weight * noise(where_to, period, seed * 8u + octave) * sin(PI * age);
            size *= 2.0;
            weight *= 0.6;
        }
    }
    rough *= s.steps.y;
    let rows = ROWS_WARM / 2u;
    let kelvin = row(FIRST_WARM + each * rows, rows, log(part) / LOG_WIDEST).x
        * pow(0.75 * (up + 2.0 / 3.0), 0.25) * exp(0.35 * rough);
    let cover = 1.0 - exp(-6.0 * inside * outside * exp(1.5 * rough));
    return vec4<f32>(black_body(kelvin / frequency), cover);
}

/// One step of a path.
struct Leg {
    place: vec3<f32>,
    momentum: vec3<f32>,
    time: f32,
    step: f32,
    start: Rates,
    end: Rates,
    // The changes from its start to its end.
    moved: vec3<f32>,
    pushed: vec3<f32>,
};

/// Add the light of the disk of a hole, if a step goes through it. `start` and `end` are the hole at
/// both ends of the step.
fn through(leg: Leg, start: Hole, end: Hole, each: u32, glow: vec4<f32>) -> vec4<f32> {
    let disk = history[row_of(leg.time)][each][3];
    let before = leg.place - start.place.xyz;
    let after = leg.place + leg.moved - end.place.xyz;
    let a = dot(before, disk.xyz);
    let b = dot(after, disk.xyz);
    let reach = 1.2 * disk.w - leg.step;
    if a * b > 0.0 || disk.w <= 0.0 || dot(before, before) > reach * reach {
        return glow;
    }
    // Where between: a curve with the right change at both ends.
    let da = leg.step * dot(leg.start.place.xyz - start.speed.xyz, disk.xyz);
    let db = leg.step * dot(leg.end.place.xyz - end.speed.xyz, disk.xyz);
    let bend = da + db - 2.0 * (b - a);
    let lean = 3.0 * (b - a) - 2.0 * da - db;
    var part = a / (a - b);
    for (var turn = 0; turn < 3; turn++) {
        let off = a + (da + (lean + bend * part) * part) * part;
        let change = da + (2.0 * lean + 3.0 * bend * part) * part;
        part = clamp(part - off / change, 0.0, 1.0);
    }
    let step = leg.step;
    let at = between(leg.place, step * leg.start.place.xyz, leg.moved, step * leg.end.place.xyz, part);
    let momentum = between(leg.momentum, step * leg.start.momentum, leg.pushed, step * leg.end.momentum, part);
    let time = leg.time + part * step;
    let pair = pair_at(time);
    var hole = pair.one;
    if each == 1u {
        hole = pair.two;
    }
    let light = disk_light(pair, hole, each, at, momentum, time);
    return vec4<f32>(glow.rgb + glow.a * light.a * light.rgb, glow.a * (1.0 - light.a));
}

fn look(point: vec2<f32>) -> Seen {
    let on = (point - s.view.yz) * vec2<f32>(s.view.x, -s.view.x);
    let to = normalize(vec3<f32>(on, 1.0));
    var momentum = s.base.xyz - s.right.xyz * to.x - s.up.xyz * to.y - s.ahead.xyz * to.z;
    var place = s.eye.xyz;
    var time = 0.0;
    var pair = pair_at(0.0);
    var glow = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    let dark = vec4<f32>(0.0);
    for (var count = 0u; count < s.size.z; count++) {
        let one = rates_at(pair, place, momentum);
        let to_one = stretched(pair.one, place - pair.one.place.xyz);
        let to_two = stretched(pair.two, place - pair.two.place.xyz);
        if one.left < 0.01 || dot(momentum, momentum) > LOST * LOST
            || radius_of(pair.one.spin, to_one) < pair.one.speed.w
            || radius_of(pair.two.spin, to_two) < pair.two.speed.w {
            return Seen(vec4<f32>(glow.rgb, 0.0), dark);
        }
        if dot(place, place) > s.view.w * s.view.w && dot(one.place.xyz, place) < 0.0 {
            let mass = pair.one.place.w + pair.two.place.w;
            let way = outside(mass, place, momentum / one.place.w);
            return Seen(glow, vec4<f32>(normalize(way), -one.place.w));
        }
        let near = min(dot(to_one, to_one), dot(to_two, to_two));
        var step = -s.steps.x * sqrt(near);
        if time > s.joining.x && time + step < s.joining.y {
            // The holes become one in a short time, and light far from them has to notice.
            step = max(step, -2.0);
        }
        let start = pair;
        pair = pair_at(time + 0.5 * step);
        let two = rates_at(pair, place + 0.5 * step * one.place.xyz, momentum + 0.5 * step * one.momentum);
        let three = rates_at(pair, place + 0.5 * step * two.place.xyz, momentum + 0.5 * step * two.momentum);
        pair = pair_at(time + step);
        let four = rates_at(pair, place + step * three.place.xyz, momentum + step * three.momentum);
        if min(min(two.left, three.left), four.left) < 0.01 {
            return Seen(vec4<f32>(glow.rgb, 0.0), dark);
        }
        let rate = (one.place.xyz + 2.0 * (two.place.xyz + three.place.xyz) + four.place.xyz) / 6.0;
        let push = (one.momentum + 2.0 * (two.momentum + three.momentum) + four.momentum) / 6.0;
        if DISKS {
            let leg = Leg(place, momentum, time, step, one, four, step * rate, step * push);
            glow = through(leg, start.one, pair.one, 0u, glow);
            glow = through(leg, start.two, pair.two, 1u, glow);
            if glow.a < s.steps.z {
                return Seen(vec4<f32>(glow.rgb, 1e-9), dark);
            }
        }
        place += step * rate;
        momentum += step * push;
        time += step;
    }
    return Seen(vec4<f32>(glow.rgb, 0.0), dark);
}

/// A point between `from` and `from + apart` on a curve that leaves with `a` and arrives with `b`.
fn between(start_at: vec3<f32>, a: vec3<f32>, apart: vec3<f32>, b: vec3<f32>, t: f32) -> vec3<f32> {
    let bend = a + b - 2.0 * apart;
    let lean = 3.0 * apart - 2.0 * a - b;
    return start_at + (a + (lean + bend * t) * t) * t;
}
