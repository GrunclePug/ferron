// Fog and dust in the air, and smoke. Up to some height, fog is the same everywhere, and above it there is less.
// Smoke has a shape. How much of both is somewhere is a pair of numbers: a part of the thickest fog, and what the
// cells of the smoke say. Depths are the same times metres.

@group(1) @binding(27) var smoke: texture_3d<f32>;

// Cells of smoke for each step of a ray through it, 1 or 2. Rays from the eye take every cell.
var<private> smoke_pace: f32 = 2.0;

// 1 if smoke turns light exactly as it does, and 0 if what it turns by a degree or two counts as straight light, also for
// the eye.
var<private> smoke_full: u32 = 0u;

// How much of the light that is turned at the last place where a ray met something was turned by smoke.
var<private> smoky: f32 = 0.0;

fn has_haze() -> bool {
    return HAS_HAZE && world.hazy != 0u;
}

// How much haze there is up to a height, counted from the place where it begins to get thinner.
fn haze_sum(height: f32) -> f32 {
    let up = max(height, world.haze_bottom - world.haze_top);
    return min(up, 0.0) + world.haze_fade * (1.0 - exp(-max(up, 0.0) / world.haze_fade));
}

fn layer_depth(start: vec3<f32>, along: vec3<f32>, far: f32) -> f32 {
    if world.everywhere == 0u {
        return 0.0;
    }
    let height = start.y - world.haze_top;
    let up = along.y * far;
    if abs(up) < 1e-3 * world.haze_fade {
        return far * layer_at(start + 0.5 * far * along);
    }
    return (haze_sum(height + up) - haze_sum(height)) / along.y;
}

// The way back: where a ray has gone through so much haze. More than FAR if it never does.
fn layer_far(start: vec3<f32>, along: vec3<f32>, depth: f32) -> f32 {
    if world.everywhere == 0u {
        return 2.0 * FAR;
    }
    let height = start.y - world.haze_top;
    let straight = depth * exp(max(height, 0.0) / world.haze_fade);
    if abs(along.y * straight) < 1e-3 * world.haze_fade {
        return select(2.0 * FAR, straight, start.y >= world.haze_bottom);
    }
    let sum = haze_sum(height) + depth * along.y;
    if sum >= world.haze_fade || sum < haze_sum(world.haze_bottom - world.haze_top) {
        return 2.0 * FAR;
    }
    let end = select(-world.haze_fade * log(1.0 - sum / world.haze_fade), sum, sum < 0.0);
    return (end - height) / along.y;
}

// The way of a ray through the box of the smoke, in cells.
struct Through {
    from_there: f32,    // metres on the ray
    to: f32,            // not more than the other if it misses the box
    step: f32,
    at: vec3<f32>,
    along: vec3<f32>,
}

fn into_smoke(at: vec3<f32>) -> vec3<f32> {
    return vec3(dot(world.smoke_x.xyz, at), dot(world.smoke_y.xyz, at), dot(world.smoke_z.xyz, at))
        + vec3(world.smoke_x.w, world.smoke_y.w, world.smoke_z.w);
}

// The way back, from 0 to 1 along each side of the box.
fn out_of_smoke(part: vec3<f32>) -> vec3<f32> {
    let way = part * world.smoke_cells - vec3(world.smoke_x.w, world.smoke_y.w, world.smoke_z.w);
    let first = cross(world.smoke_y.xyz, world.smoke_z.xyz);
    let second = cross(world.smoke_z.xyz, world.smoke_x.xyz);
    let third = cross(world.smoke_x.xyz, world.smoke_y.xyz);
    return (way.x * first + way.y * second + way.z * third) / dot(world.smoke_x.xyz, first);
}

fn has_smoke() -> bool {
    return HAS_SMOKE && world.smoke_most > 0.0;
}

fn through_smoke(start: vec3<f32>, along: vec3<f32>, far: f32) -> Through {
    let at = into_smoke(start);
    let way = vec3(dot(world.smoke_x.xyz, along), dot(world.smoke_y.xyz, along), dot(world.smoke_z.xyz, along));
    let inverse = 1.0 / select(way, vec3(1e-12), abs(way) < vec3(1e-12));
    let a = -at * inverse;
    let b = (world.smoke_cells - at) * inverse;
    let low = min(a, b);
    let high = max(a, b);
    return Through(max(max(low.x, low.y), max(low.z, 0.0)), min(min(high.x, high.y), min(high.z, far)),
        smoke_pace / length(way), at, way);
}

// More steps than fit into the box, where each is so many cells long. Far away, a step can get lost in rounding, and
// a loop would never end.
fn most_in_smoke(pace: f32) -> u32 {
    return u32(1.1 * length(world.smoke_cells) / pace) + 2u;
}

fn smoke_in(way: Through, far: f32) -> f32 {
    return textureSampleLevel(smoke, smooth_table, (way.at + far * way.along) / world.smoke_cells, smoke_pace - 1.0).x;
}

fn haze_depth(start: vec3<f32>, along: vec3<f32>, far: f32) -> vec2<f32> {
    var sum = 0.0;
    if has_smoke() {
        let way = through_smoke(start, along, far);
        // The middle of each step stands for all of it. The same steps come out for each `far`.
        let most = most_in_smoke(smoke_pace);
        var at = way.from_there;
        for (var i = 0u; i < most; i++) {
            if at >= way.to {
                break;
            }
            sum += smoke_in(way, at + 0.5 * way.step) * min(way.step, way.to - at);
            at += way.step;
        }
    }
    return vec2(layer_depth(start, along, far), sum);
}

// Where a ray has gone so deep.
struct Reach {
    far: f32,           // more than FAR if it never does
    depth: vec2<f32>,
    much: vec2<f32>,    // how much is there
}

// `worth` is how much a depth of 1 of both counts.
fn haze_far(start: vec3<f32>, along: vec3<f32>, depth: f32, worth: vec2<f32>) -> Reach {
    var sum = vec2(0.0);
    var from_here = 0.0;
    if has_smoke() && worth.y > 0.0 {
        let way = through_smoke(start, along, FAR);
        if way.to > way.from_there {
            sum.x = layer_depth(start, along, way.from_there);
            if sum.x * worth.x < depth {
                let most = most_in_smoke(smoke_pace);
                var at = way.from_there;
                for (var i = 0u; i < most; i++) {
                    if at >= way.to {
                        break;
                    }
                    let long = min(way.step, way.to - at);
                    let much = vec2(layer_depth(start + at * along, along, long) / long, smoke_in(way, at + 0.5 * way.step));
                    let rest = depth - dot(sum, worth);
                    if rest <= dot(much, worth) * long {
                        let part = rest / dot(much, worth);
                        return Reach(at + part, sum + part * much, much);
                    }
                    sum += much * long;
                    at += way.step;
                }
                from_here = way.to;
            } else {
                sum.x = 0.0;
            }
        }
    }
    let more = layer_far(start + from_here * along, along, (depth - dot(sum, worth)) / max(worth.x, 1e-20));
    let far = from_here + more;
    return Reach(far, vec2(max(depth - sum.y * worth.y, 0.0) / max(worth.x, 1e-20), sum.y), vec2(layer_at(start + far * along), 0.0));
}

fn layer_at(at: vec3<f32>) -> f32 {
    return select(0.0, exp(-max(at.y - world.haze_top, 0.0) / world.haze_fade),
        world.everywhere != 0u && at.y >= world.haze_bottom);
}

// How much there is at a place.
fn haze_at(at: vec3<f32>) -> vec2<f32> {
    var much = vec2(layer_at(at), 0.0);
    if has_smoke() {
        let place = into_smoke(at);
        if all(place >= vec3(0.0)) && all(place <= world.smoke_cells) {
            much.y = textureSampleLevel(smoke, smooth_table, place / world.smoke_cells, smoke_pace - 1.0).x;
        }
    }
    return much;
}

// The part of a ray on which there is haze: from where, and to where.
fn way_of_haze(start: vec3<f32>, along: vec3<f32>, far: f32) -> vec2<f32> {
    if world.everywhere != 0u {
        let end = start.y + far * along.y;
        let low = world.haze_bottom;
        if has_smoke() || (start.y >= low && end >= low) {
            return vec2(0.0, far);
        }
        if start.y < low && end < low {
            return vec2(0.0);
        }
        let there = clamp((low - start.y) / along.y, 0.0, far);
        return select(vec2(there, far), vec2(0.0, there), start.y >= low);
    }
    if !has_smoke() {
        return vec2(0.0);
    }
    let way = through_smoke(start, along, far);
    return vec2(way.from_there, max(way.to, way.from_there));
}

// The same for a place: whether there can be haze.
fn may_have_haze(at: vec3<f32>) -> bool {
    if world.everywhere != 0u && (has_smoke() || at.y >= world.haze_bottom) {
        return true;
    }
    let place = into_smoke(at);
    return has_smoke() && all(place >= vec3(0.0)) && all(place <= world.smoke_cells);
}

// Fog counts in two ways. FULL is what an eye sees. SOFT is for its light on other things: what large drops
// turn by a degree or two counts as if it went straight on. For smoke, `smoke_full` says that.
const FULL = 0u;
const SOFT = 1u;

// What fog or smoke does to light: the parts that it takes away on a metre, those of that which go on elsewhere, and
// how.
struct Hazy {
    out: Light,
    keeps: Light,
    lobes: vec4<f32>,
}

fn haze_as(how: u32) -> Hazy {
    if how == FULL {
        return Hazy(world.haze, world.haze_keeps, world.haze_lobes);
    }
    return Hazy(world.haze_soft, world.haze_soft_keeps, world.haze_soft_lobes);
}

fn smoke_as() -> Hazy {
    return Hazy(world.smoke_out[smoke_full], world.smoke_keeps[smoke_full], world.smoke_lobes[smoke_full]);
}

// What is left of light behind so much of both.
fn left_behind(depth: vec2<f32>, how: u32) -> Light {
    var sum = haze_as(how).out * depth.x;
    if HAS_SMOKE {
        sum += smoke_as().out * depth.y;
    }
    return exp(-sum);
}

// What is left of light after some way.
fn haze_lets(start: vec3<f32>, along: vec3<f32>, far: f32, how: u32) -> Light {
    if !has_haze() || far <= 0.0 {
        return Light(1.0);
    }
    return left_behind(haze_depth(start, along, far), how);
}

// How much light is turned on a metre where there is so much of both. From here on, haze turns light as it does there.
fn turns_at(much: vec2<f32>, how: u32) -> Light {
    let fog = haze_as(how);
    let first = much.x * fog.out * fog.keeps;
    if !HAS_SMOKE {
        return first;
    }
    let second = much.y * smoke_as().out * smoke_as().keeps;
    let all = dot(first + second, vec4(1.0));
    smoky = select(0.0, dot(second, vec4(1.0)) / all, all > 0.0);
    return first + second;
}

// How far a ray went through haze until it met something, or `most`: nothing inside of glass and water. A ray
// that meets the back of something was in it.
fn way_in_haze(spot: Spot, inside: vec2<u32>, most: f32) -> f32 {
    if !has_haze() || inside.x != NONE {
        return 0.0;
    }
    if spot.distance < 0.0 {
        return most;
    }
    return select(spot.distance, 0.0, !spot.front && has_inside(spot.thing));
}

// How much of the light goes into each direction (Draine 2003). `cosine` is between the old and the new one.
fn haze_lobe(cosine: f32, g: f32, alpha: f32) -> f32 {
    let a = max(square(1.0 - g) + 2.0 * g * (1.0 - cosine), 1e-12);
    return (1.0 - g * g) / (4.0 * PI * a * sqrt(a))
        * (1.0 + alpha * cosine * cosine) / (1.0 + alpha * (1.0 + 2.0 * g * g) / 3.0);
}

// Small balls of water: two such lobes (Jendersie and d'Eon 2023).
fn both_lobes(cosine: f32, lobes: vec4<f32>) -> f32 {
    return mix(haze_lobe(cosine, lobes.x, 0.0), haze_lobe(cosine, lobes.y, lobes.z), lobes.w);
}

// The same for what is at the last place: also the chance of `haze_turn`.
fn haze_sends(cosine: f32, how: u32) -> f32 {
    var sum = 0.0;
    if !HAS_SMOKE || smoky < 1.0 {
        sum = both_lobes(cosine, haze_as(how).lobes);
    }
    if HAS_SMOKE && smoky > 0.0 {
        sum = mix(sum, both_lobes(cosine, smoke_as().lobes), smoky);
    }
    return sum;
}

// The mean of the second polynomial of Legendre over cosine² times a lobe of Henyey and Greenstein.
fn second_of(g: f32) -> f32 {
    let g2 = g * g;
    return 2.0 / 15.0 + g2 * (11.0 / 21.0 + 12.0 / 35.0 * g2);
}

// The same for light from many directions around one, spread like the lobe of Henyey and Greenstein with the mean
// cosine `narrow`. Each order of the harmonics of the result is the product of both. For one more such lobe, that is
// one again, with both numbers multiplied. For that of Draine, this finds the one with the right first two orders.
fn haze_sends_all(cosine: f32, narrow: f32, how: u32) -> f32 {
    var sum = 0.0;
    if !HAS_SMOKE || smoky < 1.0 {
        sum = lobes_send_all(cosine, narrow, haze_as(how).lobes);
    }
    if HAS_SMOKE && smoky > 0.0 {
        sum = mix(sum, lobes_send_all(cosine, narrow, smoke_as().lobes), smoky);
    }
    return sum;
}

fn lobes_send_all(cosine: f32, narrow: f32, lobes: vec4<f32>) -> f32 {
    let whole = 1.0 + lobes.z * (1.0 + 2.0 * lobes.y * lobes.y) / 3.0;
    let first = narrow * lobes.y * (1.0 + lobes.z * (3.0 + 2.0 * lobes.y * lobes.y) / 5.0) / whole;
    let second = narrow * narrow * (lobes.y * lobes.y + lobes.z * second_of(lobes.y)) / whole;
    var g = lobes.y * narrow;
    var alpha = 0.0;
    for (var i = 0u; i < 2u; i++) {
        let g2 = g * g;
        alpha = clamp((second - g2) / max(second_of(g) - second * (1.0 + 2.0 * g2) / 3.0, 1e-4), 0.0, 1000.0);
        g = first * (1.0 + alpha * (1.0 + 2.0 * g2) / 3.0) / (1.0 + alpha * (3.0 + 2.0 * g2) / 5.0);
    }
    return mix(haze_lobe(cosine, lobes.x * narrow, 0.0), haze_lobe(cosine, g, alpha), lobes.w);
}

// The direction in which light goes on.
fn haze_turn(along: vec3<f32>, how: u32, dice: ptr<function, vec4<u32>>) -> vec3<f32> {
    let first = roll(dice);
    let lobes = select(haze_as(how).lobes, smoke_as().lobes, HAS_SMOKE && first.y < smoky);
    let second = first.x < lobes.w;
    let g = select(lobes.x, lobes.y, second);
    let alpha = select(0.0, lobes.z, second);
    var cosine = 0.0;
    var turn = 0.0;
    // The first lobe, of which the second one keeps some more often. The formula of the paper for the second
    // one isn't exact enough with 32 bits for small balls.
    for (var i = 0u; i < 40u; i++) {
        let next = roll(dice);
        turn = 2.0 * PI * next.y;
        cosine = 2.0 * next.x - 1.0;
        if abs(g) > 1e-3 {
            let t = (1.0 - g * g) / (1.0 - g + 2.0 * g * next.x);
            cosine = clamp((1.0 + g * g - t * t) / (2.0 * g), -1.0, 1.0);
        }
        if next.z * (1.0 + alpha) <= 1.0 + alpha * cosine * cosine {
            break;
        }
    }
    let out = sqrt(max(1.0 - cosine * cosine, 0.0));
    return normalize(frame(along) * vec3(out * cos(turn), out * sin(turn), cosine));
}

// Whether haze sends light elsewhere before it has gone this far: the distance, or below 0. `left` changes
// so that the mean of both ways is right for all bands.
fn meet_haze(start: vec3<f32>, along: vec3<f32>, far: f32, how: u32, left: ptr<function, Light>, dice: vec4<f32>) -> f32 {
    if far <= 0.0 {
        return -1.0;
    }
    let whole = haze_depth(start, along, far);
    let hazy = haze_as(how);
    let fog = hazy.out * hazy.keeps;
    let smoke_too = smoke_as().out * smoke_as().keeps;
    // The bands with the most light decide.
    let share = *left / max(dot(*left, Light(1.0)), 1e-30);
    let band = 3u - u32(dice.x < share.x + share.y + share.z) - u32(dice.x < share.x + share.y) - u32(dice.x < share.x);
    let worth = vec2(fog[band], smoke_too[band]);
    let depth = -log(1.0 - dice.y);
    if depth >= dot(whole, worth) {
        *left *= left_behind(whole, how) / max(dot(share, exp(-fog * whole.x - smoke_too * whole.y)), 1e-30);
        return -1.0;
    }
    let there = haze_far(start, along, depth, worth);
    let sends = turns_at(there.much, how);
    *left *= sends * left_behind(there.depth, how)
        / max(dot(share, sends * exp(-fog * there.depth.x - smoke_too * there.depth.y)), 1e-30);
    return min(there.far, far);
}
