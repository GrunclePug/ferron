// Light from clouds without shortcuts, to check the fast way: random walks between drops that scatter light exactly as
// they do in the tables, with null collisions (Woodcock and others 1965). Slow.

struct Walk {
    side: u32,
    seed: u32,
    walks: u32,
    count: u32,
}

@group(0) @binding(20) var<uniform> walk: Walk;
// For each direction: light for each lux of the Sun, the part of walks that end in the sky, those that meet nothing, and
// the squares of the first.
@group(0) @binding(21) var<storage, read_write> sums: array<vec4<f32>>;
// The angles at which equal parts of the light go on.
@group(0) @binding(22) var<storage, read> angles: array<f32>;

const EVEN = 4096.0;

// Goes to the next drop. Its height is outside of the layer if there is none.
fn next_drop(from_here: vec3<f32>, along: vec3<f32>, most: f32, dice: ptr<function, vec4<u32>>) -> vec3<f32> {
    var at = from_here;
    for (var i = 0u; i < 20000u; i++) {
        let rolled = roll(dice);
        at += along * (-log(1.0 - rolled.x) / most);
        if at.y <= 0.0 || at.y >= cloud.top {
            return at;
        }
        if rolled.y * most < thickness_at(at.xz, at.y, 0.0) {
            return at;
        }
    }
    return vec3(0.0, -1.0, 0.0);
}

// Light that gets from the Sun to a place without meeting a drop, by weights at random steps (Novák and others 2014).
fn sunlight(from_here: vec3<f32>, most: f32, dice: ptr<function, vec4<u32>>) -> f32 {
    var at = from_here;
    var left = 1.0;
    for (var i = 0u; i < 20000u; i++) {
        let rolled = roll(dice);
        at += cloud.sun * (-log(1.0 - rolled.x) / most);
        if at.y <= 0.0 || at.y >= cloud.top {
            return left;
        }
        left *= 1.0 - thickness_at(at.xz, at.y, 0.0) / most;
        if left < 0.02 {
            if rolled.z >= 0.2 {
                return 0.0;
            }
            left *= 5.0;
        }
    }
    return 0.0;
}

@compute @workgroup_size(4, 4)
fn walks(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= vec2(walk.side)) {
        return;
    }
    let place = id.y * walk.side + id.x;
    let towards = dome_direction((vec2<f32>(id.xy) + 0.5) / f32(walk.side));
    if towards.y < 0.05 {
        return;
    }
    let start = towards * reaches(towards.y, 0.0);
    let most = cloud.thick * pow(cloud.top, 2.0 / 3.0);
    var dice = vec4(id.xy, walk.seed, 0u);
    var sum = vec4(0.0);
    for (var i = 0u; i < walk.walks; i++) {
        var at = vec3(start.x, 1e-3, start.z);
        var along = towards;
        var lit = 0.0;
        for (var steps = 0u; steps < walk.count; steps++) {
            at = next_drop(at, along, most, &dice);
            if at.y >= cloud.top {
                sum.y += 1.0;
            }
            if at.y >= cloud.top || at.y <= 0.0 {
                sum.z += select(0.0, 1.0, steps == 0u);
                break;
            }
            lit += glow_of(angle_from(along, cloud.sun)) * sunlight(at, most, &dice);
            let rolled = roll(&dice);
            let which = rolled.x * (EVEN - 1.0);
            let angle = mix(angles[u32(which)], angles[u32(which) + 1u], fract(which));
            let turn = 2.0 * PI * rolled.y;
            along = normalize(frame(along) * vec3(sin(angle) * cos(turn), sin(angle) * sin(turn), cos(angle)));
        }
        sum += vec4(lit, 0.0, 0.0, lit * lit);
    }
    sums[place] += sum;
}
