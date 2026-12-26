// What goes through the lower faces across one axis, from the gas in three cells to each side.

@group(0) @binding(3) var<storage, read> faces: array<i32>;
@group(0) @binding(4) var<storage, read_write> flows: array<vec4f>;
@group(0) @binding(8) var<storage, read> fall: array<f32>;

/// The value at the upper face of the third of five cells.
fn at_face(slopes: u32, a: vec4f, b: vec4f, c: vec4f, d: vec4f, e: vec4f) -> vec4f {
    if slopes == 0u {
        return c;
    }
    if slopes == 1u {
        let low = c - b;
        let high = d - c;
        let both = low * high;
        let ok = both > vec4f(0.0);
        return c + select(vec4f(0.0), both / select(vec4f(1.0), low + high, ok), ok);
    }
    // Borges et al. (2008).
    let bend = 13.0 / 12.0;
    let r0 = a - 2.0 * b + c;
    let r1 = b - 2.0 * c + d;
    let r2 = c - 2.0 * d + e;
    let s0 = a - 4.0 * b + 3.0 * c;
    let s1 = b - d;
    let s2 = 3.0 * c - 4.0 * d + e;
    let rough0 = bend * r0 * r0 + 0.25 * s0 * s0;
    let rough1 = bend * r1 * r1 + 0.25 * s1 * s1;
    let rough2 = bend * r2 * r2 + 0.25 * s2 * s2;
    let whole = abs(rough0 - rough2);
    let tiny = 1e-6 * (b * b + c * c + d * d) + 1e-30;
    // More than enough, and its square is still a number.
    let most = vec4f(1e6);
    let w0 = min(whole / (rough0 + tiny), most);
    let w1 = min(whole / (rough1 + tiny), most);
    let w2 = min(whole / (rough2 + tiny), most);
    let v0 = 0.1 * (1.0 + w0 * w0);
    let v1 = 0.6 * (1.0 + w1 * w1);
    let v2 = 0.3 * (1.0 + w2 * w2);
    let p0 = 2.0 * a - 7.0 * b + 11.0 * c;
    let p1 = 5.0 * c - b + 2.0 * d;
    let p2 = 2.0 * c + 5.0 * d - e;
    return (v0 * p0 + v1 * p1 + v2 * p2) / (6.0 * (v0 + v1 + v2));
}

/// Where the pressure grows by this factor within two cells, there may be a strong shock.
const SHOCK = 6.0;

/// If there is one between gas with this density, pressure and speed (along the axis).
fn shocked(a: vec3f, b: vec3f) -> bool {
    let clash = a.z - b.z;
    let ahead = select(b, a, a.y < b.y);
    let heavy = ahead.x + select(0.0, 4.0, FAST) * ahead.y;
    return max(a.y, b.y) > SHOCK * ahead.y && clash > 0.0 && clash * clash * heavy > ahead.y;
}

/// Gas at a face, seen from the third of five cells, which go along the axis or (-1) against it.
fn side(cells: array<u32, 5>, along: f32) -> State {
    var a: array<vec4f, 5>;
    var b: array<vec4f, 5>;
    for (var n = 0; n < 5; n += 1) {
        a[n] = prims[2u * cells[n]];
        b[n] = prims[2u * cells[n] + 1u];
    }
    let own = a[2];
    // Flat inside a strong shock, where slopes make gas that can't be.
    let lower = vec3f(a[1].zw, b[1].x);
    let upper = vec3f(a[3].zw, b[3].x);
    let shock = shocked(
        vec3f(a[1].xy, along * lower[AXIS]),
        vec3f(a[3].xy, along * upper[AXIS]),
    );
    let slopes = select(SLOPES, 0u, shock);
    var lifted = 0.0;
    if FALLS {
        // Pressure without what holds the gas up.
        var push: array<f32, 4>;
        for (var n = 0; n < 4; n += 1) {
            push[n] = 0.5 * (a[n].x + a[n + 1].x) * (fall[cells[n + 1]] - fall[cells[n]]);
        }
        a[3].y += push[2];
        a[4].y += push[2] + push[3];
        a[1].y -= push[1];
        a[0].y -= push[1] + push[0];
        lifted = 0.5 * own.x * (fall[cells[3]] - fall[cells[2]]);
    }
    let last = at_face(slopes, b[0], b[1], b[2], b[3], b[4]);
    var first = at_face(slopes, a[0], a[1], a[2], a[3], a[4]);
    first.y -= lifted;
    var rest = last;
    if slopes == 2u && !(first.x > 0.0 && first.y > 0.0) {
        first = at_face(1u, a[0], a[1], a[2], a[3], a[4]);
        first.y -= lifted;
        rest = at_face(1u, b[0], b[1], b[2], b[3], b[4]);
    }
    if !(first.x > 0.0 && first.y > 0.0) {
        first = own;
        rest = b[2];
        first.y -= lifted;
        if !(first.y > 0.0) {
            first.y = own.y;
        }
    }
    return State(first.x, first.y, vec3f(first.zw, rest.x), rest.yzw);
}

fn far(at: vec3i, steps: i32, stride: i32) -> u32 {
    var origin = at;
    if stride > 1 {
        origin.z += steps * stride + select(0, stride - 1, steps < 0);
        origin.z = (origin.z + 2 * CELLS.z) % CELLS.z;
    } else {
        origin[AXIS] += steps;
    }
    return index_of(origin);
}

fn field_of(at: vec3i, k: u32) -> f32 {
    return prims[2u * index_of(at) + 1u][1u + k];
}

/// How a part of the field grows along an axis, next to a face.
fn along(at: vec3i, down: vec3i, way: u32) -> f32 {
    if CELLS[way] == 1 {
        return 0.0;
    }
    let step = unit(way);
    return 0.25 * (field_of(at + step, AXIS) - field_of(at - step, AXIS)
        + field_of(down + step, AXIS) - field_of(down - step, AXIS)) / SPACING[way];
}

/// The energy that a field carries where it slips through the gas.
fn rub(at: vec3i, left: vec3f, right: vec3f) -> f32 {
    let a = (AXIS + 1u) % 3u;
    let b = (AXIS + 2u) % 3u;
    let down = at - unit(AXIS);
    let over = vec2f(
        field_of(at, a) - field_of(down, a),
        field_of(at, b) - field_of(down, b),
    ) / SPACING[AXIS];
    let current = vec2f(along(at, down, b) - over.y, over.x - along(at, down, a));
    let mean = 0.5 * vec2f(left[a] + right[a], left[b] + right[b]);
    return rules.resistance * (current.x * mean.y - current.y * mean.x);
}

@compute @workgroup_size(64)
fn flow(@builtin(global_invocation_id) id: vec3u) {
    // The faces that touch the grid, and one more to each side of them.
    let out = min(PADS, vec3i(1));
    var at = vec3i(id) - out;
    at[AXIS] = i32(id[AXIS]);
    if any(at >= CELLS + out) {
        return;
    }
    let stride = select(1, merged_in(at.y), AXIS == 2u);
    let near = array<u32, 6>(
        far(at, -3, stride),
        far(at, -2, stride),
        far(at, -1, stride),
        far(at, 0, stride),
        far(at, 1, stride),
        far(at, 2, stride),
    );
    var left = side(array<u32, 5>(near[0], near[1], near[2], near[3], near[4]), 1.0);
    var right = side(array<u32, 5>(near[5], near[4], near[3], near[2], near[1]), -1.0);
    // Both sides of a wall are the same, whatever holds the gas up.
    if at[AXIS] == 0 && border_of(AXIS, 0u) == EDGE_WALL {
        left = right;
        left.speed[AXIS] = -right.speed[AXIS];
    } else if at[AXIS] == CELLS[AXIS] && border_of(AXIS, 1u) == EDGE_WALL {
        right = left;
        right.speed[AXIS] = -left.speed[AXIS];
    }
    let space = space_on(at, AXIS);
    // The field across the face is the same to both sides.
    var field = 0.0;
    if CURVED && AXIS == 1u {
        field = south_face(SLOT, at);
    } else {
        field = through(SLOT, at, AXIS) / face_area(AXIS);
        if CURVED {
            field /= space.volume * space.grow * select(space.sin, 1.0, AXIS == 2u);
        }
    }
    left.field[AXIS] = field;
    right.field[AXIS] = field;
    var normal = space.normal;
    if AXIS == 1u {
        normal = space.south;
    } else if AXIS == 2u {
        normal = space.normal2;
    }
    let way = select(0.0, space.shift * normal / space.lapse, AXIS == 0u);
    var l = State(
        left.density,
        left.pressure,
        local(space, AXIS, left.speed),
        local(space, AXIS, left.field),
    );
    var r = State(
        right.density,
        right.pressure,
        local(space, AXIS, right.speed),
        local(space, AXIS, right.field),
    );
    // The same to the last digit on both sides.
    r.field.x = l.field.x;
    let f = exchange(l, r, way);
    var energy = f.b.x;
    if RESISTS {
        energy += rub(at, left.field, right.field);
    }
    let m = lower(space, AXIS, f.a.yzw);
    energy = space.lapse * energy + space.lag * f.a.x - space.shift * m.x;
    let to = 6u * index_of(at) + 2u * AXIS;
    if !CURVED {
        flows[to] = vec4f(f.a.x, m);
        flows[to + 1u] = vec4f(energy, f.b.y, -f.b.z, f.b.w);
        return;
    }
    let s = space.sin;
    let radius = space.radius;
    let a = space.lapse;
    var area = space.spacetime / normal;
    var electric = vec2f(0.0);
    let by = space.volume / radius;
    if AXIS == 0u {
        area *= s * space.grow;
        electric = by * vec2f(
            -s * a / (space.normal * space.south) * f.b.z,
            space.grow * (a / (space.normal * space.around) * f.b.w
                + space.shift * space.lean / space.around * field),
        );
    } else if AXIS == 1u {
        area *= s;
        electric = by * vec2f(
            -a / (space.south * space.around) * (f.b.z - space.lean / space.normal * f.b.w),
            s * (a / (space.south * space.normal) * f.b.w + space.shift * field),
        );
    } else {
        area *= space.grow;
        electric = by * vec2f(
            -space.grow * (a / (space.normal2 * space.outward) * f.b.z + space.shift * field),
            a / (space.normal2 * space.south) * f.b.w,
        );
    }
    flows[to] = area * vec4f(f.a.x, m.x, radius * m.y, radius * s * m.z);
    flows[to + 1u] = vec4f(area * energy, area * f.b.y, electric);
}
