// One number for each cell of the grid, to draw it: see `Quantity`.


@group(0) @binding(14) var<uniform> look: vec4u;
@group(0) @binding(15) var<storage, read_write> picture: array<f32>;

/// One part of the curl of the field or the speed, in flat space.
fn curl(at: vec3i, first: u32, k: u32) -> f32 {
    let a = (k + 1u) % 3u;
    let b = (k + 2u) % 3u;
    var sum = 0.0;
    if CELLS[a] > 1 {
        sum += (part(at + unit(a), first, b) - part(at - unit(a), first, b)) / SPACING[a];
    }
    if CELLS[b] > 1 {
        sum -= (part(at + unit(b), first, a) - part(at - unit(b), first, a)) / SPACING[b];
    }
    return 0.5 * sum;
}

fn part(at: vec3i, first: u32, k: u32) -> f32 {
    let q = gas_in(index_of(at));
    return select(q.speed[k], q.field[k], first == 1u);
}

/// The strongest part for one that points out of a plane, or its length.
fn whole_curl(at: vec3i, first: u32) -> f32 {
    if CELLS.z == 1 {
        return curl(at, first, 2u);
    }
    return length(vec3f(curl(at, first, 0u), curl(at, first, 1u), curl(at, first, 2u)));
}

fn number_of(at: vec3i, q: State) -> f32 {
    let space = space_in(at);
    let u = local(space, 0u, q.speed);
    let b = local(space, 0u, q.field);
    var square = dot(b, b);
    var speed = length(u);
    if FAST {
        let time = dot(u, b);
        let gamma2 = 1.0 + dot(u, u);
        square = (square + time * time) / gamma2;
    }
    switch look.x {
        case 0u: {
            return q.density;
        }
        case 1u: {
            return q.pressure;
        }
        case 2u: {
            return q.pressure / q.density;
        }
        case 3u: {
            return speed;
        }
        case 4u: {
            return sqrt(square);
        }
        case 5u: {
            // Gas pressure by that of the field.
            return q.pressure / max(0.5 * square, 1e-30);
        }
        case 6u: {
            return square / q.density;
        }
        case 7u: {
            return whole_curl(at, 1u);
        }
        case 8u: {
            return whole_curl(at, 0u);
        }
        default: {
            return b.z;
        }
    }
}

@compute @workgroup_size(64)
fn draw(@builtin(global_invocation_id) id: vec3u) {
    let at = vec3i(id);
    if !is_inside(at) {
        return;
    }
    let q = gas_in(index_of(at));
    let to = STRIDE * u32((at.z * CELLS.y + at.y) * CELLS.x + at.x);
    picture[to] = number_of(at, q);
    if STRIDE == 4u {
        let arrow = select(q.field, q.speed, look.y == 1u);
        for (var k = 0u; k < 3u; k += 1u) {
            picture[to + 1u + k] = arrow[k];
        }
    }
}
