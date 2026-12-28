// Plastic and glass under stress. The same as in `volume/optics/stress.rs`, for four wavelengths at once.

const STRESSED: u32 = 5u;

// Most pieces that a way through a plate is cut into.
const MOST_STRAIN_STEPS: f32 = 32.0;

// Stress along `x`, along `y` and between them.
//
//     0: kind, which load, whether `y` of the thing is across the plate, size over which the stress changes
//     1: delay in radians for each metre and pascal
//     2: numbers of the load
//     3: first row, columns and rows of the map
fn stress_at(row: u32, place: vec2<f32>) -> vec3<f32> {
    let load = tables[row + 2u];
    let which = u32(tables[row].y);
    if which == 0u {
        let radius = load.x;
        let over = radius - place.y;
        let under = radius + place.y;
        let square = place.x * place.x;
        let least = 1e-4 * radius * radius;
        var a = 1.0 / max(square + over * over, least);
        var b = 1.0 / max(square + under * under, least);
        a *= a;
        b *= b;
        let even = 0.5 / radius;
        return load.y * vec3(
            even - square * (over * a + under * b),
            even - over * over * over * a - under * under * under * b,
            place.x * (over * over * a - under * under * b),
        );
    }
    if which == 1u {
        // Half the height, stress, inner and outer end.
        let away = abs(place.x);
        if away >= load.w {
            return vec3(0.0);
        }
        let part = min((load.w - away) / (load.w - load.z), 1.0);
        let change = select(0.0, -sign(place.x) * load.y / (load.w - load.z), away > load.z);
        return vec3(
            load.y * part * place.y / load.x,
            0.0,
            change * (load.x * load.x - place.y * place.y) / (2.0 * load.x),
        );
    }
    // Between the middles of four cells of the map.
    let map = tables[row + 3u];
    let size = vec2<i32>(map.yz);
    let cell = clamp(place / load.xy * 0.5 + 0.5, vec2(0.0), vec2(1.0)) * map.yz - 0.5;
    let low = vec2<i32>(floor(cell));
    let part = cell - floor(cell);
    var sum = vec3(0.0);
    for (var i = 0; i < 4; i++) {
        let corner = vec2(i & 1, i >> 1u);
        let node = clamp(low + corner, vec2(0), size - 1);
        let share = select(1.0 - part, part, corner == vec2(1));
        sum += share.x * share.y * tables[u32(map.x) + u32(node.y * size.x + node.x)].xyz;
    }
    return load.z * sum;
}

// Change `polar` on a way through a plate. Everything is in the frame of the plate, whose `z` is across.
fn strain(row: u32, start: vec3<f32>, along: vec3<f32>, side: vec3<f32>, distance: f32) {
    let other = cross(along, side);
    // A ray straight through meets the same stress all the way. Others need more pieces the further they
    // get to the side, and the more turns the state makes meanwhile.
    let wide = distance * length(along.xy) / tables[row].w;
    let middle = stress_at(row, start.xy + 0.5 * distance * along.xy);
    let turns = distance * abs(tables[row + 1u].x) * length(vec2(middle.x - middle.y, 2.0 * middle.z));
    let steps = clamp(ceil(wide * max(0.5 * turns, 1.0)), 1.0, MOST_STRAIN_STEPS);
    let long = distance / steps;
    for (var i = 0u; i < u32(steps); i++) {
        let stress = stress_at(row, start.xy + (f32(i) + 0.5) * long * along.xy);
        let ss = dot(vec3(side.xy * side.xy, 2.0 * side.x * side.y), stress);
        let tt = dot(vec3(other.xy * other.xy, 2.0 * other.x * other.y), stress);
        let st = dot(vec3(side.xy * other.xy, side.x * other.y + side.y * other.x), stress);
        let both = vec2(tt - ss, -2.0 * st);
        let strong = length(both);
        if strong == 0.0 {
            continue;
        }
        // The state turns around this axis.
        let axis = both / strong;
        let angle = strong * long * tables[row + 1u];
        let sine = sin(angle);
        let cosine = cos(angle);
        let along_axis = axis.x * polar.q + axis.y * polar.u;
        let beside = axis.x * polar.u - axis.y * polar.q;
        let turned_beside = beside * cosine - polar.v * sine;
        polar.v = polar.v * cosine + beside * sine;
        polar.q = axis.x * along_axis - axis.y * turned_beside;
        polar.u = axis.y * along_axis + axis.x * turned_beside;
    }
}

// The same for a way through the solids that these bits name.
fn strain_way(solids: u32, start: vec3<f32>, along: vec3<f32>, distance: f32) {
    var left = solids;
    for (var i = 0u; i < 32u && left != 0u; i++) {
        let thing = firstTrailingBit(left);
        left &= left - 1u;
        let row = optic_of(thing);
        if scene.things[thing].matter != GLASS || row == 0u || u32(tables[row].x) != STRESSED {
            continue;
        }
        let turn = scene.things[thing].turn;
        var place = turned_back(turn, start - scene.things[thing].place);
        var way = turned_back(turn, along);
        var side = turned_back(turn, polar.side);
        if tables[row].z == 1.0 {
            place = vec3(place.x, -place.z, place.y);
            way = vec3(way.x, -way.z, way.y);
            side = vec3(side.x, -side.z, side.y);
        }
        strain(row, place, way, side, distance);
    }
}
