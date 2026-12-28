// Slices and volumes from X-ray pictures around a thing: Feldkamp, Davis and Kress (1984).

struct Settings {
    cells: vec3<u32>,
    views: u32,         // in this step
    corner: vec3<f32>,  // the middle of the first cell [m]
    cell: f32,          // how wide a cell is [m]
    pixels: vec2<u32>,
    // How wide a pixel is where the axis is [m].
    pixel: vec2<f32>,
    source: f32,        // from the source to the axis [m]
    share: f32,         // of a full turn for each view [rad]
    channels: u32,
    channel: u32,
    curve: f32,         // steps of the water curve for each unit, or 0 for none
    _pad: vec3<u32>,
}

@group(0) @binding(0) var<uniform> settings: Settings;
// The share of the open beam that arrives: view, channel, row, column.
@group(0) @binding(1) var<storage, read> picture: array<f32>;
// The filter by distance in pixels, and then the water curve.
@group(0) @binding(2) var<storage, read> tables: array<f32>;
// View, row, column.
@group(0) @binding(3) var<storage, read_write> filtered: array<f32>;
// Cosine and sine of the angle of each view.
@group(0) @binding(4) var<storage, read> angles: array<vec4<f32>>;
// What a metre stops.
@group(0) @binding(5) var<storage, read_write> volume: array<f32>;

const CURVE = 256u;

// How much is in the way of a pixel, weighted by how slanted its ray is.
fn line_at(view: u32, row: u32, column: u32) -> f32 {
    let begin = ((view * settings.channels + settings.channel) * settings.pixels.y + row) * settings.pixels.x;
    // With noise nothing at all can arrive.
    var line = -log(max(picture[begin + column], 1e-6));
    if settings.curve > 0.0 {
        let at = clamp(line * settings.curve, 0.0, f32(CURVE - 1u) - 1e-3);
        let low = settings.pixels.x + u32(at);
        let thick = mix(tables[low], tables[low + 1u], fract(at));
        line = select(thick, line * tables[settings.pixels.x + 1u] * settings.curve, line < 0.0);
    }
    let place = (vec2(f32(column), f32(row)) + 0.5 - 0.5 * vec2<f32>(settings.pixels)) * settings.pixel;
    return line * settings.source / sqrt(settings.source * settings.source + dot(place, place));
}

var<workgroup> lines: array<f32, 2048>;

// One group for each row of each view.
@compute @workgroup_size(256)
fn filter_rows(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) id: vec3<u32>) {
    let row = group.x;
    let view = group.y;
    let width = settings.pixels.x;
    for (var i = id.x; i < min(width, 2048u); i += 256u) {
        lines[i] = line_at(view, row, i);
    }
    workgroupBarrier();
    for (var i = id.x; i < min(width, 2048u); i += 256u) {
        var sum = 0.0;
        for (var j = 0u; j < width; j++) {
            sum += lines[j] * tables[max(i, j) - min(i, j)];
        }
        filtered[(view * settings.pixels.y + row) * width + i] = sum;
    }
}

fn filtered_at(view: u32, place: vec2<f32>) -> f32 {
    let size = settings.pixels;
    let at = place / settings.pixel + 0.5 * vec2<f32>(size) - 0.5;
    if at.x < 0.0 || at.x > f32(size.x - 1u) || at.y < -0.5 || at.y > f32(size.y) - 0.5 {
        return 0.0;
    }
    let low = vec2<u32>(clamp(floor(at), vec2(0.0), vec2<f32>(size - 1u)));
    let high = min(low + 1u, size - 1u);
    let t = clamp(at - vec2<f32>(low), vec2(0.0), vec2(1.0));
    let begin = view * size.y * size.x;
    let above = mix(filtered[begin + low.y * size.x + low.x], filtered[begin + low.y * size.x + high.x], t.x);
    if low.y == high.y {
        return above;
    }
    let below = mix(filtered[begin + high.y * size.x + low.x], filtered[begin + high.y * size.x + high.x], t.x);
    return mix(above, below, t.y);
}

@compute @workgroup_size(4, 4, 4)
fn spread_back(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= settings.cells) {
        return;
    }
    let at = settings.corner + vec3<f32>(id) * settings.cell;
    var sum = 0.0;
    for (var view = 0u; view < settings.views; view++) {
        let turn = angles[view].xy;
        // How far towards the source, and how far to the side.
        let near = dot(at.xy, turn);
        let side = dot(at.xy, vec2(-turn.y, turn.x));
        let closer = settings.source / (settings.source - near);
        // Rows count from the top.
        sum += closer * closer * filtered_at(view, vec2(side, -at.z) * closer);
    }
    volume[(id.z * settings.cells.y + id.y) * settings.cells.x + id.x] += sum * settings.share;
}
