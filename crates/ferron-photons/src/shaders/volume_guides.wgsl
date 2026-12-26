// What a denoiser wants to know about each pixel: the first surface that isn't smooth, and where
// it was on the picture before.

struct GuideThing {
    // From the thing to the world, at the time of the picture before.
    turn: vec4<f32>,
    place: vec3<f32>,
    pad_a: u32,
    // Linear Rec. 709: the reflected part, or for metal the part it reflects straight back.
    colour: vec3<f32>,
    pad_b: u32,
    // Colour of every other square.
    other: vec3<f32>,
    pad_c: u32,
    // Part absorbed for each metre inside.
    absorb: vec3<f32>,
    pad_d: u32,
}

struct Guide {
    // The camera at the time of the picture before.
    eye: vec3<f32>,
    pad_a: u32,
    ahead: vec3<f32>,
    pad_b: u32,
    // To the right and to the upper edge of the picture, one unit ahead, over their squares.
    right: vec3<f32>,
    pad_c: u32,
    up: vec3<f32>,
    pad_d: u32,
    things: array<GuideThing, 48>,
}

@group(0) @binding(3) var<uniform> guide: Guide;
@group(0) @binding(8) var diffuse_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var specular_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var normal_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(11) var motion_out: texture_storage_2d<rgba32float, write>;

// Mirrors and surfaces of glass that a ray follows.
const MOST_SMOOTH: u32 = 16u;
// Motion of what was behind the camera.
const UNSEEN: f32 = 1e6;

struct Found {
    diffuse: vec3<f32>,
    specular: vec3<f32>,
    normal: vec3<f32>,
    roughness: f32,
    // Way of the light up to there, or FAR.
    way: f32,
    // How the place moved since the picture before, as one sees it from the camera.
    moved: vec3<f32>,
}

// By how much what is at a place moved within its thing, for one whose numbers are on a grid.
fn flowed(thing: u32, place: vec3<f32>) -> vec3<f32> {
    let first = scene.things[thing].cells_z;
    if !LEVELS || scene.things[thing].shape != LEVEL || first == 0u {
        return vec3(0.0);
    }
    let grid = grid_of(thing);
    let at = node_at(grid, thing, place);
    let cell = min(vec3<u32>(at), grid.nodes - 2u);
    let part = at - vec3<f32>(cell);
    var velocity = vec3(0.0);
    for (var i = 0u; i < 8u; i++) {
        let corner = vec3(i, i >> 1u, i >> 2u) & vec3(1u);
        let share = select(1.0 - part, part, corner == vec3(1u));
        let node = cell + corner;
        let word = first + 2u * (node.x + grid.nodes.x * (node.y + grid.nodes.y * node.z));
        let there = vec3(unpack2x16float(levels[word]), unpack2x16float(levels[word + 1u]).x);
        velocity += share.x * share.y * share.z * there;
    }
    return velocity * scene.things[thing].size.w;
}

// By how much a place on a thing moved.
fn motion_of(thing: u32, place: vec3<f32>) -> vec3<f32> {
    let now = scene.things[thing];
    let inward = turned_back(now.turn, place - now.place);
    let flowed = flowed(thing, inward);
    let before = guide.things[thing].place + turned(guide.things[thing].turn, inward - flowed);
    // Without rounding for things at rest.
    let still = all(now.turn == guide.things[thing].turn) && all(now.place == guide.things[thing].place)
        && all(flowed == vec3(0.0));
    return select(place - before, vec3(0.0), still);
}

// Schlick's approximation.
fn at_angle(straight: vec3<f32>, cosine: f32) -> vec3<f32> {
    let rest = 1.0 - clamp(cosine, 0.0, 1.0);
    return straight + (1.0 - straight) * rest * rest * rest * rest * rest;
}

fn surface(hit: Hit, place: vec3<f32>, along: vec3<f32>, way: f32) -> Found {
    let thing = hit.thing;
    let cosine = abs(dot(hit.normal, along));
    var found = Found(
        vec3(0.0), vec3(0.0), select(hit.normal, -hit.normal, dot(hit.normal, along) > 0.0),
        scene.things[thing].roughness, way, motion_of(thing, place),
    );
    switch scene.things[thing].matter {
        case MATTE: {
            found.roughness = 1.0;
            found.diffuse = guide.things[thing].colour;
            let size = scene.things[thing].squares;
            if size > 0.0 && in_other_square(thing, place) {
                found.diffuse = guide.things[thing].other;
            } else if LEVELS && size < 0.0 {
                found.diffuse = paint_at(thing, place);
            }
        }
        case METAL: {
            found.specular = at_angle(guide.things[thing].colour, cosine);
        }
        case MIRROR: {
            found.specular = guide.things[thing].colour;
        }
        case GLASS: {
            let ratio = 1.0 / scene.things[thing].index;
            found.specular = vec3(fresnel(cosine, ratio).x);
        }
        // A lamp.
        default: {
            found.roughness = 1.0;
        }
    }
    return dressed(found, thing, place, cosine);
}

// Depth of what a clear thing absorbs over a way.
fn taken(thing: u32, place: vec3<f32>, along: vec3<f32>, length: f32) -> vec3<f32> {
    let deep = -scene.things[thing].squares;
    if !STAINED || deep <= 0.0 {
        return length * guide.things[thing].absorb;
    }
    // As in `stain`, but at places that stay.
    let step = length / f32(STAINS);
    var depth = vec3(0.0);
    for (var i = 0u; i < STAINS; i++) {
        depth -= log(max(paint_at(thing, place + (f32(i) + 0.5) * step * along), vec3(DARKEST)));
    }
    return depth * step / deep;
}

// Smoke in front of what is found.
struct Veil {
    // Part of the light from behind that comes through.
    clear: f32,
    // Colour of the smoke, times how much it covers.
    colour: vec3<f32>,
    // Way to where half of the light is stopped, or FAR.
    way: f32,
}

// Depth of smoke at which half of the light is stopped.
const HALF: f32 = 0.6931472;

// Go on through a medium for a way. Only gas in cells counts. As haze and clouds of drops have no
// shape that moves, a denoiser does better without them: the bands of a rainbow stay sharper.
fn veiled(veil: Veil, medium: Medium, place: vec3<f32>, along: vec3<f32>, way: f32, reach: f32, left: vec3<f32>) -> Veil {
    let stops = medium.scatter + medium.absorb.x;
    // Near a mass, only the last part of the way is known here.
    if medium.gas == NOTHING || medium.scatter <= 0.0 || settings.mass.w > 0.0 {
        return veil;
    }
    let depth = stops * march(medium, place, along, reach, FAR).amount;
    let clear = veil.clear * exp(-depth);
    var half_way = veil.way;
    if half_way == FAR && clear < 0.5 {
        let wanted = (HALF + log(veil.clear)) / stops;
        half_way = way + march(medium, place, along, reach, wanted).at;
    }
    let colour = veil.colour + left * (veil.clear - clear) * medium.scatter / stops;
    return Veil(clear, colour, half_way);
}

// What a denoiser should know about something behind smoke.
fn behind(veil: Veil, seen: Found, along: vec3<f32>) -> Found {
    if veil.clear == 1.0 {
        return seen;
    }
    var found = seen;
    found.diffuse = found.diffuse * veil.clear + veil.colour;
    found.specular *= veil.clear;
    // Smoke scatters to all sides, as if it were a matte surface across the ray.
    // Filters expect a length of 1. Only in mirrors can the two be opposites.
    let normal = mix(-along, found.normal, veil.clear);
    found.normal = normal / max(length(normal), 1e-6);
    found.roughness = mix(1.0, found.roughness, veil.clear);
    if veil.way < FAR {
        // How fast the smoke moves isn't known here. In our tests it made neither the error nor the
        // flicker of moving smoke smaller.
        found.way = veil.way;
        found.moved = vec3(0.0);
    }
    return found;
}

fn find(start: vec3<f32>, direction: vec3<f32>) -> Found {
    var place = start;
    var along = direction;
    var solids = solids_at(start, settings.solids);
    var last = NOTHING;
    var way = 0.0;
    // What the smooth surfaces on the way leave of the light.
    var left = vec3(1.0);
    // From directions there to directions in the picture that one sees in the mirrors.
    var image = mat3x3(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), vec3(0.0, 0.0, 1.0));
    var veil = Veil(1.0, vec3(0.0), FAR);
    var crossed = 0u;
    start_sheen();
    // If nothing else is found, the first surface has to do.
    var first = Found(vec3(0.0), vec3(0.0), vec3(0.0), 0.0, FAR, vec3(0.0));
    for (var step = 0u; step < 4u * MOST_SMOOTH && work_left > 0; step++) {
        var hit: Hit;
        if settings.mass.w > 0.0 {
            let bent = nearest_bent(place, along, solids, last);
            hit = bent.hit;
            place = bent.place;
            along = bent.along;
            way += bent.travelled;
        } else {
            hit = nearest(place, along, FAR, solids, last);
        }
        veil = veiled(veil, medium_in(solids), place, along, way, hit.at, left);
        if hit.thing == NOTHING {
            let nothing = Found(vec3(0.0), vec3(0.0), vec3(0.0), 0.0, FAR, vec3(0.0));
            return behind(veil, with_sheen(nothing), direction);
        }
        if solids != 0u {
            left *= exp(-taken(countTrailingZeros(solids), place, along, hit.at));
        }
        place += hit.at * along;
        way += hit.at;
        last = hit.thing;
        let matter = scene.things[hit.thing].matter;
        if matter == CLOUD {
            solids ^= 1u << hit.thing;
            continue;
        }
        if goes_through(hit, place, along, way, &solids, &left) {
            continue;
        }
        if !is_smooth(hit.thing) || matter == LAMP || ends_ray(hit.thing) {
            var found = surface(hit, place, along, way);
            found.diffuse *= left;
            found.specular *= left;
            found.moved = image * found.moved;
            return behind(veil, with_sheen(found), direction);
        }
        if crossed == 0u {
            first = surface(hit, place, along, way);
        }
        crossed += 1u;
        if crossed > MOST_SMOOTH {
            break;
        }
        let after = solids ^ select(0u, 1u << hit.thing, matter == GLASS);
        let ratio = medium_in(solids).index / medium_in(after).index;
        let normal = turning_normal(hit, place, along, ratio.x);
        let cosine = clamp(-dot(normal, along), 0.0, 1.0);
        if matter == GLASS {
            var reflected = fresnel(cosine, ratio).x;
            var lost = vec3(reflected);
            let coat = coat_colour(hit, place, along, way, solids, left);
            if coat.x >= 0.0 {
                lost = coat;
                reflected = coat.y;
            }
            // Follow the stronger part.
            if reflected <= 0.5 {
                left *= 1.0 - lost;
                let bend = ratio.x;
                let deeper = sqrt(max(1.0 - bend * bend * (1.0 - cosine * cosine), 0.0));
                along = normalize(bend * along + (bend * cosine - deeper) * normal);
                solids = after;
                continue;
            }
            left *= lost;
        } else {
            left *= surface(hit, place, along, way).specular;
        }
        along = reflect(along, normal);
        image = image * mat3x3(
            vec3(1.0, 0.0, 0.0) - 2.0 * normal.x * normal,
            vec3(0.0, 1.0, 0.0) - 2.0 * normal.y * normal,
            vec3(0.0, 0.0, 1.0) - 2.0 * normal.z * normal,
        );
    }
    return behind(veil, with_sheen(first), direction);
}

// Where a direction from the camera before was on its picture, in pixels from the upper left.
fn before(direction: vec3<f32>, size: vec2<f32>) -> vec3<f32> {
    let depth = dot(direction, guide.ahead);
    let at = vec2(dot(direction, guide.right), -dot(direction, guide.up)) / depth;
    return vec3((at + 1.0) * 0.5 * size, depth);
}

@compute @workgroup_size(8, 8)
fn guides(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = id.xy;
    if pixel.x >= settings.width || pixel.y >= settings.height {
        return;
    }
    let size = vec2(f32(settings.width), f32(settings.height));
    let here = vec2<f32>(pixel) + select(vec2(0.5), settings.jitter, settings.jittered != 0u);
    let at = here / size * 2.0 - 1.0;
    let along = normalize(settings.ahead + at.x * settings.right - at.y * settings.up);
    let found = find(settings.eye, along);
    // A place in a mirror seems to be as far behind it as the way of its light is long.
    var seen: vec3<f32>;
    if found.way >= FAR {
        seen = before(along, size);
    } else {
        seen = before(settings.eye - guide.eye + found.way * along - found.moved, size);
    }
    let motion = select(vec2(UNSEEN), seen.xy - here, seen.z > 0.0);
    let depth = select(FAR, found.way * dot(along, settings.ahead), found.way < FAR);
    textureStore(diffuse_out, pixel, vec4(found.diffuse, 1.0));
    textureStore(specular_out, pixel, vec4(found.specular, 1.0));
    textureStore(normal_out, pixel, vec4(found.normal, found.roughness));
    let deeper = select(0.0, seen.z - depth, seen.z > 0.0 && depth < FAR);
    textureStore(motion_out, pixel, vec4(motion, depth, deeper));
}
