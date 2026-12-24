// Draws the bodies of the solar system as one sees them from a camera: one ray for each pixel and
// sample, met exactly by ellipsoids, with the Sun as a disc that others can stand in front of.
//
// Places are in km from the camera, along its right, up and back. Shading is done in the axes of
// each body, from its middle. Light has the unit of a white matte surface that faces the Sun at
// the distance of the Earth.

const PI: f32 = 3.14159265;
const BODIES: u32 = 12u;
const SUN: u32 = 0u;
const EARTH: u32 = 3u;
const SATURN: u32 = 9u;
const IO: u32 = 7u;

struct Frame {
    // Width and height, first row and how many rows to draw.
    size: vec4<u32>,
    // Sample, steps through the air, 1 to draw the Sun's corona, seed.
    count: vec4<u32>,
    // Half of the picture's width and height at a distance of 1, the angle of a pixel.
    half: vec4<f32>,
    // How far the Earth's shadow reaches at the Moon in km, and three spare numbers.
    shadow: vec4<f32>,
}

// Something that stands in the Sun's light, in the axes of the lit body.
struct Blocker {
    // Its middle, and its radius at the equator.
    place: vec4<f32>,
    // Its axis, and how much larger it is at its equator than at its poles.
    pole: vec4<f32>,
    // How far it moves while light covers a distance, and 1 if it is the Earth with its air.
    drift: vec4<f32>,
}

struct Body {
    // The body's axes, seen from the camera, with its radii.
    x: vec4<f32>,
    y: vec4<f32>,
    z: vec4<f32>,
    // Its middle, and the square of the camera's distance to it in radii, minus 1.
    place: vec4<f32>,
    // The Sun from its middle, and how strong sunlight is.
    sun: vec4<f32>,
    // What to multiply its picture with, and what kind of surface it has.
    look: vec4<f32>,
    // For bare ground: the part that follows Lommel and Seeliger, and how bright all is from this
    // side. Then where its picture starts, and how far north and south it is good.
    bare: vec4<f32>,
    // Light from another body: from where, and its colour.
    glow: vec4<f32>,
    glow_colour: vec4<f32>,
    blockers: array<Blocker, 3>,
    // How many of those there are, and 1 if the body is large enough to be drawn here.
    count: vec4<u32>,
}

const STAR: f32 = 0.0;
const BARE: f32 = 2.0;

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> bodies: array<Body, 12>;
@group(0) @binding(2) var<storage, read> tables: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> film: array<vec4<f32>>;
@group(0) @binding(4) var pictures: texture_2d_array<f32>;
@group(0) @binding(5) var picture_sampler: sampler;

// ---------------------------------------------------------------------------------------------
// Random numbers (Jarzynski and Olano 2020, "Hash Functions for GPU Rendering").

var<private> random_state: vec4<u32>;

fn random4() -> vec4<f32> {
    var v = random_state * 1664525u + 1013904223u;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    v ^= v >> vec4(16u);
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    random_state.w += 1u;
    return vec4<f32>(v >> vec4(8u)) / 16777216.0;
}

// ---------------------------------------------------------------------------------------------
// Tables.

fn line(first: u32, length: u32, part: f32) -> vec4<f32> {
    let x = clamp(part, 0.0, 1.0) * f32(length - 1u);
    let i = min(u32(x), length - 2u);
    return mix(tables[first + i], tables[first + i + 1u], x - f32(i));
}

fn sheet(first: u32, width: u32, height: u32, part: vec2<f32>) -> vec3<f32> {
    let y = clamp(part.y, 0.0, 1.0) * f32(height - 1u);
    let j = min(u32(y), height - 2u);
    let below = line(first + j * width, width, part.x);
    let above = line(first + (j + 1u) * width, width, part.x);
    return mix(below, above, y - f32(j)).rgb;
}

// ---------------------------------------------------------------------------------------------
// The Sun behind other things.

// How much of the Sun is left behind a disc, for each colour. `apart` is the distance of the
// middles and `size` the radius of the disc, both in radii of the Sun.
fn left_behind(apart: f32, size: f32) -> vec3<f32> {
    if apart >= 1.0 + size {
        return vec3(1.0);
    }
    if size >= 1.0 + apart {
        return vec3(0.0);
    }
    var taken = vec3(0.0);
    for (var i = 0u; i < SUN_RINGS; i++) {
        let ring = tables[SUN_RINGS_FIRST + i];
        let radius = ring.w;
        var part = 0.0;
        if size >= apart + radius {
            part = 1.0;
        } else if size > abs(apart - radius) {
            let cosine = (radius * radius + (apart - size) * (apart + size))
                / (2.0 * radius * apart);
            part = acos(clamp(cosine, -1.0, 1.0)) / PI;
        }
        taken += ring.rgb * part;
    }
    return max(vec3(1.0) - taken, vec3(0.0));
}

// How much of the Sun one sees at a point of a body past an ellipsoid.
fn past(point: vec3<f32>, sun: vec3<f32>, blocker: Blocker) -> vec3<f32> {
    let place = blocker.place.xyz + blocker.drift.xyz * dot(point, normalize(blocker.place.xyz));
    if blocker.drift.w > 0.5 {
        // The Earth's air bends light around it. The table has all of that.
        let behind = normalize(sun);
        let away = point - place;
        let miss = length(away - behind * dot(away, behind));
        if miss >= frame.shadow.x {
            return vec3(1.0);
        }
        return line(SHADOW_FIRST, SHADOW, miss / frame.shadow.x).rgb;
    }
    // Stretched along its axis, it is a ball.
    let pole = blocker.pole.xyz;
    let more = blocker.pole.w - 1.0;
    let away = place - point;
    let to = away + more * dot(away, pole) * pole;
    let light = sun - point;
    let ray = light + more * dot(light, pole) * pole;
    let along = dot(to, ray);
    if along <= 0.0 {
        return vec3(1.0);
    }
    let sun_size = SUN_RADIUS / length(ray);
    let apart = atan2(length(cross(to, ray)), along) / sun_size;
    let size = asin(min(blocker.place.w / length(to), 1.0)) / sun_size;
    return left_behind(apart, size);
}

// How much sunlight comes past all others to a point of a body.
fn unblocked(body: u32, point: vec3<f32>) -> vec3<f32> {
    let sun = bodies[body].sun.xyz;
    var light = vec3(1.0);
    for (var i = 0u; i < min(bodies[body].count.x, 3u); i++) {
        light *= past(point, sun, bodies[body].blockers[i]);
    }
    return light;
}

// ---------------------------------------------------------------------------------------------
// The rings of Saturn, as a thin layer of small bodies (single scattering, Chandrasekhar 1960).

// Colour and optical depth at a distance from the middle.
fn ring_at(radius: f32) -> vec4<f32> {
    let part = (radius - RING_INNER) / (RING_OUTER - RING_INNER);
    if part <= 0.0 || part >= 1.0 {
        return vec4(0.0);
    }
    return line(RINGS_FIRST, RINGS, part);
}

struct Layer {
    light: vec3<f32>,
    left: f32,
}

fn rings(point: vec3<f32>, ray: vec3<f32>) -> Layer {
    let ring = ring_at(length(point.xy));
    let depth = ring.w;
    let to_eye = max(abs(ray.z), 1e-4);
    let left = exp(-depth / to_eye);
    let saturn = &bodies[SATURN];
    let light = normalize((*saturn).sun.xyz - point);
    let to_sun = max(abs(light.z), 1e-4);
    var bright: f32;
    if light.z * ray.z < 0.0 {
        // We look at the side in the Sun.
        bright = to_sun / (to_sun + to_eye) * (1.0 - exp(-depth * (1.0 / to_sun + 1.0 / to_eye)));
    } else if abs(to_sun - to_eye) < 1e-3 * to_sun {
        bright = depth / to_eye * exp(-depth / to_eye);
    } else {
        bright = to_sun / (to_sun - to_eye) * (exp(-depth / to_sun) - exp(-depth / to_eye));
    }
    // Such bodies throw most of the light back to where it came from (Dones and others 1993).
    let back = PI - acos(clamp(dot(-ray, light), -1.0, 1.0));
    let phase = RING_PHASE * pow(max(back, 0.0), RING_POWER);
    // The shadow of the planet.
    let planet = Blocker(
        vec4(0.0, 0.0, 0.0, (*saturn).x.w),
        vec4(0.0, 0.0, 1.0, (*saturn).x.w / (*saturn).z.w),
        vec4(0.0),
    );
    let sunlight = shade_of_planet(point, (*saturn).sun.xyz, planet) * (*saturn).sun.w;
    return Layer(ring.rgb * (0.25 * phase * bright) * sunlight, left);
}

fn shade_of_planet(point: vec3<f32>, sun: vec3<f32>, planet: Blocker) -> vec3<f32> {
    let pole = planet.pole.xyz;
    let more = planet.pole.w - 1.0;
    let to = -point - more * dot(point, pole) * pole;
    let light = sun - point;
    let ray = light + more * dot(light, pole) * pole;
    let along = dot(to, ray);
    if along <= 0.0 {
        return vec3(1.0);
    }
    let sun_size = SUN_RADIUS / length(ray);
    let apart = atan2(length(cross(to, ray)), along) / sun_size;
    let size = asin(min(planet.place.w / length(to), 1.0)) / sun_size;
    return left_behind(apart, size);
}

// ---------------------------------------------------------------------------------------------
// The Earth's air. Here the Earth is a ball with the radius GROUND.

fn air_through(height: f32, up: f32) -> vec3<f32> {
    let radius = GROUND + clamp(height, 0.0, TOP);
    let along = radius * up;
    let below = along * along - radius * radius + GROUND * GROUND;
    if up < 0.0 && below > 0.0 {
        return vec3(0.0);
    }
    let away = sqrt(max((radius - GROUND) * (radius + GROUND), 0.0));
    let widest = sqrt(TOP * (2.0 * GROUND + TOP));
    let far = along * along + (GROUND + TOP - radius) * (GROUND + TOP + radius);
    let way = max(sqrt(max(far, 0.0)) - along, 0.0);
    let shortest = GROUND + TOP - radius;
    let part = (way - shortest) / (away + widest - shortest);
    return sheet(THROUGH_FIRST, THROUGH_WIDTH, THROUGH_HEIGHT, vec2(part, away / widest));
}

fn sun_column(up: f32) -> f32 {
    return 0.5 + 0.5 * sign(up) * sqrt(abs(up));
}

// Scattered by molecules, by haze, and lost, per km.
struct Air {
    molecules: vec3<f32>,
    haze: f32,
    lost: vec3<f32>,
}

fn air_at(height: f32) -> Air {
    let molecules = MOLECULES * exp(-height / MOLECULES_HEIGHT);
    let haze = exp(-height / HAZE_HEIGHT);
    let ozone = OZONE * max(1.0 - abs(height - 25.0) / 15.0, 0.0);
    return Air(
        molecules,
        HAZE * haze,
        molecules + (HAZE + HAZE_SWALLOWS) * haze + ozone,
    );
}

struct Sky {
    light: vec3<f32>,
    left: vec3<f32>,
}

// The light of the air along a ray from `from` to `to`, as distances from the point that is
// closest to the middle of the Earth. `near` is that point and `ray` has the length 1, both in the
// Earth's axes. The Earth is a ball here.
fn air_along(near: vec3<f32>, ray: vec3<f32>, start: f32, end: f32, inside: bool) -> Sky {
    var sky = Sky(vec3(0.0), vec3(1.0));
    let steps = clamp(frame.count.y, 1u, 64u);
    let dice = random4();
    let sun = bodies[EARTH].sun.xyz;
    let sunlight = bodies[EARTH].sun.w;
    let round = vec3(1.0, 1.0, bodies[EARTH].z.w / bodies[EARTH].x.w);
    let to_sun = normalize(sun);
    let cosine = dot(ray, to_sun);
    let by_molecules = 3.0 / (16.0 * PI) * (1.0 + cosine * cosine);
    let g = 0.8;
    let below = 1.0 + g * g - 2.0 * g * cosine;
    let by_haze = 3.0 / (8.0 * PI) * (1.0 - g * g) * (1.0 + cosine * cosine)
        / ((2.0 + g * g) * below * sqrt(below));
    let blocked = bodies[EARTH].count.x > 0u;
    var before = 0.0;
    for (var i = 0u; i < steps; i++) {
        var now = f32(i + 1u) / f32(steps);
        if inside {
            // Shorter steps close to the one who looks.
            now *= now;
        }
        let length_here = (now - before) * (end - start);
        let place = near + ray * (start + (before + (now - before) * dice.x) * (end - start));
        before = now;
        let away = length(place);
        let height = max(away - GROUND, 0.0);
        let up = dot(place, to_sun) / away;
        let air = air_at(height);
        var direct = air_through(height, up);
        var again = sheet(
            AGAIN_FIRST,
            AGAIN_WIDTH,
            AGAIN_HEIGHT,
            vec2(sun_column(up), (height / TOP * f32(AGAIN_HEIGHT) - 0.5) / f32(AGAIN_HEIGHT - 1u)),
        );
        if blocked {
            direct *= unblocked(EARTH, place * round);
            // Light that was scattered before comes from some way off, where the shadow may not
            // be. How far is a guess: 60 km on average.
            let side = random4();
            let turn = 2.0 * PI * side.x;
            let flat = normalize(cross(place, vec3(0.3, 0.5, 0.8)));
            let other = cross(place / away, flat);
            let off = -60.0 * log(max(side.y, 1e-6));
            again *= unblocked(
                EARTH,
                (place + (flat * cos(turn) + other * sin(turn)) * off) * round,
            );
        }
        let kept = exp(-air.lost * length_here);
        let source = direct * (air.molecules * by_molecules + air.haze * by_haze)
            + again * (air.molecules + air.haze);
        sky.light += sky.left * source * (vec3(1.0) - kept) / max(air.lost, vec3(1e-12));
        sky.left *= kept;
    }
    sky.light *= PI * sunlight;
    return sky;
}

// ---------------------------------------------------------------------------------------------
// Surfaces.

fn picture(body: u32, normal: vec3<f32>, footprint: f32) -> vec3<f32> {
    let north = asin(clamp(normal.z, -1.0, 1.0));
    let good = bodies[body].bare.w;
    let place = vec2(
        fract(atan2(normal.y, normal.x) / (2.0 * PI) + 0.5 + bodies[body].bare.z),
        0.5 - clamp(north, -good, good) / PI,
    );
    // The pixel's size on the picture, which has 2048 pixels around the equator.
    let texel = 2.0 * PI * bodies[body].x.w / 2048.0;
    let level = max(log2(footprint / texel), 0.0);
    return textureSampleLevel(pictures, picture_sampler, place, body, level).rgb;
}

// Sunlight that comes in at an angle, when a part of the Sun is below the horizon.
fn slanted(up: f32, size: f32) -> f32 {
    if up >= size {
        return up;
    }
    if up <= -size {
        return 0.0;
    }
    return (up + size) * (up + size) / (4.0 * size);
}

// Light from a point of a body. `unit` is that point where the body is a ball of radius 1. `ray`
// has the length 1, and `footprint` is the size of a pixel there.
fn surface(body: u32, unit: vec3<f32>, ray: vec3<f32>, footprint: f32) -> vec3<f32> {
    let it = &bodies[body];
    let radii = vec3((*it).x.w, (*it).y.w, (*it).z.w);
    let point = unit * radii;
    let normal = normalize(unit / radii);
    let to_eye = max(-dot(normal, ray), 1e-3);
    if (*it).look.w == STAR {
        // Brighter in the middle, where one sees deeper.
        let bright = (0.5 * LIMB + 1.0) * pow(vec3(to_eye), LIMB);
        return SUN_LIGHT * bright;
    }
    let light = (*it).sun.xyz - point;
    let distance = length(light);
    let to_sun = light / distance;
    let up = dot(normal, to_sun);
    var colour = picture(body, normal, footprint / sqrt(to_eye));
    var ocean = 0.0;
    if body == EARTH {
        ocean = smoothstep(0.35, 0.6, (colour.b - colour.r) / (colour.b + colour.r + 1e-4));
    }
    colour *= (*it).look.rgb * (1.0 - 0.6 * ocean);
    let slant = slanted(up, SUN_RADIUS / distance);
    var sunlight = vec3((*it).sun.w);
    var shone = vec3(0.0);
    if slant > 0.0 {
        sunlight *= unblocked(body, point);
        if body == SATURN && point.z * to_sun.z < 0.0 {
            // Through the rings.
            let over = point - to_sun * (point.z / to_sun.z);
            sunlight *= exp(-ring_at(length(over.xy)).w / max(abs(to_sun.z), 1e-4));
        }
    }
    if body == EARTH {
        // The Sun through the air, and the light of the sky.
        sunlight *= air_through(0.0, up);
        shone += line(SKY_FIRST, SKY, sun_column(up)).rgb * (*it).sun.w
            * mix(vec3(1.0), unblocked(EARTH, point), 0.9);
    }
    var bright = slant;
    if (*it).look.w == BARE {
        let part = (*it).bare.x;
        bright = (part * 2.0 * slant / max(slant + to_eye, 1e-4) + (1.0 - part) * slant)
            * (*it).bare.y;
    }
    shone += sunlight * bright;
    shone += (*it).glow_colour.rgb * max(dot(normal, (*it).glow.xyz), 0.0);
    var seen = colour * shone;
    if ocean > 0.0 && slant > 0.0 {
        // The Sun on waves, for a wind of 5 m/s (Cox and Munk 1954).
        let half = normalize(to_sun - ray);
        let steep = dot(half, normal);
        let slope = max(1.0 - steep * steep, 0.0) / (steep * steep);
        let spread = 0.0286;
        let facets = exp(-slope / spread) / (PI * spread * pow(steep, 4.0));
        let mirror = 0.02 + 0.98 * pow(1.0 - max(dot(half, to_sun), 0.0), 5.0);
        seen += ocean * sunlight * mirror * facets / (4.0 * max(to_eye, 0.05)) * PI;
    }
    return seen;
}

// ---------------------------------------------------------------------------------------------
// Rays.

struct Meeting {
    // How far along the ray, and where the body is a ball of radius 1.
    along: f32,
    unit: vec3<f32>,
    body: u32,
}

// The ray in the axes of a body where it is a ball of radius 1.
struct Inside {
    ray: vec3<f32>,
    // The point of the ray that is closest to the middle.
    near: vec3<f32>,
    // The camera.
    eye: vec3<f32>,
}

// Computed so that nothing is lost for a small body far away: the distance to its middle comes
// from the cross product of two vectors that are exact, and not as a difference of large numbers
// (compare Haines and others 2019, "Precision Improvements for Ray/Sphere Intersection").
fn into(body: u32, ray: vec3<f32>) -> Inside {
    let it = &bodies[body];
    let radii = vec3((*it).x.w, (*it).y.w, (*it).z.w);
    let turned = vec3(dot((*it).x.xyz, ray), dot((*it).y.xyz, ray), dot((*it).z.xyz, ray)) / radii;
    let across = cross((*it).place.xyz, ray);
    let moment = vec3(
        dot((*it).x.xyz, across),
        dot((*it).y.xyz, across),
        dot((*it).z.xyz, across),
    ) * radii / (radii.x * radii.y * radii.z);
    let near = cross(moment, turned) / dot(turned, turned);
    let middle = (*it).place.xyz;
    let eye = -vec3(dot((*it).x.xyz, middle), dot((*it).y.xyz, middle), dot((*it).z.xyz, middle))
        / radii;
    return Inside(turned, near, eye);
}

fn meet(body: u32, ray: vec3<f32>) -> Meeting {
    let nothing = Meeting(-1.0, vec3(0.0), body);
    let it = into(body, ray);
    let square = dot(it.ray, it.ray);
    let to_near = -dot(it.eye, it.ray);
    if to_near <= 0.0 {
        return nothing;
    }
    // How far the ray goes inside, squared. Close to the ground the way there is short and exact,
    // and from far away the closest point is.
    let outside = bodies[body].place.w;
    var inside = square * (1.0 - dot(it.near, it.near));
    if outside < 0.5 {
        inside = to_near * to_near - square * outside;
    }
    if inside <= 0.0 {
        return nothing;
    }
    let root = sqrt(inside);
    let along = outside / (to_near + root);
    if along <= 0.0 {
        return nothing;
    }
    return Meeting(along, it.near - it.ray * (root / square), body);
}

// The Sun's corona by its distance from the middle in radii of the Sun: the light of its
// electrons and of dust, as in Allen's Astrophysical Quantities. The streams are made up.
fn corona(across: vec3<f32>, away: f32) -> vec3<f32> {
    if frame.count.z == 0u || away < 1.0 {
        return vec3(0.0);
    }
    let r = 1.0 / away;
    let electrons = 1.425 * pow(r, 7.0) + 2.565 * pow(r, 17.0);
    let dust = 0.0532 * pow(r, 2.5);
    let north = across.z / max(length(across), 1e-6);
    let around = atan2(across.y, across.x);
    let around_pole = acos(clamp(north, -1.0, 1.0));
    var streams = 0.55 + 0.45 * (1.0 - north * north);
    let side = select(-1.0, 1.0, dot(across.xy, vec2(0.8, 0.6)) > 0.0);
    streams += 0.35 * sin(7.0 * around_pole * side + 1.3 * side)
        * sin(4.0 * around_pole + 0.7) * smoothstep(1.0, 1.8, away);
    streams += 0.10 * sin(31.0 * around_pole * side + 2.0 * side) * smoothstep(1.0, 1.3, away);
    let inner = electrons * mix(1.0, max(streams, 0.1), 0.8);
    return vec3(1.0, 0.97, 0.94) * ((inner + dust) * 1e-6 * SUN_LIGHT);
}

// The empty sky with the Sun and its corona, seen from `start` in the direction `ray`.
fn beyond(start: vec3<f32>, ray: vec3<f32>, with_disc: bool) -> vec3<f32> {
    let it = &bodies[SUN];
    let away = (*it).place.xyz - start;
    if dot(away, ray) <= 0.0 {
        return vec3(0.0);
    }
    let moment = cross(away, ray);
    let near = -cross(ray, moment) / dot(ray, ray);
    let radius = length(near) / SUN_RADIUS;
    if radius < 1.0 {
        if !with_disc {
            return vec3(0.0);
        }
        let height = sqrt(1.0 - radius * radius);
        return SUN_LIGHT * (0.5 * LIMB + 1.0) * pow(vec3(max(height, 1e-3)), LIMB);
    }
    if (*it).count.y == 0u {
        return vec3(0.0);
    }
    let across = vec3(dot((*it).x.xyz, near), dot((*it).y.xyz, near), dot((*it).z.xyz, near));
    return corona(across, radius);
}

// A ray that goes through the Earth's air and out again.
struct Around {
    passes: bool,
    // How high it passes the ground, in which direction from the middle of the Earth, and where.
    height: f32,
    out: vec3<f32>,
    place: vec3<f32>,
}

// The Sun and its corona behind the air. The light of the whole Sun can come through a layer that
// is thinner than a pixel, so this looks at several heights.
fn bent_light(ray: vec3<f32>, around: Around) -> vec3<f32> {
    const HEIGHTS: u32 = 12u;
    let scale = length(ray);
    let tall = min(length(around.place) * frame.half.z, 2.0 * TOP);
    let dice = random4().x;
    var light = vec3(0.0);
    for (var i = 0u; i < HEIGHTS; i++) {
        let height = around.height + ((f32(i) + dice) / f32(HEIGHTS) - 0.5) * tall;
        if height <= 0.0 {
            continue;
        }
        let angle = SLOWS * sqrt(2.0 * PI * (GROUND + height) / MOLECULES_HEIGHT)
            * exp(-height / MOLECULES_HEIGHT);
        let place = around.place + around.out * (height - around.height);
        light += line(PAST_FIRST, PAST, height / TOP).rgb * beyond(place, ray - around.out * angle * scale, true);
    }
    return light / f32(HEIGHTS);
}

// Light along a ray through a pixel, and how much of what is behind everything comes through.
fn look(ray: vec3<f32>) -> vec4<f32> {
    var hit = Meeting(3e38, vec3(0.0), BODIES);
    for (var body = 0u; body < BODIES; body++) {
        if bodies[body].count.y == 0u {
            continue;
        }
        let met = meet(body, ray);
        if met.along > 0.0 && met.along < hit.along {
            hit = met;
        }
    }
    let scale = length(ray);
    var light = vec3(0.0);
    var left = vec3(1.0);
    var clear = 1.0;

    // The rings, if they are not behind something.
    var ring = Layer(vec3(0.0), 1.0);
    var ring_along = -1.0;
    if bodies[SATURN].count.y == 1u {
        let it = &bodies[SATURN];
        let turned = vec3(
            dot((*it).x.xyz, ray), dot((*it).y.xyz, ray), dot((*it).z.xyz, ray));
        let eye = -vec3(
            dot((*it).x.xyz, (*it).place.xyz),
            dot((*it).y.xyz, (*it).place.xyz),
            dot((*it).z.xyz, (*it).place.xyz));
        let along = -eye.z / turned.z;
        if along > 0.0 && along < hit.along {
            let point = vec3(eye.xy + turned.xy * along, 0.0);
            let away = length(point.xy);
            if away > RING_INNER && away < RING_OUTER {
                ring = rings(point, turned / scale);
                ring_along = along;
            }
        }
    }

    // The Earth's air, up to the ground or to what is in front of it.
    var sky = Sky(vec3(0.0), vec3(1.0));
    var sky_along = -1.0;
    var around = Around(false, 0.0, vec3(0.0), vec3(0.0));
    if bodies[EARTH].count.y == 1u {
        let it = into(EARTH, ray);
        let near = it.near * GROUND;
        let closest = length(near);
        let long = length(it.ray);
        if closest < GROUND + TOP {
            let half = sqrt((GROUND + TOP - closest) * (GROUND + TOP + closest));
            let eye = dot(it.eye, it.ray) / long * GROUND;
            let start = max(eye, -half);
            var end = half;
            let ground = closest < GROUND && eye < 0.0;
            if ground {
                end = -sqrt((GROUND - closest) * (GROUND + closest));
            }
            // Something may stand in the air: a moon can't, but the ground of the camera's own
            // place can.
            let first = (start - eye) / (long * GROUND);
            if end > start && first < hit.along && (first < ring_along || ring_along < 0.0) {
                let inside = eye > -half;
                sky = air_along(near, it.ray / long, start, end, inside);
                sky_along = first;
                let tall = min((start - eye) * frame.half.z, 2.0 * TOP);
                if !inside && closest > GROUND - 0.5 * tall {
                    // Light that passes the Earth is bent towards it.
                    let axes = &bodies[EARTH];
                    let out = (*axes).x.xyz * near.x + (*axes).y.xyz * near.y
                        + (*axes).z.xyz * near.z;
                    around = Around(
                        true,
                        closest - GROUND,
                        normalize(out),
                        ray * ((-eye) / (long * GROUND)),
                    );
                }
            }
        }
    }

    // From front to back.
    if sky_along >= 0.0 && (ring_along < 0.0 || sky_along < ring_along) {
        light += sky.light;
        left *= sky.left;
    }
    if ring_along > 0.0 {
        light += left * ring.light;
        left *= ring.left;
    }
    if hit.body < BODIES && !(around.passes && hit.body == SUN) {
        let it = &bodies[hit.body];
        let turned = vec3(
            dot((*it).x.xyz, ray), dot((*it).y.xyz, ray), dot((*it).z.xyz, ray)) / scale;
        light += left * surface(hit.body, hit.unit, turned, hit.along * scale * frame.half.z);
        clear = 0.0;
    } else if !around.passes {
        light += left * beyond(vec3(0.0), ray, false);
    }
    if around.passes {
        light += ring.left * bent_light(ray, around);
    }
    return vec4(light, clear * dot(left, vec3(0.2126, 0.7152, 0.0722)));
}

@compute @workgroup_size(8, 8)
fn draw(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = vec2(id.x, id.y + frame.size.z);
    if id.x >= frame.size.x || id.y >= frame.size.w || pixel.y >= frame.size.y {
        return;
    }
    random_state = vec4(pixel, frame.count.x, frame.count.w);
    // The samples of a pixel are spread evenly over it (Roberts 2018), from a start of its own.
    let start = vec4(pixel, 0u, frame.count.w);
    let keep = random_state;
    random_state = start;
    let shift = random4().xy;
    random_state = keep;
    let spot = fract(shift + f32(frame.count.x) * vec2(0.754877666, 0.569840296));
    let place = (vec2<f32>(pixel) + spot) / vec2<f32>(frame.size.xy) * 2.0 - 1.0;
    let ray = vec3(place.x * frame.half.x, -place.y * frame.half.y, -1.0);
    var seen = look(ray);
    // One broken number would stay in the picture forever.
    if !all(seen >= vec4(0.0)) || !all(seen < vec4(1e30)) {
        seen = vec4(0.0);
    }
    let index = pixel.y * frame.size.x + pixel.x;
    if frame.count.x == 0u {
        film[index] = seen;
    } else {
        film[index] += seen;
    }
}
