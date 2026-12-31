// What surfaces do with light.
//
// Most are opaque: microfacets (GGX, with visible normals after Heitz 2018) that reflect, over a rough
// matte base (EON, Portsmouth and others 2025). What the microfacets keep among themselves is given
// back (Turquin 2019), and the base gets what they let through, the same way in both directions
// (Kelemen and Szirmay-Kalos 2001). Over both there can be varnish, which is a second layer of
// microfacets, and over everything the short fibres of velvet. Glass and water are chosen by chance where a
// material is only partly clear, so there never is a mix of both.

@group(1) @binding(23) var shine_table: texture_2d<f32>;
@group(1) @binding(24) var smooth_table: sampler;

// Below this roughness, a surface is a perfect mirror.
const MIRROR = 0.04;

// A surface as seen from one side.
struct Look {
    normal: vec3<f32>,
    flat: vec3<f32>,        // the normal of the triangle, below which no light goes out
    up: vec3<f32>,          // the normal without bumps
    skin: f32,
    is_door: bool,          // whether light only goes in or out here, on its way under the surface (`under.wgsl`)
    eye: vec3<f32>,         // where the path came from
    facing: f32,            // cosine between the normal and that
    matte: Light,           // what the base reflects
    through: Light,         // and what comes out on the other side
    straight: Light,        // reflected when one looks straight at it
    dip: Light,             // how much less at a grazing angle (Hoffman 2023)
    boost: Light,           // for light that the microfacets reflect more than once
    kept: Light,            // what comes back from the shine of light from everywhere
    lets: Light,            // what gets through all layers to the base from the eye's side, and on average
    lets_mean: Light,
    dull: Light,            // what comes back from the base and from velvet of light from everywhere
    alpha: f32,
    rough: f32,             // the root of it, or a mean for brushed metal
    grain: f32,
    mirror: bool,
    // Brushed metal: where to its shine is drawn out, the alpha there, what that adds to the square of
    // `alpha`, and the same for the inverse, over that of `alpha`.
    brush: vec3<f32>,
    along: f32,
    stretch: f32,
    squeeze: f32,
    film: f32,              // thickness in nanometres, or 0
    film_bend: f32,
    fuzz: Light,
    fuzz_rough: f32,
    fuzz_lets: f32,         // what gets through velvet to the eye, and on average
    fuzz_mean: f32,
    coat: Coat,
    tilt: Tilt,
    // Chances to choose the shine, the base, the other side, and the shine of varnish.
    chances: vec4<f32>,
}

// Varnish over a surface.
struct Coat {
    much: f32,              // the part of the surface that has it
    normal: vec3<f32>,
    facing: f32,
    alpha: f32,
    boost: f32,
    lets: f32,              // what gets through it to the eye, and on average
    lets_mean: f32,
    kept: f32,              // what comes back of light from everywhere
}

// Bumps turn the normal of a surface that stays where it is. Light that a turned mirror sends into the surface would
// get lost, and leave dark rims. So each bump is a small step: the side that the normal belongs to, and a second one that
// goes straight up from the surface, like a mirror that takes nothing (Schuessler and others 2017). Light can meet the
// second side before the first one and after it. What still goes down then meets more bumps in reality. Here it comes
// out as if from a level mirror, so that nothing gets lost.
struct Tilt {
    is_on: bool,
    side: vec3<f32>,        // where the second side faces
    level: f32,             // cosine and sine between the normal and the surface
    slope: f32,
    share: f32,             // of light that meets the first side at once
    eye: vec3<f32>,         // what the first side sees in the second one
    facing: f32,
    boost: Light,
}

// Which part of the light on its way from or to a direction isn't hidden by the bumps.
fn unhidden(look: Look, along: vec3<f32>) -> f32 {
    let first = max(dot(along, look.normal), 0.0);
    let second = max(dot(along, look.tilt.side), 0.0) * look.tilt.slope;
    return clamp(dot(along, look.up) * look.tilt.level / max(first + second, 1e-6), 0.0, 1.0);
}

fn tilt_of(look: Look, rough: f32) -> Tilt {
    var tilt: Tilt;
    tilt.level = dot(look.normal, look.up);
    tilt.is_on = tilt.level < 0.9998 && tilt.level > 0.01;
    if !tilt.is_on {
        return tilt;
    }
    tilt.side = normalize(look.up * tilt.level - look.normal);
    tilt.slope = sqrt(max(1.0 - tilt.level * tilt.level, 0.0));
    let first = max(dot(look.eye, look.normal), 0.0);
    let second = max(dot(look.eye, tilt.side), 0.0) * tilt.slope;
    tilt.share = first / max(first + second, 1e-6);
    tilt.eye = reflect(look.eye, tilt.side);
    tilt.facing = clamp(dot(tilt.eye, look.normal), 1e-3, 1.0);
    let table = shine_at(tilt.facing, rough);
    var once = table.x + table.y;
    if HAS_BRUSHED && look.stretch > 0.0 {
        once = dot(brushed_at(look, tilt.eye, tilt.facing, rough), vec2(1.0));
    }
    tilt.boost = 1.0 + look.straight * (1.0 / max(once, 1e-3) - 1.0);
    return tilt;
}

// How much all microfacets together reflect: a factor for `straight`, and what comes on top. The other
// two are averages over all directions.
fn shine_at(facing: f32, rough: f32) -> vec4<f32> {
    let at = (vec2(facing, rough) * (f32(SHINE) - 1.0) + 0.5) / vec2<f32>(TABLES);
    return textureSampleLevel(shine_table, smooth_table, at, 0.0);
}

// The part of light from everywhere that velvet reflects, and the average of that over all directions.
fn velvet_at(facing: f32, rough: f32) -> vec2<f32> {
    let at = (vec2(clamp(facing, 0.0, 1.0), rough) * (f32(SHINE) - 1.0) + vec2(f32(SHINE) + 0.5, 0.5)) / vec2<f32>(TABLES);
    return textureSampleLevel(shine_table, smooth_table, at, 0.0).xy;
}

// The first two numbers of `shine_at` for brushed metal.
fn brushed_at(look: Look, eye: vec3<f32>, facing: f32, rough: f32) -> vec2<f32> {
    let strong = sqrt(clamp((look.along - look.alpha) / max(1.0 - look.alpha, 1e-6), 0.0, 1.0));
    let turn = square(dot(eye, look.brush)) / max(1.0 - facing * facing, 1e-6);
    let place = clamp(vec2(strong, turn), vec2(0.0), vec2(1.0)) * vec2<f32>(BRUSH_TILES - 1u);
    let tile = min(floor(place), vec2<f32>(BRUSH_TILES - 2u));
    let part = place - tile;
    let own = vec2(sqrt(facing), rough) * (f32(BRUSH_TILE) - 1.0) + vec2(0.5, 0.5 + f32(SHINE));
    var sum = vec2(0.0);
    for (var i = 0u; i < 4u; i++) {
        let step = vec2(f32(i & 1u), f32(i >> 1u));
        let share = mix(1.0 - part, part, step);
        sum += share.x * share.y * textureSampleLevel(shine_table, smooth_table,
            (own + (tile + step) * f32(BRUSH_TILE)) / vec2<f32>(TABLES), 0.0).xy;
    }
    return sum;
}

// The mean over each band of a wave that is late by so many nanometres, as a complex number.
struct Wave {
    re: Light,
    im: Light,
}

fn film_wave(late: f32) -> Wave {
    let row = f32(SHINE + BRUSH_TILES.y * BRUSH_TILE) + 0.5;
    let at = min(late / FILM_STEP, f32(TABLES.x) - 1.0) + 0.5;
    let c = textureSampleLevel(shine_table, smooth_table, vec2(at, row) / vec2<f32>(TABLES), 0.0);
    let s = textureSampleLevel(shine_table, smooth_table, vec2(at, row + 1.0) / vec2<f32>(TABLES), 0.0);
    let turn = 2.0 * PI * fract(late * FILM_TURNS);
    let x = cos(turn);
    let y = sin(turn);
    return Wave(c * x - s * y, c * y + s * x);
}

// The sum of all waves after the third, each over the one before it by `q` and as late as the third is after the second.
fn film_rest(q: Light, last: Wave, before: Wave) -> Light {
    let long2 = max(before.re * before.re + before.im * before.im, Light(1e-4));
    var re = (last.re * before.re + last.im * before.im) / long2;
    var im = (last.im * before.re - last.re * before.im) / long2;
    let fit = q / max(sqrt(re * re + im * im), Light(1.0));
    re *= fit;
    im *= fit;
    // last * r / (1 - r)
    let low = (1.0 - re) * (1.0 - re) + im * im;
    let x = (re * (1.0 - re) - im * im) / low;
    let y = im / low;
    return last.re * x - last.im * y;
}

// How much a surface reflects that has a thin film. `under` is how much what is below bends light. Light goes back and
// forth in the film (Airy), and each time adds a wave that is late by the same distance. The means of these waves over
// each band are known (Belcour and Barla 2017), so there is no need to go through all wavelengths.
fn film_shine(thick: f32, bend: f32, under: Light, cosine: f32) -> Light {
    let flat2 = 1.0 - cosine * cosine;
    let inside = sqrt(1.0 - flat2 / (bend * bend));
    let below = sqrt(1.0 - flat2 / (under * under));
    // What the front and the back reflect, for both directions of the electric field.
    let front_s = (cosine - bend * inside) / (cosine + bend * inside);
    let front_p = (bend * cosine - inside) / (bend * cosine + inside);
    let back_s = (bend * inside - under * below) / (bend * inside + under * below);
    let back_p = (under * inside - bend * below) / (under * inside + bend * below);
    let late = 2.0 * bend * thick * inside;
    let q_s = -front_s * back_s;
    let q_p = -front_p * back_p;
    let t_s = (1.0 - front_s * front_s) * back_s;
    let t_p = (1.0 - front_p * front_p) * back_p;
    let more_s = t_s * t_s / (1.0 - q_s * q_s);
    let more_p = t_p * t_p / (1.0 - q_p * q_p);
    let first = film_wave(late);
    let second = film_wave(2.0 * late);
    let third = film_wave(3.0 * late);
    let waves_s = first.re + q_s * (second.re + q_s * (third.re + film_rest(q_s, third, second)));
    let waves_p = first.re + q_p * (second.re + q_p * (third.re + film_rest(q_p, third, second)));
    let sum = 0.5 * (front_s * front_s + front_p * front_p + more_s + more_p)
        + (front_s * t_s + more_s * q_s) * waves_s + (front_p * t_p + more_p * q_p) * waves_p;
    return clamp(sum, Light(0.0), Light(1.0));
}

// Varnish bends light as much as most glass, and reflects this part of light that falls straight on it.
const VARNISH_BEND = 1.5;
const VARNISH = 0.04;

fn coat_of(spot: Spot, eye: vec3<f32>, much: f32, rough: f32) -> Coat {
    var coat: Coat;
    coat.much = much;
    coat.normal = spot.even;
    coat.facing = clamp(dot(spot.even, eye), 1e-3, 1.0);
    coat.alpha = square(rough);
    let table = shine_at(coat.facing, rough);
    coat.boost = 1.0 + VARNISH * (1.0 / max(table.x + table.y, 1e-3) - 1.0);
    coat.kept = much * min((VARNISH * table.x + table.y) * coat.boost, 1.0);
    coat.lets = 1.0 - coat.kept;
    let mean = max(table.z + table.w, 1e-3);
    coat.lets_mean = 1.0 - much * (VARNISH * table.z + table.w) * (1.0 + VARNISH * (1.0 / mean - 1.0));
    return coat;
}

// What varnish lets through from a direction.
fn coat_lets(look: Look, cosine: f32) -> f32 {
    let table = shine_at(cosine, sqrt(look.coat.alpha));
    return 1.0 - look.coat.much
        * min((VARNISH * table.x + table.y) * (1.0 + VARNISH * (1.0 / max(table.x + table.y, 1e-3) - 1.0)), 1.0);
}

fn most_of(light: Light) -> f32 {
    return max(max(light.x, light.y), max(light.z, light.w));
}

fn fuzz_lets(look: Look, cosine: f32) -> f32 {
    return 1.0 - most_of(look.fuzz) * velvet_at(cosine, look.fuzz_rough).x;
}

// What all layers let through to the base from a direction. The cosines are to the normal with bumps, and to that of
// varnish.
fn lets_from(look: Look, cosine: f32, even: f32) -> Light {
    var lets = Light(1.0);
    if any(look.straight > vec4(0.0)) {
        let table = shine_at(cosine, look.rough);
        let once = max(table.x + table.y, 1e-3);
        lets -= min((look.straight * table.x + table.y) * (1.0 + look.straight * (1.0 / once - 1.0)), Light(1.0));
    }
    if HAS_VARNISH && look.coat.much > 0.0 {
        lets *= coat_lets(look, even);
    }
    if HAS_VELVET && any(look.fuzz > vec4(0.0)) {
        lets *= fuzz_lets(look, cosine);
    }
    return lets;
}

fn look_of(spot: Spot, eye: vec3<f32>) -> Look {
    let matter = matters[spot.matter];
    var look: Look;
    look.normal = spot.normal;
    look.flat = spot.flat;
    look.up = spot.even;
    look.skin = spot.skin;
    look.eye = eye;
    look.facing = clamp(dot(spot.normal, eye), 1e-3, 1.0);
    var rough = spot.rough;
    let varnished = HAS_VARNISH && matter.varnish > 0.0;
    if varnished {
        look.coat = coat_of(spot, eye, matter.varnish, matter.varnish_rough);
        // Rough varnish makes what is under it look rougher (as in OpenPBR).
        rough = max(sqrt(sqrt(min(square(square(rough)) + 2.0 * matter.varnish * square(look.coat.alpha), 1.0))), 0.05);
    }
    look.alpha = max(square(rough), 1e-4);
    look.rough = rough;
    look.mirror = rough < MIRROR;
    look.along = look.alpha;
    if HAS_BRUSHED && spot.brushed > 0.0 {
        look.along = mix(look.alpha, 1.0, square(spot.brushed));
        look.brush = normalize(spot.brush - spot.normal * dot(spot.brush, spot.normal));
        look.stretch = square(look.along) - square(look.alpha);
        look.squeeze = square(look.alpha / look.along) - 1.0;
        look.rough = sqrt(sqrt(0.5 * (square(look.along) + square(look.alpha))));
        look.mirror = false;
    }
    look.grain = matter.grain;
    var plain = square((matter.bend - 1.0) / (matter.bend + 1.0));
    if varnished {
        // What is under varnish shines less, because both bend light alike.
        plain = select(mix(plain, square((matter.bend - VARNISH_BEND) / (matter.bend + VARNISH_BEND)), matter.varnish),
            0.0, matter.bend == 1.0);
    }
    look.straight = mix(Light(plain), spot.colour, spot.metal);
    // The formula has its lowest point at a cosine of 1/7.
    let there = look.straight + (1.0 - look.straight) * pow(6.0 / 7.0, 5.0);
    look.dip = there * (1.0 - mix(Light(1.0), matter.edge, spot.metal)) * (7.0 / pow(6.0 / 7.0, 6.0));
    look.matte = spot.colour * (1.0 - spot.metal);
    look.through = matter.through * (1.0 - spot.metal);
    // Without a difference in the bend there is no surface to shine.
    look.film = spot.film;
    look.film_bend = matter.film_bend;
    let has_shine = plain > 0.0 || spot.metal > 0.0;
    let shines = select(0.0, 1.0, has_shine || spot.film > 0.0);
    var table = shine_at(look.facing, look.rough) * shines;
    if HAS_BRUSHED && look.stretch > 0.0 {
        table = vec4(brushed_at(look, eye, look.facing, rough), table.zw);
    }
    let once = max(table.x + table.y, 1e-3);
    var glance = look.straight;
    if HAS_FILMS && spot.film > 0.0 {
        // A facet with the usual angle to the eye: the table knows the mean of the fifth power for all of them.
        glance = facet(look, 1.0 - pow(table.y / once, 0.2));
    }
    look.boost = 1.0 + glance * (1.0 / once - 1.0) * shines;
    if HAS_FILMS && spot.film > 0.0 {
        look.kept = min(glance * once * look.boost, Light(1.0));
    } else {
        look.kept = min((glance * table.x + table.y) * look.boost, Light(1.0));
    }
    let mean = max(table.z + table.w, 1e-3);
    look.lets = 1.0 - look.kept;
    look.lets_mean = 1.0 - min((look.straight * table.z + table.w)
        * (1.0 + look.straight * (1.0 / mean - 1.0)), Light(0.999)) * select(0.0, 1.0, has_shine);
    look.straight *= shines;
    look.fuzz_lets = 1.0;
    if varnished {
        look.lets *= look.coat.lets;
        look.kept *= look.coat.lets;
    }
    let fuzzy = HAS_VELVET && any(matter.fuzz > vec4(0.0));
    if fuzzy {
        look.fuzz = matter.fuzz;
        look.fuzz_rough = matter.fuzz_rough;
        let much = velvet_at(look.facing, look.fuzz_rough);
        look.fuzz_lets = 1.0 - most_of(look.fuzz) * much.x;
        look.fuzz_mean = 1.0 - most_of(look.fuzz) * much.y;
        look.lets *= look.fuzz_lets;
        look.kept *= look.fuzz_lets;
        look.coat.kept *= look.fuzz_lets;
    }
    if varnished || fuzzy {
        // The mean over all directions, from four of them (Gauss and Legendre).
        var cosines = vec4(0.0694318, 0.3300095, 0.6699905, 0.9305682);
        var weights = vec4(0.024152, 0.2152142, 0.4369311, 0.3237027);
        look.lets_mean = Light(0.0);
        for (var i = 0u; i < 4u; i++) {
            look.lets_mean += weights[i] * lets_from(look, cosines[i], cosines[i]);
        }
        look.lets_mean = max(look.lets_mean, Light(0.001));
    }
    look.dull = look.matte * look.lets;
    if fuzzy {
        look.dull += look.fuzz * velvet_at(look.facing, look.fuzz_rough).x;
    }
    if shines > 0.0 {
        look.tilt = tilt_of(look, rough);
    }
    let chances = vec4(
        bright(look.kept),
        bright(look.dull),
        bright(look.through * look.lets),
        bright(Light(look.coat.kept)),
    );
    let sum = dot(chances, vec4(1.0));
    // If there is only one, it has to be exactly 1, and graphics cards don't promise that for x / x.
    look.chances = select(vec4(0.0, 1.0, 0.0, 0.0), select(chances / sum, vec4(1.0), chances == vec4(sum)), sum > 0.0);
    return look;
}

// How much a facet reflects at an angle.
fn facet(look: Look, cosine: f32) -> Light {
    if HAS_FILMS && look.film > 0.0 {
        let root = sqrt(min(look.straight, Light(0.998)));
        return film_shine(look.film, look.film_bend, (1.0 + root) / (1.0 - root), cosine);
    }
    let c = clamp(1.0 - cosine, 0.0, 1.0);
    let c2 = c * c;
    let c5 = c2 * c2 * c;
    let white = select(0.0, 1.0, any(look.straight > vec4(0.0)));
    return max(look.straight + (white - look.straight) * c5 - look.dip * cosine * c5 * c, Light(0.0));
}

fn smith(cosine: f32, alpha: f32) -> f32 {
    return sqrt(alpha * alpha + (1.0 - alpha * alpha) * cosine * cosine);
}

// The shine of a surface and that of its varnish, times the cosine, each with the chance of the direction.
struct Shines {
    shine: Light,
    shine_chance: f32,
    coat: Light,
    coat_chance: f32,
}

// Light comes to a bump by its first side or by the second one, and leaves it in one of three ways: past the
// second side, by it, or by it and then up from the surface. What an even surface would send into its triangle goes
// up instead, too. All of these are the same formula for other directions. It is there only once, in a loop,
// because graphics drivers put a copy of it wherever this function is used.
fn shines_of(look: Look, along: vec3<f32>) -> Shines {
    const VARNISHED = 6u;
    var shines: Shines;
    let has_shine = look.chances.x > 0.0 && !look.mirror;
    let has_coat = HAS_VARNISH && look.chances.w > 0.0;
    let is_tilted = look.tilt.is_on;
    var once = along;
    var shares = vec3(1.0, 0.0, 0.0);
    if is_tilted {
        shares.x = unhidden(look, along);
        if dot(along, look.tilt.side) > 0.0 {
            once = reflect(along, look.tilt.side);
            shares.y = 1.0 - unhidden(look, once);
            shares.z = 1.0;
        }
    }
    let last = select(select(2u, VARNISHED, is_tilted), VARNISHED + 2u, has_coat);
    for (var i = select(VARNISHED, 0u, has_shine); i < last; i++) {
        var normal = look.normal;
        var eye = look.eye;
        var facing = look.facing;
        var alpha = look.alpha;
        var stretch = vec2(look.stretch, look.squeeze);
        var way = along;
        var share = 1.0;
        if i >= VARNISHED {
            normal = look.coat.normal;
            facing = look.coat.facing;
            alpha = look.coat.alpha;
            stretch = vec2(0.0);
            if i > VARNISHED {
                if dot(normal, look.flat) > 0.9998 {
                    break;
                }
                way = reflect(along, look.flat);
            }
        } else if is_tilted {
            share = shares[i % 3u];
            if i >= 3u {
                eye = look.tilt.eye;
                facing = look.tilt.facing;
                share *= 1.0 - look.tilt.share;
            } else {
                share *= look.tilt.share;
            }
            if i % 3u > 0u {
                way = once;
            }
            if i % 3u == 2u {
                way = reflect(once, look.up);
            }
        } else if i == 1u && dot(normal, look.flat) < 0.9998 {
            way = reflect(along, look.flat);
        } else if i > 0u {
            continue;
        }
        let cosine = dot(normal, way);
        if share <= 0.0 || cosine <= 0.0 {
            continue;
        }
        let half = normalize(way + eye);
        let up = dot(normal, half);
        let a = alpha * alpha;
        let s = up * up * (a - 1.0) + 1.0 + stretch.y * square(dot(look.brush, half));
        // Facets with this normal, times the part that the eye sees. Both sides of the facets hide each other
        // (Heitz 2014).
        let facets = a / (PI * s * s) * select(alpha / look.along, 1.0, i >= VARNISHED) * share;
        let here = sqrt(a + (1.0 - a) * facing * facing + stretch.x * square(dot(look.brush, eye)));
        let there = sqrt(a + (1.0 - a) * cosine * cosine + stretch.x * square(dot(look.brush, way)));
        let much = facets * 0.5 * cosine / (cosine * here + facing * there);
        let chance = facets / (2.0 * (facing + here));
        let turned = dot(half, way);
        if i < VARNISHED {
            shines.shine += facet(look, turned) * select(look.boost, look.tilt.boost, i >= 3u) * much;
            shines.shine_chance += chance;
        } else {
            let c = clamp(1.0 - turned, 0.0, 1.0);
            let part = VARNISH + (1.0 - VARNISH) * square(square(c)) * c;
            shines.coat += Light(look.coat.much * part * look.coat.boost * much);
            shines.coat_chance += chance;
        }
    }
    if has_coat {
        shines.shine *= through_layer(look.coat.lets, coat_lets(look, max(dot(look.coat.normal, along), 0.0)),
            look.coat.lets_mean, look.rough);
    }
    if HAS_VELVET && any(look.fuzz > vec4(0.0)) {
        let lets = fuzz_lets(look, max(dot(look.normal, along), 0.0));
        shines.shine *= through_layer(look.fuzz_lets, lets, look.fuzz_mean, look.rough);
        shines.coat *= through_layer(look.fuzz_lets, lets, look.fuzz_mean, sqrt(look.coat.alpha));
    }
    return shines;
}

// What of shine gets through a layer above it that lets some light through from each side, and `mean` on average. A
// mirror sends light out at the angle at which it came in, and a rough surface anywhere. With this mean of both, light
// goes both ways alike, and 2% of it get lost or come on top (6% at worst; `docs/design.md` has more on this).
fn through_layer(there: f32, back: f32, mean: f32, rough: f32) -> f32 {
    return there * back / max(sqrt(mix(there, mean, rough) * mix(back, mean, rough)), 1e-6);
}

// How light that comes from the first side of a bump gets out.
fn step_out(look: Look, first: vec3<f32>, dice: f32) -> vec3<f32> {
    var along = first;
    if dice >= unhidden(look, along) {
        along = reflect(along, look.tilt.side);
    }
    return along + max(-2.0 * dot(along, look.up), 0.0) * look.up;
}

// Shapes look round because their normals change within a triangle. At their outlines, light would go into the triangle.
fn lifted(look: Look, along: vec3<f32>) -> vec3<f32> {
    return along + max(-2.0 * dot(along, look.flat), 0.0) * look.flat;
}

// Where a facet that an eye sees sends light, or no direction at all if it goes into the surface.
fn facet_way(look: Look, eye: vec3<f32>, dice: vec2<f32>) -> vec3<f32> {
    var base = frame(look.normal);
    if HAS_BRUSHED && look.stretch > 0.0 {
        base = mat3x3(look.brush, cross(look.normal, look.brush), look.normal);
    }
    let along = reflect(-eye, visible_facet(base, vec2(look.along, look.alpha), eye, dice));
    return select(vec3(0.0), along, dot(along, look.normal) > 0.0);
}

// A direction of the shine. The last number of the dice is for bumps.
fn shine_way(look: Look, dice: vec3<f32>) -> vec3<f32> {
    let share = look.tilt.share;
    if !look.tilt.is_on {
        return lifted(look, facet_way(look, look.eye, dice.xy));
    } else if dice.z < share {
        return step_out(look, facet_way(look, look.eye, dice.xy), dice.z / share);
    }
    return step_out(look, facet_way(look, look.tilt.eye, dice.xy), (dice.z - share) / (1.0 - share));
}

// The same for varnish.
fn varnish_way(look: Look, dice: vec2<f32>) -> vec3<f32> {
    let coat = look.coat;
    let along = reflect(-look.eye, visible_facet(frame(coat.normal), vec2(coat.alpha), look.eye, dice));
    if dot(along, coat.normal) <= 0.0 {
        return vec3(0.0);
    }
    return lifted(look, along);
}

// Where a smooth mirror sends light, and what is left of it.
struct Mirrored {
    along: vec3<f32>,
    light: Light,
}

fn mirrored(look: Look, dice: f32) -> Mirrored {
    var way = Mirrored(reflect(-look.eye, look.normal), Light(0.0));
    var facing = look.facing;
    if look.tilt.is_on {
        let share = look.tilt.share;
        if dice < share {
            way.along = step_out(look, way.along, dice / share);
        } else {
            facing = look.tilt.facing;
            way.along = step_out(look, reflect(-look.tilt.eye, look.normal), (dice - share) / (1.0 - share));
        }
    }
    way.along = lifted(look, way.along);
    way.light = facet(look, facing) * look.fuzz_lets;
    return way;
}

// How much of the light a rough matte surface reflects into one direction (EON).
fn matte_whole(cosine: f32, grain: f32) -> f32 {
    let c = 1.0 - cosine;
    let g = c * (0.0571085289 + c * (0.491881867 + c * (-0.332181442 + c * 0.0714429953)));
    return (1.0 + grain * g) / (1.0 + (0.5 - 2.0 / (3.0 * PI)) * grain);
}

// The matte base for unit light, without the cosine.
fn matte(look: Look, along: vec3<f32>, cosine: f32) -> Light {
    let r = look.grain;
    if r == 0.0 {
        return look.matte / PI;
    }
    let one = 0.5 - 2.0 / (3.0 * PI);
    let s = dot(along, look.eye) - cosine * look.facing;
    let t = select(s, s / max(cosine, look.facing), s > 0.0);
    let a = 1.0 / (1.0 + one * r);
    let mean = a * (1.0 + (2.0 / 3.0 - 28.0 / (15.0 * PI)) * r);
    let once = look.matte / PI * a * (1.0 + r * t);
    let more = look.matte * look.matte * mean / (1.0 - look.matte * (1.0 - mean));
    let lost = max(1.0 - matte_whole(cosine, r), 1e-7) * max(1.0 - matte_whole(look.facing, r), 1e-7)
        / max(1.0 - mean, 1e-7);
    return once + more / PI * lost;
}

// Light that comes from a direction and goes to the eye, times the cosine, by the base and by velvet, or from
// the other side of a sheet, with the chance of the direction.
struct Dull {
    light: Light,
    chance: f32,
}

fn dull_of(look: Look, along: vec3<f32>) -> Dull {
    let cosine = dot(look.normal, along);
    let is_above = dot(look.flat, along) > 0.0;
    if is_above && (cosine <= 0.0 || look.chances.y <= 0.0) {
        return Dull(Light(0.0), max(cosine, 0.0) / PI);
    }
    let c = abs(select(min(cosine, 0.0), cosine, is_above));
    let even = select(c, max(dot(look.coat.normal, along), 0.0), is_above);
    if HAS_UNDER && look.is_door {
        return Dull(lets_from(look, c, even) / look.lets_mean * select(0.0, c / PI, is_above), c / PI);
    }
    var light = look.through / PI;
    if is_above {
        light = matte(look, along, c);
    }
    light *= look.lets * lets_from(look, c, even) / look.lets_mean * c;
    if HAS_VELVET && is_above && any(look.fuzz > vec4(0.0)) {
        light += look.fuzz * (velvet(look.facing, c, dot(look.eye, along), look.fuzz_rough) * c);
    }
    return Dull(light, c / PI);
}

// All of it, with the chance that `scatter` chooses this direction.
struct Value {
    light: Light,
    chance: f32,
}

fn value_of(look: Look, along: vec3<f32>) -> Value {
    let dull = dull_of(look, along);
    if dot(look.flat, along) <= 0.0 {
        return Value(dull.light, look.chances.z * dull.chance);
    }
    let shines = shines_of(look, along);
    return Value(
        dull.light + shines.shine + shines.coat,
        look.chances.y * dull.chance + look.chances.x * shines.shine_chance + look.chances.w * shines.coat_chance,
    );
}

// A normal of a facet that one can see (Dupuy and Benyoub 2023).
fn visible_facet(base: mat3x3<f32>, alpha: vec2<f32>, from_eye: vec3<f32>, dice: vec2<f32>) -> vec3<f32> {
    let eye = from_eye * base;
    let v = normalize(vec3(eye.xy * alpha, max(eye.z, 1e-4)));
    let turn = 2.0 * PI * dice.x;
    let z = (1.0 - dice.y) * (1.0 + v.z) - v.z;
    let out = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
    let h = vec3(out * cos(turn), out * sin(turn), z) + v;
    return base * normalize(vec3(h.xy * alpha, max(h.z, 1e-6)));
}

// Where light goes on.
struct Way {
    along: vec3<f32>,
    light: Light,       // what is left of it
    chance: f32,        // of this direction, or 0 if there was no other
    smooth_way: bool,   // whether a mirror or glass sent it there, so that it still is a beam
    likely: bool,       // for glass: whether most of the light goes this way
    back: Light,        // and how much of it a smooth one sends back
}

fn scatter(look: Look, dice: vec4<f32>) -> Way {
    var way: Way;
    if dice.x < look.chances.x {
        if look.mirror {
            let shown = mirrored(look, dice.w);
            way.along = shown.along;
            way.smooth_way = true;
            way.light = shown.light / look.chances.x;
            return way;
        }
        way.along = shine_way(look, dice.yzw);
    } else if dice.x < look.chances.x + look.chances.w {
        way.along = varnish_way(look, dice.yz);
    } else if dice.x < 1.0 - look.chances.z {
        way.along = around(look.normal, dice.yz);
    } else {
        way.along = around(-look.normal, dice.yz);
    }
    let value = value_of(look, way.along);
    if value.chance > 0.0 {
        way.light = value.light / value.chance;
        way.chance = value.chance;
    }
    return way;
}

// How much a smooth surface between two clear things reflects. `bend` is that of the other side over
// that of this side.
fn fresnel(cosine: f32, bend: f32) -> f32 {
    let g2 = bend * bend - 1.0 + cosine * cosine;
    if g2 <= 0.0 {
        return 1.0;
    }
    let g = sqrt(g2);
    let a = (g - cosine) / (g + cosine);
    let b = (cosine * (g + cosine) - 1.0) / (cosine * (g - cosine) + 1.0);
    return 0.5 * a * a * (1.0 + b * b);
}

// What a clear sheet lets through. Light goes back and forth between its two sides.
fn sheet_lets(spot: Spot, along: vec3<f32>) -> Light {
    return spot.colour * (1.0 - sheet_back(spot, abs(dot(spot.normal, along))));
}

// And what it reflects. A film is on one of its sides.
fn sheet_back(spot: Spot, cosine: f32) -> Light {
    let matter = matters[spot.matter];
    let once = fresnel(cosine, matter.bend);
    if HAS_FILMS && spot.film > 0.0 {
        let front = film_shine(spot.film, matter.film_bend, Light(matter.bend), cosine);
        return front + (1.0 - front) * (1.0 - front) * once / (1.0 - front * once);
    }
    return Light(2.0 * once / (1.0 + once));
}

// One of the wavelengths of light, for a path that has all of them. Returns what is left.
fn choose_hue(hue: ptr<function, u32>, dice: f32) -> Light {
    *hue = min(u32(dice * 64.0), 63u);
    return world.parts[*hue];
}

// The chance to choose a part of light: how bright it is. For a part without a colour, that is the part itself.
fn chance_of(part: Light) -> f32 {
    return clamp(bright(part) / bright(Light(1.0)), 0.0, 1.0);
}

// Who asks where glass and water send light: a lamp, an eye whose picture has to be right in the end, or
// one that wants a picture at once.
const PHOTON = 0u;
const EXACT = 1u;
const QUICK = 2u;
// Unless a picture has to be exact, all colours go the same way as long as they would part by less than the
// first angle in radians, and never from the second one on.
//
// A ray from something matte or rough stands for light from many directions, and the place that it goes to is blurred by so
// many radians. Where each colour ends up in there makes no difference to their sum. If such a ray still went on with one
// colour, that would be four times as bright, so single rays made green and blue spots.
const TOGETHER = vec2(0.010, 0.016);

// Glass and water. What one sees gets brighter in glass, because the beams are narrower there, but there
// isn't more light, so photons don't. `blur` is how wide the light is spread for which the ray stands, and `least` is the
// least chance to go back from glass that sends back anything at all.
fn scatter_clear(spot: Spot, eye: vec3<f32>, hue: ptr<function, u32>, asks: u32, blur: f32, least: f32,
    dice: vec4<f32>) -> Way {
    let matter = matters[spot.matter];
    var way: Way;
    way.smooth_way = true;
    var half = spot.normal;
    let is_rough = spot.rough >= MIRROR;
    var look: Look;
    if is_rough {
        look.normal = spot.normal;
        look.eye = eye;
        look.facing = max(dot(spot.normal, eye), 1e-3);
        look.alpha = square(spot.rough);
        half = visible_facet(frame(look.normal), vec2(look.alpha), eye, dice.yz);
        way.smooth_way = false;
    }
    let cosine = max(dot(half, eye), 1e-4);
    if matter.thin == 1u {
        let part = sheet_back(spot, cosine);
        let much = chance_of(part);
        let back = select(much, max(much, least), much > 0.0);
        way.back = part;
        let mirrored = reflect(-eye, half);
        way.likely = (dice.x < back) == (much > 0.5);
        if dice.x < back {
            way.along = mirrored;
            way.light = part / back;
        } else {
            way.along = select(-eye, mirrored - 2.0 * dot(mirrored, spot.normal) * spot.normal, is_rough);
            way.light = spot.colour * (1.0 - part) / (1.0 - back);
        }
        if (dot(way.along, spot.flat) > 0.0) != (dice.x < back) {
            way.light = Light(0.0);
        }
        return way;
    }
    let mean = select(1.0 / matter.bend, matter.bend, spot.front);
    var part = Light(fresnel(cosine, mean));
    if HAS_FILMS && spot.film > 0.0 && part.x < 1.0 {
        // It is the same from both sides. The formula wants the angle outside.
        let outer = select(sqrt(1.0 - (1.0 - cosine * cosine) * square(matter.bend)), cosine, spot.front);
        part = film_shine(spot.film, matter.film_bend, Light(matter.bend), outer);
    }
    let much = chance_of(part);
    let back = select(much, max(much, least), much > 0.0);
    way.back = part;
    way.likely = (dice.x < back) == (much > 0.5);
    if dice.x < back {
        way.along = reflect(-eye, half);
        way.light = part / back;
        if dot(way.along, spot.flat) <= 0.0 {
            way.light = Light(0.0);
        }
    } else {
        way.light = spot.colour * (1.0 - part) / (1.0 - back);
        var bend = matter.bend;
        if matter.spread > 0.0 {
            // The same number once more, as if it had been rolled again.
            var again = (dice.x - back) / (1.0 - back);
            if *hue == NONE && asks != EXACT {
                let ratio = select(1.0 / bend, bend, spot.front);
                let sine = (1.0 - cosine * cosine) / (ratio * ratio);
                let wide = matter.spread * (world.hues[0].x - world.hues[15].w);
                let part = wide / bend * sqrt(sine / max(1.0 - sine, 1e-4));
                let chance = clamp((part - blur - TOGETHER.x) / (TOGETHER.y - TOGETHER.x), 0.0, 1.0);
                again = select(-1.0, again / max(chance, 1e-6), again < chance);
            }
            if *hue == NONE && again >= 0.0 {
                way.light *= choose_hue(hue, again);
            }
            if *hue != NONE {
                bend += matter.spread * world.hues[*hue / 4u][*hue % 4u];
            }
        }
        let ratio = select(1.0 / bend, bend, spot.front);
        let under = 1.0 - (1.0 - cosine * cosine) / (ratio * ratio);
        if under <= 0.0 {
            // Only this wavelength can't get out.
            way.along = reflect(-eye, half);
            return way;
        }
        way.along = normalize(-eye / ratio + half * (cosine / ratio - sqrt(under)));
        if asks != PHOTON {
            way.light /= ratio * ratio;
        }
        if dot(way.along, spot.flat) >= 0.0 {
            way.light = Light(0.0);
        }
    }
    if is_rough {
        // What other facets hide on the way out.
        let c = abs(dot(spot.normal, way.along));
        let a = look.alpha * look.alpha;
        let out = 2.0 * c / max(c + sqrt(a + (1.0 - a) * c * c), 1e-6);
        let both = smith_both(look.facing, c, look.alpha);
        let first = 2.0 * look.facing / (look.facing + smith(look.facing, look.alpha));
        way.light *= select(out, min(both / max(first, 1e-6), 1.0), dice.x < back);
    }
    return way;
}

// Part of the facets that both directions see, on the same side.
fn smith_both(a: f32, b: f32, alpha: f32) -> f32 {
    return 2.0 * a * b / max(b * smith(a, alpha) + a * smith(b, alpha), 1e-6);
}

// What clear matter leaves of light after a distance inside it. NONE is air.
fn deep(matter: u32, distance: f32) -> Light {
    if matter == NONE {
        return Light(1.0);
    }
    return exp(-matters[matter].deep * distance);
}

// The clear matter that a ray is in, and what is around that, like water around a ball of glass. NONE is
// air. Nothing has more than two around it here.
const IN_AIR = vec2(NONE, NONE);

fn has_inside(thing: u32) -> bool {
    let matter = things[thing].matter;
    return matters[matter].thin == 0u && matters[matter].clear > 0.0 && things[thing].closed != 0u;
}

// What a place is in: what a ray from there leaves first.
fn clear_around(at: vec3<f32>) -> vec2<u32> {
    if world.depths == 0u {
        return IN_AIR;
    }
    // Up, but not along any edges.
    const UP = vec3(0.0132, 0.9998, 0.0171);
    let met = first_met_of(CLEAR, at, UP, 0.0, FAR);
    if met.distance < 0.0 || !has_inside(met.placed) || look_at(met, UP, 0.0).front {
        return IN_AIR;
    }
    return vec2(things[met.placed].matter, NONE);
}

// What is left of light on its way to what it met. A ray that meets the back of something was in it.
fn left_of(spot: Spot, inside: vec2<u32>) -> Light {
    return deep(select(inside.x, spot.matter, !spot.front && has_inside(spot.thing)), spot.distance);
}

// The same for where it goes from there.
fn inside_after(spot: Spot, along: vec3<f32>, inside: vec2<u32>) -> vec2<u32> {
    if !has_inside(spot.thing) {
        return inside;
    }
    let is_known = inside.x == spot.matter;
    if dot(along, spot.flat) < 0.0 {
        if spot.front {
            return vec2(spot.matter, inside.x);
        }
        return vec2(select(NONE, inside.y, is_known), NONE);
    }
    if spot.front {
        return inside;
    }
    return vec2(spot.matter, select(NONE, inside.y, is_known));
}
