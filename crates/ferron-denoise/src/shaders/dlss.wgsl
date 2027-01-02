// What DLSS wants besides what comes in, and the way back. The matrices lie in columns.

struct Settings {
    // From the colours of the light to ACEScg at the right exposure, and back.
    there: mat3x3<f32>,
    back: mat3x3<f32>,
    // From the colours of surfaces to ACEScg.
    surfaces: mat3x3<f32>,
    // Whether the alpha of the light is the part of it that may be noise.
    knows_noise: u32,
}

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var light_in: texture_2d<f32>;
@group(0) @binding(2) var diffuse_in: texture_2d<f32>;
@group(0) @binding(3) var specular_in: texture_2d<f32>;
@group(0) @binding(4) var motion_in: texture_2d<f32>;
@group(0) @binding(5) var light_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var diffuse_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var specular_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var depth_out: texture_storage_2d<r32float, write>;
@group(0) @binding(9) var calm_out: texture_storage_2d<r32float, write>;
// Of the picture before, or a single 0 if there is none: what DLSS made, the light of its sparks, the depth, and how calm
// it was.
@group(0) @binding(10) var old_made: texture_2d<f32>;
@group(0) @binding(11) var old_sparks: texture_2d<f32>;
@group(0) @binding(12) var old_depth: texture_2d<f32>;
@group(0) @binding(13) var old_calm: texture_2d<f32>;
// The light without sparks, with the part of all that may be noise. And that of the sparks of each tile, and below all of
// these, what each knows about it, as in `Rest`.
@group(0) @binding(14) var even_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(15) var sparks_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(16) var even: texture_2d<f32>;
@group(0) @binding(17) var sparks: texture_2d<f32>;
// Which part of the pixels were sparks around a place, for each part of a tile, for how many pictures it was in view,
// which part of what its tile has to give is usual there, and the logarithm of how bright sparks are, times the first one.
@group(0) @binding(18) var often_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(19) var old_often: texture_2d<f32>;
@group(0) @binding(20) var often: texture_2d<f32>;
// How bright the brightest pixel of each tile is, without what is there in every picture.
@group(0) @binding(21) var peaks_out: texture_storage_2d<r32float, write>;
@group(0) @binding(22) var peaks: texture_2d<f32>;

// Depth of the sky.
const FAR: f32 = 65504.0;

fn depth_at(pixel: vec2<i32>) -> f32 {
    return min(textureLoad(motion_in, pixel, 0).z, FAR);
}

fn most_of(light: vec3<f32>) -> f32 {
    return max(max(light.r, light.g), light.b);
}

// The light of a pixel, and which part of it may be noise. 1 looks white.
fn light_at(pixel: vec2<i32>) -> vec4<f32> {
    let last = vec2<i32>(textureDimensions(light_in)) - 1;
    let here = textureLoad(light_in, clamp(pixel, vec2(0), last), 0);
    return vec4(settings.there * sound(here.rgb), select(1.0, clamp(here.a, 0.0, 1.0), settings.knows_noise == 1u));
}

fn noise_at(pixel: vec2<i32>) -> vec3<f32> {
    let light = light_at(pixel);
    return light.rgb * light.a;
}

// Sparks
//
// Now and then, a ray finds something far brighter than most others from there do, such as the board right behind a neon
// tube. DLSS mostly ignores a single pixel like that. But fog blurs what is behind it, and hands what a single ray has found
// to up to five others. DLSS makes a dot of light out of them that is gone in the next picture. So no colour of a pixel may
// be more than a few times as bright as it was around there in the last picture that DLSS made. If one is, all of them get
// darker by the same factor. When only that one did, a place that lacked blue by chance lost more blue than others in the
// next picture, and so it stayed yellow for a second. There is no limit if many pixels next to it are about as bright,
// because then it is something to see. The light may also know which part of it is there in every picture, such as a neon
// tube in a window pane, which is only a pixel wide. That part has no limit, or its tile would glow around it.
//
// The light that this takes away is real. Without it, a dark street would lose the light of its lamps on the wet road. So
// each tile of the picture gives it back to its pixels, spread over some pictures. Most of it goes to what was bright in
// the last picture, and to where most sparks come from. But a tile only gives what is usual there, and not what a single ray
// brought: that made a blue spot on a yellow wall, or a glow on a black one, which took ten pictures to fade.
//
// Some light comes by few pixels all the time, though, such as that of a window that a ray hardly ever finds the way
// through. DLSS makes a clear window of it if one pixel in 20 has it, and tiles would only put a glow around it. So the
// limit holds where sparks are rare. Where they aren't, they may be as bright as they usually are. Without that, many weak
// sparks let the one through that is a hundred times brighter, and that was a dot of light on the front of a shop.

const TILE: u32 = 16u;          // as in `dlss/library.rs`
const PART: u32 = 4u;           // of a tile, also there
const LONELY: f32 = 4.0;        // times what was there
const NEARLY: f32 = 0.25;       // as bright as it
const MANY: u32 = 8u;           // of the 24 around it, as at a lamp that comes out from behind a wall
const DARKEST: f32 = 0.05;      // that is a limit, times what looks white
// What a tile gives back of a pixel, times what looks white. A single ray can bring thousands of times that, and to spread
// it would make the whole tile flash. It is less than one part in a hundred of the light.
const GIVEN: f32 = 30.0;
// Over how many pictures. With 32, the light went too far astray while the eye moves, because each picture blurs the tiles.
const SPREAD: f32 = 8.0;
// What a single picture brings counts as usual up to so many times what was. So a single spark isn't usual, but light that
// always comes by few pixels soon is. Without that, a place with such light would stay dark. It is at least the first of
// these, and grows faster up to the second one, which one hardly sees.
const UNUSUAL: f32 = 4.0;
const FASTER: f32 = 16.0;
const USUAL = vec2(0.0005, 0.02);
// Where nothing moves, up to so many. With 8, the image of a lamp that few rays find went on and off.
const RESTING: f32 = 64.0;
const NEW: f32 = 12.0;          // pictures, in which a place learns faster what is usual
const COUNTED: f32 = 32.0;      // pictures for how many pixels were sparks
const RARELY: f32 = 0.002;      // of the pixels are sparks, which is enough for twice the light of a tile
// What part of the pixels may be sparks: the limit holds up to the first one, and there is none from the second one on.
const OFTEN = vec2(0.03, 0.06);
const FIRST: f32 = 4.0;         // pictures that a new place seems to have had so many already, so it has no limit at first
const BRIGHTER: f32 = 8.0;      // times what sparks have where they aren't rare

// Where a pixel was in the picture before, in its own pixels.
fn place_before(pixel: vec2<i32>) -> vec2<f32> {
    return vec2<f32>(pixel) + 0.5 + textureLoad(motion_in, pixel, 0).xy;
}

// The same for the middle of a tile. Even half a pixel beside it, light would crawl from tile to tile.
fn tile_before(corner: vec2<u32>, wide: u32) -> vec2<f32> {
    let middle = corner + wide / 2u;
    return vec2<f32>(middle) + select(motion_of(middle), vec2(0.0), rests(middle));
}

// How a pixel has moved, or the last one in the picture if it is outside.
fn motion_of(pixel: vec2<u32>) -> vec2<f32> {
    return textureLoad(motion_in, vec2<i32>(min(pixel, textureDimensions(motion_in) - 1u)), 0).xy;
}

fn rests(pixel: vec2<u32>) -> bool {
    return all(abs(motion_of(pixel)) < vec2(0.05));
}

// Whether there is a picture before, and it shows that place.
fn is_known(place: vec2<f32>) -> bool {
    return textureDimensions(old_made).x > 1u && all(place >= vec2(0.0)) && all(place < vec2<f32>(textureDimensions(motion_in)));
}

// Where that is in the picture that DLSS made.
fn made_at(place: vec2<f32>) -> vec2<i32> {
    return vec2<i32>(place * vec2<f32>(textureDimensions(old_made)) / vec2<f32>(textureDimensions(motion_in)));
}

// The most that a pixel may have, if there is a limit.
fn limit_at(pixel: vec2<i32>, light: vec3<f32>, place: vec2<f32>) -> vec3<f32> {
    if most_of(light) <= DARKEST || !is_known(place) {
        return light;
    }
    let last = vec2<i32>(textureDimensions(old_made)) - 1;
    let at = made_at(place);
    var usual = vec3(0.0);
    for (var i = 0; i < 9; i++) {
        let to = 2 * vec2(i % 3 - 1, i / 3 - 1);
        usual = max(usual, textureLoad(old_made, clamp(at + to, vec2(0), last), 0).rgb);
    }
    let limit = max(LONELY * usual, vec3(DARKEST));
    let over = most_of(light / limit);
    if over <= 1.0 {
        return light;
    }
    var others = 0u;
    for (var i = 0; i < 25; i++) {
        let to = vec2(i % 5 - 2, i / 5 - 2);
        if any(to != vec2(0)) && most_of(noise_at(pixel + to) / limit) > NEARLY * over {
            others += 1u;
        }
    }
    return select(light / over, light, others >= MANY);
}

// The four tiles around a place in pixels, by how much each counts there.
struct Around {
    low: vec2<i32>,
    share: vec2<f32>,
    is_seen: bool,      // or it is far outside of the picture
}

fn around(tiles: texture_2d<f32>, wide: u32, place: vec2<f32>) -> Around {
    let at = place / f32(wide) - 0.5;
    let low = floor(at);
    // The edge of the picture cuts through tiles, so the middle of one may be beyond it.
    const BEYOND = f32(TILE / 2u);
    let is_seen = all(place >= vec2(-BEYOND)) && all(place <= vec2<f32>(textureDimensions(motion_in)) + BEYOND);
    return Around(vec2<i32>(low), at - low, is_seen);
}

fn weight_of(there: Around, i: i32) -> f32 {
    let weight = select(1.0 - there.share, there.share, vec2(i & 1, i >> 1u) == vec2(1));
    return select(0.0, weight.x * weight.y, there.is_seen);
}

fn tile_of(tiles: texture_2d<f32>, wide: u32, there: Around, i: i32) -> vec4<f32> {
    let last = vec2<i32>(min((textureDimensions(motion_in) - 1u) / wide, textureDimensions(tiles) - 1u));
    return textureLoad(tiles, clamp(there.low + vec2(i & 1, i >> 1u), vec2(0), last), 0);
}

// Which part of the pixels around a place in pixels were sparks, for how many pictures it was in view, which part of what
// tiles have to give is usual there, and how bright sparks are, as in `often_out`.
fn often_at(parts: texture_2d<f32>, place: vec2<f32>) -> vec4<f32> {
    let there = around(parts, PART, place);
    var sum = vec4(0.0);
    for (var i = 0; i < 4; i++) {
        sum += weight_of(there, i) * tile_of(parts, PART, there, i);
    }
    return sum;
}

// Which part of what one of the tiles has to give is usual in that tile. All parts of a tile know that. A place only takes
// what is usual there and here. Without the first, all of a single spark came over from the next tile and was a glow on a
// black wall. Without the second, the wall beside a window glows.
fn usual_of(parts: texture_2d<f32>, there: Around, i: i32) -> f32 {
    const WIDE = i32(TILE / PART);
    let last = (vec2<i32>(textureDimensions(parts)) - 1) / WIDE;
    return textureLoad(parts, clamp(there.low + vec2(i & 1, i >> 1u), vec2(0), last) * WIDE, 0).z;
}

// What tiles give back around a place in pixels: the mean for a pixel, and how many shares it has on average. `usual` is
// which part of it is usual at the place.
fn sparks_at(tiles: texture_2d<f32>, parts: texture_2d<f32>, place: vec2<f32>, usual: f32) -> vec4<f32> {
    let there = around(tiles, TILE, place);
    var sum = vec4(0.0);
    for (var i = 0; i < 4; i++) {
        let gives = min(usual_of(parts, there, i), usual);
        sum += weight_of(there, i) * vec4(vec3(gives), 1.0) * tile_of(tiles, TILE, there, i);
    }
    return sum;
}

// What a tile knows about its light: for how many pictures nothing has moved there, what usually comes in one, the square of
// that, and how much more or less has come lately. No pixel counts for more than GIVEN here.
struct Rest {
    pictures: f32,
    usual: f32,
    square: f32,
    more: f32,
}

// Where that is.
fn below(tile: vec2<u32>) -> vec2<u32> {
    return vec2(tile.x, tile.y + (textureDimensions(motion_in).y - 1u) / TILE + 1u);
}

// What the tile knew that was at a place in the picture before.
fn rest_of(place: vec2<f32>) -> Rest {
    let last = vec2<f32>((textureDimensions(motion_in) - 1u) / TILE);
    let tile = vec2<u32>(clamp(floor(place / f32(TILE)), vec2(0.0), last));
    let found = textureLoad(old_sparks, min(below(tile), textureDimensions(old_sparks) - 1u), 0);
    return Rest(found.x, found.y, found.z, found.w);
}

// How much light a single spark brings to a tile, where not all bring the same.
fn spark_of(rest: Rest) -> f32 {
    return max(rest.square - rest.usual * rest.usual, 1e-8) / max(rest.usual, 1e-6);
}

// How many sparks the tile remembers, or how many that are all alike would tell it as much.
fn sparks_of(rest: Rest) -> f32 {
    return max(rest.pictures, SPREAD) * rest.usual / spark_of(rest);
}

// What the tile knows after one more picture, in which so much came. If a lamp goes out, what was given back of it mustn't
// stay for a second. So this adds up what is missing, or is too much, except for half of what usually comes, in the spirit of
// Page 1954. If that is as much as some sparks bring, what was before hardly counts any more. By chance, there are some
// sparks too many more often than too few.
fn after(rest: Rest, came: f32) -> Rest {
    const MISSING = 4.5;
    const TOO_MANY = 10.0;
    if rest.pictures < SPREAD {
        return Rest(rest.pictures, rest.usual, rest.square, 0.0);
    }
    let differs = rest.more + came - rest.usual;
    let more = sign(differs) * max(abs(differs) - 0.5 * rest.usual, 0.0);
    let sparks = more / max(spark_of(rest), came);
    let is_new = smoothstep(1.0, 1.5, max(-sparks / MISSING, sparks / TOO_MANY));
    return Rest(mix(rest.pictures, SPREAD, is_new), rest.usual, rest.square, more);
}

// The most that the tile takes of a pixel: as many times more as it remembers longer, or what doesn't change it by much.
fn given_of(rest: Rest) -> f32 {
    const MUCH = 0.1;
    let pictures = max(rest.pictures, SPREAD);
    return clamp(MUCH * f32(TILE * TILE) * pictures * rest.usual, GIVEN * pictures / SPREAD, GIVEN * RESTING / SPREAD);
}

// How much of the limit there is at a place where so many of the pixels were sparks. There is none where nobody knows what
// was there before. So that place gets nothing from its tile either, or the edge of the picture would glow.
fn limited(often: vec4<f32>, place: vec2<f32>) -> f32 {
    return select(0.0, 1.0 - smoothstep(OFTEN.x, OFTEN.y, often.x), is_known(place) && often.y > 0.0);
}

// Which part of a spark the tile gets if there is so much of the limit. What the tile gives back has to follow the same
// curve, or there is too much light while a new place gets its limit.
fn taken(part: f32) -> f32 {
    const OVER = 100.0;     // times its limit, as sparks often are
    return 1.0 - pow(OVER, -part);
}

// Which part of this light is as bright as sparks usually are, for one that is so many times over its limit. `others` is the
// logarithm of how bright the others in its tile are. In a new place, nothing else tells how bright sparks are.
fn known_of(light: f32, over: f32, often: vec4<f32>, others: f32) -> f32 {
    return clamp(BRIGHTER * exp(max(often.w / max(often.x, 1e-4), others)) / light, 1.0 / over, 1.0);
}

// Whether sparks like this one are usual around a tile, by what the tiles there have in this picture: 0 if it is alone, and 1
// if many have something about as bright. On a wet road before a neon sign, one pixel in 800 may have half of the light, a
// hundred times as bright as white. Each of them looks like a ray that found a lamp by chance in a dark alley. But on the
// road, every third tile has one, and the one in the alley is the only one. So nobody needs to see the road for a second to
// know that the light belongs there. A single ray in fog can be in four tiles.
fn company_of(tile: vec2<i32>, light: f32) -> f32 {
    const FAR_OFF = 2;
    const ALONE = 3.0;
    const USUAL = 6.0;
    let last = vec2<i32>(textureDimensions(peaks)) - 1;
    var tiles = 0.0;
    for (var y = max(tile.y - FAR_OFF, 0); y <= min(tile.y + FAR_OFF, last.y); y++) {
        for (var x = max(tile.x - FAR_OFF, 0); x <= min(tile.x + FAR_OFF, last.x); x++) {
            tiles += select(0.0, 1.0, textureLoad(peaks, vec2(x, y), 0).x >= NEARLY * light);
        }
    }
    return saturate((tiles - ALONE) / (USUAL - ALONE));
}

var<workgroup> brightest: atomic<u32>;

@compute @workgroup_size(16, 16)
fn peak(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) tile: vec3<u32>,
    @builtin(local_invocation_index) number: u32) {
    if all(id.xy < textureDimensions(light_in)) {
        // Numbers above zero have the same order as their bits.
        atomicMax(&brightest, bitcast<u32>(max(most_of(noise_at(vec2<i32>(id.xy))), 0.0)));
    }
    workgroupBarrier();
    if number == 0u {
        textureStore(peaks_out, tile.xy, vec4(bitcast<f32>(atomicLoad(&brightest))));
    }
}

// A new place begins with the guess that many of its pixels are sparks. This is how much that still counts after so many
// pictures.
fn guess_of(pictures: f32) -> f32 {
    return FIRST / clamp(pictures, FIRST, COUNTED) * pow(1.0 - 1.0 / COUNTED, max(pictures - COUNTED, 0.0));
}

// How many times as many shares a place has as in the picture before, only because that guess counts less. The light of a
// tile must not change by that. It did, so what came into view was a fifth too dark for half a second.
//
// Both sides take the guess for what it should count, and not for what is left of it. Otherwise this is 0.85 for good where
// nothing sparkles. Then the light of a tile grows faster than it fades, and after some seconds there are white squares.
fn settles(often: vec4<f32>) -> f32 {
    let now = guess_of(often.y);
    let found = max(often.x - OFTEN.y * now, 0.0) / max(1.0 - now, 1e-3);
    let shares = 1.0 + mix(vec2(found), vec2(OFTEN.y), vec2(now, guess_of(often.y - 1.0))) / RARELY;
    return shares.x / shares.y;
}

// How many shares a pixel gets of the light of its tile. It gets more if it was brighter in the picture before, or a black
// thing would glow in front of a white wall. But a lamp mustn't get all that belongs to the wall next to it, so that counts
// up to what a surface can show in bright light, and only the part of it that may be noise. And it gets more where more
// sparks come from, because the wall around a bright window has none of its light.
fn shares_of(pixel: vec2<i32>, place: vec2<f32>, often: vec4<f32>, noise: f32) -> f32 {
    const LEAST = 0.02;
    const BRIGHT = 10.0;
    let shows = dot(textureLoad(diffuse_in, pixel, 0).rgb + textureLoad(specular_in, pixel, 0).rgb, vec3(1.0 / 3.0)) + LEAST;
    var bright = shows;
    if is_known(place) {
        let last = vec2<i32>(textureDimensions(old_made)) - 1;
        let old = clean(textureLoad(old_made, clamp(made_at(place), vec2(0), last), 0).rgb);
        bright = clamp(noise * dot(old, vec3(1.0 / 3.0)), 1e-3, max(BRIGHT * shows, 0.5));
    }
    return bright * (1.0 + often.x / RARELY);
}

// What each pixel of a tile gives, and whether it is a spark. And which part the tile takes, that times its shares, the
// logarithm of how bright it is if it is a spark, and what it gives for `Rest`.
var<workgroup> given: array<vec4<f32>, 256>;
var<workgroup> gets: array<vec4<f32>, 256>;
// Which part of what the tile has to give is usual there.
var<workgroup> usual: f32;
// The mean logarithm of how bright all sparks of the tile are but the brightest, which would count for itself.
var<workgroup> ordinary: f32;

@compute @workgroup_size(16, 16)
fn collect(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_id) own: vec3<u32>,
    @builtin(workgroup_id) tile: vec3<u32>, @builtin(local_invocation_index) number: u32) {
    let size = textureDimensions(light_in);
    let pixel = vec2<i32>(id.xy);
    var found = vec4(0.0);
    var light = vec3(0.0);
    var often_there = vec4(0.0);
    var part = 0.0;
    // How many times over the limit the light is.
    var over = 1.0;
    let tile_was = tile_before(tile.xy * TILE, TILE);
    var rest = rest_of(tile_was);
    given[number] = vec4(0.0);
    gets[number] = vec4(0.0);
    if all(id.xy < size) {
        found = light_at(pixel);
        light = found.rgb * found.a;
        let place = place_before(pixel);
        often_there = often_at(old_often, place);
        part = limited(often_there, place);
        let limit = limit_at(pixel, light, place);
        // Where the tile takes nothing, its light still has to know by how many shares it goes around.
        let takes = max(taken(part), 1e-6);
        gets[number] = vec4(takes, takes * shares_of(pixel, place, often_there, found.a), 0.0, 0.0);
        if any(limit < light) {
            over = most_of(light) / most_of(limit);
            gets[number].z = log(most_of(light));
            // A share of the light, and not a difference for each colour. The purest colours have less than nothing of others:
            // a blue ray that was cut to what a tile takes lost less green than it seemed to have, and was green light.
            let share = min(given_of(rest) / most_of(light), 1.0) - pow(over, -part);
            given[number] = vec4(max(light, vec3(0.0)) * max(share, 0.0), 1.0);
            gets[number].w = max(min(GIVEN, most_of(light)) - most_of(light) * pow(over, -part), 0.0);
        }
    }
    workgroupBarrier();
    if number == 0u {
        var sum = vec2(0.0);
        var most = log(DARKEST);
        for (var i = 0u; i < TILE * TILE; i++) {
            if given[i].w == 1.0 {
                sum += vec2(gets[i].z, 1.0);
                most = max(most, gets[i].z);
            }
        }
        ordinary = select(log(DARKEST), (sum.x - most) / (sum.y - 1.0), sum.y > 1.0);
    }
    workgroupBarrier();
    if all(id.xy < size) {
        // With half of the limit, a spark that is a hundred times too bright is ten times too bright, and not fifty. And where
        // there is no limit, it can be as bright as sparks usually are, here or around. The tile doesn't get the rest, because
        // it couldn't give that to anyone there.
        var keeps = light;
        if over > 1.0 {
            let alone = 1.0 - company_of(vec2<i32>(tile.xy), most_of(light));
            keeps *= pow(over, -part) * pow(known_of(most_of(light), over, often_there, ordinary), alone * (1.0 - part));
        }
        textureStore(even_out, pixel, vec4(clean(found.rgb - light + keeps), found.a));
        // A shader can write to no more than four textures on every device, and `prepare` has those.
        textureStore(depth_out, pixel, vec4(depth_at(pixel)));
    }
    workgroupBarrier();
    if number == 0u {
        var sum = vec3(0.0);
        var all = vec3(0.0);
        for (var i = 0u; i < TILE * TILE; i++) {
            sum += given[i].rgb;
            all += gets[i].xyw;
        }
        let shares = all.y / max(all.x, 1e-6);
        // While the eye moves, a tile takes over something of those next to it. That is by how many shares each has, or
        // the light of a bright one would end up on the dark road beside it.
        let there = around(old_sparks, TILE, tile_was);
        let known = often_at(old_often, tile_was);
        let alike = shares / settles(known);
        // While it doesn't, there is nothing to take over, and the light mustn't grow with the shares of what it lights up.
        let still = rests(tile.xy * TILE + TILE / 2u);
        var before = vec3(0.0);
        var was = 0.0;
        for (var i = 0; i < 4; i++) {
            let old = tile_of(old_sparks, TILE, there, i);
            let brings = weight_of(there, i) * old.rgb * select(min(alike / max(old.a, 1e-6), 2.0), 1.0, still);
            before += brings;
            was += min(usual_of(old_often, there, i), known.z) * most_of(brings);
        }
        // For each pixel that has a limit. So nothing is lost or counts twice while that changes.
        const LEAST = 8.0;
        let mean = sum / max(all.x, LEAST);
        let came = all.z / max(all.x, LEAST);
        let in_view = max(known.y - FIRST, 0.0);
        rest.pictures = select(0.0, min(rest.pictures + 1.0, min(in_view, RESTING)), still);
        rest = after(rest, came);
        let pictures = max(rest.pictures, clamp(in_view, 1.0, SPREAD));
        let gives = clean(mix(before, mean, 1.0 / pictures));
        textureStore(sparks_out, tile.xy, vec4(gives, shares));
        let faster = FASTER * max(was, USUAL.x);
        let most = max(UNUSUAL * was, min(faster, USUAL.y));
        let brought = most_of(mean);
        let now = mix(was, min(brought, most), 1.0 / pictures);
        rest.usual = mix(rest.usual, came, 1.0 / pictures);
        rest.square = mix(rest.square, came * came, 1.0 / pictures);
        textureStore(sparks_out, below(tile.xy), vec4(rest.pictures, rest.usual, rest.square, rest.more));
        usual = min(now / max(most_of(gives), 1e-6), 1.0);
        // And all of it is where the tile remembers enough sparks to know how much light they bring.
        if in_view > SPREAD {
            usual = max(usual, smoothstep(3.0, 10.0, sparks_of(rest)));
        }
        // In a new place, what two pictures in a row bring is usual, too, or it would be too dark at first.
        if known.y < NEW {
            usual = max(usual, min(brought, most_of(before)) / max(max(brought, most_of(before)), 1e-6));
        }
    }
    workgroupBarrier();
    let corner = tile.xy * TILE + own.xy * PART;
    if all(own.xy < vec2(TILE / PART)) && all(corner < size) {
        var found = vec2(0.0);
        for (var i = 0u; i < PART * PART; i++) {
            let at = own.xy * PART + vec2(i % PART, i / PART);
            let pixel = at.y * TILE + at.x;
            found += vec2(given[pixel].w, gets[pixel].z);
        }
        let place = tile_before(corner, PART);
        // Where nobody knows what was there, nothing is a spark, so that picture doesn't count.
        var often = vec4(OFTEN.y, FIRST, usual, OFTEN.y * log(DARKEST));
        if is_known(place) {
            let before = often_at(old_often, place);
            often.y = min(before.y + 1.0, 4.0 * COUNTED);
            let now = mix(before.xw, found / f32(PART * PART), 1.0 / max(rest.pictures, min(often.y, COUNTED)));
            often.x = now.x;
            often.w = now.y;
        }
        textureStore(often_out, corner / PART, often);
    }
}

// How little DLSS follows what changes in a pixel, from 0 for as it likes to -1, which is as low as NVIDIA's guide goes.
// While the eye moves, it follows noise, and patches flicker. But where something has just moved away, such as a lamp in
// front of a wall, it has to forget that at once, or the lamp gets a tail. So places begin at 0, and get calmer from
// picture to picture as long as nothing in front of them moves away.
fn calm_at(pixel: vec2<i32>, depth: f32) -> f32 {
    const CALMER = 0.0625;
    const SIDE = 5;
    // The sky has clouds, and nothing tells how those move.
    if depth == FAR {
        return 0.0;
    }
    let motion = textureLoad(motion_in, pixel, 0);
    let last = vec2<i32>(textureDimensions(motion_in)) - 1;
    let at = vec2<i32>(floor(vec2<f32>(pixel) + 0.5 + motion.xy));
    if any(at < vec2(0)) || any(at > last) {
        return 0.0;
    }
    // The nearest thing around it now and before.
    var now = depth;
    var before = FAR;
    for (var i = 0; i < SIDE * SIDE; i++) {
        let to = vec2(i % SIDE, i / SIDE) - SIDE / 2;
        now = min(now, textureLoad(motion_in, clamp(pixel + to, vec2(0), last), 0).z);
        before = min(before, textureLoad(old_depth, clamp(at + to, vec2(0), last), 0).x);
    }
    if before < 0.95 * (now + motion.w) || before > 1.05 * (depth + motion.w) {
        return 0.0;
    }
    return max(textureLoad(old_calm, at, 0).x - CALMER, -1.0);
}

@compute @workgroup_size(8, 8)
fn prepare(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(motion_in)) {
        return;
    }
    let pixel = vec2<i32>(id.xy);
    let middle = vec2<f32>(pixel) + 0.5;
    let often_there = often_at(often, middle);
    let known = textureLoad(even, pixel, 0);
    let place = place_before(pixel);
    let shares = shares_of(pixel, place, often_there, known.a);
    let back = sparks_at(sparks, often, middle, often_there.z);
    let light = known.rgb + back.rgb * taken(limited(often_there, place)) * shares / max(back.a, 1e-6);
    let depth = depth_at(pixel);
    // NVIDIA's guide asks for grey where there is only sky.
    let diffuse = select(textureLoad(diffuse_in, pixel, 0).rgb, vec3(0.5), depth == FAR);
    let specular = textureLoad(specular_in, pixel, 0).rgb;
    textureStore(light_out, pixel, vec4(clean(light), 1.0));
    textureStore(diffuse_out, pixel, vec4(settings.surfaces * diffuse, 1.0));
    textureStore(specular_out, pixel, vec4(settings.surfaces * specular, 1.0));
    textureStore(calm_out, pixel, vec4(calm_at(pixel, depth)));
}

@compute @workgroup_size(8, 8)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = id.xy;
    if any(pixel >= textureDimensions(light_in)) {
        return;
    }
    let light = settings.back * clean(textureLoad(light_in, pixel, 0).rgb);
    textureStore(light_out, pixel, vec4(clean(light), 1.0));
}
