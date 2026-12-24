// What the shaders for surfaces share. Needs the dimension prelude of ferron-gpu in front.
//
// In 2D there is a single layer of nodes along z.

struct Field {
    lower: vec4<f32>,      // the first node
    low_walls: vec4<f32>,  // walls towards lower coordinates, far away if there are none
    high_walls: vec4<f32>,
    nodes: vec4<u32>,      // nodes along each axis, and all of them
    bricks: vec4<u32>,     // the same for bricks
    step: f32,             // distance between nodes
    spacing: f32,          // distance between particles at rest
    ahead: f32,
    overlap: f32,          // how far matter reaches into walls and solids
    fullness: f32,         // what one particle adds to the nodes around it
    most: f32,             // the fullest a node can be
    cut: f32,              // the largest distance
    ball: f32,             // radius of the ball around a stray particle
    narrow: f32,           // widths of the two smooth fields
    wide: f32,
    kind_bits: u32,        // where a label has the kind
    kinds: u32,            // one bit for each kind that belongs to the surface
    count: u32,            // particles
    solids: u32,
    reach: u32,            // how many bricks away a blur can look
    pad: u32,
}

// A box with round edges.
struct Solid {
    place: vec3<f32>,
    radius: f32,
    turn: vec4<f32>,
    half: vec3<f32>,
    pad: f32,
}

// Nodes are handled in bricks of 64.
const BRICK: vec3<u32> = select(vec3(4u), vec3(8u, 8u, 1u), DIM == 2u);

// Flags of a brick.
const TOUCHED: u32 = 1u; // particles add to its nodes
const EDGE: u32 = 2u;    // a part of what is around its nodes is wall or solid
const FULL: u32 = 4u;    // full of matter, without walls or solids
const MIXED: u32 = 8u;   // neither it and all bricks around it are full, nor are all empty
const DONE: u32 = 16u;   // gets distances
const BEFORE_Y: u32 = 32u;
const BEFORE_X: u32 = 64u;

// Lists of bricks, one after the other in one buffer, and the size of the work for each.
const JOIN_LIST: u32 = 0u;
const DONE_LIST: u32 = 1u;
const Y_LIST: u32 = 2u;
const X_LIST: u32 = 3u;

// 32 solids for each number.
const NEAR_WORDS: u32 = 8u;

// Whole numbers for a fullness of 1 and for a length of one node distance.
const WHOLE: f32 = 65536.0;

// Stands for a distance that nobody knows, deep inside of something solid.
const UNKNOWN: f32 = 1e9;

// Fields end this many widths away from the surface.
const FAR: f32 = 2.2;

// What there is about a node in the narrow field: the distance, and how much of what is around it
// lies in something solid.
fn narrow_pair(field: Field, stored: u32) -> vec2<f32> {
    let pair = unpack2x16snorm(stored);
    return vec2(select(pair.x * FAR * field.narrow, UNKNOWN, pair.y > ALL), pair.y);
}

// Where more than this lies in something solid, the rest says nothing.
const ALL: f32 = 0.998;

fn node_index(field: Field, at: vec3<u32>) -> u32 {
    return at.x + field.nodes.x * (at.y + field.nodes.y * at.z);
}

fn brick_index(field: Field, at: vec3<u32>) -> u32 {
    return at.x + field.bricks.x * (at.y + field.bricks.y * at.z);
}

fn brick_at(field: Field, index: u32) -> vec3<u32> {
    let row = index / field.bricks.x;
    return vec3(index % field.bricks.x, row % field.bricks.y, row / field.bricks.y);
}

// Where thread `i` of 64 is in a brick.
fn in_brick(i: u32) -> vec3<u32> {
    return vec3(i % BRICK.x, i / BRICK.x % BRICK.y, i / (BRICK.x * BRICK.y));
}

fn place_of(field: Field, at: vec3<u32>) -> vec3<f32> {
    return field.lower.xyz + vec3<f32>(at) * field.step;
}

fn distance_to(solid: Solid, place: vec3<f32>) -> f32 {
    let away = place - solid.place;
    let side = 2.0 * cross(-solid.turn.xyz, away);
    let at = away + solid.turn.w * side + cross(-solid.turn.xyz, side);
    var q = abs(at) - solid.half;
    if DIM == 2u {
        q.z = -1e30;
    }
    return length(max(q, vec3(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - solid.radius;
}

// How much of what is around a node lies on the outer side of something flat, for a node that is
// `d` node distances away from it. The same weights as for particles.
fn share(d: f32) -> f32 {
    let far = min(abs(d), 1.5);
    let rest = 1.5 - far;
    let outside = select(1.0 - rest * rest * rest / 6.0, 0.5 + 0.75 * far - far * far * far / 3.0,
        far < 0.5);
    return select(outside, 1.0 - outside, d < 0.0);
}
