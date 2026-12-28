// Walk down a tree of boxes, the closer side first.

struct Branch {
    low: vec3<f32>,
    first: u32,         // the first of two branches, or the first part of a leaf
    high: vec3<f32>,
    count: u32,         // of parts in a leaf, or 0
}

@group(RAYS_GROUP) @binding(1) var<storage, read> rays_branches: array<Branch>;
@group(RAYS_GROUP) @binding(2) var<storage, read> rays_order: array<u32>;

const RAYS_NEVER = 3.4e38;

// Where a ray enters a box, or RAYS_NEVER.
fn rays_enter(branch: u32, start: vec3<f32>, slope: vec3<f32>, nearest: f32, furthest: f32) -> f32 {
    let a = (rays_branches[branch].low - start) * slope;
    let b = (rays_branches[branch].high - start) * slope;
    let low = min(a, b);
    let high = max(a, b);
    let enter = max(max(low.x, low.y), max(low.z, nearest));
    // Rounding in the products can be wrong by a few last digits.
    let leave = min(min(high.x, high.y), min(high.z, furthest)) * 1.0000004;
    return select(RAYS_NEVER, enter, enter <= leave);
}

// One over each part of a direction, without infinities.
fn rays_slope(along: vec3<f32>) -> vec3<f32> {
    let least = vec3(1e-20);
    let safe = select(along, select(least, -least, along < vec3(0.0)), abs(along) < least);
    return 1.0 / safe;
}

fn rays_in_form(met: ptr<function, Met>, placed: u32, start: vec3<f32>, along: vec3<f32>,
                nearest: f32, furthest: f32, any: bool) {
    let ray = ray_in_form(placed, start, along);
    let slope = rays_slope(ray.along);
    let root = rays_root(placed);
    let parts = rays_parts(placed);
    let copies = rays_copies();
    var waiting: array<u32, RAYS_DEEPEST>;
    var where_from: array<f32, RAYS_DEEPEST>;
    var left = 0u;
    var branch = root;
    if rays_enter(root, ray.start, slope, nearest, rays_reach(met, furthest)) == RAYS_NEVER {
        return;
    }
    // Each round looks at another branch.
    let most = arrayLength(&rays_branches);
    for (var round = 0u; round < most; round++) {
        let first = rays_branches[branch].first;
        let count = rays_branches[branch].count;
        if count == 0u {
            let reach = rays_reach(met, furthest);
            let a = root + first;
            let enter_a = rays_enter(a, ray.start, slope, nearest, reach);
            let enter_b = rays_enter(a + 1u, ray.start, slope, nearest, reach);
            let b_first = enter_b < enter_a;
            let close = min(enter_a, enter_b);
            let far = max(enter_a, enter_b);
            if close < RAYS_NEVER {
                branch = select(a, a + 1u, b_first);
                if far < RAYS_NEVER {
                    waiting[left] = select(a + 1u, a, b_first);
                    where_from[left] = far;
                    left++;
                }
                continue;
            }
        } else {
            for (var i = 0u; i < count; i++) {
                let at = parts + first + i;
                rays_try(met, placed, copies + at, at, ray, nearest, furthest);
            }
            if any && (*met).distance >= 0.0 {
                return;
            }
        }
        // Go on with what is waiting, if it isn't behind what was met.
        var found = false;
        for (var tried = 0u; tried < RAYS_DEEPEST; tried++) {
            if left == 0u {
                break;
            }
            left--;
            if where_from[left] <= rays_reach(met, furthest) {
                branch = waiting[left];
                found = true;
                break;
            }
        }
        if !found {
            return;
        }
    }
}

fn rays_search(kinds: u32, start: vec3<f32>, along: vec3<f32>, nearest: f32, furthest: f32, any: bool) -> Met {
    var met = Met(-1.0, 0u, 0u, vec2(0.0));
    if RAYS_SINGLE {
        rays_in_form(&met, 0u, start, along, nearest, furthest, any);
        return met;
    }
    let slope = rays_slope(along);
    var waiting: array<u32, RAYS_DEEPEST>;
    var left = 0u;
    if rays_enter(0u, start, slope, nearest, furthest) < RAYS_NEVER {
        waiting[0] = 0u;
        left = 1u;
    }
    let most = arrayLength(&rays_branches);
    for (var round = 0u; round < most; round++) {
        if left == 0u {
            break;
        }
        left--;
        let branch = waiting[left];
        let reach = rays_reach(&met, furthest);
        if rays_enter(branch, start, slope, nearest, reach) == RAYS_NEVER {
            continue;
        }
        let first = rays_branches[branch].first;
        let count = rays_branches[branch].count;
        if count == 0u {
            let enter_a = rays_enter(first, start, slope, nearest, reach);
            let enter_b = rays_enter(first + 1u, start, slope, nearest, reach);
            let b_first = u32(enter_b < enter_a);
            if max(enter_a, enter_b) < RAYS_NEVER {
                waiting[left] = first + 1u - b_first;
                left++;
            }
            if min(enter_a, enter_b) < RAYS_NEVER {
                waiting[left] = first + b_first;
                left++;
            }
            continue;
        }
        for (var i = 0u; i < count; i++) {
            let placed = rays_order[first + i];
            if (rays_kinds(placed) & kinds) == 0u {
                continue;
            }
            rays_in_form(&met, placed, start, along, nearest, furthest, any);
            if any && met.distance >= 0.0 {
                return met;
            }
        }
    }
    return met;
}
