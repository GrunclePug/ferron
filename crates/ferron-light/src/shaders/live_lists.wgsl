// Lists of pixels for the next step of `live_see.wgsl` and `live_gather.wgsl`.

// How many pixels are in four lists, and some other numbers. Then the lists: two for rays, which take turns, one for
// questions, or before that for pixels behind glass, and one for rays that ended in haze.
@group(0) @binding(18) var<storage, read_write> lists: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> groups: array<u32>;

const QUESTIONS = 2u;
const IN_HAZE = 3u;
// Rounds of questions so far, how many pixels are in the list at work if it isn't one of the first two, and how many of
// them have been taken.
const ROUND = 4u;
const AT_WORK = 5u;
const TAKEN = 6u;
const LISTS = 7u;
const SHARED = 2u;          // pixels for each thread that takes more than one

fn list_start(list: u32) -> u32 {
    return LISTS + list * live.width * live.height;
}

fn put(list: u32, number: u32) {
    atomicStore(&lists[list_start(list) + atomicAdd(&lists[list], 1u)], number);
}

// Take the next pixel of a list. Returns whether there was one.
fn take_next(list: u32, count: u32, number: ptr<function, u32>) -> bool {
    let next = atomicAdd(&lists[TAKEN], 1u);
    if next >= count {
        return false;
    }
    *number = atomicLoad(&lists[list_start(list) + next]);
    return true;
}

// Work for threads that take pixels until none are left. So a dispatch can also have fewer of them.
fn share_rays(count: u32) {
    atomicStore(&lists[TAKEN], 0u);
    groups[6] = min((count + SHARED * 64u - 1u) / (SHARED * 64u), 65535u);
    groups[7] = 1u;
    groups[8] = 1u;
}

fn hand_out(list: u32) {
    let count = atomicExchange(&lists[list], 0u);
    atomicStore(&lists[AT_WORK], count);
    share_rays(count);
}
