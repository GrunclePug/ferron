//! Tables that are ready to use. Parts that their numbers are about have a name, and so have all
//! detectors.

use super::{Kind, Pair, Part, Table, When};

/// The surface of a mirror that sends light from the left up, and from below to the right.
const UP: u8 = 2;
/// The other way: light from the left goes down, and from below to the left.
const DOWN: u8 = 6;

fn detector(efficiency: f64) -> Kind {
    Kind::Detector {
        efficiency,
        dark: 0.0,
    }
}

const HALF: Kind = Kind::Splitter { reflects: 0.5 };

fn mirror(at: [i32; 2], turn: u8) -> Part {
    Part::new(at, Kind::Mirror).turned(turn)
}

/// The interferometer of Mach and Zehnder without a source and without its second splitter. The
/// phase is in the upper way.
fn two_ways(table: &mut Table, [x, y]: [i32; 2], [wide, high]: [i32; 2]) {
    table.put(Part::new([x, y], HALF).turned(UP));
    table.put(mirror([x + wide, y], UP));
    table.put(mirror([x, y + high], UP));
    let phase = Kind::Phase { angle: 0.0 };
    table.put(Part::new([x + wide / 2, y + high], phase).named("phase"));
}

/// One photon at a time through the interferometer of Mach and Zehnder. The chance for A is
/// `cos²(phase / 2)`, and B gets the rest.
pub fn one_photon() -> Table {
    let mut table = Table::new([24, 14]);
    table.put(Part::new([1, 3], Kind::Photon { angle: 0.0 }).named("source"));
    two_ways(&mut table, [5, 3], [12, 6]);
    table.put(Part::new([17, 9], HALF).turned(UP).named("last"));
    table.put(Part::new([21, 9], detector(0.9)).named("A"));
    table.put(Part::new([17, 12], detector(0.9)).named("B"));
    table
}

/// The same, but a coin decides about the last splitter when the photon is already inside
/// (Wheeler's idea, built by Jacques and others in 2007). Heads, and the splitter isn't there.
pub fn delayed_choice() -> Table {
    let mut table = one_photon();
    if let Some(last) = table.named("last") {
        table.parts[last].other = Some((Kind::Gap, When::Coin(0)));
    }
    table
}

/// A photon of a pair goes through an interferometer that marks its way in the polarisation of its
/// partner. The partner is measured later. A coin decides how: tails asks for the way, heads
/// makes that impossible to know.
pub fn eraser() -> Table {
    let mut table = Table::new([25, 15]);
    let pair = Kind::Crystal {
        pair: Pair::Same(0.0),
        apart: 4,
        gain: 0.0,
    };
    table.put(Part::new([8, 3], pair).named("source"));
    // Upright light goes the upper way, and is turned there to be like the other.
    table.put(Part::new([11, 3], Kind::PolarisingSplitter).turned(UP));
    table.put(mirror([19, 3], UP));
    table.put(mirror([11, 9], UP));
    table.put(Part::new([13, 9], Kind::HalfWave { angle: 45.0 }));
    table.put(Part::new([16, 9], Kind::Phase { angle: 0.0 }).named("phase"));
    table.put(Part::new([19, 9], HALF).turned(UP));
    table.put(Part::new([23, 9], detector(0.9)).named("A"));
    table.put(Part::new([19, 12], detector(0.9)).named("B"));
    // The partner takes a longer way.
    table.put(mirror([1, 3], DOWN));
    table.put(mirror([1, 12], UP));
    let choice = Part::new([4, 12], Kind::HalfWave { angle: 0.0 }).named("choice");
    table.put(choice.or(Kind::HalfWave { angle: 22.5 }, When::Coin(0)));
    table.put(Part::new([7, 12], Kind::PolarisingSplitter).turned(DOWN));
    table.put(Part::new([10, 12], detector(0.9)).named("C"));
    table.put(Part::new([7, 9], detector(0.9)).named("D"));
    table
}

/// Two photons meet at a splitter (Hong, Ou and Mandel, 1987). They always leave together if
/// nothing tells them apart. With one late by `x` lengths, both detectors click with a chance of
/// `(1 - exp(-x²)) / 2`.
pub fn dip() -> Table {
    let mut table = Table::new([22, 14]);
    let pair = Kind::Crystal {
        pair: Pair::Plain,
        apart: 2,
        gain: 0.0,
    };
    table.put(Part::new([4, 2], pair).named("source"));
    table.put(mirror([14, 2], UP));
    table.put(mirror([4, 8], UP));
    table.put(Part::new([9, 8], Kind::Delay { length: 0.0 }).named("delay"));
    table.put(Part::new([14, 8], HALF).turned(UP));
    table.put(Part::new([19, 8], detector(0.9)).named("A"));
    table.put(Part::new([14, 12], detector(0.9)).named("B"));
    table
}

/// A test of Bell's inequality as Clauser, Horne, Shimony and Holt wrote it. Each side throws a
/// coin for one of two angles: 0° or 45° on the left, and 22.5° or 67.5° on the right. A and C
/// click for light along the angle, B and D for light across.
pub fn bell() -> Table {
    let mut table = Table::new([25, 11]);
    let pair = Kind::Crystal {
        pair: Pair::Same(0.0),
        apart: 4,
        gain: 0.0,
    };
    table.put(Part::new([12, 4], pair).turned(8).named("source"));
    // A plate at half the angle turns light along that angle into light along the table.
    let plate = |at, name, [first, second]: [f64; 2]| {
        let [first, second] = [first, second].map(|angle| Kind::HalfWave { angle: angle / 2.0 });
        (name, Part::new(at, first).named(name), second)
    };
    let sides = [
        (plate([7, 4], "left", [0.0, 45.0]), 0),
        (plate([17, 4], "right", [22.5, 67.5]), 1),
    ];
    for ((_, part, second), coin) in sides {
        table.put(part.or(second, When::Coin(coin)));
    }
    table.put(Part::new([4, 4], Kind::PolarisingSplitter).turned(DOWN));
    table.put(Part::new([20, 4], Kind::PolarisingSplitter).turned(UP));
    table.put(Part::new([1, 4], detector(0.9)).named("A"));
    table.put(Part::new([4, 7], detector(0.9)).named("B"));
    table.put(Part::new([23, 4], detector(0.9)).named("C"));
    table.put(Part::new([20, 7], detector(0.9)).named("D"));
    table
}

/// A bomb that goes off when a single photon hits it, in one way of an interferometer in which B
/// never clicks (Elitzur and Vaidman, 1993). A coin makes it a dud. Each click of B is a
/// working bomb that no photon was seen at.
pub fn bomb() -> Table {
    let mut table = one_photon();
    let bomb = Part::new([11, 9], Kind::Bomb { live: true }).named("bomb");
    table.put(bomb.or(Kind::Bomb { live: false }, When::Coin(0)));
    for name in ["A", "B"] {
        if let Some(part) = table.named(name) {
            table.parts[part].kind = detector(1.0);
        }
    }
    table
}

/// The same bomb in the upper way of many splitters in a row that each let little through
/// (Kwiat and others, 1995). A photon that starts below stays below with a chance of
/// `cos(pi / 2n)` to the power of `2n` if the bomb works, and always leaves above if not. `rounds`
/// is from 2 to 6.
pub fn many_bombs(rounds: u8) -> Table {
    let rounds = i32::from(rounds.clamp(2, 6));
    let mut table = Table::new([4 * rounds + 6, 11]);
    let middle = 5;
    table.put(
        Part::new([1, middle - 2], Kind::Photon { angle: 0.0 })
            .turned(2)
            .named("source"),
    );
    let leaks = libm::sin(std::f64::consts::FRAC_PI_2 / f64::from(rounds));
    let splitter = Kind::Splitter {
        reflects: 1.0 - leaks * leaks,
    };
    for round in 0..rounds {
        let x = 3 + 4 * round;
        table.put(Part::new([x, middle], splitter));
        if round + 1 < rounds {
            table.put(mirror([x + 2, middle + 2], 0));
            table.put(mirror([x + 2, middle - 2], 0));
            let bomb = Part::new([x + 1, middle + 1], Kind::Bomb { live: true });
            table.put(bomb.or(Kind::Bomb { live: false }, When::Coin(0)));
        }
    }
    let last = 3 + 4 * (rounds - 1);
    table.put(Part::new([last + 2, middle - 2], detector(1.0)).named("B"));
    table.put(Part::new([last + 2, middle + 2], detector(1.0)).named("A"));
    table
}

/// Something that sorts photons by polarisation in one of two ways. Tails: along +45° or -45°.
/// Heads: whether light goes around in circles to one side or to the other.
fn sorter(
    table: &mut Table,
    [plate, splitter, plus, minus]: [[i32; 2]; 4],
    turn: u8,
    names: [&'static str; 2],
    coin: u8,
) {
    let plate = Part::new(plate, Kind::HalfWave { angle: 22.5 });
    table.put(plate.or(Kind::QuarterWave { angle: 45.0 }, When::Coin(coin)));
    table.put(Part::new(splitter, Kind::PolarisingSplitter).turned(turn));
    table.put(Part::new(plus, detector(0.9)).named(names[0]));
    table.put(Part::new(minus, detector(0.9)).named(names[1]));
}

/// Three photons after Greenberger, Horne and Zeilinger, made from two pairs by a splitter and a
/// fourth photon that says when it worked. Each of the three is measured in one of two ways, as
/// a coin says. A, C and E stand for plus, and B, D and F for minus.
pub fn ghz() -> Table {
    let mut table = Table::new([22, 15]);
    let pair = |apart| Kind::Crystal {
        pair: Pair::Same(0.0),
        apart,
        gain: 0.0,
    };
    // Both reach the splitter in the middle at the same time.
    table.put(Part::new([7, 7], pair(4)).named("source"));
    table.put(Part::new([12, 2], pair(6)).turned(4));
    table.put(Part::new([12, 7], Kind::PolarisingSplitter).turned(UP));
    // The photon that says when.
    table.put(Part::new([4, 7], Kind::HalfWave { angle: 22.5 }));
    table.put(Part::new([2, 7], Kind::PolarisingSplitter).turned(DOWN));
    table.put(Part::new([0, 7], detector(0.9)).named("T"));
    table.put(Part::new([2, 10], Kind::Stop));
    sorter(
        &mut table,
        [[12, 9], [12, 11], [12, 13], [9, 11]],
        DOWN,
        ["A", "B"],
        0,
    );
    sorter(
        &mut table,
        [[15, 7], [17, 7], [20, 7], [17, 10]],
        UP,
        ["C", "D"],
        1,
    );
    sorter(
        &mut table,
        [[15, 2], [17, 2], [20, 2], [17, 5]],
        UP,
        ["E", "F"],
        2,
    );
    table
}

/// Teleportation of a polarisation (Bennett and others, 1993; Bouwmeester and others, 1997). The
/// photon from the source meets one of a pair. Four detectors tell two of the four possible results
/// apart. If it is the second one, a plate in the way of the partner mirrors the
/// polarisation. A plate at half the angle of the source then turns it back along the table, so
/// that E clicks if it arrived, and F if not.
pub fn teleport(angle: f64) -> Table {
    let mut table = Table::new([26, 15]);
    table.put(Part::new([3, 8], Kind::Photon { angle }).named("source"));
    let pair = Kind::Crystal {
        pair: Pair::Opposite(180.0),
        apart: 6,
        gain: 0.0,
    };
    table.put(Part::new([8, 3], pair).turned(4));
    table.put(Part::new([8, 8], HALF).turned(UP));
    table.put(Part::new([11, 8], Kind::PolarisingSplitter).turned(UP));
    let [a, b, c, d] = [
        ([14, 8], "A"),
        ([11, 10], "B"),
        ([8, 13], "C"),
        ([5, 11], "D"),
    ]
    .map(|(at, name)| table.put(Part::new(at, detector(0.9)).named(name)));
    table.put(Part::new([8, 11], Kind::PolarisingSplitter).turned(DOWN));
    // The partner goes around, so that the news is there before it.
    table.put(mirror([24, 3], UP));
    table.put(mirror([24, 12], DOWN));
    let when = When::Clicks {
        watched: vec![a, b, c, d],
        sets: vec![vec![a, b], vec![c, d]],
    };
    let plate = Part::new([21, 12], Kind::Gap).named("news");
    table.put(plate.or(Kind::HalfWave { angle: 0.0 }, when));
    let check = Kind::HalfWave { angle: angle / 2.0 };
    table.put(Part::new([19, 12], check).named("check"));
    table.put(Part::new([17, 12], Kind::PolarisingSplitter).turned(UP));
    table.put(Part::new([14, 12], detector(0.9)).named("E"));
    table.put(Part::new([17, 9], detector(0.9)).named("F"));
    table
}

/// Four photons through sixteen splitters. How they come out is given by permanents, which take a
/// normal computer longer and longer with more photons (Aaronson and Arkhipov, 2011).
pub fn boson_sampler() -> Table {
    let mut table = Table::new([22, 17]);
    let columns = [8, 11, 14, 17];
    let rows = [4, 7, 10, 13];
    // Any numbers will do. These are without a pattern.
    let shares = [0.42, 0.61, 0.35, 0.55, 0.68, 0.47, 0.52, 0.39];
    let phases = [40.0, 310.0, 135.0, 220.0, 85.0, 265.0, 175.0];
    for (i, x) in columns.into_iter().enumerate() {
        for (j, y) in rows.into_iter().enumerate() {
            let number = 4 * i + j;
            let reflects = shares[number * 3 % 8];
            table.put(Part::new([x, y], Kind::Splitter { reflects }).turned(UP));
            if i + j < 6 {
                let angle = phases[number * 5 % 7];
                table.put(Part::new([x + 1, y], Kind::Phase { angle }));
            }
        }
    }
    // All ways from a source to a splitter are as long as those of the others.
    let photon = Kind::Photon { angle: 0.0 };
    for (at, turn) in [([7, 4], 0), ([4, 7], 0), ([8, 3], 4), ([11, 0], 4)] {
        table.put(Part::new(at, photon).turned(turn));
    }
    let names = ["A", "B", "C", "D", "E", "F", "G", "H"];
    let ends = rows.map(|y| [20, y]).into_iter();
    let ends = ends.chain(columns.map(|x| [x, 16]));
    for (at, name) in ends.zip(names) {
        table.put(Part::new(at, detector(0.9)).named(name));
    }
    table
}
