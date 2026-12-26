"""Write neutrons.txt, the tables for neutrons of ferron-radiation. Needs NumPy.

    python3 -I neutrons.py ENDF > neutrons.txt

ENDF is a folder with files of ENDF/B-VIII.0 from https://www.nndc.bnl.gov/endf-b8.0/download.html:
n-001_H_001.endf, n-005_B_010.endf, n-005_B_011.endf, n-006_C_012.endf and n-008_O_016.endf, and
tsl-HinH2O.endf, how the hydrogen of water moves (Marquez Damian, Granada and Malaspina 2014).

Curves keep only the points they need: straight lines between them, on logarithmic scales, stay within
TOLERANCE of all points that were there.
"""

import re
import sys

import numpy as np

TOLERANCE = 0.005
HIGHEST = 1.0e7  # eV
KT = 8.617333262e-5 * 293.6  # eV
ROOM = 0.0253  # eV
ANGLES = 20  # equally likely parts of the cosine, for a fast neutron
TURNS = 8  # and for a slow one
PARTS = 48  # parts of the energy after a hit, of any size
SLOW = np.geomspace(5e-4, 4.0, 56)  # eV


def number(text):
    text = text.strip()
    if not text:
        return 0.0
    short = re.match(r"^([+-]?\d*\.?\d+)([+-]\d+)$", text)
    return float(short[1] + "e" + short[2]) if short else float(text)


class Section:
    """One table of a file in the format ENDF-6."""

    def __init__(self, path, file, section):
        key = f"{file:2}{section:3}"
        self.rows = [line[:66] for line in open(path, errors="ignore") if line[70:75] == key]
        self.at = 0

    def head(self):
        self.at += 1
        row = self.rows[self.at - 1].ljust(66)
        return [number(row[i : i + 11]) for i in range(0, 66, 11)]

    def numbers(self, count):
        rows = -(-count // 6)
        found = [
            number(row[i : i + 11])
            for row in self.rows[self.at : self.at + rows]
            for i in range(0, 66, 11)
        ]
        self.at += rows
        return found[:count]

    def table(self):
        head = self.head()
        ways = self.numbers(2 * int(head[4]))
        flat = np.array(self.numbers(2 * int(head[5])))
        return head, ways, flat[::2], flat[1::2]


def curve(path, section):
    """A cross section by energy, with straight lines between its points, or nothing."""
    table = Section(path, 3, section)
    if not table.rows:
        return None
    table.head()
    head, ways, x, y = table.table()
    if any(way not in (2, 5) for way in ways[1::2]):
        raise ValueError(f"{path} {section}: lines of kind {ways}")
    return head[1], x, y


def thin(x, y):
    """Leave out points that a line between others comes close enough to, on logarithmic scales."""
    good = (y > 1e-8) & (x > 0)
    x, y = np.log(x[good]), np.log(y[good])
    keep, at = [0], 0
    while at < len(x) - 1:
        reach, step = at + 1, 1
        while at + step < len(x):
            far = at + step
            if x[far] > x[at]:
                inside = y[at] + (y[far] - y[at]) * (x[at:far] - x[at]) / (x[far] - x[at])
                if np.any(np.abs(inside - y[at:far]) > TOLERANCE):
                    break
                reach = far
            step += 1
        keep.append(reach)
        at = reach
    return np.exp(x[keep]), np.exp(y[keep])


def together(curves):
    """The sum of some curves."""
    curves = [c for c in curves if c is not None]
    if not curves:
        return None
    x = np.unique(np.concatenate([c[1] for c in curves]))
    return x, sum(np.interp(x, c[1], c[2], left=0.0) for c in curves)


def angles(path):
    """Where equally likely parts of the cosine end, seen from the middle of the masses, by energy."""
    section = Section(path, 4, 2)
    kind = section.head()
    if section.head()[3] != 2:
        raise ValueError("angles are not seen from the middle of the masses")
    found, cos = [], np.linspace(-1, 1, 2001)
    parts = np.linspace(0, 1, ANGLES + 1)

    def add(energy, chance):
        chance = np.maximum(chance, 0)
        below = np.concatenate([[0], np.cumsum((chance[1:] + chance[:-1]) / 2)])
        found.append((energy, np.interp(parts, below / below[-1], cos)))

    if kind[3] in (1, 3):
        head = section.head()
        section.numbers(2 * int(head[4]))
        for _ in range(int(head[5])):
            one = section.head()
            some = [1.0, *section.numbers(int(one[4]))]
            terms = [(2 * i + 1) / 2 * a for i, a in enumerate(some)]
            add(one[1], np.polynomial.legendre.legval(cos, terms))
    if kind[3] in (2, 3):
        head = section.head()
        section.numbers(2 * int(head[4]))
        for _ in range(int(head[5])):
            one, _, x, y = section.table()
            add(one[1], np.interp(cos, x, y))
    # From one energy to the next, the parts move along straight lines.
    kept, at = [found[0]], 0
    while at < len(found) - 1 and found[at][0] < HIGHEST:
        reach = at + 1
        for far in range(at + 2, len(found)):
            (e0, a), (e1, b) = found[at], found[far]
            if e1 == e0 or any(
                np.max(np.abs(a + (b - a) * (e - e0) / (e1 - e0) - m)) > 0.03
                for e, m in found[at + 1 : far]
            ):
                break
            reach = far
        at = reach
        kept.append(found[at])
    return kept


def bends(x, y):
    """Choose points of a curve from 0 to 1, so that lines between them stay close to it."""

    def off(a, b):
        inside = y[a:b]
        line = y[a] + (y[b] - y[a]) * (x[a:b] - x[a]) / (x[b] - x[a])
        # The ends count more, and no part may be too large.
        missed = np.abs(line - inside) / np.sqrt(inside * (1 - inside) + 1e-7)
        return missed + (y[b] - y[a] > 0.07) * np.minimum(inside - y[a], y[b] - inside)

    kept = [0, len(x) - 1]
    gaps = [(off(*kept), *kept)]
    while len(kept) <= PARTS:
        worst = max(range(len(gaps)), key=lambda i: gaps[i][0].max())
        found, a, b = gaps.pop(worst)
        middle = a + int(found.argmax())
        kept.append(middle)
        gaps += [(off(a, middle), a, middle), (off(middle, b), middle, b)]
    return sorted(kept)


class Water:
    """How hydrogen in water at 293.6 K takes hits of slow neutrons."""

    def __init__(self, path):
        section = Section(path, 7, 4)
        section.head()
        head = section.head()
        constants = section.numbers(int(head[4]))
        self.free, self.ratio = constants[0], constants[2]
        head = section.head()
        section.numbers(2 * int(head[4]))
        count = int(head[5])
        self.beta, self.log = np.zeros(count), []
        for i in range(count):
            head, _, alpha, first = section.table()
            tables, warmth = [first], [head[0]]
            self.beta[i] = head[1]
            for _ in range(int(head[2])):
                one = section.head()
                warmth.append(one[0])
                tables.append(np.array(section.numbers(int(one[4]))))
            self.alpha = alpha
            self.log.append(tables[warmth.index(293.6)])
        with np.errstate(divide="ignore"):
            self.log = np.log(np.array(self.log))
        _, _, warmth, effective = section.table()
        self.effective = float(effective[list(warmth).index(293.6)])

    def scatter(self, alpha, beta):
        """S(alpha, beta), for one beta. Where the table has nothing, the short collision time."""
        beta = abs(beta)
        a, b = alpha * KT / ROOM, beta * KT / ROOM
        row = min(max(int(np.searchsorted(self.beta, b)) - 1, 0), len(self.beta) - 2)
        share = (b - self.beta[row]) / (self.beta[row + 1] - self.beta[row])
        with np.errstate(invalid="ignore"):
            values = [np.interp(a, self.alpha, self.log[row + i]) for i in (0, 1)]
            table = np.exp(values[0] * (1 - share) + values[1] * share)
        width = alpha * self.effective / 293.6
        short = np.exp(-((alpha - beta) ** 2) / (4 * width) - beta / 2) / np.sqrt(4 * np.pi * width)
        # At first, S grows with alpha.
        table *= np.minimum(a / self.alpha[0], 1)
        return np.where(np.isfinite(table) & (table > 0) & (a <= self.alpha[-1]), table, short)

    def hits(self, energy):
        """Cross section [barn] for one energy, energies after a hit, and cosines for each."""
        # Close to no change, energies have to be close together.
        near = np.concatenate([[0], np.geomspace(1e-7, 14.0, 700)])
        after = np.unique(np.concatenate([energy - near, energy + near, energy * np.linspace(0, 1, 300)]))
        after = after[(after > 0) & (after < energy + 14.0)]
        parts = np.linspace(0, 1, 241)
        weight = np.zeros(len(after))
        cosines = np.zeros((len(after), len(parts)))
        bound = self.free * ((self.ratio + 1) / self.ratio) ** 2
        for i, out in enumerate(after):
            ends = [(np.sqrt(energy) - np.sqrt(out)) ** 2, (np.sqrt(energy) + np.sqrt(out)) ** 2]
            alpha = np.array(ends) / (self.ratio * KT)
            first = max(alpha[0], 1e-9)
            x = np.linspace(np.sqrt(first), np.sqrt(alpha[1]), 500) ** 2
            x = np.unique(np.concatenate([x, np.geomspace(first, alpha[1], 500)[1:-1]]))
            beta = (out - energy) / KT
            s = self.scatter(x, beta)
            below = np.concatenate([[0], np.cumsum((s[1:] + s[:-1]) / 2 * np.diff(x))])
            # d alpha is 2 sqrt(E E') / (A k T) d cosine, and the turn around makes 2 pi.
            weight[i] = bound / (4 * energy) * self.ratio * np.exp(-beta / 2) * below[-1]
            back = np.interp(parts, below / below[-1], x)
            cosines[i] = (energy + out - back * self.ratio * KT) / (2 * np.sqrt(energy * out))
        grown = (weight[1:] + weight[:-1]) / 2 * np.diff(after)
        below = np.concatenate([[0], np.cumsum(grown)])
        total = below[-1]
        slowed = float(np.sum((after[1:] + after[:-1]) / 2 * grown) / total)
        most = int(np.searchsorted(below / total, 1 - 1e-5))
        x = np.concatenate([[0], after[: most + 1]])
        y = np.concatenate([[0], below[: most + 1] / below[most]])
        kept = bends(x, y)
        ends, edges = y[kept], x[kept]
        turns = []
        for low, high in zip(edges, edges[1:]):
            inside = np.linspace(low, high, 9)
            rows = np.array([[np.interp(e, after, cosines[:, k]) for k in range(len(parts))] for e in inside])
            heights = np.interp(inside, after, weight)
            order = np.argsort(rows.ravel())
            much = np.repeat(heights, len(parts))[order]
            much = np.cumsum(much) - much / 2
            much /= much[-1]
            cos = rows.ravel()[order]
            turn = np.interp(np.linspace(0, 1, TURNS + 1), much, cos)
            # So do the first and the last part of the cosine.
            turn[0] = 2 * cos[much <= 1 / TURNS].mean() - turn[1]
            turn[-1] = 2 * cos[much >= 1 - 1 / TURNS].mean() - turn[-2]
            turns.append(turn)
        ahead = np.trapezoid(cosines, parts, axis=1)
        ahead = float(np.sum((ahead[1:] + ahead[:-1]) / 2 * grown) / total)
        return total / 2, ends, edges, np.clip(turns, -1, 1), slowed, ahead


def short(value, digits=4):
    text = f"{value:.{digits}g}"
    return re.sub(r"e([+-])0*", lambda m: "e" + m[1].replace("+", ""), text)


def show(kind, table):
    if table is None:
        return
    x, y = thin(table[0], table[1])
    points = list(zip(x, y))[: x.searchsorted(HIGHEST) + 1]
    if len(points) > 1:
        print(kind, *(f"{short(a, 6)}:{short(b)}" for a, b in points))


def main():
    folder = sys.argv[1]
    print("# How neutrons hit nuclei, for ferron-radiation, written by neutrons.py, which says how.")
    print("# n: number of the element, weight of the nucleus in neutrons, share of its atoms. Chances per")
    print("# atom, energy [eV] and barn: s elastic, c caught, with the energy of the gamma rays [MeV] in")
    print("# front, v broken, with what it sets free [MeV] in front, l left behind in a level, with its")
    print("# energy [MeV] in front. a: energy [eV], then where equally likely parts of the cosine")
    print("# end, seen from the middle of the masses. w: what the hydrogen in water moves like, as a gas")
    print("# [K]. t: energy [eV] of a slow neutron that hits hydrogen in water at 293.6 K, barn, then how")
    print("# likely it has less than some energy after that, and the energy [eV]. u: between each two of")
    print(f"# them, where {TURNS} equally likely parts of the cosine end.")
    for z, share, name in [(1, 1.0, "001_H_001"), (5, 0.199, "005_B_010"), (5, 0.801, "005_B_011"),
                           (6, 1.0, "006_C_012"), (8, 1.0, "008_O_016")]:
        path = f"{folder}/n-{name}.endf"
        weight = Section(path, 3, 2).head()[1]
        print(f"n {z} {weight:.6g} {share}")
        show("s", curve(path, 2)[1:])
        caught = curve(path, 102)
        q = Section(path, 3, 102)
        q.head()
        show(f"c {q.head()[1] * 1e-6:.4g}", caught[1:])
        broken = [curve(path, section) for section in range(103, 118)]
        largest = max((c for c in broken if c is not None), key=lambda c: c[2][c[1] <= HIGHEST].max(initial=0),
                      default=None)
        if largest is not None:
            show(f"v {largest[0] * 1e-6:.4g}", together(broken))
        for section in range(51, 91):
            level = curve(path, section)
            if level is not None and level[2][level[1] <= HIGHEST].max(initial=0) > 1e-3:
                show(f"l {-level[0] * 1e-6:.4g}", level[1:])
        for energy, ends in angles(path):
            if energy >= 1e3 or energy == 1e-5:
                print("a", short(energy, 6), *(short(v, 3) for v in ends[1:-1]))
    water = Water(f"{folder}/tsl-HinH2O.endf")
    print("w", short(water.effective, 5))
    for energy in SLOW:
        total, ends, edges, turns, slowed, ahead = water.hits(energy)
        points = (f"{short(chance, 5)}:{short(e, 6)}" for chance, e in zip(ends, edges))
        print("t", short(energy, 5), short(total), *points)
        print("u", *(short(v, 3) for v in turns.ravel()))
        middle = np.sum((edges[1:] + edges[:-1]) / 2 * np.diff(ends))
        across = np.sum(((turns[:, 1:] + turns[:, :-1]) / 2).mean(axis=1) * np.diff(ends))
        print(f"{energy:.5f} eV: {total:.2f} barn, energy after {slowed:.5f} ({middle:.5f}),"
              f" cosine {ahead:.4f} ({across:.4f})", file=sys.stderr)


main()
