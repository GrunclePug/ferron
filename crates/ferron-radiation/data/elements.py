"""Write elements.txt, the tables of ferron-radiation.

    python3 -I elements.py XRAYDB ELECTRONS > elements.txt

XRAYDB is the folder data_sources of https://github.com/xraypy/XrayDB, whose copies of EPDL97 and of
the tables of Elam, Ravel and Sieber are dedicated to the public (CC0 1.0). ELECTRONS is the folder of
the electro-atomic part of ENDF/B-VIII.0 (EEDL), from https://www.nndc.bnl.gov/endf-b8.0/download.html.

Every table keeps only the points it needs: straight lines between them, on logarithmic scales, stay
within TOLERANCE of all points that were there.
"""

import glob
import math
import re
import sys

TOLERANCE = 0.008
LOWEST = 1e-3  # MeV
SHARES = (0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95)


def number(text):
    text = text.strip()
    if not text:
        return 0.0
    short = re.match(r"^([+-]?\d*\.?\d+)([+-]\d+)$", text)
    return float(short[1] + "e" + short[2]) if short else float(text)


def between(table, x):
    for (x0, y0), (x1, y1) in zip(table, table[1:]):
        if x0 <= x <= x1 and x1 > x0:
            if min(x0, y0, y1) <= 0:
                return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
            return y0 * (y1 / y0) ** (math.log(x / x0) / math.log(x1 / x0))
    return table[-1][1]


def thin(table):
    """Leave out points that a line between others comes close enough to."""
    kept = [table[0]]
    at = 0
    while at < len(table) - 1:
        reach = at + 1
        for far in range(at + 2, len(table)):
            ends = [table[at], table[far]]
            if table[at][0] == table[at + 1][0] or min(ends[0][1], ends[0][0]) <= 0:
                break
            inside = table[at + 1 : far]
            if any(abs(between(ends, x) / y - 1) > TOLERANCE for x, y in inside if y > 0):
                break
            reach = far
        at = reach
        kept.append(table[at])
    return kept


def from_lowest(table):
    if table[0][0] >= LOWEST:
        return table
    return [(LOWEST, between(table, LOWEST))] + [p for p in table if p[0] > LOWEST]


def photons(path):
    """The tables of EPDL97 in the format ENDL, as {element: (weight, {kind: table})}."""
    elements = {}
    wanted = {(71, 0, 0): "r", (72, 0, 0): "c", (73, 0, 0): "p", (74, 0, 0): "n", (75, 0, 0): "t",
              (93, 941, 0): "f", (93, 942, 0): "s"}
    with open(path) as file:
        while head := file.readline():
            kind = file.readline()
            z = int(head[:6]) // 1000
            key = (int(kind[:2]), int(kind[2:5]), int(kind[5:8]))
            shell = number(kind[21:32])
            table = []
            for line in file:
                if line.strip() == "1":
                    break
                table.append((number(line[:11]), number(line[11:22])))
            if z <= 92:
                weight, tables = elements.setdefault(z, (number(head[13:24]), {}))
                if key in wanted and shell == 0.0:
                    tables[wanted[key]] = table
    return elements


def lines(path):
    """The K shell of each element: edge, yield, jump, and lines with their shares."""
    shells, z, inside = {}, 0, False
    for line in open(path):
        words = line.split()
        if line.startswith("Element"):
            z = int(words[2])
        elif line.startswith("Edge"):
            inside = words[1] == "K"
            if inside:
                shells[z] = ([float(w) for w in words[2:5]], [])
        elif inside and re.match(r"^\s+K-", line):
            shells[z][1].append((float(words[2]), float(words[3])))
    return shells


class Section:
    """One table of a file in the format ENDF-6."""

    def __init__(self, path, file, section):
        self.rows = [
            [number(line[i : i + 11]) for i in range(0, 66, 11)]
            for line in open(path, errors="ignore")
            if line[70:75].split() == [str(file), str(section)] or line[70:75] == f"{file:2}{section:3}"
        ]
        self.at = 0

    def head(self):
        self.at += 1
        return self.rows[self.at - 1]

    def numbers(self, count):
        rows = -(-count // 6)
        found = [v for row in self.rows[self.at : self.at + rows] for v in row]
        self.at += rows
        return found[:count]

    def table(self):
        head = self.head()
        self.numbers(2 * int(head[4]))
        flat = self.numbers(2 * int(head[5]))
        return head, list(zip(flat[::2], flat[1::2]))


def braking(path):
    """What electrons lose to light [MeV barn], and the shape of its spectrum at some energies."""
    section = Section(path, 23, 527)
    section.head()
    _, chance = section.table()
    section = Section(path, 26, 527)
    shapes = []
    for _ in range(int(section.head()[4])):
        head, _ = section.table()
        if head[3] == 1:
            both = section.head()
            section.numbers(2 * int(both[4]))
            for _ in range(int(both[5])):
                one = section.head()
                flat = section.numbers(int(one[4]))
                shapes.append((one[1], list(zip(flat[::2], flat[1::2]))))
        else:
            _, loss = section.table()
    total = [(e * 1e-6, between(chance, e) * mean * 1e-6) for e, mean in loss if e >= 900.0]
    spectra = []
    for energy, shape in shapes:
        if energy < 1000.0 and energy != max(e for e, _ in shapes if e < 1000.0):
            continue
        first = max(1e-5, 3 * shape[0][0] / energy)
        values = [between(shape, max(share, first) * energy) * max(share, first) for share in SHARES]
        values.append(max(0.0, shape[-1][1]) if shape[-1][0] >= 0.99 * energy else 0.0)
        nodes = (*SHARES, 1.0)
        whole = sum((b + a) / 2 * (y - x) for a, b, x, y in zip(values, values[1:], nodes, nodes[1:]))
        spectra.append((energy * 1e-6, [v / whole for v in values]))
    return total, spectra


def freeing(path):
    """How likely an electron frees one from the K shell [barn]."""
    section = Section(path, 23, 534)
    section.head()
    _, chance = section.table()
    return [(e * 1e-6, c) for e, c in chance if c > 0]


def short(value):
    text = f"{value:.4g}"
    return re.sub(r"e([+-])0*", lambda m: "e" + m[1].replace("+", ""), text)


def main():
    library = photons(sys.argv[1] + "/epdl97.dat")
    shells = lines(sys.argv[1] + "/elam.dat")
    print("# Elements 1 to 92 for ferron-radiation, written by elements.py, which says how.")
    print("# e: number, weight. k: K edge [keV], its yield of light, the jump of the edge, then lines with")
    print("# energy [keV] and share. Chances per atom, energy [MeV] and barn: r coherent, c incoherent,")
    print("# p photoelectric, n pairs at the nucleus, t pairs at electrons. By momentum, sin(half the angle)")
    print("# over the wavelength [1/cm]: f form factor, s incoherent scattering function. b: what an")
    print("# electron loses to light, energy [MeV] and MeV barn. x: energy [MeV], and the shape of the")
    print(f"# spectrum (energy times number, whole 1) at shares {', '.join(map(str, SHARES))} and 1. i: energy")
    print("# [MeV] and barn for an electron that frees one from the K shell.")
    for z, (weight, tables) in sorted(library.items()):
        print(f"e {z} {weight:.6g}")
        if z in shells:
            (edge, light, jump), found = shells[z]
            found = sorted(found, key=lambda line: -line[1])[:5]
            whole = sum(share for _, share in found) or 1.0
            parts = [short(edge / 1000), short(light), short(jump)]
            parts += [f"{short(e / 1000)}:{short(share / whole)}" for e, share in sorted(found)]
            print("k", *parts)
        for kind in "rcpnt":
            most = max(y for _, y in tables[kind])
            # Pairs are very rare just above their threshold.
            table = [p for p in tables[kind] if p[1] > (3e-5 * most if kind in "nt" else 0)]
            table = from_lowest(table) if kind in "rcp" else table
            print(kind, *(f"{short(x)}:{short(y)}" for x, y in thin(table)))
        for kind in "fs":
            table = [p for p in tables[kind] if 1e5 <= p[0] <= 1e10 and p[1] > 0]
            print(kind, *(f"{short(x)}:{short(y)}" for x, y in thin(table)))
        path = glob.glob(f"{sys.argv[2]}/e-{z:03}_*")[0]
        total, spectra = braking(path)
        print("b", *(f"{short(x)}:{short(y)}" for x, y in thin(from_lowest(total))))
        for energy, shape in spectra:
            print("x", short(energy), *(f"{v:.3g}" for v in shape))
        table = [p for p in freeing(path) if p[1] > 1e-6]
        print("i", *(f"{short(x)}:{short(y)}" for x, y in thin(table)))


main()
