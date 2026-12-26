"""Chooses the four bands of light in `src/bands.rs`, and compares them with whole spectra.

    python bands.py            the numbers in `bands.rs`, and how far colours are off
    python bands.py 60 7       look for better ones for 60 seconds, with 7 as the start of the dice

It needs numpy. 700 surfaces have smooth spectra with colours from Rec. 709 (Jakob and Hanika 2019).
Light from ten kinds of lamps falls on one, two or three of them in a row, 260 times each. The colour
that comes out is compared with that of the whole spectra from 380 to 730 nm by CIEDE2000, where 1 is
the smallest difference that one can see. Lamps and single surfaces in daylight have their exact colour
in each of the ways, so only what light does between them counts.
"""

import sys
import time

import numpy as np

KNOTS, SOFT = [473.1, 497.1, 604.5, 622.4], 0.37

dice = np.random.default_rng(1)
at = np.arange(380, 731, 5.0)


# --- The eye (Wyman and others 2013) and daylight (CIE D65).
def lobe(centre, left, right):
    return np.exp(-0.5 * ((at - centre) * np.where(at < centre, left, right)) ** 2)


EYE = np.stack([
    0.362 * lobe(442.0, 0.0624, 0.0374) + 1.056 * lobe(599.8, 0.0264, 0.0323)
    - 0.065 * lobe(501.1, 0.0490, 0.0382),
    0.821 * lobe(568.8, 0.0213, 0.0247) + 0.286 * lobe(530.9, 0.0613, 0.0322),
    1.217 * lobe(437.0, 0.0845, 0.0278) + 0.681 * lobe(459.0, 0.0385, 0.0725),
])
DAYLIGHT = np.interp(at, np.arange(380, 731, 10), [
    49.9755, 54.6482, 82.7549, 91.486, 93.4318, 86.6823, 104.865, 117.008, 117.812, 114.861,
    115.923, 108.811, 109.354, 107.802, 104.79, 107.689, 104.405, 104.046, 100, 96.3342, 95.788,
    88.6856, 90.0062, 89.5991, 87.6987, 83.2886, 83.6992, 80.0268, 80.2146, 82.2778, 78.2842,
    69.7213, 71.6091, 74.349, 61.604, 69.8856,
])
DAYLIGHT = DAYLIGHT / (EYE[1] @ DAYLIGHT)


# --- Lamps, all equally bright.
def hot(kelvins):
    metres = at * 1e-9
    return 1 / (metres**5 * (np.exp(1.4387769e-2 / (metres * kelvins)) - 1))


def peak(centre, width):
    return np.exp(-0.5 * ((at - centre) / width) ** 2)


LAMPS = {
    "candle": hot(1900),
    "bulb": hot(2700),
    "halogen": hot(3200),
    "sun": hot(5800),
    "sky": hot(12000),
    "warm LED": 0.35 * peak(450, 9) + peak(600, 50),
    "cool LED": peak(450, 9) + 0.9 * peak(555, 50),
    "fluorescent": 0.5 * peak(436, 3) + 1.2 * peak(544, 4) + 1.1 * peak(611, 4)
    + 0.35 * peak(488, 8) + 0.3 * peak(585, 6) + 0.05,
    "sodium": peak(589, 4) + 0.12 * peak(569, 4) + 0.12 * peak(616, 4) + 0.05 * peak(498, 4),
    "RGB LED": peak(465, 10) + 0.8 * peak(525, 15) + peak(630, 9),
}
LAMPS = {name: lamp / (EYE[1] @ lamp) for name, lamp in LAMPS.items()}


# --- Colour spaces, with the white of the daylight above.
def space(primaries):
    ends = np.array([[x / y, 1, (1 - x - y) / y] for x, y in primaries]).T
    return ends * np.linalg.solve(ends, EYE @ DAYLIGHT)


REC709 = space([(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)])
REC2020 = space([(0.708, 0.292), (0.170, 0.797), (0.131, 0.046)])


# --- Surfaces.
def surface(colour):
    """A smooth spectrum with this colour in daylight, and how far it is off."""
    along = (at - 555) / 175.0
    powers = np.stack([along * along, along, np.ones_like(along)])
    mean = colour.mean()
    parts = np.array([0.0, 0.0, (mean - 0.5) / np.sqrt(max(mean * (1 - mean), 1e-4))])
    for _ in range(40):
        u = parts @ powers
        spectrum = 0.5 + u / (2 * np.sqrt(1 + u * u))
        off = np.linalg.solve(REC709, EYE @ (spectrum * DAYLIGHT)) - colour
        if np.abs(off).max() < 1e-6:
            break
        slope = np.linalg.solve(REC709, (EYE * (DAYLIGHT / (2 * (1 + u * u) ** 1.5))) @ powers.T)
        step = np.linalg.lstsq(slope + 1e-9 * np.eye(3), off, rcond=None)[0]
        parts -= step * min(1, 3 / max(np.abs(step).max(), 1e-9))
    return spectrum, np.abs(off).max()


COLOURS, SURFACES = [], []
while len(SURFACES) < 700:
    if dice.random() < 0.5:
        colour = dice.uniform(0.03, 0.9, 3)
    else:
        colour = np.clip(dice.uniform(0.1, 0.85) * (1 + dice.normal(0, 0.25, 3)), 0.02, 0.93)
    spectrum, off = surface(colour)
    if off < 1e-4:
        COLOURS.append(colour)
        SURFACES.append(spectrum)
COLOURS, SURFACES = np.array(COLOURS), np.array(SURFACES)

ROWS = [dice.integers(0, len(SURFACES), (260, bounces)) for bounces in (1, 2, 3)]
TRUTH = {
    (name, bounces): (np.prod(SURFACES[row], 1) * lamp) @ EYE.T
    for name, lamp in LAMPS.items()
    for bounces, row in enumerate(ROWS)
}


# --- How different two colours look (CIEDE2000).
def lab(seen, white):
    part = np.maximum(seen / white, 0)
    f = np.where(part > 216 / 24389, np.cbrt(part), (24389 / 27 * part + 16) / 116)
    return np.stack([
        116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])
    ], -1)


def difference(one, other):
    (l1, a1, b1), (l2, a2, b2) = one.T, other.T
    chroma = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    more = 1.5 - 0.5 * np.sqrt(chroma**7 / (chroma**7 + 25.0**7))
    a1, a2 = a1 * more, a2 * more
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1)) % 360, np.degrees(np.arctan2(b2, a2)) % 360
    grey = c1 * c2 == 0
    turn = np.where(grey, 0, (h2 - h1 + 180) % 360 - 180)
    dl, dc = l2 - l1, c2 - c1
    dh = 2 * np.sqrt(c1 * c2) * np.sin(np.radians(turn / 2))
    l, c = (l1 + l2) / 2, (c1 + c2) / 2
    h = np.where(np.abs(h1 - h2) <= 180, (h1 + h2) / 2, (h1 + h2 + 360) / 2)
    h = np.where(grey, h1 + h2, h)
    t = (1 - 0.17 * np.cos(np.radians(h - 30)) + 0.24 * np.cos(np.radians(2 * h))
         + 0.32 * np.cos(np.radians(3 * h + 6)) - 0.2 * np.cos(np.radians(4 * h - 63)))
    sl = 1 + 0.015 * (l - 50) ** 2 / np.sqrt(20 + (l - 50) ** 2)
    sc, sh = 1 + 0.045 * c, 1 + 0.015 * c * t
    rt = (-2 * np.sqrt(c**7 / (c**7 + 25.0**7))
          * np.sin(np.radians(60 * np.exp(-(((h - 275) / 25) ** 2)))))
    return np.sqrt((dl / sl) ** 2 + (dc / sc) ** 2 + (dh / sh) ** 2 + rt * dc / sc * dh / sh)


def errors(lamp_of, surfaces, to_eye):
    """How far colours are off for each lamp and number of surfaces."""
    found = {}
    for name, lamp in LAMPS.items():
        light, white = lamp_of(lamp), EYE @ lamp
        for bounces, row in enumerate(ROWS):
            true = TRUTH[name, bounces]
            # As if the eye got used to less light after more surfaces.
            brighter = TRUTH[name, 0][:, 1].mean() / true[:, 1].mean()
            seen = (np.prod(surfaces[row], 1) * light) @ to_eye.T
            found[name, bounces] = difference(lab(true * brighter, white), lab(seen * brighter, white))
    return found


def flat(found):
    return np.concatenate(list(found.values()))


def three_colours(matrix):
    back = np.linalg.inv(matrix)
    return errors(lambda lamp: back @ (EYE @ lamp), (COLOURS @ REC709.T) @ back.T, matrix)


# --- Bands.
def shares(knots, soft):
    """How much each wavelength counts in each band."""
    all_bands = []
    for i, knot in enumerate(knots):
        share = np.ones_like(at)
        if i > 0:
            half = max((knot - knots[i - 1]) / 2, 1)
            share *= np.clip(0.5 + (at - (knot - half)) / (2 * half * soft), 0, 1)
        if i + 1 < len(knots):
            half = max((knots[i + 1] - knot) / 2, 1)
            share *= np.clip(0.5 - (at - (knot + half)) / (2 * half * soft), 0, 1)
        all_bands.append(share)
    return np.array(all_bands) * (EYE.sum(0) + 0.02)


class Bands:
    def __init__(self, knots, soft):
        self.shares = shares(knots, soft)
        plain = (SURFACES * DAYLIGHT) @ self.shares.T / (self.shares @ DAYLIGHT)
        # The best way back to what the eye sees. Lamps have their exact colour, for which one has to
        # know it, so this goes around a few times.
        self.to_eye = None
        for _ in range(3):
            left, right = [], []
            for name, lamp in LAMPS.items():
                light = self.shares @ lamp if self.to_eye is None else self.lamp(lamp)
                for bounces, row in enumerate(ROWS):
                    true = TRUTH[name, bounces]
                    size = 1 / max(true[:, 1].mean(), 1e-6)
                    left.append(np.prod(plain[row], 1) * light * size)
                    right.append(true * size)
                left.append(np.tile(self.shares @ lamp * 20, (4, 1)))
                right.append(np.tile(EYE @ lamp * 20, (4, 1)))
            self.to_eye = np.linalg.lstsq(
                np.concatenate(left), np.concatenate(right), rcond=None)[0].T
        # Surfaces have their exact colour in daylight.
        lit = self.to_eye * self.lamp(DAYLIGHT)
        off = (SURFACES * DAYLIGHT) @ EYE.T - plain @ lit.T
        self.surfaces = np.clip(plain + off @ np.linalg.pinv(lit).T, 0, 1)

    def lamp(self, lamp):
        light = self.shares @ lamp
        return light + np.linalg.pinv(self.to_eye) @ (EYE @ lamp - self.to_eye @ light)

    def errors(self):
        return errors(self.lamp, self.surfaces, self.to_eye)

    def of_colour(self):
        """The matrix from a colour in Rec. 709 to bands. White has all of each, and the colour is
        exact. What is left to choose comes closest to the surfaces above."""
        to_colour = np.linalg.inv(REC709) @ (self.to_eye * self.lamp(DAYLIGHT))
        back = np.linalg.pinv(to_colour)
        free = np.linalg.svd(to_colour)[2][3]
        wanted = (self.surfaces - COLOURS @ back.T) @ free
        white = (1 - back @ np.ones(3)) @ free
        first = COLOURS[:, :2] - COLOURS[:, 2:]
        two = np.linalg.lstsq(first, wanted - white * COLOURS[:, 2], rcond=None)[0]
        return back + np.outer(free, [two[0], two[1], white - two.sum()])


def show(name, found):
    every = flat(found)
    rows = [np.concatenate([found[lamp, i] for lamp in LAMPS]).mean() for i in range(3)]
    print(f"{name:32s} mean {every.mean():5.2f}, 95% below {np.quantile(every, 0.95):5.2f}, worst "
          f"{every.max():5.1f}, after 1, 2 and 3 surfaces", *[f"{row:5.2f}" for row in rows])


def search(seconds, seed):
    own = np.random.default_rng(seed)
    knots, soft = np.sort(own.uniform(430, 660, 4)), own.uniform(0.3, 1)
    best, step, end = np.inf, 25.0, time.time() + seconds
    while time.time() < end:
        new = np.clip(knots + own.normal(0, step, 4) * (own.random(4) < 0.5), 400, 700)
        new, new_soft = np.sort(new), np.clip(soft + own.normal(0, 0.15), 0.02, 1)
        if np.diff(new).min() < 8:
            continue
        found = flat(Bands(new, new_soft).errors())
        value = found.mean() + 0.15 * np.quantile(found, 0.95)
        if value < best:
            knots, soft, best, step = new, new_soft, value, min(step * 1.2, 30)
        else:
            step = max(step * 0.97, 1.5)
    print("knots", np.round(knots, 1), "soft", round(float(soft), 2), "value", round(float(best), 3))


if len(sys.argv) > 1:
    search(float(sys.argv[1]), int(sys.argv[2]))
else:
    np.set_printoptions(precision=8, suppress=True)
    bands = Bands(KNOTS, SOFT)
    matrix = bands.of_colour()
    print("TO_XYZ\n", bands.to_eye)
    print("OF_COLOUR\n", matrix)
    show("red, green, blue of Rec. 709", three_colours(REC709))
    show("red, green, blue of Rec. 2020", three_colours(REC2020))
    show("four bands, surfaces measured", bands.errors())
    known = np.clip(COLOURS @ matrix.T, 0, 1)
    show("four bands, from Rec. 709", errors(bands.lamp, known, bands.to_eye))
