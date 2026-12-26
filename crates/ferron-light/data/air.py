"""Makes `air.txt`: sunlight above the air and how much light ozone takes, every 5 nm.

    curl -o sun.csv 'https://lasp.colorado.edu/lisird/latis/dap/tsis1_hsrs_p1nm.csv?wavelength,irradiance&wavelength>=370&wavelength<=740'
    curl -o ozone.dat https://www.iup.uni-bremen.de/gruppen/molspec/downloads/serdyuchenkogorshelev5digits.dat
    python air.py sun.csv ozone.dat > air.txt

Sunlight is the TSIS-1 Hybrid Solar Reference Spectrum (Coddington and others 2021). Ozone was measured
by Serdyuchenko and others (2014), here at 223 K, as it is where most of it is.
"""

import sys


def rows(path, column, skip=lambda line: False):
    for line in open(path, encoding="latin-1"):
        parts = line.replace(",", " ").split()
        try:
            numbers = [float(part) for part in parts]
        except ValueError:
            continue
        if len(numbers) > column:
            yield numbers[0], numbers[column]


def means(pairs):
    """Averages around each wavelength with the weights of a triangle that ends at its neighbours."""
    sums = {}
    for at, value in pairs:
        for middle in (int(at // 5) * 5, int(at // 5) * 5 + 5):
            share = 1 - abs(at - middle) / 5
            if 380 <= middle <= 730 and share > 0:
                total, weight = sums.get(middle, (0, 0))
                sums[middle] = (total + share * value, weight + share)
    return {middle: total / weight for middle, (total, weight) in sums.items()}


# The columns of ozone are 293, 283, 273, 263, 253, 243, 233, 223, 213, 203 and 193 K.
sun, ozone = means(rows(sys.argv[1], 1)), means(rows(sys.argv[2], 8))
print("# nm, sunlight above the air in W/(m2 nm), ozone in 1e-25 m2 for each molecule. See air.py.")
for middle in range(380, 731, 5):
    print(middle, f"{sun[middle]:.4f}", f"{ozone[middle] * 1e21:.4f}")
