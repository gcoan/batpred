"""
Half-hourly tariff shapes for the fleet scenario basket, in pence per kWh, 48 values from 00:00 (region A, 29 November 2026,
read from the Compare tariffs in a live Predbat's comparisons.yaml, so they are the rates Predbat itself plans with).
"""


def bands(default, *changes):
    """
    A 48 slot day at one rate with bands (start hour, end hour, rate) laid over it
    """
    day = [default] * 48
    for start, end, rate in changes:
        for slot in range(int(start * 2), int(end * 2)):
            day[slot] = rate
    return day


# Octopus Cosy (variable): cheap 04:00-07:00, 13:00-16:00 and 22:00-24:00, peak 16:00-19:00
COSY = bands(28.82, (4, 7, 14.13), (13, 16, 14.13), (16, 19, 43.22), (22, 24, 14.13))
# Octopus Go (variable): one cheap rate overnight, 00:30-05:30
GO = bands(34.71, (0.5, 5.5, 9.4))
# Octopus Flux import and export: cheap 02:00-05:00, peak 16:00-19:00
FLUX_IMPORT = bands(26.79, (2, 5, 16.18), (16, 19, 37.41))
FLUX_EXPORT = bands(11.12, (2, 5, 4.72), (16, 19, 30.33))
# Octopus Agile import on 29 November
AGILE_IMPORT = [
    29.84, 30.05, 29.84, 29.84, 28.5, 29.34, 28.16, 26.76,
    30.26, 29.16, 30.57, 29.71, 29.84, 28.78, 30.05, 30.47,
    31.2, 32.54, 32.28, 32.08, 31.2, 30.85, 31.49, 31.2,
    31.2, 31.2, 32.43, 32.36, 32.36, 33.83, 35.3, 38.96,
    52.71, 53.54, 53.54, 53.39, 53.68, 53.68, 39.98, 38.01,
    37.7, 34.34, 36.98, 33.41, 33.29, 30.53, 27.95, 28.96,
]
# Octopus Agile Outgoing on 29 November
AGILE_EXPORT = [
    16.1, 16.2, 16.1, 16.1, 15.49, 15.87, 15.34, 14.71,
    16.29, 15.79, 16.43, 16.04, 16.1, 15.62, 16.2, 16.38,
    16.72, 17.32, 17.2, 17.11, 16.72, 16.56, 16.84, 16.72,
    16.72, 16.72, 17.27, 17.24, 17.24, 17.9, 18.57, 20.22,
    27.6, 27.98, 27.98, 27.91, 28.05, 28.04, 20.69, 19.8,
    19.66, 18.14, 19.33, 17.72, 17.66, 16.41, 16.19, 16.15,
]
FLAT_EXPORT = [12.0] * 48

# The tariff pairs of the basket: name -> (import, export)
TARIFFS = {
    "cosy_flat": (COSY, FLAT_EXPORT),
    "cosy_agile": (COSY, AGILE_EXPORT),
    "go_flat": (GO, FLAT_EXPORT),
    "go_agile": (GO, AGILE_EXPORT),
    "agile_agile": (AGILE_IMPORT, AGILE_EXPORT),
    "flux": (FLUX_IMPORT, FLUX_EXPORT),
}
