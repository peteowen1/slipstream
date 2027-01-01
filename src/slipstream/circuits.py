"""Circuit taxonomy and physical characteristics for F1 tracks.

Just as Tennis models surface affinity (Hard/Clay/Grass) and Cricket models
venue pace/spin/dew, F1 cars and drivers perform differently across circuit
archetypes (high-downforce aero, low-drag power, bumpy street circuits, high
tyre degradation, high altitude) and starting grid position matters far more
at low-overtaking circuits (Monaco, Hungary, Zandvoort, Singapore) than at
high-overtaking circuits (Monza, Spa, Interlagos, Bahrain, Las Vegas).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CircuitProfile:
    circuit_id: str
    archetype: str          # "street", "power", "aero", "balanced"
    is_street: int          # 1 = street / semi-street circuit
    downforce: float        # 0.0 (Monza low drag) -> 1.0 (Monaco/Hungary max DF)
    power_sens: float       # 0.0 -> 1.0 (full-throttle / straight-line sensitivity)
    overtake_diff: float    # 0.0 (easy overtaking) -> 1.0 (Monaco impossible)
    tyre_deg: float         # 0.0 (low deg) -> 1.0 (Bahrain/Suzuka/Barcelona high)
    sc_base_rate: float     # historical Safety Car / VSC probability
    altitude_m: float       # metres above sea level (Mexico 2285m, Brazil 760m, Austria 677m)


# Keyed by Jolpica/Ergast circuitId
CIRCUIT_PROFILES: dict[str, CircuitProfile] = {
    "monaco":       CircuitProfile("monaco",       "street",   1, 1.00, 0.10, 1.00, 0.25, 0.78,    7),
    "marina_bay":   CircuitProfile("marina_bay",   "street",   1, 0.95, 0.25, 0.88, 0.55, 0.90,   18),
    "hungaroring":  CircuitProfile("hungaroring",  "aero",     0, 0.95, 0.25, 0.86, 0.65, 0.35,  264),
    "zandvoort":    CircuitProfile("zandvoort",    "aero",     0, 0.88, 0.35, 0.84, 0.75, 0.55,    6),
    "imola":        CircuitProfile("imola",        "aero",     0, 0.75, 0.55, 0.82, 0.45, 0.65,   37),
    "albert_park":  CircuitProfile("albert_park",  "street",   1, 0.65, 0.65, 0.62, 0.45, 0.72,   10),
    "suzuka":       CircuitProfile("suzuka",       "aero",     0, 0.85, 0.65, 0.72, 0.90, 0.50,   45),
    "catalunya":    CircuitProfile("catalunya",    "aero",     0, 0.85, 0.55, 0.70, 0.90, 0.35,  109),
    "silverstone":  CircuitProfile("silverstone",  "aero",     0, 0.78, 0.72, 0.48, 0.85, 0.62,  153),
    "losail":       CircuitProfile("losail",       "aero",     0, 0.85, 0.65, 0.65, 0.90, 0.55,   12),
    "americas":     CircuitProfile("americas",     "aero",     0, 0.75, 0.65, 0.45, 0.80, 0.50,  161),
    "yas_marina":   CircuitProfile("yas_marina",   "balanced", 0, 0.65, 0.65, 0.58, 0.55, 0.45,    3),
    "bahrain":      CircuitProfile("bahrain",      "balanced", 0, 0.60, 0.70, 0.32, 0.95, 0.48,    7),
    "shanghai":     CircuitProfile("shanghai",     "balanced", 0, 0.65, 0.72, 0.40, 0.75, 0.55,    5),
    "miami":        CircuitProfile("miami",        "street",   1, 0.55, 0.75, 0.52, 0.55, 0.60,    3),
    "villeneuve":   CircuitProfile("villeneuve",   "street",   1, 0.45, 0.82, 0.42, 0.40, 0.75,   13),
    "red_bull_ring":CircuitProfile("red_bull_ring","power",    0, 0.50, 0.85, 0.35, 0.75, 0.45,  677),
    "spa":          CircuitProfile("spa",          "power",    0, 0.35, 0.92, 0.25, 0.75, 0.60,  401),
    "monza":        CircuitProfile("monza",        "power",    0, 0.05, 1.00, 0.30, 0.45, 0.55,  162),
    "baku":         CircuitProfile("baku",         "street",   1, 0.30, 0.90, 0.38, 0.40, 0.82,   -7),
    "jeddah":       CircuitProfile("jeddah",       "street",   1, 0.40, 0.90, 0.45, 0.35, 0.85,   15),
    "vegas":        CircuitProfile("vegas",        "street",   1, 0.15, 0.96, 0.28, 0.35, 0.65,  610),
    "interlagos":   CircuitProfile("interlagos",   "balanced", 0, 0.70, 0.75, 0.30, 0.75, 0.70,  760),
    "rodriguez":    CircuitProfile("rodriguez",    "balanced", 0, 0.90, 0.80, 0.55, 0.55, 0.55, 2285),
    "madrid":       CircuitProfile("madrid",       "street",   1, 0.65, 0.70, 0.65, 0.50, 0.65,  650),
    # Historical circuits (2010-2023)
    "sochi":        CircuitProfile("sochi",        "street",   1, 0.55, 0.72, 0.68, 0.35, 0.50,    2),
    "ricard":       CircuitProfile("ricard",       "balanced", 0, 0.60, 0.75, 0.45, 0.75, 0.35,  408),
    "portimao":     CircuitProfile("portimao",     "aero",     0, 0.72, 0.68, 0.42, 0.70, 0.45,  108),
    "istanbul":     CircuitProfile("istanbul",     "aero",     0, 0.78, 0.68, 0.40, 0.85, 0.45,  130),
    "hockenheimring":CircuitProfile("hockenheimring","balanced",0, 0.55, 0.78, 0.40, 0.65, 0.55,  103),
    "nurburgring":  CircuitProfile("nurburgring",  "aero",     0, 0.75, 0.62, 0.55, 0.65, 0.55,  620),
    "sepang":       CircuitProfile("sepang",       "aero",     0, 0.72, 0.75, 0.38, 0.90, 0.50,   18),
    "mugello":      CircuitProfile("mugello",      "aero",     0, 0.82, 0.68, 0.68, 0.85, 0.80,  292),
    "valencia":     CircuitProfile("valencia",     "street",   1, 0.65, 0.65, 0.82, 0.50, 0.60,    4),
    "yeongam":      CircuitProfile("yeongam",      "balanced", 0, 0.65, 0.70, 0.50, 0.65, 0.55,    5),
    "buddh":        CircuitProfile("buddh",        "aero",     0, 0.72, 0.72, 0.45, 0.65, 0.40,  194),
}

DEFAULT_PROFILE = CircuitProfile("unknown", "balanced", 0, 0.60, 0.65, 0.52, 0.60, 0.55, 100)


# Map f1db kebab-case & alias circuit IDs to canonical CircuitProfile keys
CIRCUIT_ID_ALIASES: dict[str, str] = {
    "spa-francorchamps": "spa",
    "las-vegas": "vegas",
    "melbourne": "albert_park",
    "spielberg": "red_bull_ring",
    "montreal": "villeneuve",
    "mexico-city": "rodriguez",
    "madring": "madrid",
    "marina-bay": "marina_bay",
    "yas-marina": "yas_marina",
    "austin": "americas",
    "lusail": "losail",
    "sakhir": "bahrain",
    "jeddah-corniche": "jeddah",
    "paul-ricard": "ricard",
    "sirius": "sochi",
    "hockenheim": "hockenheimring",
    "nurburgring": "nurburgring",
    "yeongam": "yeongam",
    "buddh": "buddh",
    "portimao": "portimao",
    "mugello": "mugello",
    "valencia": "valencia",
    "istanbul": "istanbul",
}


def canonical_circuit(circuit_id: str) -> str:
    cid = str(circuit_id or "").strip().lower()
    cid = CIRCUIT_ID_ALIASES.get(cid, cid)
    return cid.replace("-", "_")


def get_circuit_profile(circuit_id: str) -> CircuitProfile:
    cid = canonical_circuit(circuit_id)
    return CIRCUIT_PROFILES.get(cid, DEFAULT_PROFILE)


# Canonical constructor lineage mapping across rebrands & f1db kebab-case IDs
CONSTRUCTOR_LINEAGE: dict[str, str] = {
    "red_bull": "red_bull",
    "red-bull": "red_bull",
    "mercedes": "mercedes",
    "ferrari": "ferrari",
    "mclaren": "mclaren",
    "williams": "williams",
    "haas": "haas",
    # Aston Martin / Racing Point / Force India lineage
    "aston_martin": "aston_martin",
    "aston-martin": "aston_martin",
    "racing_point": "aston_martin",
    "racing-point": "aston_martin",
    "force_india": "aston_martin",
    "force-india": "aston_martin",
    # Alpine / Renault / Lotus F1 lineage
    "alpine": "alpine",
    "renault": "alpine",
    "lotus_f1": "alpine",
    "lotus-f1": "alpine",
    # Racing Bulls / RB / AlphaTauri / Toro Rosso lineage
    "rb": "racing_bulls",
    "racing_bulls": "racing_bulls",
    "racing-bulls": "racing_bulls",
    "alphatauri": "racing_bulls",
    "toro_rosso": "racing_bulls",
    "toro-rosso": "racing_bulls",
    # Audi / Sauber / Alfa Romeo lineage
    "audi": "sauber_audi",
    "sauber": "sauber_audi",
    "alfa": "sauber_audi",
    "alfa-romeo": "sauber_audi",
    "kick_sauber": "sauber_audi",
    "kick-sauber": "sauber_audi",
    # Cadillac (2026 new entrant — genuine fresh team!)
    "cadillac": "cadillac",
    "andretti": "cadillac",
    # Older backmarkers
    "manor": "marussia",
    "marussia": "marussia",
    "virgin": "marussia",
    "caterham": "caterham",
    "lotus_racing": "caterham",
    "lotus-racing": "caterham",
    "hrt": "hrt",
}

# Major FIA technical regulation reset years (triggers larger constructor Kalman Q shock)
MAJOR_REG_RESET_YEARS: dict[int, float] = {
    2014: 1.00,   # V6 turbo-hybrid power unit revolution
    2017: 0.45,   # Wide-body / high-downforce aero reset
    2022: 0.90,   # Ground-effect aero revolution
    2026: 1.00,   # 50/50 MGU-K active-aero revolution
}


def canonical_constructor(constructor_id: str) -> str:
    cid = str(constructor_id or "").strip().lower()
    return CONSTRUCTOR_LINEAGE.get(cid, cid)


def is_dsq_status(position_text: str = "", status: str = "") -> int:
    """Return 1 if a race result represents a disqualification (F1DB or Jolpica/Ergast)."""
    pt = str(position_text or "").strip().upper()
    if pt in ("DSQ", "DQ", "D"):
        return 1
    s = str(status or "").strip().lower()
    if "disqualified" in s:
        return 1
    return 0


def is_medical_retirement(status: str = "") -> bool:
    """Return True if retirement reason is driver illness/unwell/injury."""
    s = str(status or "").strip().lower()
    return any(k in s for k in ("unwell", "injury", "illness"))


def classify_dnf_status(status: str) -> tuple[int, int]:
    """Return (is_dnf, is_mechanical_dnf) from F1DB/Jolpica status or retirement text.

    Separating mechanical/reliability DNFs (attributed to constructor) from
    driver crashes/collisions (attributed to driver + circuit volatility) is a
    classic F1 signal that raw DNF rate conflates.
    """
    s = str(status or "").strip().lower()
    if not s or s == "finished" or s.startswith("+"):
        return (0, 0)
    if s in ("disqualified", "excluded", "not classified", "retired"):
        return (1, 0)
    # Check formation-lap, crash, spin, medical, and exclusion keywords BEFORE
    # lapped-finisher checks ("1 Lap", "2 Laps") so e.g. "Accident on formation lap"
    # is classified as a crash DNF (1, 0) rather than a lapped finisher (0, 0).
    crash_kws = (
        "formation lap", "accident", "collision", "spun", "spin", "crash", "damage",
        "debris", "puncture", "illness", "unwell", "injury", "withdrew", "did not",
        "excluded", "disqualified",
    )
    if any(k in s for k in crash_kws):
        return (1, 0)
    if "lap" in s:
        return (0, 0)
    # Everything else (Engine, Gearbox, Hydraulics, Power Unit, Brakes, Electrical, Turbo, Fuel, etc.)
    return (1, 1)
