import hashlib
import math
from pathlib import Path
import numpy as np
import pandas as pd
import pgeocode
import pvlib
from oemof.demand import bdew

# ==============================================================================
# 1. 2026 GERMAN MARKET & STATUTORY CONSTANTS
# ==============================================================================

CACHE_DIR = Path("./pvgis_cache")
CACHE_DIR.mkdir(exist_ok=True)

# Statutory EEG partial feed-in tariff tiers (from 1 Aug 2026)
EEG_RATE_UP_TO_10KWP = 0.0770          # 7.70 ct/kWh
EEG_RATE_10_TO_40KWP = 0.0666          # 6.66 ct/kWh pro-rata above 10 kWp

# 2026 German residential retail electricity price bands by Bundesland (EUR/kWh)
STATE_GRID_PRICE_BAND_EUR = {
    "Bayern": (0.320, 0.408),
    "Baden-Württemberg": (0.340, 0.423),
    "Berlin": (0.335, 0.429),
    "Brandenburg": (0.315, 0.435),
    "Bremen": (0.320, 0.399),
    "Hamburg": (0.375, 0.451),
    "Hessen": (0.335, 0.420),
    "Mecklenburg-Vorpommern": (0.310, 0.448),
    "Niedersachsen": (0.320, 0.385),
    "Nordrhein-Westfalen": (0.335, 0.430),
    "Rheinland-Pfalz": (0.340, 0.425),
    "Saarland": (0.340, 0.446),
    "Sachsen": (0.325, 0.380),
    "Sachsen-Anhalt": (0.320, 0.385),
    "Schleswig-Holstein": (0.330, 0.398),
    "Thüringen": (0.320, 0.450),
}
DEFAULT_GRID_PRICE_BAND_EUR = (0.334, 0.413)

# Turnkey residential PV benchmarks in Germany (0% VAT, EUR/kWp)
PANEL_TIERS = {
    "standard": {
        "name": "Standard TOPCon (430 Wp)",
        "panel_wp": 430,
        "panel_area_m2": 1.96,
        "cost_per_kwp": (1050, 1300),
    },
    "all_black": {
        "name": "All-Black TOPCon (450 Wp)",
        "panel_wp": 450,
        "panel_area_m2": 2.00,
        "cost_per_kwp": (1120, 1400),
    },
    "premium": {
        "name": "High-Efficiency ABC/HJT (475 Wp)",
        "panel_wp": 475,
        "panel_area_m2": 2.00,
        "cost_per_kwp": (1250, 1550),
    },
}

# Installed residential LFP battery benchmarks (0% VAT, EUR)
BATTERY_PRICES_EUR = {
    0: (0, 0),
    5: (2500, 4200),
    10: (4000, 7200),
    15: (5800, 10200),
}

ROOF_SIZE_PRESETS_M2 = {
    "small": {"label": "Small Roof (~35 m²)", "area_m2": 35.0},
    "medium": {"label": "Medium Roof (~60 m²)", "area_m2": 60.0},
    "large": {"label": "Large Roof (~90 m²)", "area_m2": 90.0},
}

PACKING_FACTOR = {
    "slanted": 0.75,
    "flat": 0.82,
}


# ==============================================================================
# 2. LOCATION, TARIFF & ROOF SIZING
# ==============================================================================

def resolve_location(postal_code: str, country: str = "DE") -> dict:
    nomi = pgeocode.Nominatim(country.lower())
    loc = nomi.query_postal_code(str(postal_code).strip())
    if pd.isna(loc.latitude) or pd.isna(loc.longitude):
        raise ValueError(f"Could not resolve postal code '{postal_code}' in '{country}'.")
    return {
        "postal_code": str(postal_code).strip(),
        "country": country.upper(),
        "place": str(loc.place_name),
        "state": str(loc.state_name),
        "lat": float(loc.latitude),
        "lon": float(loc.longitude),
    }


def get_state_grid_band(state_name: str) -> tuple[float, float]:
    """Matches German state name (including common English/ASCII spellings) to price band."""
    if state_name in STATE_GRID_PRICE_BAND_EUR:
        return STATE_GRID_PRICE_BAND_EUR[state_name]

    normalized = state_name.strip().lower()
    alias_map = {
        "bavaria": "Bayern",
        "baden-wuerttemberg": "Baden-Württemberg",
        "lower saxony": "Niedersachsen",
        "north rhine-westphalia": "Nordrhein-Westfalen",
        "rhineland-palatinate": "Rheinland-Pfalz",
        "saxony": "Sachsen",
        "saxony-anhalt": "Sachsen-Anhalt",
        "thuringia": "Thüringen",
    }
    matched_state = alias_map.get(normalized)
    if matched_state and matched_state in STATE_GRID_PRICE_BAND_EUR:
        return STATE_GRID_PRICE_BAND_EUR[matched_state]

    return DEFAULT_GRID_PRICE_BAND_EUR


def size_roof_system(
    roof_size_key: str | None = "medium",
    custom_roof_area_m2: float | None = None,
    roof_type: str = "slanted",
    panel_tier: str = "all_black",
) -> dict:
    if roof_type not in PACKING_FACTOR:
        raise ValueError(f"Invalid roof_type='{roof_type}'. Choose 'slanted' or 'flat'.")
    if panel_tier not in PANEL_TIERS:
        raise ValueError(f"Invalid panel_tier='{panel_tier}'.")

    if custom_roof_area_m2 is not None:
        if custom_roof_area_m2 < 10.0 or custom_roof_area_m2 > 500.0:
            raise ValueError("Custom roof area must be between 10 m² and 500 m².")
        gross_area_m2 = float(custom_roof_area_m2)
        roof_label = f"Custom ({gross_area_m2:.0f} m²)"
    else:
        if roof_size_key not in ROOF_SIZE_PRESETS_M2:
            raise ValueError(f"Invalid roof_size_key='{roof_size_key}'.")
        gross_area_m2 = ROOF_SIZE_PRESETS_M2[roof_size_key]["area_m2"]
        roof_label = ROOF_SIZE_PRESETS_M2[roof_size_key]["label"]

    tier = PANEL_TIERS[panel_tier]
    usable_area_m2 = gross_area_m2 * PACKING_FACTOR[roof_type]
    panel_count = max(2, math.floor(usable_area_m2 / tier["panel_area_m2"]))
    system_kwp = round((panel_count * tier["panel_wp"]) / 1000.0, 2)

    return {
        "roof_label": roof_label,
        "gross_area_m2": gross_area_m2,
        "usable_area_m2": round(usable_area_m2, 1),
        "panel_tier": panel_tier,
        "panel_tier_name": tier["name"],
        "panel_wp": tier["panel_wp"],
        "panel_count": panel_count,
        "system_kwp": system_kwp,
        "pv_cost_low_eur": round(system_kwp * tier["cost_per_kwp"][0]),
        "pv_cost_high_eur": round(system_kwp * tier["cost_per_kwp"][1]),
    }


def calculate_eeg_rate(system_kwp: float) -> float:
    """Blended statutory German EEG partial feed-in rate (EUR/kWh)."""
    if system_kwp <= 10.0:
        return EEG_RATE_UP_TO_10KWP
    tier1_kwp = 10.0
    tier2_kwp = min(system_kwp, 40.0) - 10.0
    blended = ((tier1_kwp * EEG_RATE_UP_TO_10KWP) + (tier2_kwp * EEG_RATE_10_TO_40KWP)) / min(
        system_kwp, 40.0
    )
    return round(blended, 5)


# ==============================================================================
# 3. CACHED PVGIS 8,760-HOUR SOLAR YIELD (1 kWp REFERENCE, NO SYNTHETIC DATA)
# ==============================================================================

def fetch_unit_pv_profile(lat: float, lon: float, roof_type: str, direction: str) -> np.ndarray:
    """
    Returns an 8,760-element numpy array of hourly AC output (kW per 1 kWp installed)
    from the EU PVGIS API. Caches results on disk by rounded coordinates + orientation.
    Raises RuntimeError if PVGIS cannot be reached.
    """
    cache_key = f"{round(lat, 2)}_{round(lon, 2)}_{roof_type}_{direction}"
    cache_hash = hashlib.md5(cache_key.encode()).hexdigest()[:12]
    cache_file = CACHE_DIR / f"pv_{cache_hash}.npy"

    if cache_file.exists():
        return np.load(cache_file)

    if roof_type == "flat":
        orientations = [(12, 90), (12, 270)]   # 12 deg East-West sawtooth
    elif direction == "south":
        orientations = [(35, 180)]             # 35 deg South (pvlib: 180 = South)
    elif direction == "east_west":
        orientations = [(35, 90), (35, 270)]   # 35 deg split East & West
    elif direction == "north":
        orientations = [(35, 0)]               # 35 deg North
    else:
        raise ValueError(f"Invalid roof_type='{roof_type}' or direction='{direction})
