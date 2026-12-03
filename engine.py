# -*- coding: utf-8 -*-
"""PV + BESS feasibility engine with explicit engineering assumptions."""

import hashlib
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import pgeocode
import pvlib

logger = logging.getLogger(__name__)

# ==============================================================================
# 1. CONFIGURATION TABLES & EXPLICIT ASSUMPTIONS
# ==============================================================================

CACHE_DIR = Path("./pvgis_cache")
CACHE_DIR.mkdir(exist_ok=True)

PVGIS_START_YEAR = 2023
PVGIS_END_YEAR = 2023
PV_SYSTEM_LOSS_PCT = 10.0  # cabling, inverter, soiling, mismatch (%)

ASSUMPTIONS = {
    "pack_factor_slanted": 0.75,
    "pack_factor_flat": 0.78,            # accounts for tilt ballast & row spacing
    "usable_dod": 0.85,                  # 10% to 95% SoC window
    "max_c_rate": 0.50,                  # charge/discharge C-rate limit (kW / kWh)
    "charge_eff": 0.96,
    "discharge_eff": 0.96,
    "pv_annual_degradation": 0.004,      # 0.4%/yr compound degradation
    "battery_reserve_eur_per_kwh": 140.0,  # mid-life cell/O&M reserve per kWh
    "annual_om_pct_min": 0.005,          # 0.5%/yr of PV capex
    "annual_om_pct_max": 0.012,          # 1.2%/yr of PV capex
    "fixed_meter_fee_eur_mo": 12.0,
    "min_inferred_annual_kwh": 1200.0,
    "analysis_years": 20,
}

ROOF_PRESETS_M2 = {
    "small": 35.0,      # Reihenhaus
    "standard": 60.0,   # Einfamilienhaus
    "large": 90.0,      # Large detached / bungalow
}

PANEL_TIERS = {
    "standard": {
        "name": "Standard Value (420 Wp)",
        "panel_wp": 420,
        "panel_area_m2": 2.00,
        "cost_per_kwp": (1050.0, 1300.0),  # EUR/kWp turnkey PV (0% USt)
    },
    "all_black": {
        "name": "All-Black TOPCon (445 Wp)",
        "panel_wp": 445,
        "panel_area_m2": 2.00,
        "cost_per_kwp": (1120.0, 1400.0),
    },
    "premium": {
        "name": "High-Efficiency HJT (475 Wp)",
        "panel_wp": 475,
        "panel_area_m2": 2.00,
        "cost_per_kwp": (1250.0, 1550.0),
    },
}

BATTERY_PRICES_EUR = {
    0: (0.0, 0.0),
    5: (2200.0, 3400.0),
    10: (3500.0, 5200.0),
    15: (4800.0, 6900.0),
}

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

EEG_RATE_UP_TO_10KWP = 0.0770  # 7.70 ct/kWh
EEG_RATE_10_TO_40KWP = 0.0666  # 6.66 ct/kWh pro-rata above 10 kWp

_NOMINATIM_CACHE: dict[str, pgeocode.Nominatim] = {}


# ==============================================================================
# 2. LOCATION RESOLUTION
# ==============================================================================

def _get_nominatim(country: str) -> pgeocode.Nominatim:
    code = country.lower()
    if code not in _NOMINATIM_CACHE:
        _NOMINATIM_CACHE[code] = pgeocode.Nominatim(code)
    return _NOMINATIM_CACHE[code]


def resolve_location(postal_code: str, country: str = "DE") -> dict:
    code = str(postal_code).strip()
    if not code:
        raise ValueError("Postal code cannot be empty.")
    nomi = _get_nominatim(country)
    loc = nomi.query_postal_code(code)
    if pd.isna(loc.latitude) or pd.isna(loc.longitude):
        raise ValueError(f"Could not resolve postal code '{code}' in '{country}'.")
    return {
        "postal_code": code,
        "country": country.upper(),
        "place": str(loc.place_name),
        "state": str(loc.state_name),
        "lat": float(loc.latitude),
        "lon": float(loc.longitude),
    }


def get_state_grid_band(state_name: str) -> tuple[float, float]:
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


# ==============================================================================
# 3. CACHED PVGIS 8,760-HOUR SOLAR YIELD (1 kWp REFERENCE)
# ==============================================================================

def _align_to_8760_hours(series_kw: pd.Series) -> np.ndarray:
    """Aligns hourly PVGIS output onto a clean 8,760-hour non-leap sequence."""
    idx = pd.to_datetime(series_kw.index)
    s = pd.Series(series_kw.to_numpy(dtype=float), index=idx)
    s = s[~((s.index.month == 2) & (s.index.day == 29))]
    values = np.clip(s.to_numpy(dtype=float), 0.0, None)
    if len(values) >= 8760:
        return values[:8760]
    padded = np.zeros(8760, dtype=float)
    padded[: len(values)] = values
    return padded


def fetch_unit_pv_profile(lat: float, lon: float, roof_type: str, direction: str) -> tuple[np.ndarray, str, bool]:
    if roof_type == "flat":
        orientations = [(12.0, 90.0), (12.0, 270.0)]
    elif direction == "south":
        orientations = [(35.0, 180.0)]
    elif direction == "east_west":
        orientations = [(35.0, 90.0), (35.0, 270.0)]
    elif direction == "north":
        orientations = [(35.0, 0.0)]
    else:
        raise ValueError(f"Invalid roof_type='{roof_type}' or direction='{direction}'.")

    cache_key = (
        f"v4|{round(lat, 2)}|{round(lon, 2)}|{roof_type}|{direction}|"
        f"{PVGIS_START_YEAR}-{PVGIS_END_YEAR}|loss={PV_SYSTEM_LOSS_PCT}"
    )
    cache_hash = hashlib.md5(cache_key.encode()).hexdigest()[:12]
    cache_file = CACHE_DIR / f"pv_{cache_hash}.npy"

    if cache_file.exists():
        try:
            loaded = np.load(cache_file)
            if loaded.shape == (8760,):
                return loaded, f"PVGIS ({PVGIS_START_YEAR}, cached)", True
        except Exception as exc:
            logger.warning("Corrupt PVGIS cache file %s ignored: %s", cache_file, exc)

    try:
        hourly_curves = []
        for tilt
