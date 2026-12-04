# -*- coding: utf-8 -*-
"""Complete Solar & Battery Sizing and 20-Year Valuation Engine + Streamlit App (Parts A-E)."""

import hashlib
import logging
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pgeocode
import pvlib
import streamlit as st

logger = logging.getLogger(__name__)

# ==============================================================================
# PART A: LOCATION, ROOF GEOMETRY & 10-YEAR LOCAL-TIME PVGIS YIELD ENGINE
# ==============================================================================

CACHE_DIR = Path("./pvgis_cache")
CACHE_DIR.mkdir(exist_ok=True)

PART_A_CONSTANTS = {
    "pvgis_start_year": 2014,
    "pvgis_end_year": 2023,
    "local_timezone": "Europe/Berlin",
    "mounting_place": "building",      # Roof-mounted cooling (warmer than free-standing)
    "system_loss_pct": 14.0,           # Inverter, wiring, mismatch, soiling, snow (%)
    "panel_wp": 440,                   # Default standard crystalline silicon module (Wp)
    "panel_area_m2": 2.00,             # Physical footprint per module (m²)
    "pack_factor_slanted": 0.80,       # 80% usable roof area (edges, chimneys, skylights)
    "pack_factor_flat": 0.68,          # 68% usable roof area (parapet shadows, walkways, vents)
    "tilt_slanted_deg": 35.0,
    "tilt_flat_deg": 12.0,
    "min_roof_area_m2": 10.0,
    "max_roof_area_m2": 300.0,
}

PANEL_TIERS = {
    "budget": {"name": "Budget (~410 Wp, ~2.0 m²)", "panel_wp": 410, "panel_area_m2": 2.00},
    "standard": {"name": "Standard (~440 Wp, ~2.0 m²)", "panel_wp": 440, "panel_area_m2": 2.00},
    "high_eff": {"name": "High-Efficiency (~470 Wp, ~2.0 m²)", "panel_wp": 470, "panel_area_m2": 2.00},
}

ROOF_PRESETS_M2 = {
    "small": 35.0,      # Reihenhaus
    "standard": 60.0,   # Einfamilienhaus
    "large": 90.0,      # Large detached / bungalow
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

_NOMINATIM_CACHE: dict[str, pgeocode.Nominatim] = {}


def _get_nominatim(country: str) -> pgeocode.Nominatim:
    code = country.strip().lower()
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
        raise ValueError(f"Could not resolve postal code '{code}' in '{country.upper()}'.")

    return {
        "postal_code": code,
        "country": country.strip().upper(),
        "place": str(loc.place_name),
        "state": str(loc.state_name),
        "lat": float(loc.latitude),
        "lon": float(loc.longitude),
    }


def get_state_grid_band(state_name: str) -> tuple[float, float]:
    if state_name in STATE_GRID_PRICE_BAND_EUR:
        return STATE_GRID_PRICE_BAND_EUR[state_name]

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
    matched_state = alias_map.get(state_name.strip().lower())
    if matched_state in STATE_GRID_PRICE_BAND_EUR:
        return STATE_GRID_PRICE_BAND_EUR[matched_state]

    return DEFAULT_GRID_PRICE_BAND_EUR


def size_pv_system(
    roof_type: str = "slanted",
    direction: str = "south",
    roof_area_m2: float | None = None,
    roof_preset: str = "standard",
    panel_tier: str = "standard",
) -> dict:
    """Enforces roof geometry guardrails and computes discrete panel count and kWp."""
    r_type = roof_type.strip().lower()
    if r_type not in ("slanted", "flat"):
        raise ValueError(f"Invalid roof_type='{roof_type}'. Expected 'slanted' or 'flat'.")

    tier_key = panel_tier.strip().lower()
    if tier_key not in PANEL_TIERS:
        raise ValueError(f"Invalid panel_tier='{panel_tier}'. Expected one of {list(PANEL_TIERS)}.")
    panel_wp = int(PANEL_TIERS[tier_key]["panel_wp"])
    panel_area_m2 = float(PANEL_TIERS[tier_key]["panel_area_m2"])

    if roof_area_m2 is not None:
        gross_area = float(roof_area_m2)
    else:
        preset = roof_preset.strip().lower()
        if preset not in ROOF_PRESETS_M2:
            raise ValueError(f"Invalid roof_preset='{roof_preset}'. Expected one of {list(ROOF_PRESETS_M2)}.")
        gross_area = ROOF_PRESETS_M2[preset]

    min_area = PART_A_CONSTANTS["min_roof_area_m2"]
    max_area = PART_A_CONSTANTS["max_roof_area_m2"]
    if not (min_area <= gross_area <= max_area):
        raise ValueError(f"Roof area {gross_area} m² is outside valid residential bounds ({min_area}–{max_area} m²).")

    if r_type == "flat":
        effective_direction = "east_west"
        pack_factor = PART_A_CONSTANTS["pack_factor_flat"]
        tilt = PART_A_CONSTANTS["tilt_flat_deg"]
        orientations = [(tilt, 90.0), (tilt, 270.0)]
    else:
        d_norm = direction.strip().lower()
        if d_norm not in ("south", "east_west"):
            raise ValueError(f"Invalid direction='{direction}' for slanted roof. Expected 'south' or 'east_west'.")
        effective_direction = d_norm
        pack_factor = PART_A_CONSTANTS["pack_factor_slanted"]
        tilt = PART_A_CONSTANTS["tilt_slanted_deg"]
        orientations = [(tilt, 180.0)] if effective_direction == "south" else [(tilt, 90.0), (tilt, 270.0)]

    usable_area_m2 = round(gross_area * pack_factor, 2)
    panel_count = max(1, int(usable_area_m2 // panel_area_m2))
    system_kwp = round((panel_count * panel_wp) / 1000.0, 2)

    return {
        "roof_type": r_type,
        "effective_direction": effective_direction,
        "gross_roof_area_m2": gross_area,
        "usable_roof_area_m2": usable_area_m2,
        "pack_factor": pack_factor,
        "tilt_deg": tilt,
        "orientations": orientations,
        "panel_tier": tier_key,
        "panel_wp": panel_wp,
        "panel_count": panel_count,
        "system_size_kwp": system_kwp,
    }


def _split_to_10x8760(
    series_kw: pd.Series,
    start_year: int,
    end_year: int,
    local_tz: str = PART_A_CONSTANTS["local_timezone"],
) -> np.ndarray:
    """Converts PVGIS UTC timestamps to German local wall-clock time and aligns to (N_years, 8760)."""
    idx = pd.to_datetime(series_kw.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    local_idx = idx.tz_convert(local_tz).floor("h").tz_localize(None)

    s = pd.Series(series_kw.to_numpy(dtype=float), index=local_idx)
    if s.isna().any():
        raise ValueError("PVGIS returned missing (NaN) hourly values.")

    s = s.groupby(level=0).mean()

    yearly_arrays = []
    for yr in range(
