# -*- coding: utf-8 -*-
"""Solar & Battery Sizing and 20-Year Financial Valuation Engine (Parts A-E)."""

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pgeocode
import pvlib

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
    "panel_wp": 440,                   # Standard crystalline silicon module (Wp)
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


def _last_sunday_of_march(year: int) -> pd.Timestamp:
    """Returns the date of the EU spring DST transition (last Sunday in March)."""
    march_31 = pd.Timestamp(f"{year}-03-31")
    offset = (march_31.weekday() + 1) % 7
    return march_31 - pd.Timedelta(days=offset)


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
    else:
        idx = idx.tz_convert("UTC")

    # Floor in UTC first so autumn DST fallback never creates ambiguous local timestamps
    utc_floored_idx = idx.floor("h")
    local_idx = utc_floored_idx.tz_convert(local_tz).tz_localize(None)

    s = pd.Series(series_kw.to_numpy(dtype=float), index=local_idx)
    if s.isna().any():
        raise ValueError("PVGIS returned missing (NaN) hourly values.")

    # Average repeated autumn DST fallback hour (02:00)
    s = s.groupby(level=0).mean()

    yearly_arrays = []
    for yr in range(start_year, end_year + 1):
        full_grid = pd.date_range(f"{yr}-01-01 00:00", f"{yr}-12-31 23:00", freq="h")
        full_grid = full_grid[~((full_grid.month == 2) & (full_grid.day == 29))]

        yr_series = s.reindex(full_grid, fill_value=0.0)

        # Explicitly enforce 0.0 kW on the skipped spring DST 02:00 hour
        dst_spring_day = _last_sunday_of_march(yr)
        skipped_ts = dst_spring_day + pd.Timedelta(hours=2)
        if skipped_ts in yr_series.index:
            yr_series.loc[skipped_ts] = 0.0

        values = np.clip(yr_series.to_numpy(dtype=float), 0.0, None)
        if len(values) != 8760:
            raise ValueError(f"Expected 8,760 hours for year {yr}, got {len(values)}.")
        yearly_arrays.append(values)

    return np.vstack(yearly_arrays)


def _find_nearest_cached_profile(
    lat: float, lon: float, roof_type: str, effective_direction: str
) -> tuple[np.ndarray, float] | None:
    """Falls back to closest cached location with matching roof geometry if PVGIS is offline."""
    best_dist = float("inf")
    best_profile = None

    for file_path in CACHE_DIR.glob("pv10yr_v2_*.npz"):
        try:
            with np.load(file_path, allow_pickle=False) as cached:
                if (
                    str(cached["roof_type"]) == roof_type
                    and str(cached["direction"]) == effective_direction
                    and cached["profile"].shape == (10, 8760)
                ):
                    c_lat = float(cached["lat"])
                    c_lon = float(cached["lon"])
                    dist_deg = float(np.hypot(lat - c_lat, lon - c_lon))
                    if dist_deg < best_dist:
                        best_dist = dist_deg
                        best_profile = cached["profile"]
        except Exception:
            continue

    if best_profile is not None:
        return best_profile, round(best_dist * 111.0, 1)
    return None


def fetch_unit_pv_10yr(
    lat: float,
    lon: float,
    roof_type: str,
    effective_direction: str,
    orientations: list[tuple[float, float]],
) -> tuple[np.ndarray, str, bool, str | None]:
    """Returns (10, 8760) local-time hourly kW per 1 kWp, source label, availability, and error."""
    start_yr = PART_A_CONSTANTS["pvgis_start_year"]
    end_yr = PART_A_CONSTANTS["pvgis_end_year"]
    loss_pct = PART_A_CONSTANTS["system_loss_pct"]
    mounting = PART_A_CONSTANTS["mounting_place"]
    local_tz = PART_A_CONSTANTS["local_timezone"]

    cache_key = (
        f"partA_v2|{round(lat, 2)}|{round(lon, 2)}|{roof_type}|{effective_direction}|"
        f"{orientations}|{mounting}|loss={loss_pct}|{local_tz}|{start_yr}-{end_yr}"
    )
    cache_hash = hashlib.md5(cache_key.encode()).hexdigest()[:12]
    cache_file = CACHE_DIR / f"pv10yr_v2_{cache_hash}.npz"

    if cache_file.exists():
        try:
            with np.load(cache_file, allow_pickle=False) as cached:
                profile = cached["profile"]
                if profile.shape == (10, 8760) and not np.isnan(profile).any():
                    return profile, f"PVGIS SARAH-3 ({start_yr}–{end_yr}, cached)", True, None
        except Exception as exc:
            logger.warning("Corrupt PVGIS cache %s ignored: %s", cache_file, exc)

    try:
        orientation_curves = []
        for tilt, azimuth in orientations:
            data, _ = pvlib.iotools.get_pvgis_hourly(
                latitude=lat,
                longitude=lon,
                start=start_yr,
                end=end_yr,
                surface_tilt=tilt,
                surface_azimuth=azimuth,
                pvcalculation=True,
                peakpower=1.0,
                loss=loss_pct,
                mountingplace=mounting,
                components=False,
            )
            yr_matrix = _split_to_10x8760(data["P"] / 1000.0, start_yr, end_yr, local_tz)
            orientation_curves.append(yr_matrix)

        profile = np.mean(orientation_curves, axis=0)
        np.savez_compressed(
            cache_file,
            profile=profile,
            lat=np.array(lat),
            lon=np.array(lon),
            roof_type=np.array(roof_type),
            direction=np.array(effective_direction),
        )
        return profile, f"PVGIS SARAH-3 ({start_yr}–{end_yr})", True, None

    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        logger.warning("PVGIS unavailable (%s); checking offline spatial fallback.", err_msg)
        fallback = _find_nearest_cached_profile(lat, lon, roof_type, effective_direction)
        if fallback is not None:
            fb_profile, dist_km = fallback
            return (
                fb_profile,
                f"PVGIS Offline Fallback (~{dist_km} km away, {start_yr}–{end_yr})",
                True,
                err_msg,
            )

        return np.zeros((10, 8760), dtype=float), "PVGIS Unavailable (no offline cache)", False, err_msg


def run_part_a(
    postal_code: str,
    country: str = "DE",
    roof_type: str = "slanted",
    direction: str = "south",
    roof_area_m2: float | None = None,
    roof_preset: str = "standard",
    panel_tier: str = "standard",
) -> dict:
    """Executes Part A end-to-end and returns 10 independent 8,760-hour local-time PV curves."""
    loc = resolve_location(postal_code, country)
    grid_low, grid_high = get_state_grid_band(loc["state"])
    sizing = size_pv_system(roof_type, direction, roof_area_m2, roof_preset, panel_tier)

    unit_pv_10yr, yield_source, pvgis_available, pvgis_error = fetch_unit_pv_10yr(
        lat=loc["lat"],
        lon=loc["lon"],
        roof_type=sizing["roof_type"],
        effective_direction=sizing["effective_direction"],
        orientations=sizing["orientations"],
    )

    pv_kw_10yr = unit_pv_10yr * sizing["system_size_kwp"]
    annual_yields_10yr = pv_kw_10yr.sum(axis=1)

    return {
        "location": f"{loc['place']}, {loc['state']} ({loc['postal_code']})",
        "coordinates": (loc["lat"], loc["lon"]),
        "state": loc["state"],
        "state_grid_price_eur_kwh": (grid_low, grid_high),
        "roof_type": sizing["roof_type"],
        "effective_direction": sizing["effective_direction"],
        "gross_roof_area_m2": sizing["gross_roof_area_m2"],
        "usable_roof_area_m2": sizing["usable_roof_area_m2"],
        "panel_tier": sizing["panel_tier"],
        "panel_wp": sizing["panel_wp"],
        "panel_count": sizing["panel_count"],
        "system_size_kwp": sizing["system_size_kwp"],
        "yield_source": yield_source,
        "pvgis_available": pvgis_available,
        "pvgis_error": pvgis_error,
        "pv_kw_10yr": pv_kw_10yr,
        "median_annual_yield_kwh": int(round(float(np.median(annual_yields_10yr)))),
        "annual_yield_range_kwh": (
            int(round(float(np.min(annual_yields_10yr)))),
            int(round(float(np.max(annual_yields_10yr)))),
        ),
        "part_a_constants": PART_A_CONSTANTS,
    }


# ==============================================================================
# PART B: SINGLE-HOUSEHOLD 8,760-HOUR ELECTRICITY DEMAND RECONSTRUCTION
# ==============================================================================

PART_B_CONSTANTS = {
    "start_year": 2014,
    "end_year": 2023,
    "min_annual_kwh": 800.0,
    "max_annual_kwh": 30000.0,
    "baseload_share": 0.28,            # Constant always-on load (fridge, router, standby)
    "workday_day_factor": 1.00,        # Workday daily multiplier
    "saturday_day_factor": 1.08,       # Saturday daily total relative to workday (+8%)
    "sunday_day_factor": 1.05,         # Sunday daily total relative to workday (+5%)
    "daily_variability_sigma": 0.15,   # Day-to-day active consumption spread (+/- 15%)
    "mean_daily_appliance_spikes": 1.3,# Avg high-draw cycles/day (oven, washer, dishwasher)
    "spike_kw_min": 1.2,
    "spike_kw_max": 2.4,
    "random_seed": 42,
}

WORKDAY_24H = np.array([
    0.15, 0.10, 0.08, 0.08, 0.10, 0.22,  # 00:00 - 05:00
    0.55, 0.85, 0.70, 0.45, 0.40, 0.45,  # 06:00 - 11:00
    0.55, 0.50, 0.42, 0.45, 0.58, 0.82,  # 12:00 - 17:00
    1.05, 1.20, 1.15, 0.90, 0.55, 0.28,  # 18:00 - 23:00
], dtype=float)

SATURDAY_24H = np.array([
    0.18, 0.12, 0.09, 0.08, 0.09, 0.14,  # 00:00 - 05:00
    0.25, 0.48, 0.78, 0.95, 1.02, 1.05,  # 06:00 - 11:00
    1.08, 0.98, 0.90, 0.85, 0.88, 0.96,  # 12:00 - 17:00
    1.08, 1.15, 1.10, 0.92, 0.62, 0.34,  # 18:00 - 23:00
], dtype=float)

SUNDAY_24H = np.array([
    0.20, 0.13, 0.09, 0.08, 0.08, 0.12,  # 00:00 - 05:00
    0.20, 0.38, 0.68, 0.90, 1.02, 1.12,  # 06:00 - 11:00
    1.18, 1.06, 0.95, 0.88, 0.90, 0.98,  # 12:00 - 17:00
    1.08, 1.12, 1.05, 0.85, 0.52, 0.26,  # 18:00 - 23:00
], dtype=float)


def _bdew_seasonal_factors_365() -> np.ndarray:
    """Smooth 365-day German BDEW residential seasonal dynamization curve."""
    d = np.arange(1, 366, dtype=float)
    factors = (
        -3.92e-10 * (d ** 4)
        + 3.20e-7 * (d ** 3)
        - 7.02e-5 * (d ** 2)
        + 2.10e-3 * d
        + 1.24
    )
    return factors / np.mean(factors)


def _year_day_types_365(year: int) -> np.ndarray:
    """Returns weekday integers (0=Mon .. 6=Sun) for 365 days with Feb 29 removed."""
    dates = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    dates = dates[~((dates.month == 2) & (dates.day == 29))]
    if len(dates) != 365:
        raise ValueError(f"Expected 365 calendar days for {year}, got {len(dates)}.")
    return dates.weekday.to_numpy()


def _build_single_year_load(
    annual_meter_kwh: float,
    year: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Reconstructs one 8,760-hour single-household demand curve for a given calendar year."""
    baseload_share = PART_B_CONSTANTS["baseload_share"]
    baseload_kw = (annual_meter_kwh * baseload_share) / 8760.0
    active_target_kwh = annual_meter_kwh * (1.0 - baseload_share)

    workday_sum = WORKDAY_24H.sum()
    workday_scaled = WORKDAY_24H * PART_B_CONSTANTS["workday_day_factor"]
    saturday_scaled = SATURDAY_24H * (workday_sum / SATURDAY_24H.sum()) * PART_B_CONSTANTS["saturday_day_factor"]
    sunday_scaled = SUNDAY_24H * (workday_sum / SUNDAY_24H.sum()) * PART_B_CONSTANTS["sunday_day_factor"]

    weekdays = _year_day_types_365(year)
    seasonal_365 = _bdew_seasonal_factors_365()

    daily_noise = np.clip(
        rng.normal(1.0, PART_B_CONSTANTS["daily_variability_sigma"], size=365),
        0.60,
        1.50,
    )
    waking_hours = np.arange(7, 23)

    hourly_active = np.zeros((365, 24), dtype=float)
    for day_idx in range(365):
        wd = weekdays[day_idx]
        if wd == 5:
            base_24h = saturday_scaled
        elif wd == 6:
            base_24h = sunday_scaled
        else:
            base_24h = workday_scaled

        day_profile = base_24h * seasonal_365[day_idx] * daily_noise[day_idx]

        n_spikes = int(rng.poisson(PART_B_CONSTANTS["mean_daily_appliance_spikes"]))
        if n_spikes > 0:
            probs = base_24h[waking_hours] / base_24h[waking_hours].sum()
            chosen_hours = rng.choice(waking_hours, size=n_spikes, replace=True, p=probs)
            spike_magnitudes = rng.uniform(
                PART_B_CONSTANTS["spike_kw_min"],
                PART_B_CONSTANTS["spike_kw_max"],
                size=n_spikes,
            )
            for hr, kw in zip(chosen_hours, spike_magnitudes):
                day_profile[hr] += kw

        hourly_active[day_idx] = day_profile

    flat_active = hourly_active.reshape(8760)
    flat_active *= active_target_kwh / flat_active.sum()

    return flat_active + baseload_kw


def run_part_b(
    annual_consumption_kwh: float | None = None,
    annual_meter_kwh: float | None = None,
    start_year: int = PART_B_CONSTANTS["start_year"],
    end_year: int = PART_B_CONSTANTS["end_year"],
) -> dict:
    """Executes Part B and returns calendar-aligned (N_years, 8760) hourly load curves."""
    raw_kwh = annual_consumption_kwh if annual_consumption_kwh is not None else annual_meter_kwh
    if raw_kwh is None:
        raise ValueError("Provide annual_consumption_kwh or annual_meter_kwh.")

    kwh = float(raw_kwh)
    min_kwh = PART_B_CONSTANTS["min_annual_kwh"]
    max_kwh = PART_B_CONSTANTS["max_annual_kwh"]
    if not (min_kwh <= kwh <= max_kwh):
        raise ValueError(
            f"annual_consumption_kwh={kwh} is outside valid residential bounds ({min_kwh}–{max_kwh} kWh/yr)."
        )

    rng = np.random.default_rng(PART_B_CONSTANTS["random_seed"])
    yearly_loads = [
        _build_single_year_load(kwh, yr, rng)
        for yr in range(start_year, end_year + 1)
    ]
    load_kw_10yr = np.vstack(yearly_loads)
    baseload_w = round((kwh * PART_B_CONSTANTS["baseload_share"] / 8760.0) * 1000.0, 1)

    return {
        "annual_consumption_kwh": round(kwh, 1),
        "baseload_w": baseload_w,
        "peak_load_kw": round(float(np.max(load_kw_10yr)), 2),
        "load_kw_10yr": load_kw_10yr,
        "part_b_constants": PART_B_CONSTANTS,
    }


# ==============================================================================
# PART C: HOUR-BY-HOUR ENERGY BALANCE & LFP BATTERY DISPATCH SIMULATION
# ==============================================================================

PART_C_CONSTANTS = {
    "battery_sizes_kwh": (0.0, 5.0, 10.0, 15.0),
    "soc_min_frac": 0.10,          # 10% lower reserve floor
    "soc_max_frac": 0.95,          # 95% upper charge ceiling
    "usable_dod": 0.85,            # 85% usable Depth of Discharge (0.95 - 0.10)
    "c_rate_max": 0.50,            # 0.5 C max charge/discharge speed
    "charge_efficiency": 0.96,     # 4% conversion/heat loss on charge
    "discharge_efficiency": 0.96,  # 4% conversion/heat loss on discharge
    "round_trip_efficiency": round(0.96 * 0.96, 4),  # 0.9216 (92.2%)
}


def _run_hourly_dispatch(
    pv_kw: np.ndarray,
    load_kw: np.ndarray,
    capacity_kwh: float,
    usable_dod: float = PART_C_CONSTANTS["usable_dod"],
    c_rate_max: float = PART_C_CONSTANTS["c_rate_max"],
    eta_chg: float = PART_C_CONSTANTS["charge_efficiency"],
    eta_dis: float = PART_C_CONSTANTS["discharge_efficiency"],
) -> dict:
    """Shared 8,760-hour energy routing core with strict energy conservation verification."""
    if pv_kw.shape != (8760,) or load_kw.shape != (8760,):
        raise ValueError(f"Expected (8760,) arrays, got PV={pv_kw.shape}, Load={load_kw.shape}.")

    if capacity_kwh <= 0.0:
        direct = np.minimum(pv_kw, load_kw)
        export = np.maximum(0.0, pv_kw - load_kw)
        imp = np.maximum(0.0, load_kw - pv_kw)

        total_pv = float(pv_kw.sum())
        total_load = float(load_kw.sum())
        total_direct = float(direct.sum())
        total_export = float(export.sum())
        total_import = float(imp.sum())

        return {
            "direct_self_use_kwh": total_direct,
            "battery_charged_bus_kwh": 0.0,
            "battery_discharged_bus_kwh": 0.0,
            "battery_losses_kwh": 0.0,
            "grid_export_kwh": total_export,
            "grid_import_kwh": total_import,
            "self_sufficiency_pct": ((total_load - total_import) / total_load) * 100.0,
            "self_consumption_pct": ((total_pv - total_export) / total_pv) * 100.0 if total_pv > 0 else 0.0,
            "equivalent_full_cycles": 0.0,
        }

    usable_cap = capacity_kwh * usable_dod
    max_power = capacity_kwh * c_rate_max

    stored = 0.0
    initial_stored = stored

    total_direct = 0.0
    total_chg_bus = 0.0
    total_dis_bus = 0.0
    total_loss_chg = 0.0
    total_loss_dis = 0.0
    total_export = 0.0
    total_import = 0.0

    for h in range(8760):
        pv = float(pv_kw[h])
        load = float(load_kw[h])

        if pv >= load:
            total_direct += load
            surplus = pv - load

            headroom = usable_cap - stored
            if headroom > 0.0 and surplus > 0.0:
                max_in_bus = headroom / eta_chg
                chg_bus = surplus if surplus < max_power else max_power
                if max_in_bus < chg_bus:
                    chg_bus = max_in_bus

                stored_added = chg_bus * eta_chg
                stored += stored_added
                total_chg_bus += chg_bus
                total_loss_chg += chg_bus - stored_added
                total_export += surplus - chg_bus
            else:
                total_export += surplus
        else:
            total_direct += pv
            deficit = load - pv

            if stored > 0.0 and deficit > 0.0:
                max_out_bus = stored * eta_dis
                dis_bus = deficit if deficit < max_power else max_power
                if max_out_bus < dis_bus:
                    dis_bus = max_out_bus

                stored_removed = dis_bus / eta_dis
                stored -= stored_removed
                total_dis_bus += dis_bus
                total_loss_dis += stored_removed - dis_bus
                total_import += deficit - dis_bus
            else:
                total_import += deficit

    total_pv = float(pv_kw.sum())
    total_load = float(load_kw.sum())

    energy_in = total_pv + total_import
    energy_out = total_load + total_export + total_loss_chg + total_loss_dis + (stored - initial_stored)
    if abs(energy_in - energy_out) > 1e-5:
        raise RuntimeError(f"Energy balance mismatch ({energy_in:.6f} vs {energy_out:.6f} kWh).")

    total_losses = total_loss_chg + total_loss_dis
    eq_cycles = (total_dis_bus / eta_dis) / usable_cap

    return {
        "direct_self_use_kwh": total_direct,
        "battery_charged_bus_kwh": total_chg_bus,
        "battery_discharged_bus_kwh": total_dis_bus,
        "battery_losses_kwh": total_losses,
        "grid_export_kwh": total_export,
        "grid_import_kwh": total_import,
        "self_sufficiency_pct": ((total_load - total_import) / total_load) * 100.0,
        "self_consumption_pct": ((total_pv - total_export) / total_pv) * 100.0 if total_pv > 0 else 0.0,
        "equivalent_full_cycles": eq_cycles,
    }


def _simulate_single_year_battery(
    pv_kw: np.ndarray,
    load_kw: np.ndarray,
    capacity_kwh: float,
) -> dict:
    """Simulates 8,760 hourly energy routing steps for one weather year and battery size."""
    return _run_hourly_dispatch(pv_kw, load_kw, capacity_kwh)


def _select_median_year_index(yearly_runs: list[dict]) -> int:
    """Returns the index of the median weather year sorted by annual grid import."""
    n_years = len(yearly_runs)
    sorted_indices = sorted(range(n_years), key=lambda idx: yearly_runs[idx]["grid_import_kwh"])
    return sorted_indices[(n_years - 1) // 2]


def run_part_c(
    part_a_result: dict | None = None,
    part_b_result: dict | None = None,
    pv_kw_10yr: np.ndarray | None = None,
    load_kw_10yr: np.ndarray | None = None,
    battery_sizes_kwh: tuple[float, ...] = PART_C_CONSTANTS["battery_sizes_kwh"],
) -> dict:
    """Evaluates all battery sizes across 10 historical years and selects the median weather year."""
    if part_a_result is not None and part_b_result is not None:
        pv_arr = np.asarray(part_a_result["pv_kw_10yr"], dtype=float)
        load_arr = np.asarray(part_b_result["load_kw_10yr"], dtype=float)
    else:
        if pv_kw_10yr is None or load_kw_10yr is None:
            raise ValueError("Provide (part_a_result, part_b_result) or (pv_kw_10yr, load_kw_10yr).")
        pv_arr = np.asarray(pv_kw_10yr, dtype=float)
        load_arr = np.asarray(load_kw_10yr, dtype=float)

    if pv_arr.shape != load_arr.shape or pv_arr.ndim != 2 or pv_arr.shape[1] != 8760:
        raise ValueError(
            f"Shape mismatch: expected matching (N_years, 8760) arrays, "
            f"got PV={pv_arr.shape}, Load={load_arr.shape}."
        )

    n_years = pv_arr.shape[0]
    start_yr = PART_A_CONSTANTS["pvgis_start_year"]
    results_by_capacity = {}

    for cap in battery_sizes_kwh:
        cap_val = float(cap)
        yearly_runs = [
            _simulate_single_year_battery(pv_arr[yr_idx], load_arr[yr_idx], cap_val)
            for yr_idx in range(n_years)
        ]

        median_idx = _select_median_year_index(yearly_runs)
        med = yearly_runs[median_idx]

        all_imports = [r["grid_import_kwh"] for r in yearly_runs]
        all_autarkie = [r["self_sufficiency_pct"] for r in yearly_runs]

        results_by_capacity[cap_val] = {
            "capacity_kwh": cap_val,
            "usable_capacity_kwh": round(cap_val * PART_C_CONSTANTS["usable_dod"], 2),
            "max_power_kw": round(cap_val * PART_C_CONSTANTS["c_rate_max"], 2),
            "median_weather_year_index": median_idx,
            "median_weather_year": start_yr + median_idx,
            "direct_self_use_kwh": round(med["direct_self_use_kwh"], 1),
            "battery_charged_bus_kwh": round(med["battery_charged_bus_kwh"], 1),
            "battery_discharged_bus_kwh": round(med["battery_discharged_bus_kwh"], 1),
            "battery_losses_kwh": round(med["battery_losses_kwh"], 1),
            "grid_export_kwh": round(med["grid_export_kwh"], 1),
            "grid_import_kwh": round(med["grid_import_kwh"], 1),
            "grid_import_range_kwh": (round(min(all_imports), 1), round(max(all_imports), 1)),
            "median_self_sufficiency_pct": round(med["self_sufficiency_pct"], 1),
            "self_sufficiency_pct": round(med["self_sufficiency_pct"], 1),
            "self_sufficiency_range_pct": (round(min(all_autarkie), 1), round(max(all_autarkie), 1)),
            "self_consumption_pct": round(med["self_consumption_pct"], 1),
            "equivalent_full_cycles": round(med["equivalent_full_cycles"], 1),
            "yearly_runs": yearly_runs,
        }

    return {
        "battery_scenarios": results_by_capacity,
        "part_c_constants": PART_C_CONSTANTS,
    }


# ==============================================================================
# PART D: 20-YEAR FINANCIAL VALUATION ENGINE
# ==============================================================================

PART_D_CONSTANTS = {
    "analysis_years": 20,
    "vat_rate": 0.0,                        # 0% VAT in Germany (§ 12 Abs. 3 UStG)
    "pv_cost_eur_kwp": (1150.0, 1300.0, 1450.0),
    "battery_cost_eur_kwh": (450.0, 550.0, 700.0),
    "flat_roof_adder_frac": 0.17,           # +17% on PV turnkey cost for extra flat-roof ballast/mats
    "pv_annual_om_frac": 0.008,             # 0.8%/yr of initial PV turnkey cost
    "battery_year10_reserve_eur_kwh": 70.0, # EUR/kWh mid-life BMS/inverter reserve in Year 10
    "battery_reserve_year": 10,
    "eeg_fit_up_to_10kwp_eur": 0.0770,      # 7.70 ct/kWh <= 10 kWp
    "eeg_fit_10_to_40kwp_eur": 0.0666,      # 6.66 ct/kWh > 10 kWp
    "pv_annual_degradation": 0.004,         # 0.4%/yr module output decline
    "real_discount_rate": 0.03,             # 3.0% real discount rate for optional NPV
    "min_grid_tariff_eur": 0.15,
    "max_grid_tariff_eur": 0.80,
}


def get_default_grid_price_eur_kwh(part_a_result: dict) -> float:
    """Returns regional state tariff midpoint (EUR/kWh) to pre-fill the user input."""
    raw_low, raw_high = part_a_result["state_grid_price_eur_kwh"]
    return round((float(raw_low) + float(raw_high)) / 2.0, 3)


def compute_eeg_feed_in_tariff(system_size_kwp: float) -> float:
    """Computes blended statutory German EEG feed-in tariff (EUR/kWh) by kWp tier."""
    kwp = float(system_size_kwp)
    if kwp <= 0.0:
        raise ValueError("system_size_kwp must be positive.")

    rate_10 = PART_D_CONSTANTS["eeg_fit_up_to_10kwp_eur"]
    rate_40 = PART_D_CONSTANTS["eeg_fit_10_to_40kwp_eur"]

    if kwp <= 10.0:
        return round(rate_10, 5)

    blended = (10.0 * rate_10 + (kwp - 10.0) * rate_40) / kwp
    return round(blended, 5)


def _build_20yr_degraded_flows(
    pv_kw_10yr: np.ndarray,
    load_kw_10yr: np.ndarray,
    yearly_runs: list[dict],
    capacity_kwh: float,
    part_c_constants: dict,
    median_idx: int | None = None,
) -> list[tuple[float, float]]:
    """Computes (grid_import_kwh, grid_export_kwh) for Years 1..20 on the selected median weather year."""
    idx = median_idx if median_idx is not None else _select_median_year_index(yearly_runs)

    deg_rate = PART_D_CONSTANTS["pv_annual_degradation"]
    horizon = PART_D_CONSTANTS["analysis_years"]

    usable_dod = float(part_c_constants.get("usable_dod", PART_C_CONSTANTS["usable_dod"]))
    c_rate_max = float(part_c_constants.get("c_rate_max", PART_C_CONSTANTS["c_rate_max"]))
    eta_chg = float(part_c_constants.get("charge_efficiency", PART_C_CONSTANTS["charge_efficiency"]))
    eta_dis = float(part_c_constants.get("discharge_efficiency", PART_C_CONSTANTS["discharge_efficiency"]))

    flows_20yr: list[tuple[float, float]] = []
    for yr_t in range(1, horizon + 1):
        deg_factor = (1.0 - deg_rate) ** (yr_t - 1)
        dispatch = _run_hourly_dispatch(
            pv_kw=pv_kw_10yr[idx] * deg_factor,
            load_kw=load_kw_10yr[idx],
            capacity_kwh=capacity_kwh,
            usable_dod=usable_dod,
            c_rate_max=c_rate_max,
            eta_chg=eta_chg,
            eta_dis=eta_dis,
        )
        flows_20yr.append((dispatch["grid_import_kwh"], dispatch["grid_export_kwh"]))

    return flows_20yr


def _evaluate_cashflow_case(
    system_size_kwp: float,
    roof_type: str,
    capacity_kwh: float,
    annual_load_kwh: float,
    flows_20yr: list[tuple[float, float]],
    pv_eur_kwp: float,
    batt_eur_kwh: float,
    grid_price_eur_kwh: float,
    fit_eur_kwh: float,
) -> dict:
    """Computes CapEx, Year-1 savings, 20-yr net profit, payback, and NPV for one parameter set."""
    adder_mult = (
        1.0 + PART_D_CONSTANTS["flat_roof_adder_frac"]
        if roof_type == "flat"
        else 1.0
    )
    pv_turnkey_eur = system_size_kwp * pv_eur_kwp * adder_mult
    battery_capex_eur = capacity_kwh * batt_eur_kwh
    total_capex_eur = pv_turnkey_eur + battery_capex_eur

    annual_om_eur = pv_turnkey_eur * PART_D_CONSTANTS["pv_annual_om_frac"]
    yr10_reserve_eur = capacity_kwh * PART_D_CONSTANTS["battery_year10_reserve_eur_kwh"]
    reserve_year = PART_D_CONSTANTS["battery_reserve_year"]
    discount_rate = PART_D_CONSTANTS["real_discount_rate"]

    cumulative = -total_capex_eur
    npv = -total_capex_eur
    payback_years: float | None = None
    year1_gross_savings = 0.0
    year1_net_cashflow = 0.0
    total_gross_savings_20yr = 0.0

    for yr_t, (grid_import_kwh, grid_export_kwh) in enumerate(flows_20yr, start=1):
        avoided_import_kwh = max(0.0, annual_load_kwh - grid_import_kwh)
        gross_savings = (avoided_import_kwh * grid_price_eur_kwh) + (grid_export_kwh * fit_eur_kwh)
        total_gross_savings_20yr += gross_savings
        reserve_cost = yr10_reserve_eur if yr_t == reserve_year else 0.0
        net_cf = gross_savings - annual_om_eur - reserve_cost

        if yr_t == 1:
            year1_gross_savings = gross_savings
            year1_net_cashflow = net_cf

        prev_cum = cumulative
        cumulative += net_cf
        if payback_years is None and cumulative >= 0.0 and net_cf > 0.0:
            fraction = abs(prev_cum) / net_cf
            payback_years = round((yr_t - 1) + fraction, 1)

        npv += net_cf / ((1.0 + discount_rate) ** yr_t)

    return {
        "upfront_cost_eur": round(total_capex_eur, 0),
        "pv_turnkey_eur": round(pv_turnkey_eur, 0),
        "battery_cost_eur": round(battery_capex_eur, 0),
        "year1_gross_savings_eur": round(year1_gross_savings, 0),
        "year1_net_cashflow_eur": round(year1_net_cashflow, 0),
        "total_gross_savings_20yr_eur": round(total_gross_savings_20yr, 0),
        "simple_payback_years": payback_years,
        "net_profit_20yr_eur": round(cumulative, 0),
        "npv_20yr_eur": round(npv, 0),
    }


def run_part_d(
    part_a_result: dict,
    part_b_result: dict,
    part_c_result: dict,
    grid_price_eur_kwh: float,
) -> dict:
    """Executes Part D 20-year valuation across all simulated battery sizes."""
    tariff = round(float(grid_price_eur_kwh), 4)
    min_t = PART_D_CONSTANTS["min_grid_tariff_eur"]
    max_t = PART_D_CONSTANTS["max_grid_tariff_eur"]
    if not (min_t <= tariff <= max_t):
        raise ValueError(
            f"grid_price_eur_kwh={tariff} is outside valid bounds ({min_t}–{max_t} EUR/kWh)."
        )

    system_kwp = float(part_a_result["system_size_kwp"])
    roof_type = str(part_a_result["roof_type"]).strip().lower()
    pv_kw_10yr = part_a_result["pv_kw_10yr"]
    load_kw_10yr = part_b_result["load_kw_10yr"]
    annual_load_kwh = float(part_b_result["annual_consumption_kwh"])

    fit_eur_kwh = compute_eeg_feed_in_tariff(system_kwp)

    pv_low, pv_base, pv_high = PART_D_CONSTANTS["pv_cost_eur_kwp"]
    batt_low, batt_base, batt_high = PART_D_CONSTANTS["battery_cost_eur_kwh"]

    part_c_constants = part_c_result.get("part_c_constants", {})
    scenarios_in = part_c_result["battery_scenarios"]

    valuations_by_capacity = {}
    for cap_val, scenario in sorted(scenarios_in.items()):
        cap = float(cap_val)
        flows_20yr = _build_20yr_degraded_flows(
            pv_kw_10yr=pv_kw_10yr,
            load_kw_10yr=load_kw_10yr,
            yearly_runs=scenario["yearly_runs"],
            capacity_kwh=cap,
            part_c_constants=part_c_constants,
            median_idx=scenario.get("median_weather_year_index"),
        )

        base_case = _evaluate_cashflow_case(
            system_size_kwp=system_kwp,
            roof_type=roof_type,
            capacity_kwh=cap,
            annual_load_kwh=annual_load_kwh,
            flows_20yr=flows_20yr,
            pv_eur_kwp=pv_base,
            batt_eur_kwh=batt_base,
            grid_price_eur_kwh=tariff,
            fit_eur_kwh=fit_eur_kwh,
        )

        low_quote_case = _evaluate_cashflow_case(
            system_size_kwp=system_kwp,
            roof_type=roof_type,
            capacity_kwh=cap,
            annual_load_kwh=annual_load_kwh,
            flows_20yr=flows_20yr,
            pv_eur_kwp=pv_low,
            batt_eur_kwh=batt_low,
            grid_price_eur_kwh=tariff,
            fit_eur_kwh=fit_eur_kwh,
        )

        high_quote_case = _evaluate_cashflow_case(
            system_size_kwp=system_kwp,
            roof_type=roof_type,
            capacity_kwh=cap,
            annual_load_kwh=annual_load_kwh,
            flows_20yr=flows_20yr,
            pv_eur_kwp=pv_high,
            batt_eur_kwh=batt_high,
            grid_price_eur_kwh=tariff,
            fit_eur_kwh=fit_eur_kwh,
        )

        valuations_by_capacity[cap] = {
            "capacity_kwh": cap,
            "upfront_cost_eur": {
                "base": base_case["upfront_cost_eur"],
                "range": (low_quote_case["upfront_cost_eur"], high_quote_case["upfront_cost_eur"]),
            },
            "year1_gross_savings_eur": {
                "base": base_case["year1_gross_savings_eur"],
                "range": (base_case["year1_gross_savings_eur"], base_case["year1_gross_savings_eur"]),
            },
            "year1_net_cashflow_eur": {
                "base": base_case["year1_net_cashflow_eur"],
                "range": (high_quote_case["year1_net_cashflow_eur"], low_quote_case["year1_net_cashflow_eur"]),
            },
            "simple_payback_years": {
                "base": base_case["simple_payback_years"],
                "range": (low_quote_case["simple_payback_years"], high_quote_case["simple_payback_years"]),
            },
            "net_profit_20yr_eur": {
                "base": base_case["net_profit_20yr_eur"],
                "range": (high_quote_case["net_profit_20yr_eur"], low_quote_case["net_profit_20yr_eur"]),
            },
            "npv_20yr_eur": {
                "base": base_case["npv_20yr_eur"],
                "range": (high_quote_case["npv_20yr_eur"], low_quote_case["npv_20yr_eur"]),
            },
            "cases": {
                "base": base_case,
                "low_quote": low_quote_case,
                "high_quote": high_quote_case,
            },
        }

    pv_only_profit_base = valuations_by_capacity.get(0.0, {}).get("net_profit_20yr_eur", {}).get("base")
    if pv_only_profit_base is not None:
        for cap, val in valuations_by_capacity.items():
            val["marginal_battery_profit_20yr_base_eur"] = round(
                val["net_profit_20yr_eur"]["base"] - pv_only_profit_base, 0
            )

    return {
        "analysis_years": PART_D_CONSTANTS["analysis_years"],
        "grid_price_eur_kwh": tariff,
        "feed_in_tariff_eur_kwh": fit_eur_kwh,
        "compliant_meter_cabinet_assumed": True,
        "valuations_by_capacity": valuations_by_capacity,
        "part_d_constants": PART_D_CONSTANTS,
    }


# ==============================================================================
# PART E: MARGINAL BATTERY SIZING ENGINE (0 -> 5 -> 10 -> 15 kWh)
# ==============================================================================

PART_E_CONSTANTS = {
    "min_pv_kwp_for_battery": 3.5,               # Below 3.5 kWp -> recommend 0 kWh
    "standard_household_max_payback_yrs": 11.5,  # Standard household limit (yrs)
    "high_self_use_max_payback_yrs": 10.0,       # Optional elevated self-use ceiling (yrs)
    "near_threshold_window_yrs": 0.5,            # Borderline indicator window (+/- yrs)
}


def run_part_e(
    part_a_result: dict,
    part_d_result: dict,
    high_self_use_profile: bool = False,
) -> dict:
    """Evaluates 0 -> 5 -> 10 -> 15 kWh steps via marginal payback and returns structured results."""
    system_kwp = float(part_a_result["system_size_kwp"])
    analysis_years = float(part_d_result.get("analysis_years", 20))
    valuations = part_d_result["valuations_by_capacity"]
    ordered_caps = sorted(float(c) for c in valuations.keys())

    min_kwp = PART_E_CONSTANTS["min_pv_kwp_for_battery"]
    payback_limit = (
        PART_E_CONSTANTS["high_self_use_max_payback_yrs"]
        if high_self_use_profile
        else PART_E_CONSTANTS["standard_household_max_payback_yrs"]
    )
    near_window = PART_E_CONSTANTS["near_threshold_window_yrs"]

    step_evaluations: list[dict] = []
    recommended_kwh = 0.0
    stop_code = "max_tier_reached"

    if system_kwp < min_kwp:
        recommended_kwh = 0.0
        stop_code = "below_min_kwp"
    else:
        for i in range(len(ordered_caps) - 1):
            prev_cap = ordered_caps[i]
            next_cap = ordered_caps[i + 1]

            prev_val = valuations[prev_cap]
            next_val = valuations[next_cap]

            prev_capex = float(prev_val["upfront_cost_eur"]["base"])
            next_capex = float(next_val["upfront_cost_eur"]["base"])
            delta_capex = round(next_capex - prev_capex, 0)

            prev_avg_bill_sav = float(prev_val["cases"]["base"]["total_gross_savings_20yr_eur"]) / analysis_years
            next_avg_bill_sav = float(next_val["cases"]["base"]["total_gross_savings_20yr_eur"]) / analysis_years
            delta_avg_bill_sav = round(next_avg_bill_sav - prev_avg_bill_sav, 2)

            prev_avg_cf = (prev_capex + float(prev_val["net_profit_20yr_eur"]["base"])) / analysis_years
            next_avg_cf = (next_capex + float(next_val["net_profit_20yr_eur"]["base"])) / analysis_years
            delta_avg_cf = round(next_avg_cf - prev_avg_cf, 2)

            prev_yr1_sav = float(prev_val["year1_gross_savings_eur"]["base"])
            next_yr1_sav = float(next_val["year1_gross_savings_eur"]["base"])
            delta_yr1_sav = round(next_yr1_sav - prev_yr1_sav, 0)

            if delta_avg_bill_sav > 0.0 and delta_capex > 0.0:
                marginal_payback: float | None = round(delta_capex / delta_avg_bill_sav, 1)
                passes = marginal_payback <= payback_limit
                near_threshold = abs(marginal_payback - payback_limit) <= near_window
                fail_code = "payback_exceeded"
            elif delta_capex <= 0.0:
                marginal_payback = 0.0
                passes = True
                near_threshold = False
                fail_code = "max_tier_reached"
            else:
                marginal_payback = None
                passes = False
                near_threshold = False
                fail_code = "zero_marginal_gain"

            step_evaluations.append({
                "from_kwh": prev_cap,
                "to_kwh": next_cap,
                "delta_capex_eur": delta_capex,
                "delta_avg_annual_bill_savings_eur": delta_avg_bill_sav,
                "delta_avg_annual_net_cf_eur": delta_avg_cf,
                "delta_year1_savings_eur": delta_yr1_sav,
                "marginal_payback_years": marginal_payback,
                "threshold_years": payback_limit,
                "passes": passes,
                "near_threshold": near_threshold,
                "status_code": "passed" if passes else fail_code,
            })

            if passes:
                recommended_kwh = next_cap
            else:
                stop_code = fail_code
                break

    return {
        "recommended_battery_kwh": recommended_kwh,
        "system_size_kwp": system_kwp,
        "small_system_rule_triggered": system_kwp < min_kwp,
        "high_self_use_profile": bool(high_self_use_profile),
        "payback_threshold_years": payback_limit,
        "stop_code": stop_code,
        "step_evaluations": step_evaluations,
        "part_e_constants": PART_E_CONSTANTS,
    }


# ==============================================================================
# COMBINED PIPELINE RUNNER FOR UI / CALLERS
# ==============================================================================

def run_full_pipeline(
    postal_code: str,
    roof_type: str,
    direction: str,
    roof_area_m2: float | None,
    roof_preset: str,
    annual_kwh: float,
    panel_tier: str,
    grid_price_eur_kwh: float,
    high_self_use_profile: bool = False,
) -> dict:
    """Runs Parts A through E sequentially for a standard household load profile."""
    part_a = run_part_a(
        postal_code=postal_code,
        roof_type=roof_type,
        direction=direction,
        roof_area_m2=roof_area_m2,
        roof_preset=roof_preset,
        panel_tier=panel_tier,
    )
    part_b = run_part_b(
        annual_consumption_kwh=annual_kwh,
    )
    part_c = run_part_c(
        part_a_result=part_a,
        part_b_result=part_b,
    )
    part_d = run_part_d(
        part_a_result=part_a,
        part_b_result=part_b,
        part_c_result=part_c,
        grid_price_eur_kwh=grid_price_eur_kwh,
    )
    part_e = run_part_e(
        part_a_result=part_a,
        part_d_result=part_d,
        high_self_use_profile=high_self_use_profile,
    )
    return {
        "part_a": part_a,
        "part_b": part_b,
        "part_c": part_c,
        "part_d": part_d,
        "part_e": part_e,
    }
