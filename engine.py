import functools
import hashlib
import math
from pathlib import Path
import numpy as np
import pandas as pd
import pgeocode
import pvlib
import scipy.optimize as opt
from scipy.sparse import lil_matrix
from oemof.demand import bdew

# ==============================================================================
# 1. 2026 GERMAN MARKET & STATUTORY CONSTANTS
# ==============================================================================

CACHE_DIR = Path("./pvgis_cache")
CACHE_DIR.mkdir(exist_ok=True)

# Statutory EEG 2023 feed-in tariff tiers (1 Aug – 31 Dec 2026)
EEG_PARTIAL_UP_TO_10KWP = 0.0770       # 7.70 ct/kWh (Teileinspeisung <= 10 kWp)
EEG_PARTIAL_10_TO_40KWP = 0.0666       # 6.66 ct/kWh (Teileinspeisung 10–40 kWp)
EEG_FULL_UP_TO_10KWP = 0.1222          # 12.22 ct/kWh (Volleinspeisung <= 10 kWp)
EEG_FULL_10_TO_40KWP = 0.1024          # 10.24 ct/kWh (Volleinspeisung 10–40 kWp)

# Additional annual load blocks (kWh/yr)
EV_ANNUAL_KWH = 2800.0
HP_ANNUAL_KWH = 3500.0

# § 14a EnWG annual flat grid-fee rebate (Modul 1 average across German DSOs, EUR/yr)
ENWG_14A_MODUL1_REBATE_EUR = 150.0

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

# Turnkey residential PV benchmarks in Germany (0% VAT <= 30 kWp, EUR/kWp)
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


def _safe_round_int(value: float, default: int = 0) -> int:
    try:
        val = float(value)
        if not math.isfinite(val):
            return default
        return int(round(val))
    except (TypeError, ValueError):
        return default


# ==============================================================================
# 2. LOCATION, TARIFF & ROOF / INVERTER SIZING
# ==============================================================================

@functools.lru_cache(maxsize=8)
def _get_nominatim(country_code: str):
    return pgeocode.Nominatim(country_code)


def resolve_location(postal_code: str, country: str = "DE") -> dict:
    nomi = _get_nominatim(country.lower())
    loc = nomi.query_postal_code(str(postal_code).strip())
    if pd.isna(loc.latitude) or pd.isna(loc.longitude):
        raise ValueError(f"Could not resolve postal code '{postal_code}' in '{country}'.")

    raw_place = "" if pd.isna(loc.place_name) else str(loc.place_name)
    place_clean = raw_place.split(",")[0].strip() or str(postal_code).strip()

    raw_state = "" if pd.isna(loc.state_name) else str(loc.state_name).strip()
    state_clean = raw_state if raw_state else "Germany"

    return {
        "postal_code": str(postal_code).strip(),
        "country": country.upper(),
        "place": place_clean,
        "state": state_clean,
        "lat": float(loc.latitude),
        "lon": float(loc.longitude),
    }


def get_state_grid_band(state_name: str) -> tuple[float, float]:
    """Matches German state name (including common English/ASCII spellings) to price band."""
    if not state_name or state_name.strip().lower() in {"nan", "none", "germany"}:
        return DEFAULT_GRID_PRICE_BAND_EUR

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
    dc_ac_ratio: float = 1.15,
) -> dict:
    if roof_type not in PACKING_FACTOR:
        raise ValueError(f"Invalid roof_type='{roof_type}'. Choose 'slanted' or 'flat'.")
    if panel_tier not in PANEL_TIERS:
        raise ValueError(f"Invalid panel_tier='{panel_tier}'.")
    if dc_ac_ratio < 0.90 or dc_ac_ratio > 1.50:
        raise ValueError("DC/AC ratio must be between 0.90 and 1.50.")

    if custom_roof_area_m2 is not None:
        if custom_roof_area_m2 < 10.0 or custom_roof_area_m2 > 150.0:
            raise ValueError(
                "Custom roof area must be between 10 m² and 150 m² (residential <= 30 kWp scope)."
            )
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
    inverter_kw = round(system_kwp / dc_ac_ratio, 2)

    return {
        "roof_label": roof_label,
        "gross_area_m2": gross_area_m2,
        "usable_area_m2": round(usable_area_m2, 1),
        "panel_tier": panel_tier,
        "panel_tier_name": tier["name"],
        "panel_wp": tier["panel_wp"],
        "panel_count": panel_count,
        "system_kwp": system_kwp,
        "inverter_kw": inverter_kw,
        "dc_ac_ratio": dc_ac_ratio,
        "pv_cost_low_eur": _safe_round_int(system_kwp * tier["cost_per_kwp"][0]),
        "pv_cost_high_eur": _safe_round_int(system_kwp * tier["cost_per_kwp"][1]),
    }


def calculate_eeg_rate(system_kwp: float, full_feed_in: bool = False) -> float:
    """
    Blended statutory German EEG feed-in rate (EUR/kWh) up to 40 kWp
    for partial feed-in (Teileinspeisung) or full feed-in (Volleinspeisung).
    """
    effective_kwp = min(system_kwp, 40.0)
    r1 = EEG_FULL_UP_TO_10KWP if full_feed_in else EEG_PARTIAL_UP_TO_10KWP
    r2 = EEG_FULL_10_TO_40KWP if full_feed_in else EEG_PARTIAL_10_TO_40KWP

    if effective_kwp <= 10.0:
        return r1
    tier1_kwp = 10.0
    tier2_kwp = effective_kwp - 10.0
    blended = ((tier1_kwp * r1) + (tier2_kwp * r2)) / effective_kwp
    return round(blended, 5)


# ==============================================================================
# 3. CACHED PVGIS 8,760-HOUR SOLAR YIELD & INVERTER CLIPPING MODEL
# ==============================================================================

def _align_pvgis_to_local_year(series: pd.Series, year: int = 2023) -> np.ndarray:
    """
    Converts a PVGIS UTC hourly Series (whose timestamps carry :10/:30 offsets)
    to Europe/Berlin local wall-clock hours (Jan 1 00:00 .. Dec 31 23:00).
    """
    s = pd.to_numeric(series, errors="coerce").astype(float)

    if isinstance(s.index, pd.DatetimeIndex):
        if s.index.tz is None:
            s.index = s.index.tz_localize("UTC")
        else:
            s.index = s.index.tz_convert("UTC")

        s.index = s.index.floor("1h")
        s = s[~s.index.duplicated(keep="first")].sort_index()

        s_berlin = s.tz_convert("Europe/Berlin")
        local_wall_index = s_berlin.index.tz_localize(None)
        s_local = pd.Series(s_berlin.to_numpy(dtype=float), index=local_wall_index)
        s_local = s_local[~s_local.index.duplicated(keep="first")].sort_index()

        target_index = pd.date_range(f"{year}-01-01 00:00", periods=8760, freq="1h")
        aligned = s_local.reindex(target_index).interpolate(method="linear").bfill().ffill()
        arr = aligned.to_numpy(dtype=float)[:8760]
    else:
        arr = s.to_numpy(dtype=float)[:8760]

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if len(arr) < 8760:
        arr = np.pad(arr, (0, 8760 - len(arr)), mode="edge")
    return arr[:8760]


def fetch_unit_pv_profile(lat: float, lon: float, roof_type: str, direction: str) -> np.ndarray:
    """
    Returns an 8,760-element numpy array of hourly PV output (kW per 1 kWp installed)
    in Europe/Berlin local clock time from EU PVGIS. Caches results on disk.
    """
    if roof_type == "flat":
        orientations = [(12, 90), (12, 270)]
        dir_key = "ew_flat"
    elif direction == "south":
        orientations = [(35, 180)]
        dir_key = direction
    elif direction == "east_west":
        orientations = [(35, 90), (35, 270)]
        dir_key = direction
    elif direction == "east":
        orientations = [(35, 90)]
        dir_key = direction
    elif direction == "west":
        orientations = [(35, 270)]
        dir_key = direction
    elif direction == "north":
        orientations = [(35, 0)]
        dir_key = direction
    else:
        raise ValueError(
            f"Invalid roof_type='{roof_type}' or direction='{direction}'. "
            "Choose 'south', 'east_west', 'east', 'west', or 'north'."
        )

    cache_key = f"berlin_v2_{round(lat, 2)}_{round(lon, 2)}_{roof_type}_{dir_key}"
    cache_hash = hashlib.md5(cache_key.encode()).hexdigest()[:12]
    cache_file = CACHE_DIR / f"pv_{cache_hash}.npy"

    if cache_file.exists():
        cached = np.load(cache_file)
        if len(cached) == 8760 and np.isfinite(cached).all() and float(cached.sum()) > 100.0:
            return cached

    try:
        hourly_curves = []
        for tilt, azimuth in orientations:
            data, _ = pvlib.iotools.get_pvgis_hourly(
                latitude=lat,
                longitude=lon,
                start=2023,
                end=2023,
                surface_tilt=tilt,
                surface_azimuth=azimuth,
                pvcalculation=True,
                peakpower=1.0,
                loss=10.0,
                components=False,
            )
            kw_series = data["P"] / 1000.0
            hourly_curves.append(_align_pvgis_to_local_year(kw_series, year=2023))

        profile = np.mean(hourly_curves, axis=0)
        if not np.isfinite(profile).all() or float(profile.sum()) <= 100.0:
            raise ValueError("PVGIS returned empty or invalid irradiance values.")

        np.save(cache_file, profile)
        return profile
    except Exception as exc:
        raise RuntimeError(
            f"Could not fetch real solar data from PVGIS right now ({exc}). "
            "Please wait a few seconds and try again."
        ) from exc


def apply_inverter_model(
    raw_pv_kw: np.ndarray,
    inverter_kw: float,
    standby_draw_kw: float = 0.025,
) -> tuple[np.ndarray, float]:
    """
    Applies part-load inverter efficiency weighting, AC rated power clipping (DC/AC oversizing),
    and nighttime hybrid-inverter standby consumption.
    Returns (net_ac_pv_kw, clipping_loss_kwh).
    """
    if inverter_kw <= 0.0:
        return np.zeros_like(raw_pv_kw), 0.0

    dc_est_kw = raw_pv_kw / 0.985
    load_frac = np.clip(dc_est_kw / inverter_kw, 0.0, 1.5)

    # Part-load European inverter efficiency curve (~94% at 5% load, ~98.2% at 30–100% load)
    eta_inv = np.where(
        load_frac > 0.005,
        0.984 - 0.003 / np.maximum(load_frac, 0.04) - 0.008 * (load_frac ** 2),
        0.0,
    )
    eta_inv = np.clip(eta_inv, 0.0, 0.985)

    unclipped_ac = dc_est_kw * eta_inv
    clipped_ac = np.minimum(unclipped_ac, inverter_kw)
    clipping_loss_kwh = float(np.sum(unclipped_ac - clipped_ac))

    net_ac = np.where(clipped_ac > standby_draw_kw, clipped_ac - standby_draw_kw, 0.0)
    return net_ac, round(clipping_loss_kwh, 1)


# ==============================================================================
# 4. BDEW H0_DYN LOAD PROFILE & SYNTHETIC EPEX DAY-AHEAD SPOT SERIES
# ==============================================================================

def build_hourly_load(
    annual_kwh: float,
    year: int = 2023,
    daytime_home: bool = False,
    has_ev: bool = False,
    has_heat_pump: bool = False,
) -> np.ndarray:
    """
    Generates an 8,760-hour German residential demand curve (kWh/h) in local time
    using the BDEW dynamic household profile (h0_dyn) plus EV and heat pump load blocks.
    """
    e_slp = bdew.ElecSlp(year=year)
    slp_15min = e_slp.get_scaled_profiles({"h0_dyn": float(annual_kwh)})["h0_dyn"]

    hourly_series = slp_15min.resample("1h").mean()
    if len(hourly_series) == 8784:
        feb29 = (hourly_series.index.month == 2) & (hourly_series.index.day == 29)
        hourly_series = hourly_series[~feb29]

    load_kw = np.nan_to_num(hourly_series.to_numpy(dtype=float)[:8760], nan=0.0)
    if float(load_kw.sum()) <= 0.0:
        raise RuntimeError("Failed to generate BDEW h0_dyn household load profile.")
    load_kw = load_kw * (float(annual_kwh) / float(load_kw.sum()))

    hour_of_day = np.arange(8760) % 24

    # Shift 12% of base household load from evening/night into daytime (09:00–16:00)
    if daytime_home:
        day_mask = (hour_of_day >= 9) & (hour_of_day <= 16)
        shift_kwh = 0.12 * annual_kwh
        off_peak_total = float(load_kw[~day_mask].sum())
        if off_peak_total > shift_kwh:
            load_kw[~day_mask] *= (off_peak_total - shift_kwh) / off_peak_total
            load_kw[day_mask] += shift_kwh / day_mask.sum()

    # Add EV home charging (+2,800 kWh/yr)
    if has_ev:
        if daytime_home:
            ev_mask = np.where((hour_of_day >= 11) & (hour_of_day <= 15), 1.0, 0.0)
        else:
            ev_mask = np.where((hour_of_day >= 17) & (hour_of_day <= 21), 1.0, 0.0)
        load_kw += ev_mask * (EV_ANNUAL_KWH / ev_mask.sum())

    # Add heat pump demand (+3,500 kWh/yr) weighted by German monthly heating demand
    if has_heat_pump:
        monthly_hp_weights = np.array(
            [0.19, 0.17, 0.13, 0.07, 0.02, 0.00, 0.00, 0.00, 0.02, 0.08, 0.14, 0.18]
        )
        month_index = pd.date_range(f"{year}-01-01", periods=8760, freq="1h").month.to_numpy() - 1
        seasonal_weight = monthly_hp_weights[month_index]

        daily_weight = np.where((hour_of_day >= 10) & (hour_of_day <= 16), 1.35, 0.85)
        hp_shape = seasonal_weight * daily_weight
        load_kw += hp_shape * (HP_ANNUAL_KWH / hp_shape.sum())

    return np.nan_to_num(load_kw, nan=0.0, posinf=0.0, neginf=0.0)


def build_spot_and_dynamic_tariff(
    base_retail_eur: float,
    enwg_14a_modul3: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generates a calibrated 8,760-hour German EPEX day-ahead spot series and dynamic retail
    tariff (EUR/kWh) whose annual mean equals `base_retail_eur`, including spring/summer
    midday negative-spot hours and optional § 14a EnWG Modul 3 off-peak grid-fee reduction.
    """
    t = np.arange(8760)
    doy = t // 24
    hod = t % 24

    seasonal = 0.085 + 0.035 * np.cos(2 * np.pi * (doy - 15) / 365.0)
    diurnal = (
        -0.015 * np.exp(-((hod - 3.5) / 2.2) ** 2)
        + 0.025 * np.exp(-((hod - 8.0) / 1.8) ** 2)
        - 0.045 * np.exp(-((hod - 13.0) / 2.3) ** 2)
        + 0.055 * np.exp(-((hod - 19.5) / 2.2) ** 2)
    )
    summer_dip = (
        -0.045
        * np.maximum(0.0, np.sin(np.pi * (doy - 75) / 210.0))
        * np.exp(-((hod - 13.0) / 2.0) ** 2)
    )
    rng = np.random.default_rng(seed=42)
    daily_noise = np.repeat(rng.normal(0.0, 0.022, size=365), 24)

    spot_eur = seasonal + diurnal + summer_dip + daily_noise
    fixed_adder = max(0.12, base_retail_eur - float(np.mean(spot_eur)))
    retail_eur = np.maximum(0.05, spot_eur + fixed_adder)

    # § 14a EnWG Modul 3: time-variable grid fee discount (~5.5 ct/kWh off-peak 00:00–05:00 & 11:00–15:00)
    if enwg_14a_modul3:
        off_peak_mask = ((hod >= 0) & (hod <= 5)) | ((hod >= 11) & (hod <= 15))
        retail_eur = np.where(off_peak_mask, np.maximum(0.05, retail_eur - 0.055), retail_eur)

    return spot_eur, retail_eur


# ==============================================================================
# 5. BATTERY DISPATCH ENGINES (RULE-BASED vs. ROLLING-HORIZON MILP)
# ==============================================================================

def simulate_rule_based_flow(
    pv_kw: np.ndarray,
    load_kw: np.ndarray,
    battery_kwh: float = 0.0,
    export_cap_kw: float = np.inf,
    eeg_rate_arr: np.ndarray | float = 0.0770,
    retail_price_arr: np.ndarray | float = 0.364,
) -> tuple[dict, dict]:
    """
    Hourly rule-based self-consumption dispatch with Solarspitzengesetz export cap
    and negative spot-price zero-EEG accounting.
    """
    usable_cap = battery_kwh * 0.85
    max_power_kw = battery_kwh * 0.50
    eta = 0.96
    soc = usable_cap * 0.50

    n_hours = len(pv_kw)
    eeg_vec = np.full(n_hours, float(eeg_rate_arr)) if np.isscalar(eeg_rate_arr) else np.asarray(eeg_rate_arr)
    ret_vec = np.full(n_hours, float(retail_price_arr)) if np.isscalar(retail_price_arr) else np.asarray(retail_price_arr)

    direct_arr = np.zeros(n_hours)
    batt_dis_arr = np.zeros(n_hours)
    batt_chg_arr = np.zeros(n_hours)
    export_arr = np.zeros(n_hours)
    curtailed_arr = np.zeros(n_hours)
    import_arr = np.zeros(n_hours)
    soc_arr = np.zeros(n_hours)

    for i, (pv, load) in enumerate(zip(pv_kw, load_kw)):
        direct = min(pv, load)
        surplus = pv - direct
        deficit = load - direct

        charged = 0.0
        if surplus > 0.0 and usable_cap > 0.0 and soc < usable_cap:
            charged = min(surplus, max_power_kw, (usable_cap - soc) / eta)
            soc += charged * eta
            surplus -= charged

        exported = min(surplus, export_cap_kw)
        curtailed = surplus - exported

        discharged = 0.0
        if deficit > 0.0 and usable_cap > 0.0 and soc > 0.0:
            discharged = min(deficit, max_power_kw, soc * eta)
            soc -= discharged / eta
            deficit -= discharged

        direct_arr[i] = direct
        batt_chg_arr[i] = charged
        batt_dis_arr[i] = discharged
        export_arr[i] = exported
        curtailed_arr[i] = curtailed
        import_arr[i] = deficit
        soc_arr[i] = soc

    direct_self_use = float(direct_arr.sum())
    batt_discharge_to_load = float(batt_dis_arr.sum())
    grid_export = float(export_arr.sum())
    curtailed_pv = float(curtailed_arr.sum())
    grid_import = float(import_arr.sum())
    total_pv = float(pv_kw.sum())
    total_load = float(load_kw.sum())
    total_self_use = direct_self_use + batt_discharge_to_load

    yr1_eeg_revenue_mid = float(np.sum(export_arr * eeg_vec))
    yr1_bill_savings_mid = float(np.sum((direct_arr + batt_dis_arr) * ret_vec))
    zero_eeg_export_kwh = float(np.sum(export_arr[eeg_vec <= 0.0]))

    summary = {
        "battery_kwh": battery_kwh,
        "dispatch_mode": "rule_based",
        "total_pv_kwh": round(total_pv, 1),
        "total_load_kwh": round(total_load, 1),
        "direct_self_use_kwh": round(direct_self_use, 1),
        "battery_self_use_kwh": round(batt_discharge_to_load, 1),
        "grid_to_batt_kwh": 0.0,
        "total_self_use_kwh": round(total_self_use, 1),
        "grid_export_kwh": round(grid_export, 1),
        "zero_eeg_export_kwh": round(zero_eeg_export_kwh, 1),
        "curtailed_pv_kwh": round(curtailed_pv, 1),
        "grid_import_kwh": round(grid_import, 1),
        "self_sufficiency_pct": round((total_self_use / total_load * 100.0) if total_load > 0 else 0.0, 1),
        "self_consumption_pct": round((total_self_use / total_pv * 100.0) if total_pv > 0 else 0.0, 1),
        "yr1_eeg_revenue_mid_eur": yr1_eeg_revenue_mid,
        "yr1_bill_savings_mid_eur": yr1_bill_savings_mid,
    }
    hourly_arrays = {
        "direct": direct_arr,
        "batt_dis": batt_dis_arr,
        "batt_chg": batt_chg_arr,
        "export": export_arr,
        "curtailed": curtailed_arr,
        "import": import_arr,
        "soc": soc_arr,
    }
    return summary, hourly_arrays


def optimize_battery_rolling_milp(
    pv_kw: np.ndarray,
    load_kw: np.ndarray,
    battery_kwh: float,
    retail_price_arr: np.ndarray,
    eeg_rate_arr: np.ndarray,
    export_cap_kw: float = np.inf,
    cycle_cost_eur_per_kwh: float = 0.025,
    horizon_h: int = 48,
    step_h: int = 24,
) -> tuple[dict, dict]:
    """
    Rolling-horizon LP/MILP battery dispatch optimizer using scipy.optimize.milp (HiGHS).
    Co-optimizes solar self-consumption, dynamic spot/§14a tariff arbitrage, export cap
    peak-shaving, and battery cycle degradation cost.
    """
    if battery_kwh <= 0.0:
        summ, arrs = simulate_rule_based_flow(
            pv_kw=pv_kw,
            load_kw=load_kw,
            battery_kwh=0.0,
            export_cap_kw=export_cap_kw,
            eeg_rate_arr=eeg_rate_arr,
            retail_price_arr=retail_price_arr,
        )
        summ["dispatch_mode"] = "milp_arbitrage"
        return summ, arrs

    n_hours = len(pv_kw)
    usable_cap = battery_kwh * 0.85
    max_power_kw = battery_kwh * 0.50
    eta = 0.96
    soc = usable_cap * 0.50

    p_chg_all = np.zeros(n_hours)
    p_dis_all = np.zeros(n_hours)
    p_imp_all = np.zeros(n_hours)
    p_exp_all = np.zeros(n_hours)
    p_curt_all = np.zeros(n_hours)
    soc_all = np.zeros(n_hours)

    for start in range(0, n_hours, step_h):
        end = min(n_hours, start + horizon_h)
        H = end - start
        pv_h = pv_kw[start:end]
        ld_h = load_kw[start:end]
        ret_h = retail_price_arr[start:end]
        eeg_h = eeg_rate_arr[start:end]

        n_vars = 6 * H
        c = np.zeros(n_vars)
        lb = np.zeros(n_vars)
        ub = np.zeros(n_vars)

        for t in range(H):
            c[0 * H + t] = cycle_cost_eur_per_kwh
            c[1 * H + t] = cycle_cost_eur_per_kwh
            c[2 * H + t] = ret_h[t]
            c[3 * H + t] = -eeg_h[t]
            c[4 * H + t] = 0.0
            c[5 * H + t] = 0.0

            ub[0 * H + t] = max_power_kw
            ub[1 * H + t] = max_power_kw
            ub[2 * H + t] = np.inf
            ub[3 * H + t] = export_cap_kw
            ub[4 * H + t] = max(0.0, float(pv_h[t]))
            ub[5 * H + t] = usable_cap

        # Terminal SoC shadow price so horizon boundary does not artificially dump SoC
        c[5 * H + (H - 1)] = -0.5 * float(np.mean(ret_h)) * eta

        A = lil_matrix((2 * H, n_vars))
        b = np.zeros(2 * H)

        for t in range(H):
            # Power balance: p_imp - p_exp - p_curt - p_chg + p_dis = load - pv
            A[t, 0 * H + t] = -1.0
            A[t, 1 * H + t] = 1.0
            A[t, 2 * H + t] = 1.0
            A[t, 3 * H + t] = -1.0
            A[t, 4 * H + t] = -1.0
            b[t] = ld_h[t] - pv_h[t]

            # SoC balance: soc_t - soc_{t-1} - eta * p_chg + (1/eta) * p_dis = 0
            row = H + t
            A[row, 5 * H + t] = 1.0
            A[row, 0 * H + t] = -eta
            A[row, 1 * H + t] = 1.0 / eta
            if t == 0:
                b[row] = soc
            else:
                A[row, 5 * H + (t - 1)] = -1.0
                b[row] = 0.0

        res = opt.milp(
            c=c,
            bounds=opt.Bounds(lb, ub),
            constraints=opt.LinearConstraint(A.tocsc(), b, b),
        )
        if not res.success:
            raise RuntimeError(f"MILP dispatch failed at hour {start}: {res.message}")

        x = res.x
        commit = min(step_h, H)
        p_chg_all[start : start + commit] = x[0 * H : 0 * H + commit]
        p_dis_all[start : start + commit] = x[1 * H : 1 * H + commit]
        p_imp_all[start : start + commit] = x[2 * H : 2 * H + commit]
        p_exp_all[start : start + commit] = x[3 * H : 3 * H + commit]
        p_curt_all[start : start + commit] = x[4 * H : 4 * H + commit]
        soc_all[start : start + commit] = x[5 * H : 5 * H + commit]
        soc = float(x[5 * H + (commit - 1)])

    direct_arr = np.minimum(pv_kw, load_kw)
    pv_surplus_arr = np.maximum(0.0, pv_kw - direct_arr)
    pv_to_batt_arr = np.minimum(p_chg_all, pv_surplus_arr)
    grid_to_batt_arr = np.maximum(0.0, p_chg_all - pv_to_batt_arr)

    solar_share = float(pv_to_batt_arr.sum()) / float(p_chg_all.sum()) if p_chg_all.sum() > 0 else 1.0
    batt_solar_to_load_arr = p_dis_all * solar_share

    total_pv = float(pv_kw.sum())
    total_load = float(load_kw.sum())
    solar_self_use = float(direct_arr.sum() + batt_solar_to_load_arr.sum())

    baseline_import_cost = float(np.sum(load_kw * retail_price_arr))
    optimized_import_cost = float(np.sum(p_imp_all * retail_price_arr))
    yr1_bill_savings_mid = max(0.0, baseline_import_cost - optimized_import_cost)
    yr1_eeg_revenue_mid = float(np.sum(p_exp_all * eeg_rate_arr))
    zero_eeg_export_kwh = float(np.sum(p_exp_all[eeg_rate_arr <= 0.0]))

    summary = {
        "battery_kwh": battery_kwh,
        "dispatch_mode": "milp_arbitrage",
        "total_pv_kwh": round(total_pv, 1),
        "total_load_kwh": round(total_load, 1),
        "direct_self_use_kwh": round(float(direct_arr.sum()), 1),
        "battery_self_use_kwh": round(float(batt_solar_to_load_arr.sum()), 1),
        "grid_to_batt_kwh": round(float(grid_to_batt_arr.sum()), 1),
        "total_self_use_kwh": round(solar_self_use, 1),
        "grid_export_kwh": round(float(p_exp_all.sum()), 1),
        "zero_eeg_export_kwh": round(zero_eeg_export_kwh, 1),
        "curtailed_pv_kwh": round(float(p_curt_all.sum()), 1),
        "grid_import_kwh": round(float(p_imp_all.sum()), 1),
        "self_sufficiency_pct": round((solar_self_use / total_load * 100.0) if total_load > 0 else 0.0, 1),
        "self_consumption_pct": round((solar_self_use / total_pv * 100.0) if total_pv > 0 else 0.0, 1),
        "yr1_eeg_revenue_mid_eur": yr1_eeg_revenue_mid,
        "yr1_bill_savings_mid_eur": yr1_bill_savings_mid,
    }
    hourly_arrays = {
        "direct": direct_arr,
        "batt_dis": p_dis_all,
        "batt_chg": p_chg_all,
        "export": p_exp_all,
        "curtailed": p_curt_all,
        "import": p_imp_all,
        "soc": soc_all,
    }
    return summary, hourly_arrays


# ==============================================================================
# 6. 20-YEAR DCF FINANCIAL ENGINE, MONTE CARLO RISK & RECOMMENDATION
# ==============================================================================

def _calculate_irr(cashflows: np.ndarray) -> float | None:
    """Computes Internal Rate of Return (IRR) via bracketed bisection on NPV(r) = 0."""
    if cashflows[0] >= 0 or np.all(cashflows <= 0):
        return None
    years = np.arange(len(cashflows), dtype=float)

    def npv_at(r: float) -> float:
        return float(np.sum(cashflows / ((1.0 + r) ** years)))

    lo, hi = -0.50, 1.50
    f_lo, f_hi = npv_at(lo), npv_at(hi)
    if f_lo * f_hi > 0:
        return None
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f_mid = npv_at(mid)
        if abs(f_mid) < 1e-6:
            return mid
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return 0.5 * (lo + hi)


def _discounted_payback(cashflows: np.ndarray, discount_rate: float) -> float | None:
    years = np.arange(len(cashflows), dtype=float)
    disc_cfs = cashflows / ((1.0 + discount_rate) ** years)
    cum = np.cumsum(disc_cfs)
    for y in range(1, len(cashflows)):
        if cum[y] >= 0:
            prev = cum[y - 1]
            step = disc_cfs[y]
            return round((y - 1) + (-prev / step), 1) if step > 0 else float(y)
    return None


def evaluate_scenario_dcf(
    energy: dict,
    pv_cost_low: float,
    pv_cost_high: float,
    grid_price_low: float,
    grid_price_high: float,
    discount_rate: float = 0.04,
    elec_inflation: float = 0.025,
    pv_deg: float = 0.0045,
    batt_deg: float = 0.012,
    inv_replace_yr: int = 13,
    inv_replace_cost: float = 1600.0,
    enwg_14a_annual_rebate: float = 0.0,
    horizon_yrs: int = 20,
) -> dict:
    batt_key = energy["battery_kwh"]
    if batt_key not in BATTERY_PRICES_EUR:
        batt_key = int(batt_key)
    batt_low, batt_high = BATTERY_PRICES_EUR[batt_key]

    capex_low = pv_cost_low + batt_low
    capex_high = pv_cost_high + batt_high
    capex_mid = 0.5 * (capex_low + capex_high)

    mid_grid = 0.5 * (grid_price_low + grid_price_high)
    low_scale = (grid_price_low / mid_grid) if mid_grid > 0 else 1.0
    high_scale = (grid_price_high / mid_grid) if mid_grid > 0 else 1.0

    yr1_bill_mid = energy["yr1_bill_savings_mid_eur"] + enwg_14a_annual_rebate
    yr1_bill_low = energy["yr1_bill_savings_mid_eur"] * low_scale + enwg_14a_annual_rebate
    yr1_bill_high = energy["yr1_bill_savings_mid_eur"] * high_scale + enwg_14a_annual_rebate
    yr1_eeg = energy["yr1_eeg_revenue_mid_eur"]

    savings_low = yr1_bill_low + yr1_eeg
    savings_mid = yr1_bill_mid + yr1_eeg
    savings_high = yr1_bill_high + yr1_eeg

    simple_pb_low = round(capex_low / savings_high, 1) if savings_high > 0 else 99.0
    simple_pb_high = round(capex_high / savings_low, 1) if savings_low > 0 else 99.0

    def build_cf(capex_val: float, bill_yr1: float) -> tuple[np.ndarray, float]:
        cfs = np.zeros(horizon_yrs + 1)
        cfs[0] = -capex_val
        annual_om = 75.0 if batt_key == 0 else 100.0
        disc_pv_kwh = 0.0
        disc_costs = capex_val
        yr1_pv = energy["total_pv_kwh"]

        for y in range(1, horizon_yrs + 1):
            pv_fac = (1.0 - pv_deg) ** (y - 1)
            batt_fac = ((1.0 - batt_deg) ** (y - 1)) if batt_key > 0 else 1.0
            eff_fac = 0.5 * (pv_fac + batt_fac)
            price_fac = (1.0 + elec_inflation) ** (y - 1)

            om_y = annual_om * ((1.02) ** (y - 1))
            rep_y = inv_replace_cost if y == inv_replace_yr else 0.0

            cfs[y] = (bill_yr1 * eff_fac * price_fac) + (yr1_eeg * pv_fac) - om_y - rep_y

            df = (1.0 + discount_rate) ** y
            disc_pv_kwh += (yr1_pv * pv_fac) / df
            disc_costs += (om_y + rep_y) / df

        lcoe_ct = (disc_costs / disc_pv_kwh) * 100.0 if disc_pv_kwh > 0 else 0.0
        return cfs, lcoe_ct

    cfs_low, _ = build_cf(capex_high, yr1_bill_low)
    cfs_mid, lcoe_mid_ct = build_cf(capex_mid, yr1_bill_mid)
    cfs_high, _ = build_cf(capex_low, yr1_bill_high)

    years = np.arange(horizon_yrs + 1, dtype=float)
    df_vec = (1.0 + discount_rate) ** years

    npv_low = float(np.sum(cfs_low / df_vec))
    npv_mid = float(np.sum(cfs_mid / df_vec))
    npv_high = float(np.sum(cfs_high / df_vec))

    irr_mid = _calculate_irr(cfs_mid)
    disc_pb_mid = _discounted_payback(cfs_mid, discount_rate)

    return {
        **energy,
        "capex_low_eur": _safe_round_int(capex_low),
        "capex_mid_eur": _safe_round_int(capex_mid),
        "capex_high_eur": _safe_round_int(capex_high),
        "eeg_income_eur": _safe_round_int(yr1_eeg),
        "savings_low_eur": _safe_round_int(savings_low),
        "savings_mid_eur": _safe_round_int(savings_mid),
        "savings_high_eur": _safe_round_int(savings_high),
        "yr1_bill_low_eur": yr1_bill_low,
        "yr1_bill_mid_eur": yr1_bill_mid,
        "yr1_bill_high_eur": yr1_bill_high,
        "payback_low_yrs": simple_pb_low,
        "payback_high_yrs": simple_pb_high,
        "disc_payback_mid_yrs": disc_pb_mid if disc_pb_mid is not None else 99.0,
        "npv_low_eur": _safe_round_int(npv_low),
        "npv_mid_eur": _safe_round_int(npv_mid),
        "npv_high_eur": _safe_round_int(npv_high),
        "irr_mid_pct": round(irr_mid * 100.0, 1) if irr_mid is not None else 0.0,
        "lcoe_ct": round(lcoe_mid_ct, 2),
        "cashflows_mid": cfs_mid,
    }


def run_monte_carlo_sensitivity(
    scenario: dict,
    discount_rate: float = 0.04,
    elec_inflation: float = 0.025,
    pv_deg: float = 0.0045,
    batt_deg: float = 0.012,
    inv_replace_yr: int = 13,
    inv_replace_cost: float = 1600.0,
    n_sims: int = 500,
) -> dict:
    """
    Runs 500 Monte Carlo NPV draws and deterministic one-at-a-time Tornado sensitivity swings
    around the recommended configuration.
    """
    capex_low = float(scenario["capex_low_eur"])
    capex_high = float(scenario["capex_high_eur"])
    bill_low = float(scenario["yr1_bill_low_eur"])
    bill_high = float(scenario["yr1_bill_high_eur"])
    eeg_yr1 = float(scenario["yr1_eeg_revenue_mid_eur"])
    batt_kwh = float(scenario["battery_kwh"])

    rng = np.random.default_rng(seed=2026)
    capex_draws = rng.uniform(capex_low, capex_high, size=n_sims)
    bill_draws = rng.uniform(bill_low, bill_high, size=n_sims)
    inf_draws = np.clip(rng.normal(elec_inflation, 0.012, size=n_sims), -0.01, 0.07)
    deg_draws = np.clip(rng.normal(pv_deg, 0.0015, size=n_sims), 0.002, 0.010)
    wacc_draws = np.clip(rng.normal(discount_rate, 0.008, size=n_sims), 0.01, 0.09)

    years = np.arange(1, 21, dtype=float)[:, None]
    pv_fac = (1.0 - deg_draws[None, :]) ** (years - 1.0)
    batt_fac = ((1.0 - batt_deg) ** (years - 1.0)) if batt_kwh > 0 else np.ones_like(pv_fac)
    eff_fac = 0.5 * (pv_fac + batt_fac)
    price_fac = (1.0 + inf_draws[None, :]) ** (years - 1.0)

    annual_om = 75.0 if batt_kwh == 0 else 100.0
    om_series = annual_om * ((1.02) ** (years - 1.0))
    rep_series = np.where(years == inv_replace_yr, inv_replace_cost, 0.0)

    cfs = (bill_draws[None, :] * eff_fac * price_fac) + (eeg_yr1 * pv_fac) - om_series - rep_series
    disc_factors = (1.0 + wacc_draws[None, :]) ** years
    npvs = -capex_draws + np.sum(cfs / disc_factors, axis=0)

    def det_npv(cap: float, bill: float, inf: float, deg: float, wacc: float) -> float:
        pf = (1.0 - deg) ** (years[:, 0] - 1.0)
        bf = ((1.0 - batt_deg) ** (years[:, 0] - 1.0)) if batt_kwh > 0 else np.ones_like(pf)
        ef = 0.5 * (pf + bf)
        prf = (1.0 + inf) ** (years[:, 0] - 1.0)
        cf = (bill * ef * prf) + (eeg_yr1 * pf) - om_series[:, 0] - rep_series[:, 0]
        return float(-cap + np.sum(cf / ((1.0 + wacc) ** years[:, 0])))

    c_mid = 0.5 * (capex_low + capex_high)
    b_mid = 0.5 * (bill_low + bill_high)
    base_npv = det_npv(c_mid, b_mid, elec_inflation, pv_deg, discount_rate)

    tornado = [
        {
            "Parameter": "Turnkey CAPEX",
            "Low Case NPV (€)": _safe_round_int(det_npv(capex_high, b_mid, elec_inflation, pv_deg, discount_rate)),
            "High Case NPV (€)": _safe_round_int(det_npv(capex_low, b_mid, elec_inflation, pv_deg, discount_rate)),
            "Base NPV (€)": _safe_round_int(base_npv),
        },
        {
            "Parameter": "Retail Electricity Tariff",
            "Low Case NPV (€)": _safe_round_int(det_npv(c_mid, bill_low, elec_inflation, pv_deg, discount_rate)),
            "High Case NPV (€)": _safe_round_int(det_npv(c_mid, bill_high, elec_inflation, pv_deg, discount_rate)),
            "Base NPV (€)": _safe_round_int(base_npv),
        },
        {
            "Parameter": "Electricity Escalation (±1.5%/yr)",
            "Low Case NPV (€)": _safe_round_int(det_npv(c_mid, b_mid, max(0.0, elec_inflation - 0.015), pv_deg, discount_rate)),
            "High Case NPV (€)": _safe_round_int(det_npv(c_mid, b_mid, elec_inflation + 0.015, pv_deg, discount_rate)),
            "Base NPV (€)": _safe_round_int(base_npv),
        },
        {
            "Parameter": "Discount Rate / WACC (±1.5%)",
            "Low Case NPV (€)": _safe_round_int(det_npv(c_mid, b_mid, elec_inflation, pv_deg, discount_rate + 0.015)),
            "High Case NPV (€)": _safe_round_int(det_npv(c_mid, b_mid, elec_inflation, pv_deg, max(0.005, discount_rate - 0.015))),
            "Base NPV (€)": _safe_round_int(base_npv),
        },
        {
            "Parameter": "PV Degradation (±0.25%/yr)",
            "Low Case NPV (€)": _safe_round_int(det_npv(c_mid, b_mid, elec_inflation, pv_deg + 0.0025, discount_rate)),
            "High Case NPV (€)": _safe_round_int(det_npv(c_mid, b_mid, elec_inflation, max(0.001, pv_deg - 0.0025), discount_rate)),
            "Base NPV (€)": _safe_round_int(base_npv),
        },
    ]

    return {
        "npv_samples": npvs,
        "p10_npv_eur": _safe_round_int(float(np.percentile(npvs, 10))),
        "p50_npv_eur": _safe_round_int(float(np.percentile(npvs, 50))),
        "p90_npv_eur": _safe_round_int(float(np.percentile(npvs, 90))),
        "prob_positive_npv_pct": round(float(np.mean(npvs > 0) * 100.0), 1),
        "tornado_df": pd.DataFrame(tornado),
    }


def recommend_battery_size(scenarios: list[dict]) -> dict:
    """
    Selects the optimal battery size using incremental step-up NPV (marginal NPV > 0)
    and meaningful self-sufficiency gain (+4.0 pp minimum per step).
    """
    best = scenarios[0]
    reason = "PV without battery delivers the highest risk-adjusted NPV for your current load profile."

    for prev_sc, curr_sc in zip(scenarios[:-1], scenarios[1:]):
        marginal_npv = curr_sc["npv_mid_eur"] - prev_sc["npv_mid_eur"]
        step_capex = curr_sc["capex_mid_eur"] - prev_sc["capex_mid_eur"]
        step_savings = curr_sc["savings_mid_eur"] - prev_sc["savings_mid_eur"]
        step_payback = (step_capex / step_savings) if step_savings > 0 else 99.0
        step_gain_pct = curr_sc["self_sufficiency_pct"] - prev_sc["self_sufficiency_pct"]

        if marginal_npv > 0 and step_gain_pct >= 4.0:
            best = curr_sc
            reason = (
                f"A {curr_sc['battery_kwh']} kWh LFP battery increases self-sufficiency to "
                f"{curr_sc['self_sufficiency_pct']}% (+{step_gain_pct:.1f} pp over {prev_sc['battery_kwh']} kWh) "
                f"and adds +€{marginal_npv:,} in 20-year NPV (marginal payback ~{step_payback:.1f} yrs)."
            )
        else:
            break

    return {
        "recommended_battery_kwh": best["battery_kwh"],
        "reason": reason,
        "scenario": best,
    }


# ==============================================================================
# 7. FULL TECHNO-ECONOMIC FEASIBILITY ORCHESTRATOR
# ==============================================================================

def run_feasibility_study(
    postal_code: str,
    roof_size_key: str | None = "medium",
    custom_roof_area_m2: float | None = None,
    roof_type: str = "slanted",
    direction: str = "south",
    panel_tier: str = "all_black",
    dc_ac_ratio: float = 1.15,
    usage_mode: str = "kwh",
    annual_kwh: float | None = 3800.0,
    monthly_bill_eur: float | None = None,
    custom_grid_price_ct: float | None = None,
    monthly_grundpreis_eur: float = 12.50,
    daytime_home: bool = False,
    has_ev: bool = False,
    has_heat_pump: bool = False,
    ev_already_on_bill: bool = False,
    hp_already_on_bill: bool = False,
    # 2025/2026 German Regulatory & EMS Options
    has_imsys: bool = True,
    enwg_14a_mode: str = "none",           # "none" | "modul1" | "modul3"
    dispatch_strategy: str = "rule_based", # "rule_based" | "milp_arbitrage"
    # DCF Financial Assumptions
    discount_rate: float = 0.04,
    elec_inflation: float = 0.025,
    inv_replace_yr: int = 13,
    inv_replace_cost: float = 1600.0,
) -> dict:
    # 1. Location & electricity price resolution
    loc = resolve_location(postal_code)
    state_grid_low, state_grid_high = get_state_grid_band(loc["state"])

    if custom_grid_price_ct is not None and custom_grid_price_ct > 0:
        grid_low = grid_high = round(custom_grid_price_ct / 100.0, 4)
        grid_source = "user_contract"
    else:
        grid_low, grid_high = state_grid_low, state_grid_high
        grid_source = "state_benchmark"

    mid_grid_price = 0.5 * (grid_low + grid_high)

    # 2. Estimate base annual kWh
    if usage_mode == "bill":
        if monthly_bill_eur is None or monthly_bill_eur <= monthly_grundpreis_eur:
            raise ValueError(
                f"Monthly bill must exceed the fixed base fee (€{monthly_grundpreis_eur:.2f}/mo)."
            )
        variable_monthly_eur = monthly_bill_eur - monthly_grundpreis_eur
        billed_annual_kwh = (variable_monthly_eur * 12.0) / mid_grid_price
        deduct_kwh = 0.0
        if has_ev and ev_already_on_bill:
            deduct_kwh += EV_ANNUAL_KWH
        if has_heat_pump and hp_already_on_bill:
            deduct_kwh += HP_ANNUAL_KWH
        base_annual_kwh = max(1000.0, billed_annual_kwh - deduct_kwh)
    else:
        if annual_kwh is None or annual_kwh <= 0:
            raise ValueError("Annual electricity consumption (kWh) must be greater than 0.")
        base_annual_kwh = float(annual_kwh)

    # 3. Roof, inverter sizing & PVGIS yield with DC/AC clipping
    roof = size_roof_system(
        roof_size_key=roof_size_key,
        custom_roof_area_m2=custom_roof_area_m2,
        roof_type=roof_type,
        panel_tier=panel_tier,
        dc_ac_ratio=dc_ac_ratio,
    )
    unit_pv = fetch_unit_pv_profile(loc["lat"], loc["lon"], roof_type, direction)
    raw_pv_kw = np.nan_to_num(unit_pv * roof["system_kwp"], nan=0.0, posinf=0.0, neginf=0.0)
    pv_kw, clipping_loss_kwh = apply_inverter_model(raw_pv_kw, roof["inverter_kw"])

    # 4. BDEW h0_dyn hourly load profile
    load_kw = build_hourly_load(
        annual_kwh=base_annual_kwh,
        year=2023,
        daytime_home=daytime_home,
        has_ev=has_ev,
        has_heat_pump=has_heat_pump,
    )
    total_annual_load_kwh = float(load_kw.sum())
    annual_pv_yield_kwh = float(pv_kw.sum())

    # 5. 2025/2026 German Regulatory Vectors (Solarspitzengesetz & § 14a EnWG)
    eeg_partial_rate = calculate_eeg_rate(roof["system_kwp"], full_feed_in=False)
    eeg_full_rate = calculate_eeg_rate(roof["system_kwp"], full_feed_in=True)

    spot_arr, dynamic_retail_arr = build_spot_and_dynamic_tariff(
        base_retail_eur=mid_grid_price,
        enwg_14a_modul3=(enwg_14a_mode == "modul3"),
    )

    if has_imsys:
        export_cap_kw = np.inf
        eeg_rate_arr = np.where(spot_arr < 0.0, 0.0, eeg_partial_rate)
    else:
        # Solarspitzengesetz: 60% active feed-in cap until iMSys + Steuerbox installed
        export_cap_kw = 0.60 * roof["system_kwp"]
        eeg_rate_arr = np.full(8760, eeg_partial_rate)

    retail_price_arr = (
        dynamic_retail_arr
        if (dispatch_strategy == "milp_arbitrage" or enwg_14a_mode == "modul3")
        else np.full(8760, mid_grid_price)
    )

    # 6. Evaluate 0 / 5 / 10 / 15 kWh battery scenarios (selected strategy + baseline comparison)
    scenarios = []
    baseline_scenarios = []
    hourly_by_batt = {}

    for batt_kwh in BATTERY_PRICES_EUR:
        batt_f = float(batt_kwh)
        has_controllable = (batt_f >= 5.0) or has_ev or has_heat_pump
        rebate_14a = ENWG_14A_MODUL1_REBATE_EUR if (enwg_14a_mode == "modul1" and has_controllable) else 0.0

        rb_energy, rb_hourly = simulate_rule_based_flow(
            pv_kw=pv_kw,
            load_kw=load_kw,
            battery_kwh=batt_f,
            export_cap_kw=export_cap_kw,
            eeg_rate_arr=eeg_rate_arr,
            retail_price_arr=retail_price_arr,
        )
        rb_eval = evaluate_scenario_dcf(
            energy=rb_energy,
            pv_cost_low=roof["pv_cost_low_eur"],
            pv_cost_high=roof["pv_cost_high_eur"],
            grid_price_low=grid_low,
            grid_price_high=grid_high,
            discount_rate=discount_rate,
            elec_inflation=elec_inflation,
            inv_replace_yr=inv_replace_yr,
            inv_replace_cost=inv_replace_cost,
            enwg_14a_annual_rebate=rebate_14a,
        )
        baseline_scenarios.append(rb_eval)

        if dispatch_strategy == "milp_arbitrage":
            opt_energy, opt_hourly = optimize_battery_rolling_milp(
                pv_kw=pv_kw,
                load_kw=load_kw,
                battery_kwh=batt_f,
                retail_price_arr=retail_price_arr,
                eeg_rate_arr=eeg_rate_arr,
                export_cap_kw=export_cap_kw,
            )
            opt_eval = evaluate_scenario_dcf(
                energy=opt_energy,
                pv_cost_low=roof["pv_cost_low_eur"],
                pv_cost_high=roof["pv_cost_high_eur"],
                grid_price_low=grid_low,
                grid_price_high=grid_high,
                discount_rate=discount_rate,
                elec_inflation=elec_inflation,
                inv_replace_yr=inv_replace_yr,
                inv_replace_cost=inv_replace_cost,
                enwg_14a_annual_rebate=rebate_14a,
            )
            scenarios.append(opt_eval)
            hourly_by_batt[batt_f] = opt_hourly
        else:
            scenarios.append(rb_eval)
            hourly_by_batt[batt_f] = rb_hourly

    recommendation = recommend_battery_size(scenarios)
    rec_batt = float(recommendation["recommended_battery_kwh"])
    rec_hourly = hourly_by_batt[rec_batt]
    rec_sc = recommendation["scenario"]

    rec_rb_sc = next(s for s in baseline_scenarios if float(s["battery_kwh"]) == rec_batt)
    ems_uplift_yr1_eur = _safe_round_int(rec_sc["savings_mid_eur"] - rec_rb_sc["savings_mid_eur"])
    ems_uplift_npv_eur = _safe_round_int(rec_sc["npv_mid_eur"] - rec_rb_sc["npv_mid_eur"])

    # 7. Volleinspeisung (Full Feed-In) Benchmark Comparison (0 kWh battery)
    full_eeg_vec = np.where(spot_arr < 0.0, 0.0, eeg_full_rate) if has_imsys else np.full(8760, eeg_full_rate)
    full_export_arr = np.minimum(pv_kw, export_cap_kw)
    full_yr1_rev = float(np.sum(full_export_arr * full_eeg_vec))
    full_feed_in_eval = evaluate_scenario_dcf(
        energy={
            "battery_kwh": 0.0,
            "total_pv_kwh": round(annual_pv_yield_kwh, 1),
            "total_load_kwh": round(total_annual_load_kwh, 1),
            "total_self_use_kwh": 0.0,
            "grid_export_kwh": round(float(full_export_arr.sum()), 1),
            "yr1_eeg_revenue_mid_eur": full_yr1_rev,
            "yr1_bill_savings_mid_eur": 0.0,
        },
        pv_cost_low=roof["pv_cost_low_eur"],
        pv_cost_high=roof["pv_cost_high_eur"],
        grid_price_low=grid_low,
        grid_price_high=grid_high,
        discount_rate=discount_rate,
        elec_inflation=elec_inflation,
        inv_replace_yr=inv_replace_yr,
        inv_replace_cost=inv_replace_cost,
        enwg_14a_annual_rebate=0.0,
    )

    # 8. Monte Carlo & Tornado Sensitivity Analysis on Recommended Setup
    monte_carlo = run_monte_carlo_sensitivity(
        scenario=rec_sc,
        discount_rate=discount_rate,
        elec_inflation=elec_inflation,
        inv_replace_yr=inv_replace_yr,
        inv_replace_cost=inv_replace_cost,
    )

    # 9. Build monthly balance & 24h seasonal profiles
    idx = pd.date_range("2023-01-01", periods=8760, freq="1h")
    hourly_df = pd.DataFrame(
        {
            "PV Generation (kW)": pv_kw,
            "Household Load (kW)": load_kw,
            "Self-Used Solar (kWh)": rec_hourly["direct"] + rec_hourly["batt_dis"],
            "Grid Export (kWh)": rec_hourly["export"],
            "Curtailed PV (kWh)": rec_hourly["curtailed"],
            "Grid Import (kWh)": rec_hourly["import"],
            "Battery Charge (kWh)": rec_hourly["soc"],
        },
        index=idx,
    )

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly_cols = ["Self-Used Solar (kWh)", "Grid Export (kWh)", "Grid Import (kWh)"]
    if float(rec_hourly["curtailed"].sum()) > 1.0:
        monthly_cols.append("Curtailed PV (kWh)")

    monthly_df = hourly_df.groupby(hourly_df.index.month)[monthly_cols].sum().round(0)
    monthly_df.index = month_names

    power_cols = ["PV Generation (kW)", "Household Load (kW)"]
    summer_power_df = (
        hourly_df[hourly_df.index.month == 7]
        .groupby(hourly_df[hourly_df.index.month == 7].index.hour)[power_cols]
        .mean()
        .round(2)
    )
    summer_power_df.index.name = "Hour"

    winter_power_df = (
        hourly_df[hourly_df.index.month == 1]
        .groupby(hourly_df[hourly_df.index.month == 1].index.hour)[power_cols]
        .mean()
        .round(2)
    )
    winter_power_df.index.name = "Hour"

    summer_soc_df = (
        hourly_df[hourly_df.index.month == 7]
        .groupby(hourly_df[hourly_df.index.month == 7].index.hour)[["Battery Charge (kWh)"]]
        .mean()
        .round(2)
    )
    summer_soc_df.index.name = "Hour"

    winter_soc_df = (
        hourly_df[hourly_df.index.month == 1]
        .groupby(hourly_df[hourly_df.index.month == 1].index.hour)[["Battery Charge (kWh)"]]
        .mean()
        .round(2)
    )
    winter_soc_df.index.name = "Hour"

    spec_yield = (annual_pv_yield_kwh / roof["system_kwp"]) if roof["system_kwp"] > 0 else 0.0

    return {
        "location": {
            **loc,
            "grid_price_low_eur": grid_low,
            "grid_price_high_eur": grid_high,
            "grid_price_source": grid_source,
            "eeg_rate_ct": round(eeg_partial_rate * 100.0, 2),
            "eeg_full_rate_ct": round(eeg_full_rate * 100.0, 2),
        },
        "roof": {
            **roof,
            "clipping_loss_kwh": clipping_loss_kwh,
        },
        "consumption": {
            "usage_mode": usage_mode,
            "base_annual_kwh": _safe_round_int(base_annual_kwh),
            "total_annual_load_kwh": _safe_round_int(total_annual_load_kwh),
            "annual_pv_yield_kwh": _safe_round_int(annual_pv_yield_kwh),
            "specific_yield_kwh_per_kwp": _safe_round_int(spec_yield),
        },
        "regulatory": {
            "has_imsys": has_imsys,
            "enwg_14a_mode": enwg_14a_mode,
            "dispatch_strategy": dispatch_strategy,
            "ems_uplift_yr1_eur": ems_uplift_yr1_eur,
            "ems_uplift_npv_eur": ems_uplift_npv_eur,
            "full_feed_in_npv_eur": full_feed_in_eval["npv_mid_eur"],
            "full_feed_in_irr_pct": full_feed_in_eval["irr_mid_pct"],
            "full_feed_in_yr1_eur": full_feed_in_eval["savings_mid_eur"],
        },
        "scenarios": scenarios,
        "recommendation": recommendation,
        "monte_carlo": monte_carlo,
        "monthly_df": monthly_df,
        "summer_power_df": summer_power_df,
        "winter_power_df": winter_power_df,
        "summer_soc_df": summer_soc_df,
        "winter_soc_df": winter_soc_df,
    }
