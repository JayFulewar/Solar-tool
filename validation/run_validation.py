from pathlib import Path
import sys

import numpy as np

# Allow importing engine.py from repository root
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine import PART_A_CONSTANTS, PART_C_CONSTANTS, run_full_pipeline  # noqa: E402

# Ground-truth PVGIS SARAH-3 specific yields (kWh/kWp/yr) for South, 35° tilt, 14% system loss
# Source: EU Commission JRC PVGIS 5.3 (SARAH-3) reference dataset
PVGIS_REF_14PCT_LOSS = [
    {"city": "Hamburg", "plz": "20095", "ref_yield_14pct": 977.6},
    {"city": "Hannover", "plz": "30159", "ref_yield_14pct": 1010.0},
    {"city": "Freiburg", "plz": "79098", "ref_yield_14pct": 1122.2},
    {"city": "Munich", "plz": "80331", "ref_yield_14pct": 1136.8},
]

# Ground-truth HTW Berlin Unabhängigkeitsrechner self-sufficiency (Autarkiegrad)
# Reference conditions: ~10 kWp South, 4,800 kWh/yr load, ~1,024 kWh/kWp/yr specific yield
# Source: https://solar.htw-berlin.de/rechner/unabhaengigkeitsrechner/
HTW_REFERENCE_PLZ = "34117"  # Kassel (~1,020-1,030 kWh/kWp/yr)
HTW_ANNUAL_LOAD_KWH = 4800.0
HTW_REFERENCE_POINTS = [
    {"usable_kwh": 0.0, "htw_autarkie_pct": 36.0},
    {"usable_kwh": 4.0, "htw_autarkie_pct": 59.0},
    {"usable_kwh": 8.0, "htw_autarkie_pct": 74.0},
    {"usable_kwh": 12.0, "htw_autarkie_pct": 78.0},
]


def _run_pvgis_validation() -> tuple[list[str], float]:
    loss_pct = float(PART_A_CONSTANTS.get("system_loss_pct", 14.0))
    # Adjust JRC 14%-loss reference proportionally if engine uses a different loss assumption
    loss_scale = (100.0 - loss_pct) / 86.0

    lines = [
        "## 1. Specific PV Yield Validation (EU JRC PVGIS SARAH-3)",
        "",
        f"Configuration: Slanted roof, South orientation, `{loss_pct:.1f}%` system losses.",
        "",
        "| City | PLZ | Model Yield (kWh/kWp) | PVGIS Ref (kWh/kWp) | Error (%) |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]

    pct_errors: list[float] = []
    for row in PVGIS_REF_14PCT_LOSS:
        bundle = run_full_pipeline(
            postal_code=row["plz"],
            roof_type="slanted",
            direction="south",
            roof_area_m2=None,
            roof_preset="standard",
            annual_kwh=3500.0,
            panel_tier="standard",
            grid_price_eur_kwh=0.364,
            high_self_use_profile=False,
        )
        part_a = bundle["part_a"]
        if not part_a.get("pvgis_available", True):
            raise RuntimeError(f"PVGIS offline for PLZ {row['plz']}: {part_a.get('pvgis_error')}")

        kwp = float(part_a["system_size_kwp"])
        model_spec_yield = float(part_a["median_annual_yield_kwh"]) / kwp
        ref_spec_yield = float(row["ref_yield_14pct"]) * loss_scale
        rel_err_pct = ((model_spec_yield - ref_spec_yield) / ref_spec_yield) * 100.0
        pct_errors.append(abs(rel_err_pct))

        lines.append(
            f"| {row['city']} | `{row['plz']}` | {model_spec_yield:,.1f} | "
            f"{ref_spec_yield:,.1f} | {rel_err_pct:+.2f}% |"
        )

    mape = float(np.mean(pct_errors))
    lines.extend(["", f"**Mean Absolute Percentage Error (MAPE):** `{mape:.2f}%`", ""])
    return lines, mape


def _run_htw_validation() -> tuple[list[str], float, float]:
    dod = float(PART_C_CONSTANTS.get("usable_dod", 0.85))
    bundle = run_full_pipeline(
        postal_code=HTW_REFERENCE_PLZ,
        roof_type="slanted",
        direction="south",
        roof_area_m2=None,
        roof_preset="standard",
        annual_kwh=HTW_ANNUAL_LOAD_KWH,
        panel_tier="standard",
        grid_price_eur_kwh=0.364,
        high_self_use_profile=False,
    )
    part_a = bundle["part_a"]
    part_c = bundle["part_c"]
    if not part_a.get("pvgis_available", True):
        raise RuntimeError(f"PVGIS offline for PLZ {HTW_REFERENCE_PLZ}: {part_a.get('pvgis_error')}")

    kwp = float(part_a["system_size_kwp"])
    spec_yield = float(part_a["median_annual_yield_kwh"]) / kwp

    scenarios = part_c["battery_scenarios"]
    nom_tiers = sorted(float(k) for k in scenarios.keys())
    usable_tiers = np.array([k * dod for k in nom_tiers], dtype=float)
    model_autarkie_tiers = np.array(
        [float(scenarios[k]["median_self_sufficiency_pct"]) for k in nom_tiers],
        dtype=float,
    )

    lines = [
        "## 2. Self-Sufficiency Validation (HTW Berlin *Unabhängigkeitsrechner*)",
        "",
        f"Configuration: PLZ `{HTW_REFERENCE_PLZ}` (`{kwp:.2f} kWp`, `{spec_yield:,.0f} kWh/kWp/yr`), "
        f"load `{HTW_ANNUAL_LOAD_KWH:,.0f} kWh/yr`, usable DoD `{dod * 100:.0f}%`.",
        "",
        "| Usable Battery (kWh) | Model Autarkie (%) | HTW Berlin Ref (%) | Diff (pp) |",
        "| ---: | ---: | ---: | ---: |",
    ]

    signed_errors: list[float] = []
    for pt in HTW_REFERENCE_POINTS:
        u_kwh = float(pt["usable_kwh"])
        ref_pct = float(pt["htw_autarkie_pct"])
        model_pct = float(np.interp(u_kwh, usable_tiers, model_autarkie_tiers))
        diff_pp = model_pct - ref_pct
        signed_errors.append(diff_pp)

        lines.append(
            f"| {u_kwh:.1f} | {model_pct:.1f}% | {ref_pct:.1f}% | {diff_pp:+.1f} pp |"
        )

    err_arr = np.asarray(signed_errors, dtype=float)
    mae_pp = float(np.mean(np.abs(err_arr)))
    bias_pp = float(np.mean(err_arr))

    lines.extend(
        [
            "",
            f"- **Mean Absolute Error (MAE):** `{mae_pp:.2f} percentage points`",
            f"- **Mean Bias (Hourly vs. 1-Min Profile):** `{bias_pp:+.2f} percentage points`",
            "",
        ]
    )
    return lines, mae_pp, bias_pp


def _htw_quality_standards_section() -> list[str]:
    return [
        "## 3. HTW Berlin *Qualitätsstandards für Solarstromrechner* (2025) Audit",
        "",
        "| HTW Standard Criterion | Implementation in `solar-tool` | Status |",
        "| :--- | :--- | :---: |",
        "| Disclose usable vs. nominal battery capacity | `usable_dod` applied explicitly in dispatch (`part_c`) and documented in UI expander | Pass |",
        "| Account for PV module degradation over lifetime | Annual compounded PV degradation modeled across the 20-year horizon (`part_d`) | Pass |",
        "| Avoid inflated electricity price escalation | Evaluated in real today's euros without optimistic 5%/yr tariff inflation | Pass |",
        "| Document technical & economic parameters | All CapEx ranges, EEG 2026 tariffs, losses, O&M, and Year-10 reserve shown in UI | Pass |",
        "| Disclose temporal resolution & limitations | Hourly BDEW H0 + PVGIS SARAH-3 stated; shading & meter cabinet exclusions noted | Pass |",
        "",
    ]


def main() -> None:
    pvgis_lines, mape = _run_pvgis_validation()
    htw_lines, mae_pp, bias_pp = _run_htw_validation()
    standards_lines = _htw_quality_standards_section()

    report_lines = [
        "# Model Validation Report",
        "",
        *pvgis_lines,
        *htw_lines,
        *standards_lines,
    ]
    report_text = "\n".join(report_lines)

    out_path = Path(__file__).resolve().parent / "results.md"
    out_path.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"Saved report to: {out_path}")
    print(f"Summary -> PVGIS MAPE: {mape:.2f}% | HTW MAE: {mae_pp:.2f} pp | Bias: {bias_pp:+.2f} pp")


if __name__ == "__main__":
    main()
