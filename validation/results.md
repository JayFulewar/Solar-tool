# Model Validation Report

## 1. Specific PV Yield Validation (EU JRC PVGIS SARAH-3)

Configuration: Slanted roof, South orientation, `14.0%` system losses.

| City | PLZ | Model Yield (kWh/kWp) | PVGIS Ref (kWh/kWp) | Error (%) |
| :--- | :--- | ---: | ---: | ---: |
| Hamburg | `20095` | 955.8 | 977.6 | -2.23% |
| Hannover | `30159` | 962.7 | 1,010.0 | -4.68% |
| Freiburg | `79098` | 1,087.6 | 1,122.2 | -3.08% |
| Munich | `80331` | 1,101.8 | 1,136.8 | -3.08% |

**Mean Absolute Percentage Error (MAPE):** `3.27%`

## 2. Self-Sufficiency Validation (HTW Berlin *Unabhängigkeitsrechner*)

Configuration: PLZ `34117` (`10.12 kWp`, `983 kWh/kWp/yr`), load `4,800 kWh/yr`, usable DoD `85%` (exact usable tiers).

| Usable Battery (kWh) | Model Autarkie (%) | HTW Berlin Ref (%) | Diff (pp) |
| ---: | ---: | ---: | ---: |
| 0.0 | 43.0% | 36.0% | +7.0 pp |
| 4.0 | 67.9% | 59.0% | +8.9 pp |
| 8.0 | 79.3% | 74.0% | +5.3 pp |
| 12.0 | 82.4% | 78.0% | +4.4 pp |

- **Mean Absolute Error (MAE):** `6.40 percentage points`
- **Mean Bias (Hourly vs. 1-Min Profile):** `+6.40 percentage points`

## 3. HTW Berlin *Qualitätsstandards für Solarstromrechner* (2025) Audit

| HTW Standard Criterion | Implementation in `solar-tool` | Status |
| :--- | :--- | :---: |
| Disclose usable vs. nominal battery capacity | `usable_dod` applied explicitly in dispatch (`part_c`) and documented in UI expander | Pass |
| Account for PV module degradation over lifetime | Annual compounded PV degradation modeled across the 20-year horizon (`part_d`) | Pass |
| Avoid inflated electricity price escalation | Evaluated in real today's euros without optimistic 5%/yr tariff inflation | Pass |
| Document technical & economic parameters | All CapEx ranges, EEG 2026 tariffs, losses, O&M, and Year-10 reserve shown in UI | Pass |
| Disclose temporal resolution & limitations | Hourly BDEW H0 + PVGIS SARAH-3 stated; shading & meter cabinet exclusions noted | Pass |
