# IEC 63350 / IEC 60350-1 Colour Classification

Image Analyzer ships rule sets and calibration targets that follow the colour shade
charts used by IEC cooking-appliance performance testing. This file explains where the
reference values come from, how they are used in the application, and the copyright
position.

## Attribution and copyright

The brown and green shade reference values reproduced in this repository originate from
**IEC SC 59K supplementary ("supporting") documents** and the CIELAB shade tables of
**IEC 60350-1** and **IEC 63350**.

* **Copyright of the standards and of the IEC supporting documents remains with the IEC.**
  Nothing in this repository re-licenses or re-publishes IEC documents.
* The local JSON files are **numeric reference values re-typed for software use** so the
  application can classify shades and build 3D LUTs. They are provided as-is, without any
  guarantee of matching a current edition of the standards.
* **The authoritative documents are not stored in this repository.** Download them, free
  of charge, from the IEC SC 59K supporting-document portal:
  * Supporting documents hub: <https://iec.ch/sc59k/supportingdocuments>
    (look for *"Brown shades"* and *"Green shades"* for IEC 60350-1 Ed. 3.0 / IEC 63350)
  * Brown shades supplement (IEC 60350-1 Ed. 3.0, direct PDF):
    <https://assets.iec.ch/public/sc59k/SC_59K_SUPP_Brown_Shades_60350_1_Ed_3_0.pdf>
  * Official publication pages (paid, but definitive):
    * IEC 63350:2026: <https://webstore.iec.ch/publication/94118>
    * IEC 60350-1:2016+AMD1:2021 CSV: <https://webstore.iec.ch/en/publication/69002>

Always verify your local rule files against the edition of the standard required by your
test procedure before using results for formal conformity assessment.

## Standards involved

| Standard | Role |
|---|---|
| **IEC 63350** | Specification for image-based performance assessment of cooking appliances; defines the green shade charts (e.g. vegetable/pea greenness) and the digital-system requirements. |
| **IEC 60350-1** | Household cooking appliance performance methods; references the colour charts (brown shades, green shades). |
| ISO 12647-7 / ISO 12647-2 | Proof-printing process for physical chart production (PS5 substrate). |
| CIE 15 | Spectrophotometric measurement geometry (di:8°) used to calibrate printed charts. |

## Shade sets shipped with the app

### Green shades — `config/classifications/IEC60350_green_shades.json`

* **43 shades** in a column/row grid:
  * Columns = hue bands: **a=130°, b=123°, c=116°, d=109°, e=102°, f=95°, g=88°**
  * Rows = lightness steps: **1→L\*55, 2→50, 3→45, 4→40, 5→35, 6→30, 7→25**
  * Chroma per row: C\* ≈ 52.9 / 45.7 / 38.6 / 31.4 / 24.3 / 17.1 / 10.0
  * Columns **a, c, e, g** have rows 1–7; columns **b, d, f** only rows 1–5
* Reference values are the **D65 (di:8°)** columns of the IEC tables.
* Classification tolerance used by the app: **±2.5 L\*** and **±3.5 h°** around each shade
  centre (the chart's half-step grid: rows step 5 L\*, hue bands step 7°).

### Brown shades — `config/classifications/IEC60350_brown_shades.json`

* **14 shades (4–17)**, L\* from 88.9 down to 27.8, D65 (di:8°) reference column.

### Calibration targets — `backend/calibration/colorcheckers/`

The same shade families can be used as **colour-calibration targets** instead of a
classic ColorChecker, so the camera/LUT correction is anchored on the chart the test
actually requires:

| Target ID | Layout | Purpose |
|---|---|---|
| `classic_24` | 4×6 | X-Rite ColorChecker Classic |
| `iec60350_brown_14` | 2×7 | IEC brown shades 4–17 |
| `iec60350_green_43` | 7×7 (6 blank cells) | IEC green shades a1–g7 |

Additional targets can be created in the calibration UI and are stored as JSON in the
same directory.

## Measurement / calibration requirements

These apply to **physical chart production and camera calibration**, not to the software
itself, but they define the conditions under which image results are valid:

* Printed spot colours within **ΔE₀₀ ≤ 2.5** under D50 M1 (0°:45°), printed per
  ISO 12647-7 on matt proofing paper simulating PS5.
* Printed samples calibrated with a **D65 eight-degree geometry, specular component
  included (di:8°)** spectrometer per CIE 15:
  * **ΔL\* ≤ 1.5** when used as reference colours for *lightness recognition*
  * **ΔE₀₀ ≤ 5** when used as reference colours for *colour recognition*
* Fogra52-certified proofing companies are recommended by IEC.

## Implementation mapping

* Rule files: `config/classifications/IEC60350_green_shades.json`,
  `IEC60350_brown_shades.json` (loaded via `backend/config/classification_manager.py`,
  served under `/api/v1/classify/configs`).
* Each rule stores the reference centre values (`lab`, `cielch`, `rgb`) plus the
  classification bounds (`l_min`/`l_max`/`h_min`/`h_max`) evaluated in CIELCh space
  (`L*`, `ch_h` conditions — see `frontend/src/classification/evalCondition.ts`).
* The `color` hex of each rule is an approximate overlay swatch for the UI; the numeric
  Lab/LCh fields are authoritative.
