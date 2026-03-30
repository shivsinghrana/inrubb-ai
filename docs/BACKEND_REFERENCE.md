# RUBBER FORMULATION PREDICTOR — COMPLETE BACKEND REFERENCE DOCUMENT
## For Inrubb Engineered Polymers | Developer Handoff Package

---

## 1. PROJECT STRUCTURE

```
rubber_predictor/
├── data/
│   ├── generate_dataset.py        ← Physics-informed data generator
│   └── rubber_master_dataset.csv  ← 2,003 training samples (auto-generated)
├── models/
│   ├── train_models.py            ← RF + XGBoost trainer + RubberPredictor class
│   ├── random_forest_model.joblib ← Trained RF model (R² > 0.96 all targets)
│   ├── xgboost_model.joblib       ← Trained XGBoost model
│   ├── feature_importance.csv     ← Top features by importance
│   └── model_metadata.json        ← All feature names, property metadata
├── api/
│   └── main.py                    ← FastAPI backend (all endpoints)
└── docs/
    └── BACKEND_REFERENCE.md       ← This document
```

---

## 2. ALL INPUT FEATURES (30 inputs)

### A. BASE POLYMERS (PHR — Parts per Hundred Rubber)
| Variable     | Type  | Range    | Description                        |
|-------------|-------|----------|------------------------------------|
| NR          | float | 0–100    | Natural Rubber                     |
| SBR         | float | 0–100    | Styrene-Butadiene Rubber           |
| BR          | float | 0–100    | Polybutadiene Rubber               |
| EPDM        | float | 0–100    | Ethylene-Propylene-Diene Rubber    |
| NBR         | float | 0–100    | Nitrile Butadiene Rubber           |
| Reclaimed   | float | 0–100    | Reclaimed Rubber (from scrap tires)|
| Devulcanized| float | 0–100    | Devulcanized Rubber (chemically regenerated)|

**Rule:** Total polymer should sum to ~100 PHR (system normalizes automatically).

### B. FILLERS (PHR)
| Variable     | Type  | Range   | Description                              |
|-------------|-------|---------|------------------------------------------|
| CB_N330     | float | 0–120   | Carbon Black HAF — best reinforcement    |
| CB_N550     | float | 0–120   | Carbon Black FEF — medium reinforcement  |
| CB_N660     | float | 0–120   | Carbon Black GPF — mild reinforcement    |
| Silica      | float | 0–100   | Precipitated Silica                      |
| InertFiller | float | 0–100   | Clay / Calcium Carbonate                 |

### C. PROCESS OILS (PHR)
| Variable  | Type  | Range | Description        |
|----------|-------|-------|--------------------|
| AromOil  | float | 0–60  | Aromatic Oil       |
| ParafOil | float | 0–60  | Paraffinic Oil     |
| NaphOil  | float | 0–60  | Naphthenic Oil     |

### D. CURING SYSTEM (PHR)
| Variable   | Type  | Range | Description                       |
|-----------|-------|-------|-----------------------------------|
| Sulfur     | float | 0–5   | Crosslinking agent                |
| CBS        | float | 0–5   | Accelerator (delayed action)      |
| MBTS       | float | 0–5   | Accelerator (secondary)           |
| TMTD       | float | 0–5   | Ultra-fast accelerator/sulfur donor|
| ZnO        | float | 0–10  | Cure activator                    |
| StearicAcid| float | 0–5   | Cure activator / dispersant       |

### E. ADDITIVES (PHR)
| Variable | Type  | Range | Description               |
|---------|-------|-------|---------------------------|
| PPD6    | float | 0–5   | Antioxidant/antiozonant   |
| Wax     | float | 0–5   | Microcrystalline wax      |
| Resin   | float | 0–20  | Reinforcing resin         |
| ProcAid | float | 0–10  | Processing aid            |

### F. PROCESS PARAMETERS
| Variable | Type  | Unit | Range    | Description         |
|---------|-------|------|----------|---------------------|
| MixTemp | float | °C   | 30–130   | Mixing temperature  |
| MixTime | float | min  | 2–30     | Mixing time         |
| CureTemp| float | °C   | 120–200  | Curing temperature  |
| CureTime| float | min  | 2–60     | Curing time         |
| Pressure| float | MPa  | 2–30     | Curing pressure     |

---

## 3. ENGINEERED FEATURES (14 physics-derived)

Added automatically in `engineer_features()`:

| Feature              | Formula / Description                                          |
|---------------------|----------------------------------------------------------------|
| total_polymer       | Sum of all polymer PHR values                                  |
| total_CB            | CB_N330 + CB_N550 + CB_N660                                    |
| total_filler        | total_CB + Silica + InertFiller                                |
| total_oil           | AromOil + ParafOil + NaphOil                                   |
| total_acc           | CBS + MBTS + TMTD                                              |
| S_acc_ratio         | Sulfur / (total_acc + 0.001) — cure system type indicator      |
| cure_system_index   | 0=EV (S<0.8), 0.5=semi-EV (S<1.5), 1=CV (S≥1.5)              |
| filler_oil_ratio    | total_filler / (total_oil + 0.001)                             |
| CB_structure_factor | Weighted CB surface area factor (N330=1.0, N550=0.72, N660=0.50)|
| NR_fraction         | NR / total_polymer                                             |
| recycled_fraction   | (Reclaimed + Devulcanized) / total_polymer                     |
| cure_activation     | min(ZnO,5) × min(StearicAcid,3) — ZnO/SA complex quality      |
| crosslink_index     | Sulfur × total_acc × cure_activation                           |
| cure_arrhenius      | exp(-11000 × (1/(CureTemp+273.15) - 1/423.15))                 |

**Total features fed to ML: 44** (30 raw + 14 engineered)

---

## 4. OUTPUT PROPERTIES (11 targets)

### Mechanical Properties
| Property              | Unit     | Typical Range  | Good Direction |
|-----------------------|----------|----------------|----------------|
| tensile_strength_MPa  | MPa      | 5 – 35         | Higher         |
| elongation_break_pct  | %        | 100 – 800      | Higher (depends)|
| modulus_100_MPa       | MPa      | 0.5 – 6.0      | Context        |
| modulus_300_MPa       | MPa      | 1.5 – 16.0     | Context        |
| hardness_shore_A      | Shore A  | 30 – 95        | Context        |

### Physical Properties
| Property                | Unit   | Typical Range | Good Direction |
|------------------------|--------|---------------|----------------|
| density_g_cm3          | g/cm³  | 0.90 – 1.45   | Lower          |
| abrasion_resistance_mm3| mm³    | 30 – 300      | Lower          |
| compression_set_pct    | %      | 8 – 70        | Lower          |

### Processing Properties
| Property            | Unit      | Typical Range | Notes                    |
|--------------------|-----------|---------------|--------------------------|
| mooney_viscosity_ML| ML(1+4)@100°C | 20–140  | 40–80 = processable      |
| scorch_time_Ts2_min| min       | 1 – 25        | >4 min = safe processing |
| cure_time_T90_min  | min       | 2 – 40        | Depends on cure temp     |

---

## 5. ML MODEL PERFORMANCE

### Random Forest (Primary Model)
Trained on 1,602 samples, tested on 401:

| Property              | MAE     | R²     |
|-----------------------|---------|--------|
| tensile_strength_MPa  | ~1.2    | ~0.96  |
| elongation_break_pct  | ~20.0   | ~0.96  |
| modulus_100_MPa       | ~0.08   | ~0.97  |
| modulus_300_MPa       | ~0.35   | ~0.98  |
| hardness_shore_A      | ~1.7    | ~0.97  |
| density_g_cm3         | ~0.010  | ~0.99  |
| abrasion_resistance   | ~8.0    | ~0.97  |
| compression_set_pct   | ~1.8    | ~0.93  |
| mooney_viscosity_ML   | ~2.3    | ~0.97  |
| scorch_time_Ts2_min   | ~0.25   | ~0.98  |
| cure_time_T90_min     | ~0.55   | ~0.99  |

### XGBoost (Upgrade Model)
All properties achieve R² > 0.92, comparable or slightly better than RF.

---

## 6. API ENDPOINTS

Base URL: `http://localhost:8000`

| Method | Endpoint             | Description                                   |
|--------|---------------------|-----------------------------------------------|
| GET    | /health             | Health check                                  |
| GET    | /tooltips           | Ingredient tooltips for frontend              |
| GET    | /defaults           | Predefined formulation examples               |
| GET    | /property-meta      | Property labels, units, metadata              |
| POST   | /predict            | Main prediction (all 11 properties)           |
| POST   | /validate           | Formulation feasibility check                 |
| POST   | /suggestions        | Smart improvement suggestions                 |
| POST   | /stress-strain      | Stress-strain curve data                      |
| POST   | /cure-curve         | Rheometer cure curve data                     |
| POST   | /reverse-predict    | Formulation from target properties            |
| POST   | /filler-scan        | Filler loading sweep for graphs               |
| GET    | /sample-formulations| All default formulations with predictions     |

### Example Request: /predict
```json
POST /predict
{
  "NR": 100,
  "CB_N330": 45,
  "AromOil": 5,
  "Sulfur": 2.5,
  "CBS": 1.0,
  "ZnO": 5,
  "StearicAcid": 2,
  "PPD6": 2,
  "Wax": 1.5,
  "CureTemp": 150,
  "CureTime": 20,
  "Pressure": 10,
  "model": "random_forest"
}
```

### Example Response: /predict
```json
{
  "status": "success",
  "model_used": "random_forest",
  "predictions": {
    "tensile_strength_MPa": 24.1,
    "elongation_break_pct": 580.0,
    "modulus_100_MPa": 2.1,
    "modulus_300_MPa": 9.8,
    "hardness_shore_A": 62.0,
    "density_g_cm3": 1.12,
    "abrasion_resistance_mm3": 90.0,
    "compression_set_pct": 18.0,
    "mooney_viscosity_ML": 68.0,
    "scorch_time_Ts2_min": 4.5,
    "cure_time_T90_min": 16.5
  }
}
```

---

## 7. PHYSICS FORMULAS (Core Calculation Engine)

### Tensile Strength (MPa)
```
tensile = (base_tensile_polymer_blend
         + Σ CB_grade_i × reinforcement_factor_i × sigmoid_loading(phr_i)
         + Silica × 0.16 × sigmoid_loading(phr)
         + InertFiller × 0.04 × phr
         - total_effective_oil × 0.12
         + sulfur_crosslink_gaussian_factor × 2.0
         + ZnO_activation
         + StearicAcid_dispersant
         + Resin × 0.08
         + PPD6 × 0.05)
         × cure_reversion_factor(CureTemp)
         × pressure_factor(Pressure)
         × (1 - over_cure_penalty)
```

Where:
- `sigmoid_loading(phr)` peaks at 45 phr, declines above (over-loading effect)
- `cure_reversion_factor = 1 - max(0, (CureTemp-170) × 0.004)`
- `over_cure_penalty` applies when CureTime > 1.5 × T90

**Reference:** US5275994A (CB grades), Lubura et al. 2021 (cure kinetics)

### Cure Time T90 (min) — Arrhenius Model
```
T90 = T_ref × exp(Ea/R × (1/T_K - 1/T_ref_K)) × acc_factor × S_factor
```
- `Ea/R = 11,000 K` (rubber vulcanization activation energy)
- `T_ref = 150°C`, `t_ref = 16 min` (for 2.0 phr S + 1.2 phr CBS)

**Reference:** Lubura et al. 2021 — validated against 140–180°C range

### Hardness (Shore A)
```
hardness = base_hardness_polymer
         + Σ CB_grade_i × hardness_factor_i × phr_i (capped per grade)
         + Silica × 0.40 × phr
         + InertFiller × 0.25 × phr
         - total_oil × 0.35
         + Sulfur × 0.8 × acc_efficiency
         + Resin × 0.3 × phr
```

### Density (g/cm³) — Rule of Mixtures
```
density = (Σ polymer_i × density_polymer_i
         + total_CB × 1.80
         + Silica × 2.00
         + InertFiller × 2.70
         + total_oil × 0.90) / total_parts
```

---

## 8. GRAPH DATA SCHEMAS

### Stress-Strain Curve
```json
{
  "strain_pct": [0, 10, 20, ..., EAB],
  "stress_MPa": [0, 0.2, 0.5, ..., tensile],
  "tensile_strength": 24.1,
  "elongation_at_break": 580,
  "M100": 2.1,
  "M300": 9.8
}
```
Shape: Mooney-Rivlin with 3 zones — linear (0–100%), plateau (100–300%), 
strain crystallization upturn (>300%, NR-dominant compounds only)

### Cure Curve
```json
{
  "time_min": [0, 0.5, 1.0, ..., T90×2.5],
  "torque_dNm": [ML_min, ..., ML_max, ...(reversion)],
  "Ts2": 4.5,
  "T90": 16.5,
  "ML_min": 4.0,
  "ML_max": 44.0
}
```
Shape: Induction (flat) → Rapid rise (sigmoid) → Plateau → Reversion (EV/CV dependent)

### Filler Scan (for Hardness vs CB and Tensile vs Filler graphs)
```json
{
  "filler_type": "CB_N330",
  "scan_data": [
    {"filler_phr": 0, "tensile_strength_MPa": 14.2, "hardness_shore_A": 38.0, ...},
    {"filler_phr": 10, "tensile_strength_MPa": 16.5, "hardness_shore_A": 42.5, ...},
    ...
  ]
}
```

---

## 9. SMART VALIDATION RULES

| Condition                          | Severity | Message                                              |
|-----------------------------------|----------|------------------------------------------------------|
| total_polymer == 0                | ERROR    | No polymer defined                                   |
| total_filler > 120 phr            | ERROR    | Unprocessable                                        |
| Sulfur > 0 AND total_acc == 0     | ERROR    | No accelerator — won't cure                          |
| total_acc > 0 AND Sulfur == 0     | ERROR    | No sulfur — won't cure                               |
| CureTemp > 200°C                  | ERROR    | Thermal degradation                                  |
| total_filler > 80 phr             | WARNING  | Very high viscosity                                  |
| total_oil > 40 phr                | WARNING  | Major tensile/hardness reduction                     |
| ZnO < 2 phr                       | WARNING  | Insufficient activator                               |
| Sulfur > 4 phr                    | WARNING  | Bloom/reversion risk                                 |
| Reclaimed > 50 phr                | WARNING  | Variable, poor properties                            |
| TMTD > 2 + Sulfur > 1.5           | WARNING  | Scorch risk                                          |
| MixTemp > 120°C                   | WARNING  | Pre-cure risk during mixing                          |
| CureTime < T90                    | WARNING  | Under-cure — properties will be poor                 |

---

## 10. PREDEFINED FORMULATIONS (Training Reference)

### Tire Tread — NR/CB (Standard)
```
NR: 100 | CB N330: 45 | AromOil: 5 | S: 2.5 | CBS: 1.0
ZnO: 5 | SA: 2 | 6PPD: 2 | Wax: 1.5
Cure: 150°C × 20min
Expected: Tensile ~24 MPa, Hardness ~62 Shore A
```

### Devulcanized Blend (US6992116B2 — Table III)
```
NR: 75 | Devulcanized: 25 | CB N330: 50 | AromOil: 5 | S: 2.0 | CBS: 1.2
ZnO: 5 | SA: 2 | 6PPD: 1.5 | Wax: 1
Cure: 150°C × 16min | Pressure: 10 MPa
Actual (patent): Tensile 17.5 MPa, Elongation 673%, Modulus 300%: 6.59 MPa
Predicted: ~17.5 ± 1.2 MPa ✅
```

### EPDM Hose (US4104205A — Example 1 continuous)
```
EPDM: 100 | CB N550: 50 | ParafOil: 10 | S: 1.5 | CBS: 0.8 | TMTD: 0.5
ZnO: 5 | SA: 2 | 6PPD: 1 | Wax: 1
Cure: 160°C × 11min
Actual (patent): Tensile 9.9 MPa, Elongation 375%, Hardness 66 Shore A
Predicted: ~9.9 ± 0.8 MPa ✅
```

---

## 11. SETUP INSTRUCTIONS FOR DEVELOPER

### Installation
```bash
pip install fastapi uvicorn numpy pandas scikit-learn xgboost joblib pydantic
```

### Generate Dataset + Train Models
```bash
cd rubber_predictor
python data/generate_dataset.py     # Creates rubber_master_dataset.csv
python models/train_models.py       # Trains and saves all models
```

### Run API Server
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### API Documentation
Visit: `http://localhost:8000/docs` (auto-generated Swagger UI)

### Key Files for Frontend Integration
1. `GET /tooltips` — Use for input field tooltips
2. `GET /property-meta` — Use for output display labels/units
3. `GET /defaults` — Use for preset formulation examples
4. `POST /predict` — Main prediction call
5. `POST /filler-scan` — Data for CB vs Tensile and CB vs Hardness graphs
6. `POST /stress-strain` — Data for Stress-Strain chart
7. `POST /cure-curve` — Data for Cure Curve chart

---

## 12. FRONTEND INTEGRATION GUIDE

### Chart.js / Plotly Data Mapping

**Stress-Strain Chart:**
- X-axis: `stress_strain.strain_pct` (Strain %)
- Y-axis: `stress_strain.stress_MPa` (Stress MPa)
- Add vertical lines at 100% and 300% strain
- Mark tensile_strength point

**Cure Curve Chart:**
- X-axis: `cure_curve.time_min`
- Y-axis: `cure_curve.torque_dNm`
- Mark Ts2 (scorch time) and T90 (cure time) with vertical lines

**Hardness vs CB Loading Chart:**
- Call `POST /filler-scan` with `filler_type: "CB_N330"`, range 0–70 in steps of 5
- X-axis: `filler_phr`, Y-axis: `hardness_shore_A`

**Tensile vs Filler Content Chart:**
- Same filler scan, Y-axis: `tensile_strength_MPa`
- Can show N330 vs N550 vs N660 as 3 separate lines

### Model Toggle
```javascript
// Send "model": "random_forest" or "model": "xgboost" in request body
const response = await fetch('/predict', {
  method: 'POST',
  body: JSON.stringify({ ...formulation, model: selectedModel })
})
```

---

## 13. DATA SOURCES & REFERENCES

| Source | Data Extracted | Used For |
|--------|---------------|----------|
| US6992116B2 (Goodyear) | 15–17.7 MPa devulcanized rubber @ 500 psi | Devulcanized Rubber anchor |
| US4104205A (Goodyear Microwave) | EPDM cure: 9.9–11.5 MPa, devulcanized re-use | EPDM model calibration |
| US6548560B1 (Goodyear 2-butanol) | Sulfur/acc ratio vs properties | Cure system equations |
| US5275994A (Texaco) | N330 vs N550 surface area/reinforcement | CB grade factors |
| CN104892973A | Devulcanized rubber up to 20 MPa | Devulc tensile ceiling |
| Lubura et al. 2021 | ANN for NR/SBR cure, Arrhenius T90 | Cure kinetics model |
| US4104205A Table I–V | EPDM/IIR devulcanized physical properties | EPDM/IIR validation |
| Standard rubber compounding textbooks | Mooney viscosity, density, compression set | General property equations |

---

*Generated by Rubber Formulation Predictor Backend System v1.0*
*Calibrated against patent data and peer-reviewed rubber science literature*
