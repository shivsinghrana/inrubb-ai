# RUBBER FORMULATION PREDICTOR — COMPLETE DEVELOPER GUIDE
### For Inrubb Engineered Polymers | Full-Stack AI Application

---

## TABLE OF CONTENTS
1. System Architecture Overview
2. File Structure
3. Backend Setup (FastAPI + ML)
4. Frontend Implementation (React)
5. All API Endpoints — Full Specification
6. ML Model Details & Training Data
7. Formula Engine (All Calculation Logic)
8. Graph Data Specifications
9. Suggestion Engine Rules
10. Reverse Prediction Algorithm
11. Validation Rules
12. Deployment Guide

---

## 1. SYSTEM ARCHITECTURE

```
Browser (React + Plotly/Chart.js)
         │
         │ HTTP/JSON
         ▼
FastAPI Backend (Python 3.11)
         │
    ┌────┴─────────────────┐
    │   ML Pipeline         │
    │  ┌─────────────────┐  │
    │  │ StandardScaler  │  │
    │  │        ↓        │  │
    │  │ XGBoost / RF    │  │
    │  │  Regressor      │  │
    │  └─────────────────┘  │
    │                       │
    │   Formula Engine      │
    │   (physics-based)     │
    │                       │
    │   Graph Generators    │
    │   Suggestion Engine   │
    └───────────────────────┘
         │
    ┌────┘
    │  Saved Model Files (.pkl)
    │  Training Dataset (.csv)
    └──────────────────────────
```

---

## 2. FILE STRUCTURE

```
rubber_predictor/
├── api/
│   ├── main.py                  ← FastAPI app (ALL endpoints)
│   └── requirements.txt         ← Python dependencies
├── data/
│   ├── generate_master_dataset.py  ← Dataset generator script
│   ├── master_training_dataset.csv ← 1500-sample training data
│   └── metadata.json               ← Feature/target definitions
├── models/
│   ├── train_models.py          ← Model training script
│   └── saved/
│       ├── random_forest_pipeline.pkl
│       ├── xgboost_pipeline.pkl
│       └── model_metadata.json
├── docs/
│   └── DEVELOPER_COMPLETE_GUIDE.md  ← This file
└── graphs/                      ← (optional static graph exports)
```

---

## 3. BACKEND SETUP

### Step 1: Python Environment
```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows

pip install -r api/requirements.txt
```

### Step 2: Generate Dataset & Train Models
```bash
python data/generate_master_dataset.py
python models/train_models.py
```
Expected output:
- random_forest_pipeline.pkl  (Avg R² ≈ 0.846)
- xgboost_pipeline.pkl        (Avg R² ≈ 0.929)

### Step 3: Start API Server
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```
API docs auto-available at: http://localhost:8000/docs

---

## 4. FRONTEND IMPLEMENTATION (React)

### Required npm packages
```bash
npm install axios plotly.js react-plotly.js @mui/material @emotion/react
npm install react-hook-form react-tooltip react-hot-toast
```

### Environment Variable
```
REACT_APP_API_URL=http://localhost:8000
```

### Input Form Structure (React components)

```jsx
// Section A: Base Polymers
const BASE_POLYMER_FIELDS = [
  { key: "NR",          label: "Natural Rubber",     unit: "PHR", min: 0,   max: 100,
    tooltip: "NR - excellent tensile & tear, strain crystallizes for high strength" },
  { key: "SBR",         label: "SBR",                unit: "PHR", min: 0,   max: 100,
    tooltip: "Styrene Butadiene Rubber - good abrasion, cost effective" },
  { key: "BR",          label: "BR",                 unit: "PHR", min: 0,   max: 50,
    tooltip: "Butadiene Rubber - low temperature flex, excellent abrasion" },
  { key: "EPDM",        label: "EPDM",               unit: "PHR", min: 0,   max: 100,
    tooltip: "Ethylene Propylene Diene - ozone/weather resistant" },
  { key: "NBR",         label: "NBR",                unit: "PHR", min: 0,   max: 100,
    tooltip: "Nitrile Rubber - oil and fuel resistant" },
  { key: "Reclaimed",   label: "Reclaimed Rubber",   unit: "PHR", min: 0,   max: 40,
    tooltip: "Recycled rubber - cost reduction, eco-friendly, reduces tensile" },
  { key: "Devulcanized",label: "Devulcanized Rubber", unit: "PHR", min: 0,   max: 30,
    tooltip: "Devulcanized rubber - reactive sites, moderate strength recovery" },
];

// Section B: Fillers
const FILLER_FIELDS = [
  { key: "CB_N330",    label: "Carbon Black N330", unit: "PHR", min: 0, max: 80,
    tooltip: "HAF Black - highest reinforcement. Primary tensile/hardness booster." },
  { key: "CB_N550",    label: "Carbon Black N550", unit: "PHR", min: 0, max: 80,
    tooltip: "FEF Black - medium reinforcement, good processing." },
  { key: "CB_N660",    label: "Carbon Black N660", unit: "PHR", min: 0, max: 80,
    tooltip: "GPF Black - semi-reinforcing, EPDM compounds." },
  { key: "Silica",     label: "Silica",            unit: "PHR", min: 0, max: 80,
    tooltip: "Precipitated silica - wet grip, low rolling resistance, needs silane." },
  { key: "Clay_CaCO3", label: "Clay / CaCO3",      unit: "PHR", min: 0, max: 60,
    tooltip: "Cheap extender filler. Minimal reinforcement." },
];

// Section C: Process Oils
const OIL_FIELDS = [
  { key: "Aromatic_Oil",   label: "Aromatic Oil",   unit: "PHR", min: 0, max: 40,
    tooltip: "Best compatibility with SBR/BR. Avoid in white/food-contact." },
  { key: "Paraffinic_Oil", label: "Paraffinic Oil", unit: "PHR", min: 0, max: 40,
    tooltip: "Best for EPDM and light-colored compounds." },
  { key: "Naphthenic_Oil", label: "Naphthenic Oil", unit: "PHR", min: 0, max: 40,
    tooltip: "General purpose, balanced properties." },
];

// Section D: Curing System
const CURE_FIELDS = [
  { key: "Sulfur",       label: "Sulfur",        unit: "PHR", min: 0.5, max: 4.0, step: 0.1,
    tooltip: "Primary crosslinker. 1.5-2.5 PHR typical. High S = harder, lower elongation." },
  { key: "CBS",          label: "Accelerator CBS",unit: "PHR", min: 0,   max: 3.0, step: 0.1,
    tooltip: "N-cyclohexyl-2-benzothiazole sulfenamide. Safe, delayed-action primary accelerator." },
  { key: "MBTS",         label: "Accelerator MBTS",unit:"PHR", min: 0,   max: 2.0, step: 0.1,
    tooltip: "Di-2-benzothiazolyl disulfide. Slower cure, good scorch safety." },
  { key: "TMTD",         label: "Accelerator TMTD",unit:"PHR", min: 0,   max: 1.5, step: 0.05,
    tooltip: "Tetramethyl thiuram disulfide. Ultra-fast secondary accelerator." },
  { key: "ZnO",          label: "Zinc Oxide",    unit: "PHR", min: 2,   max: 10,  step: 0.5,
    tooltip: "Activator for sulfur vulcanization. 3-5 PHR standard." },
  { key: "Stearic_Acid", label: "Stearic Acid",  unit: "PHR", min: 1,   max: 3,   step: 0.5,
    tooltip: "Co-activator. Forms zinc stearate complex with ZnO." },
];

// Section E: Additives
const ADDITIVE_FIELDS = [
  { key: "Antioxidant_6PPD", label: "Antioxidant (6PPD)", unit: "PHR", min: 0, max: 3,
    tooltip: "N-(1,3-dimethylbutyl)-N-phenyl-p-phenylenediamine. Anti-ozone, anti-flex crack." },
  { key: "Wax",              label: "Wax",                unit: "PHR", min: 0, max: 3,
    tooltip: "Blooms to surface, provides static ozone protection." },
  { key: "Resin",            label: "Resin",              unit: "PHR", min: 0, max: 10,
    tooltip: "Tackifying or reinforcing resin. Increases hardness and tack." },
  { key: "Processing_Aid",   label: "Processing Aid",     unit: "PHR", min: 0, max: 5,
    tooltip: "Fatty acid ester or similar. Reduces viscosity, improves mixing." },
];

// Section F: Process Parameters
const PROCESS_FIELDS = [
  { key: "Mix_Temp",  label: "Mixing Temperature", unit: "°C",  min: 60,  max: 180,
    tooltip: "Internal mixer dump temperature. 130-160°C typical." },
  { key: "Mix_Time",  label: "Mixing Time",         unit: "min", min: 3,   max: 20,
    tooltip: "Total mixing cycle time." },
  { key: "Cure_Temp", label: "Curing Temperature", unit: "°C",  min: 140, max: 200,
    tooltip: "Mold/vulcanization temperature. Higher = faster cure." },
  { key: "Cure_Time", label: "Curing Time",         unit: "min", min: 5,   max: 60,
    tooltip: "Time in mold/press." },
  { key: "Pressure",  label: "Pressure",            unit: "MPa", min: 5,   max: 20,
    tooltip: "Mold closing pressure in MPa." },
];
```

---

## 5. API ENDPOINTS — FULL SPECIFICATION

### BASE URL: http://localhost:8000

---

### POST /predict
**Description:** Main prediction endpoint. Returns all properties + graphs + suggestions.

**Request Body:**
```json
{
  "NR": 100, "SBR": 0, "BR": 0, "EPDM": 0, "NBR": 0,
  "Reclaimed": 0, "Devulcanized": 0,
  "CB_N330": 50, "CB_N550": 0, "CB_N660": 0, "Silica": 0, "Clay_CaCO3": 0,
  "Aromatic_Oil": 5, "Paraffinic_Oil": 0, "Naphthenic_Oil": 0,
  "Sulfur": 2.5, "CBS": 0.6, "MBTS": 0, "TMTD": 0.1,
  "ZnO": 5, "Stearic_Acid": 2,
  "Antioxidant_6PPD": 1.5, "Wax": 1, "Resin": 0, "Processing_Aid": 0,
  "Mix_Temp": 150, "Mix_Time": 8,
  "Cure_Temp": 160, "Cure_Time": 20, "Pressure": 14,
  "model": "xgboost"
}
```

**Response:**
```json
{
  "model_used": "xgboost",
  "mechanical_properties": {
    "Tensile_MPa":     {"value": 24.5,  "unit": "MPa",    "label": "Tensile Strength"},
    "Elongation_pct":  {"value": 520.0, "unit": "%",      "label": "Elongation at Break"},
    "Modulus_100":     {"value": 1.8,   "unit": "MPa",    "label": "100% Modulus"},
    "Modulus_300":     {"value": 8.2,   "unit": "MPa",    "label": "300% Modulus"},
    "Hardness_ShoreA": {"value": 62.0,  "unit": "Shore A","label": "Hardness"}
  },
  "physical_properties": {
    "Density":         {"value": 1.13,  "unit": "g/cm³",  "label": "Density"},
    "Abrasion_mm3":    {"value": 95.0,  "unit": "mm³",    "label": "Abrasion Loss (DIN)"},
    "Compression_Set": {"value": 18.0,  "unit": "%",      "label": "Compression Set"}
  },
  "processing_properties": {
    "Mooney_Viscosity":{"value": 52.0,  "unit": "MU",     "label": "Mooney Viscosity"},
    "Scorch_T5":       {"value": 14.0,  "unit": "min",    "label": "Scorch Time (T5)"},
    "Cure_T90":        {"value": 18.0,  "unit": "min",    "label": "Cure Time (T90)"}
  },
  "warnings": [
    {"severity": "info", "field": "polymers", "message": "..."}
  ],
  "suggestions": [
    {"type": "improve", "icon": "⬆", "property": "Tensile Strength",
     "action": "Increase Carbon Black N330 by 10 PHR",
     "effect": "Tensile Strength +2.5–4.0 MPa"}
  ],
  "graph_data": {
    "stress_strain": {
      "x": [0, 10, 20, ...520],
      "y": [0, 0.18, 0.42, ...24.5],
      "x_label": "Strain (%)", "y_label": "Stress (MPa)",
      "title": "Stress vs Strain Curve"
    },
    "cure_curve": {
      "x": [0, 0.5, 1.0, ...27.0],
      "y": [2.1, 2.1, 2.2, ...18.4],
      "markers": {"T5": 14.0, "T90": 18.0},
      "x_label": "Time (min)", "y_label": "Torque (dNm)",
      "title": "Cure Curve (Torque vs Time)"
    }
  }
}
```

---

### POST /graphs/filler-curves
**Description:** Generate Tensile Strength vs Filler Content comparison curves.
**Request:** Same as /predict
**Response:**
```json
{
  "x": [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80],
  "series": [
    {"name": "N330 Carbon Black", "data": [8.2, 10.1, 12.5, ...]},
    {"name": "Silica",            "data": [7.5, 9.8, 12.0, ...]},
    {"name": "N660 Carbon Black", "data": [7.0, 8.5, 10.1, ...]}
  ],
  "x_label": "Filler Content (PHR)",
  "y_label": "Tensile Strength (MPa)",
  "title": "Tensile Strength vs Filler Content"
}
```

---

### POST /graphs/cb-hardness
**Description:** Generate Hardness vs Carbon Black loading curve.
**Request:** Same as /predict
**Response:**
```json
{
  "x": [0, 5, 10, 15, ..., 80],
  "y": [42, 44, 47, 50, 53, ..., 78],
  "x_label": "Carbon Black N330 (PHR)",
  "y_label": "Hardness (Shore A)",
  "title": "Hardness vs Carbon Black Loading"
}
```

---

### POST /validate
**Description:** Validate formulation before prediction. Returns warnings/errors.
**Request:** Same as /predict
**Response:**
```json
{
  "is_valid": true,
  "warnings": [],
  "summary": {
    "total_polymer_PHR": 100.0,
    "total_filler_PHR": 50.0,
    "total_oil_PHR": 5.0,
    "filler_polymer_ratio": 0.5
  }
}
```

---

### POST /reverse
**Description:** Reverse prediction — suggest formulation to achieve target properties.
**Request:**
```json
{
  "target_tensile": 20.0,
  "target_hardness": 65.0,
  "target_elongation": null,
  "base_polymer": "NR",
  "model": "xgboost"
}
```
**Response:**
```json
{
  "suggested_formulation": {
    "NR": 100, "CB_N330": 55, "Aromatic_Oil": 5,
    "Sulfur": 2.5, "CBS": 0.8, "ZnO": 5, "Stearic_Acid": 2, ...
  },
  "predicted_properties": {
    "Tensile_MPa": 19.8, "Hardness_ShoreA": 64.5, ...
  },
  "match_score": 1.2,
  "note": "Approximate suggestion. Fine-tune manually for exact targets."
}
```

---

### GET /health
```json
{"status": "ok", "models_loaded": ["random_forest", "xgboost"]}
```

---

## 6. ML MODEL DETAILS

### Training Data: 1500 Samples
- 120 anchor points (8 real formulations × 15 noise variants)
- 1380 random physically-realistic formulations
- Sources: US6992116B2, US4104205A, EP0811657A1, ResearchGate 1128-batch study

### Input Features: 30
- 7 polymers + 5 fillers + 3 oils + 6 cure components + 4 additives + 5 process params

### Output Targets: 11
- 5 mechanical + 3 physical + 3 processing properties

### Model Performance (XGBoost):
| Property         | MAE    | R²    |
|-----------------|--------|-------|
| Tensile_MPa     | 1.34   | 0.922 |
| Elongation_pct  | 15.96  | 0.941 |
| Modulus_100     | 0.10   | 0.895 |
| Modulus_300     | 0.34   | 0.826 |
| Hardness_ShoreA | 1.97   | 0.922 |
| Density         | 0.012  | 0.933 |
| Abrasion_mm3    | 5.34   | 0.964 |
| Compression_Set | 1.20   | 0.929 |
| Mooney_Viscosity| 2.62   | 0.938 |
| Scorch_T5       | 0.59   | 0.969 |
| Cure_T90        | 1.30   | 0.979 |
| **Average**     |        | **0.929** |

---

## 7. FORMULA ENGINE (Physics-Based Calculation Logic)

### Tensile Strength
```
Base tensile = Σ(polymer_i × intrinsic_tensile_i) / total_polymer

Intrinsic tensile factors (MPa):
  NR=14.0, SBR=8.0, BR=7.0, EPDM=6.0, NBR=9.0, Reclaimed=5.0, Devulcanized=7.0

Filler reinforcement (Guth-Gold-Smallwood):
  φ = active_filler / (polymer + filler + oil)  [volume fraction]
  filler_boost = 1 + 2.5φ + 14.1φ²  (capped at 2.8×)

Active filler weights:
  N330=1.0, N550=0.85, N660=0.70, Silica=0.95, Clay=0.20

Oil penalty = 1 - 0.008 × oil_PHR
Cure factor = 1 + 0.15 × min(cure_index, 4)

Final: Tensile = base × filler_boost × oil_penalty × cure_factor
```

### Hardness (Shore A)
```
Base hardness = Σ(polymer_i × base_hardness_i) / total_polymer
  NR=40, SBR=45, BR=38, EPDM=42, NBR=55, Reclaimed=48

Filler contribution per PHR:
  N330=+0.40, N550=+0.32, N660=+0.26, Silica=+0.35, Clay=+0.12

Oil softening: -0.50 Shore A per PHR oil
Resin: +0.60 Shore A per PHR
Cure index contribution: +0.8 per unit cure_index

Cure Index = Sulfur × (1 + acc × 0.5) × (ZnO/5)^0.3
```

### Density (Rule of Mixtures)
```
Component densities (g/cm³):
  NR=1.02, SBR=1.00, BR=0.91, EPDM=0.86, NBR=1.00
  CB=1.80, Silica=2.00, CaCO3=2.60
  Aromatic oil=0.95, Paraffinic=0.85, Naphthenic=0.90
  ZnO=5.60, Sulfur=2.07, Stearic Acid=0.85

density = Σ(mass_i) / Σ(mass_i / density_i)
```

### Mooney Viscosity
```
Base MV = Σ(polymer_i × base_MV_i) / total_polymer
  NR=65, SBR=55, BR=45, EPDM=60, NBR=75, Reclaimed=35

+ Filler boost: +0.30 × active_filler
- Oil reduction: -0.80 × oil_PHR
- Processing aid: -2.50 × PA_PHR
× Temperature factor: 1 - 0.002 × (mix_temp - 100)
```

### Cure Time T90 (Arrhenius)
```
Base T90 = reference_time / acc_efficiency_factor
T90 = base_T90 × exp(Ea/R × (1/T_cure - 1/T_ref))

Ea/R = 12000 K  (activation energy / gas constant)
T_ref = 433 K (160°C)
T_cure in Kelvin

acc_efficiency = (CBS×1.2 + MBTS×0.8 + TMTD×2.0) / total_acc
```

### Stress-Strain Curve (Mooney-Rivlin)
```
λ = 1 + strain (extension ratio)
σ = (2C1 + 2C2/λ) × (λ - 1/λ²)

C1 = M100 × 0.40  (elastic network constant)
C2 = M100 × 0.10  (entanglement/non-affine term)

Strain crystallization upturn (NR):
  upturn = 1 + 3 × NR_fraction × max(0, strain/max_strain - 0.7)² × 5
```

---

## 8. GRAPH SPECIFICATIONS FOR FRONTEND

### Graph 1: Stress vs Strain
```javascript
// Plotly.js configuration
const stressStrainConfig = {
  data: [{
    x: graphData.stress_strain.x,   // Strain %
    y: graphData.stress_strain.y,   // Stress MPa
    type: 'scatter', mode: 'lines',
    line: { color: '#00d4ff', width: 2.5 },
    name: 'Compound',
    hovertemplate: 'Strain: %{x:.1f}%<br>Stress: %{y:.2f} MPa'
  }],
  layout: {
    title: 'Stress vs Strain Curve',
    xaxis: { title: 'Strain (%)', range: [0, maxStrain] },
    yaxis: { title: 'Stress (MPa)' },
    template: 'plotly_dark'
  }
}
```

### Graph 2: Cure Curve
```javascript
// Mark T5 and T90 with vertical lines
const t5  = graphData.cure_curve.markers.T5;
const t90 = graphData.cure_curve.markers.T90;

shapes: [
  { type:'line', x0:t5,  x1:t5,  y0:0, y1:maxTorque, 
    line:{color:'orange', dash:'dash'}, name:'Scorch T5' },
  { type:'line', x0:t90, x1:t90, y0:0, y1:maxTorque, 
    line:{color:'red', dash:'dash'}, name:'T90' }
]
```

### Graph 3: Tensile vs Filler (Multi-series)
```javascript
// Three lines: N330, Silica, N660
const traces = fillerData.series.map(series => ({
  x: fillerData.x, y: series.data,
  type: 'scatter', mode: 'lines+markers',
  name: series.name
}))
```

### Graph 4: Hardness vs CB Loading
```javascript
const cbTrace = {
  x: cbData.x,  // 0–80 PHR
  y: cbData.y,  // Shore A values
  type: 'scatter', mode: 'lines+markers',
  fill: 'tozeroy', fillcolor: 'rgba(0,212,255,0.1)'
}
```

---

## 9. SUGGESTION ENGINE RULES

The suggestion engine fires these rules (in priority order):

| Condition | Suggestion |
|-----------|-----------|
| Tensile < 15 MPa AND total_filler < 55 PHR | Increase N330 CB |
| Tensile < 15 MPa AND NR < 60 PHR | Increase NR content |
| Tensile < 12 MPa AND Reclaimed > 20 PHR | Reduce reclaimed rubber |
| Hardness < 50 AND total_filler < 40 | Increase CB loading |
| Hardness > 75 AND oil < 10 | Add process oil to soften |
| Mooney > 90 MU | Add processing aid |
| Total oil > 20 PHR | Reduce oil |
| T90 > 30 min | Add TMTD secondary accelerator |
| Silica > 30 AND CBS < 1.0 | Increase CBS for silica cure |

---

## 10. VALIDATION RULES (Complete List)

| Rule | Severity | Condition |
|------|----------|-----------|
| Low polymer content | ERROR | total_polymer < 50 PHR |
| High polymer content | WARNING | total_polymer > 115 PHR |
| Very high filler | WARNING | total_filler > 100 PHR |
| High oil/filler ratio | WARNING | oil > filler × 0.6 |
| No sulfur | ERROR | Sulfur < 0.5 PHR |
| No accelerator | WARNING | total_acc < 0.2 PHR |
| Low ZnO | WARNING | ZnO < 2 PHR |
| High reclaimed | WARNING | Reclaimed+Devul > 50 PHR |
| EPDM blend risk | INFO | EPDM > 0 AND other polymers > 0 |
| Reversion risk | WARNING | Cure_Temp > 185°C |

---

## 11. REFERENCE FORMULATIONS (for "Load Example" feature)

```javascript
const EXAMPLE_FORMULATIONS = {
  "NR Tire Tread": {
    NR:100, CB_N330:50, Aromatic_Oil:5, Sulfur:2.5, CBS:0.6, TMTD:0.1,
    ZnO:5, Stearic_Acid:2, Antioxidant_6PPD:1.5, Wax:1,
    Mix_Temp:150, Mix_Time:8, Cure_Temp:160, Cure_Time:20, Pressure:14
  },
  "SBR/BR Truck Tread": {
    SBR:75, BR:25, CB_N550:55, Aromatic_Oil:12, Sulfur:1.8, CBS:1.2, TMTD:0.2,
    ZnO:3, Stearic_Acid:2, Antioxidant_6PPD:2, Wax:1.5, Processing_Aid:1,
    Mix_Temp:160, Mix_Time:10, Cure_Temp:160, Cure_Time:25, Pressure:12
  },
  "NBR Oil Seal": {
    NBR:100, CB_N550:45, Clay_CaCO3:10, Paraffinic_Oil:5, Sulfur:1.5,
    MBTS:1.5, TMTD:0.5, ZnO:5, Stearic_Acid:1, Antioxidant_6PPD:1,
    Mix_Temp:100, Mix_Time:8, Cure_Temp:170, Cure_Time:15, Pressure:15
  },
  "EPDM Weatherstrip": {
    EPDM:100, CB_N660:60, Paraffinic_Oil:40, Sulfur:1.5, MBTS:1.0, TMTD:0.8,
    ZnO:5, Stearic_Acid:1, Antioxidant_6PPD:1, Wax:1, Processing_Aid:2,
    Mix_Temp:120, Mix_Time:10, Cure_Temp:180, Cure_Time:10, Pressure:10
  },
  "Reclaimed Rubber Compound": {
    NR:60, Reclaimed:30, Devulcanized:10, CB_N330:30, Clay_CaCO3:20,
    Aromatic_Oil:8, Sulfur:2.0, CBS:0.8, TMTD:0.2, ZnO:5, Stearic_Acid:2,
    Antioxidant_6PPD:1, Wax:1, Resin:2, Processing_Aid:2,
    Mix_Temp:130, Mix_Time:12, Cure_Temp:155, Cure_Time:30, Pressure:10
  },
  "High Hardness NR": {
    NR:100, CB_N330:70, Aromatic_Oil:3, Sulfur:3.5, CBS:0.5, TMTD:0.3,
    ZnO:5, Stearic_Acid:2, Antioxidant_6PPD:2, Wax:1, Resin:5,
    Mix_Temp:155, Mix_Time:8, Cure_Temp:160, Cure_Time:25, Pressure:14
  }
};
```

---

## 12. DEPLOYMENT

### Docker Setup
```dockerfile
# Dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY api/requirements.txt .
RUN pip install -r requirements.txt
COPY . .
RUN python data/generate_master_dataset.py
RUN python models/train_models.py
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### docker-compose.yml
```yaml
version: '3.8'
services:
  backend:
    build: .
    ports: ["8000:8000"]
    volumes: ["./models/saved:/app/models/saved"]
  frontend:
    build: ./frontend
    ports: ["3000:3000"]
    environment:
      - REACT_APP_API_URL=http://backend:8000
    depends_on: [backend]
```

### Production Notes
1. Replace StandardScaler + MultiOutputRegressor with single XGBRegressor per target for better performance
2. Add Redis caching for graph data endpoints (heavy computation)
3. Add rate limiting (e.g. 100 req/min per IP)
4. Store user formulations in PostgreSQL if auth is needed
5. Retrain models quarterly with new plant data

---

## 13. PROPERTY RANGES REFERENCE TABLE

| Property | Min | Typical | Max | Unit |
|----------|-----|---------|-----|------|
| Tensile Strength | 4 | 10–25 | 32 | MPa |
| Elongation | 100 | 300–600 | 800 | % |
| 100% Modulus | 0.3 | 1–3 | 6 | MPa |
| 300% Modulus | 1 | 3–12 | 22 | MPa |
| Hardness | 25 | 45–75 | 95 | Shore A |
| Density | 0.90 | 1.05–1.25 | 1.55 | g/cm³ |
| DIN Abrasion | 35 | 80–150 | 300 | mm³ |
| Compression Set | 5 | 15–35 | 75 | % |
| Mooney Viscosity | 20 | 40–80 | 150 | MU |
| Scorch T5 | 2 | 8–18 | 35 | min |
| Cure T90 | 3 | 10–25 | 60 | min |

---

*Rubber Formulation Predictor — Inrubb Engineered Polymers*
*Backend Data Package v1.0 | March 2026*
