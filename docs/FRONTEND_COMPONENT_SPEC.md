# FRONTEND COMPONENT SPECIFICATION
## React.js — Rubber Formulation Predictor UI

---

## COMPONENT TREE

```
App
├── ThemeProvider (Dark/Light)
├── Header (Logo, Mode Toggle, Model Selector)
├── MainLayout
│   ├── InputPanel (Left/Top)
│   │   ├── SectionCard: Base Polymers
│   │   ├── SectionCard: Fillers
│   │   ├── SectionCard: Process Oils
│   │   ├── SectionCard: Curing System
│   │   ├── SectionCard: Additives
│   │   ├── SectionCard: Process Parameters
│   │   ├── ExampleFormulationDropdown
│   │   ├── ValidationSummary (live warnings)
│   │   └── SubmitButton + ReversePredictButton
│   │
│   └── OutputPanel (Right/Bottom)
│       ├── PropertyCards
│       │   ├── MechanicalCard (Tensile, Elongation, Modulus, Hardness)
│       │   ├── PhysicalCard (Density, Abrasion, Compression Set)
│       │   └── ProcessingCard (Mooney, T5, T90)
│       ├── GraphSection
│       │   ├── StressStrainGraph
│       │   ├── CureCurveGraph
│       │   ├── FillerTensileGraph
│       │   └── CBHardnessGraph
│       └── InsightsPanel
│           ├── SuggestionCards
│           └── WarningCards
└── ReversePredictModal
```

---

## CSS VARIABLES (Dark + Light Themes)

```css
/* Dark Theme */
:root[data-theme="dark"] {
  --bg-primary:    #0d1117;
  --bg-secondary:  #161b22;
  --bg-card:       #1c2128;
  --bg-input:      #0d1117;
  --border:        #30363d;
  --text-primary:  #e6edf3;
  --text-secondary:#8b949e;
  --accent-blue:   #58a6ff;
  --accent-cyan:   #39d0d8;
  --accent-green:  #3fb950;
  --accent-orange: #f0883e;
  --accent-red:    #f85149;
  --accent-purple: #bc8cff;
  --gradient-1:    linear-gradient(135deg, #1c2128, #161b22);
  --shadow:        0 4px 24px rgba(0,0,0,0.4);
}

/* Light Theme */
:root[data-theme="light"] {
  --bg-primary:    #f6f8fa;
  --bg-secondary:  #ffffff;
  --bg-card:       #ffffff;
  --bg-input:      #f6f8fa;
  --border:        #d0d7de;
  --text-primary:  #1f2328;
  --text-secondary:#656d76;
  --accent-blue:   #0969da;
  --accent-cyan:   #1a7f64;
  --accent-green:  #1a7f37;
  --accent-orange: #bc4c00;
  --accent-red:    #d1242f;
  --accent-purple: #8250df;
  --gradient-1:    linear-gradient(135deg, #ffffff, #f6f8fa);
  --shadow:        0 2px 12px rgba(0,0,0,0.1);
}
```

---

## PROPERTY CARD DESIGN SPEC

Each property card shows:
- Property name (bold)
- Value (large, color-coded)
- Unit badge
- Benchmark bar (shows where value sits in typical range)
- Color logic:
  - GOOD (green):   Tensile > 18, Hardness 50-70, Abrasion < 100
  - CAUTION (amber): borderline values
  - INFO (blue):    neutral display

```jsx
const getPropertyColor = (key, value) => {
  const thresholds = {
    Tensile_MPa:     { good: 18, caution: 12 },
    Hardness_ShoreA: { good: [50, 75], caution: [40, 85] },
    Abrasion_mm3:    { good: 100, caution: 150 },  // lower is better
    Compression_Set: { good: 25, caution: 40 },    // lower is better
    Mooney_Viscosity:{ good: [40, 80], caution: [30, 95] },
  };
  // ...logic...
};
```

---

## GRAPH LAYOUT SPEC (Plotly.js)

### Common Layout Config
```javascript
const baseLayout = {
  paper_bgcolor: 'transparent',
  plot_bgcolor:  'transparent',
  font: { family: "'Inter', sans-serif", color: 'var(--text-primary)' },
  margin: { t: 40, r: 20, b: 60, l: 60 },
  xaxis: { gridcolor: 'var(--border)', zeroline: false },
  yaxis: { gridcolor: 'var(--border)', zeroline: false },
  hoverlabel: { bgcolor: 'var(--bg-card)', bordercolor: 'var(--accent-cyan)' },
  legend: { bgcolor: 'rgba(0,0,0,0)' },
};

const config = {
  responsive: true,
  displayModeBar: true,
  modeBarButtons: [['zoom2d','pan2d','resetScale2d','toImage']],
  toImageButtonOptions: { format:'png', scale:2 }
};
```

---

## API CALL PATTERN (React)

```javascript
const handlePredict = async (formData) => {
  setLoading(true);
  try {
    // Step 1: Validate
    const validResp = await axios.post(`${API_URL}/validate`, formData);
    setWarnings(validResp.data.warnings);
    if (!validResp.data.is_valid) { setLoading(false); return; }

    // Step 2: Predict
    const predResp = await axios.post(`${API_URL}/predict`, {
      ...formData, model: selectedModel
    });
    setResults(predResp.data);

    // Step 3: Fetch graph curves
    const [fillerResp, cbResp] = await Promise.all([
      axios.post(`${API_URL}/graphs/filler-curves`, {...formData, model: selectedModel}),
      axios.post(`${API_URL}/graphs/cb-hardness`,   {...formData, model: selectedModel}),
    ]);
    setFillerGraphData(fillerResp.data);
    setCBGraphData(cbResp.data);
  } catch (err) {
    toast.error(`Prediction failed: ${err.message}`);
  }
  setLoading(false);
};
```

---

## DEFAULT FORM VALUES

```javascript
const DEFAULT_FORMULATION = {
  NR: 100, SBR: 0, BR: 0, EPDM: 0, NBR: 0, Reclaimed: 0, Devulcanized: 0,
  CB_N330: 50, CB_N550: 0, CB_N660: 0, Silica: 0, Clay_CaCO3: 0,
  Aromatic_Oil: 5, Paraffinic_Oil: 0, Naphthenic_Oil: 0,
  Sulfur: 2.5, CBS: 0.6, MBTS: 0, TMTD: 0.1, ZnO: 5, Stearic_Acid: 2,
  Antioxidant_6PPD: 1.5, Wax: 1, Resin: 0, Processing_Aid: 0,
  Mix_Temp: 150, Mix_Time: 8, Cure_Temp: 160, Cure_Time: 20, Pressure: 14,
};
```

---

## RESPONSIVE BREAKPOINTS

```
Desktop (>1200px): 2-column layout (inputs left, outputs right)
Tablet (768–1200px): Stacked with collapsible input sections
Mobile (<768px): Single column, all stacked, sticky submit button
```

---
*Rubber Formulation Predictor — Frontend Component Spec v1.0*
