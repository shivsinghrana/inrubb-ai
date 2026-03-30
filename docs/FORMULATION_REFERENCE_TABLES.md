# RUBBER FORMULATION REFERENCE TABLES
## For AI Training & Validation | Inrubb Engineered Polymers

---

## TABLE 1: BASE POLYMER PROPERTIES (Literature Values)

| Polymer | Tensile (MPa) | Elongation (%) | Hardness Base | Oil Resistance | Ozone Resist | Temp Range |
|---------|--------------|----------------|--------------|----------------|--------------|------------|
| NR (Natural Rubber) | 25–32 | 600–800 | Low–Med | Poor | Poor | -50 to +80°C |
| SBR 1502 | 18–22 | 500–600 | Med | Poor | Poor | -40 to +100°C |
| BR (BR-9000) | 15–20 | 500–700 | Low | Poor | Poor | -60 to +100°C |
| EPDM | 10–18 | 300–500 | Med | Poor | Excellent | -50 to +150°C |
| NBR (33% ACN) | 15–22 | 350–500 | Med–High | Excellent | Poor | -35 to +120°C |
| Reclaimed NR | 5–10 | 200–400 | Med | Poor | Poor | -40 to +70°C |
| Devulcanized | 8–14 | 300–450 | Med | Moderate | Poor | -40 to +80°C |

---

## TABLE 2: CARBON BLACK GRADES — PROPERTIES COMPARISON

| Grade | ASTM | Particle Size (nm) | Surface Area (m²/g) | Reinforcement | Tensile Effect | Hardness Effect |
|-------|------|--------------------|---------------------|---------------|----------------|-----------------|
| N110 | SAF | 15–17 | 130–150 | Highest | +++ | +++ |
| N220 | ISAF | 17–22 | 110–130 | Very High | +++ | +++ |
| N330 | HAF | 26–30 | 75–90 | High | ++ | ++ |
| N550 | FEF | 40–48 | 35–45 | Medium | + | ++ |
| N660 | GPF | 49–60 | 26–36 | Semi-Reinf | + | + |
| N774 | SRF | 61–100 | 17–25 | Low | +/- | + |

### PHR Effect on Hardness (N330, Shore A per PHR):
```
0–20 PHR:  +0.45 Shore A per PHR
20–40 PHR: +0.38 Shore A per PHR
40–60 PHR: +0.30 Shore A per PHR
60–80 PHR: +0.22 Shore A per PHR (diminishing returns)
```

### PHR Effect on Tensile (N330 in NR base, MPa):
```
0  PHR: ~14 MPa (pure NR)
20 PHR: ~18 MPa
40 PHR: ~22 MPa
50 PHR: ~24 MPa (optimal zone)
60 PHR: ~23 MPa (slight drop)
70 PHR: ~21 MPa (over-loading)
```

---

## TABLE 3: ACCELERATOR SPEED & SCORCH SAFETY

| Accelerator | Class | Speed | Scorch Safety | Typical PHR | Best With |
|-------------|-------|-------|---------------|-------------|-----------|
| TMTD | Thiuram | Ultra-Fast | Very Low | 0.1–1.0 | Secondary |
| TETD | Thiuram | Ultra-Fast | Very Low | 0.1–0.8 | Secondary |
| CBS | Sulfenamide | Fast | Good | 0.5–2.5 | Primary |
| TBBS | Sulfenamide | Fast | Excellent | 0.5–2.5 | Primary |
| MBTS | Thiazole | Medium | Medium | 0.5–2.0 | Primary/Sec |
| MBT | Thiazole | Medium | Low | 0.5–1.5 | Old-style |
| DPG | Guanidine | Slow | High | 0.3–1.0 | Secondary |

### Cure System Ratios (from US6548560B1):
```
EV (Efficient Vulcanization):     S=0.5, CBS=2.0 → Low creep, heat resistance
CV (Conventional):                S=2.5, CBS=0.6 → High tensile, good flex
Semi-EV:                          S=1.0, CBS=1.5 → Balanced
```

---

## TABLE 4: PROCESS OIL COMPATIBILITY

| Oil Type | SBR | NR | NBR | EPDM | BR | Color | Aromatic Content |
|----------|-----|----|----|------|----|-------|-----------------|
| Aromatic | ✓✓✓ | ✓✓ | ✗ | ✗ | ✓✓ | Dark | >25% |
| Naphthenic | ✓✓ | ✓✓ | ✓ | ✓ | ✓✓ | Amber | 25–35% |
| Paraffinic | ✓ | ✓ | ✓ | ✓✓✓ | ✓ | Light | <5% |

### Oil Effect on Properties (per 10 PHR oil added):
```
Hardness:          -5 to -7 Shore A
Tensile Strength:  -1 to -2 MPa
Elongation:        +30 to +50%
Mooney Viscosity:  -8 to -12 MU
T90 Cure Time:     +1 to +2 min
```

---

## TABLE 5: ANCHOR FORMULATIONS (Real Industrial Data)
### From: US6992116B2, EP0811657A1, ResearchGate 1128-batch study

| Formulation | NR | SBR | BR | CB N330 | Oil | S | CBS | ZnO | Tensile (MPa) | Hardness | Elong (%) |
|------------|-----|-----|----|---------|-----|---|-----|-----|--------------|----------|-----------|
| NR Tire Tread | 100 | 0 | 0 | 50 | 5 | 2.5 | 0.6 | 5 | 24.5 | 62 | 520 |
| SBR/BR Tread | 0 | 75 | 25 | 55 | 12 | 1.8 | 1.2 | 3 | 18.5 | 65 | 440 |
| Silica SBR | 0 | 100 | 0 | 0/Sil:60 | 10 | 1.5 | 1.5 | 3 | 20.2 | 63 | 480 |
| NBR Oil Seal | 0 | 0 | 0 | N550:45 | 5 | 1.5 | 0 | 5 | 15.8 | 70 | 380 |
| EPDM Weatherstrip | 0 | 0 | 0 | N660:60 | 40 | 1.5 | 0 | 5 | 9.5 | 55 | 350 |
| Reclaimed Blend | 60 | 0 | 0 | 30 | 8 | 2.0 | 0.8 | 5 | 16.5 | 60 | 400 |
| High Hardness | 100 | 0 | 0 | 70 | 3 | 3.5 | 0.5 | 5 | 21.0 | 75 | 380 |
| Soft NR | 100 | 0 | 0 | 20 | 10 | 1.5 | 0.8 | 5 | 14.0 | 42 | 600 |

---

## TABLE 6: VALIDATION THRESHOLDS

| Parameter | Min Alert | Max Alert | Hard Min | Hard Max | Unit |
|-----------|-----------|-----------|----------|----------|------|
| Total polymer | 70 | 105 | 50 | 115 | PHR |
| Carbon black (any grade) | — | 80 | 0 | 100 | PHR |
| Total filler | — | 90 | 0 | 120 | PHR |
| Total oil | — | 35 | 0 | 60 | PHR |
| Sulfur | 0.8 | 3.5 | 0.5 | 4.5 | PHR |
| ZnO | 3 | 8 | 2 | 12 | PHR |
| Total accelerator | 0.3 | 3.5 | 0 | 5 | PHR |
| Cure temperature | 145 | 185 | 140 | 200 | °C |
| Cure time | 8 | 45 | 5 | 60 | min |
| Mix temperature | 120 | 175 | 60 | 180 | °C |

---

## TABLE 7: PROPERTY PREDICTION BENCHMARKS
### Reference: ASTM D412, D2240, D2084

| Application | Tensile (MPa) | Hardness (Shore A) | Elong (%) | Key Polymer |
|-------------|-------------|-------------------|-----------|-------------|
| Tire Tread | 18–26 | 60–70 | 400–600 | NR, SBR/BR |
| Tire Sidewall | 14–20 | 55–65 | 450–600 | NR, BR |
| Oil Seal | 12–20 | 65–80 | 300–450 | NBR |
| O-Ring | 10–18 | 60–80 | 200–400 | NBR, EPDM |
| Weatherstrip | 8–14 | 50–65 | 250–400 | EPDM |
| Conveyor Belt | 15–22 | 55–70 | 400–500 | NR, SBR |
| Vibration Mount | 10–18 | 40–60 | 400–600 | NR, NR/BR |
| Hose | 10–16 | 55–70 | 250–400 | EPDM, NBR |
| Footwear Sole | 8–14 | 50–70 | 300–500 | SBR, BR |
| Reclaim Sheet | 6–14 | 50–65 | 250–450 | Reclaimed NR |

---

*Table References: ASTM Standards, ACS Omega Devulcanization Study, ResearchGate 1128-batch ANN paper*
