"""
RUBBER FORMULATION PREDICTOR - FastAPI Backend
===============================================
All endpoints for prediction, suggestions, reverse-prediction, and graph data.
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Dict, List
import numpy as np
import joblib, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

MODEL_DIR = os.path.join(os.path.dirname(__file__), "../models/saved")

INPUT_COLS = ["NR","SBR","BR","EPDM","NBR","Reclaimed","Devulcanized",
    "CB_N330","CB_N550","CB_N660","Silica","Clay_CaCO3",
    "Aromatic_Oil","Paraffinic_Oil","Naphthenic_Oil",
    "Sulfur","CBS","MBTS","TMTD","ZnO","Stearic_Acid",
    "Antioxidant_6PPD","Wax","Resin","Processing_Aid",
    "Mix_Temp","Mix_Time","Cure_Temp","Cure_Time","Pressure"]

TARGET_COLS = ["Tensile_MPa","Elongation_pct","Modulus_100","Modulus_300",
    "Hardness_ShoreA","Density","Abrasion_mm3","Compression_Set",
    "Mooney_Viscosity","Scorch_T5","Cure_T90"]

TARGET_UNITS = {
    "Tensile_MPa":"MPa","Elongation_pct":"%","Modulus_100":"MPa","Modulus_300":"MPa",
    "Hardness_ShoreA":"Shore A","Density":"g/cm³","Abrasion_mm3":"mm³",
    "Compression_Set":"%","Mooney_Viscosity":"MU","Scorch_T5":"min","Cure_T90":"min"
}

VALID_RANGES = {
    "NR":(0,100),"SBR":(0,100),"BR":(0,50),"EPDM":(0,100),"NBR":(0,100),
    "Reclaimed":(0,40),"Devulcanized":(0,30),
    "CB_N330":(0,80),"CB_N550":(0,80),"CB_N660":(0,80),"Silica":(0,80),"Clay_CaCO3":(0,60),
    "Aromatic_Oil":(0,40),"Paraffinic_Oil":(0,40),"Naphthenic_Oil":(0,40),
    "Sulfur":(0.5,4.0),"CBS":(0,3.0),"MBTS":(0,2.0),"TMTD":(0,1.5),
    "ZnO":(2,10),"Stearic_Acid":(1,3),
    "Antioxidant_6PPD":(0,3),"Wax":(0,3),"Resin":(0,10),"Processing_Aid":(0,5),
    "Mix_Temp":(60,180),"Mix_Time":(3,20),"Cure_Temp":(140,200),"Cure_Time":(5,60),"Pressure":(5,20)
}

app = FastAPI(title="Rubber Formulation Predictor API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Load models
pipelines = {}
for model_name in ["random_forest","xgboost"]:
    path = os.path.join(MODEL_DIR, f"{model_name}_pipeline.pkl")
    if os.path.exists(path):
        pipelines[model_name] = joblib.load(path)
        print(f"Loaded: {model_name}")

# ============================================================
# PYDANTIC MODELS
# ============================================================
class FormulationInput(BaseModel):
    # BASE POLYMERS
    NR: float = Field(0, ge=0, le=100, description="Natural Rubber (PHR)")
    SBR: float = Field(0, ge=0, le=100, description="SBR (PHR)")
    BR: float = Field(0, ge=0, le=50, description="BR (PHR)")
    EPDM: float = Field(0, ge=0, le=100, description="EPDM (PHR)")
    NBR: float = Field(0, ge=0, le=100, description="NBR (PHR)")
    Reclaimed: float = Field(0, ge=0, le=40, description="Reclaimed Rubber (PHR)")
    Devulcanized: float = Field(0, ge=0, le=30, description="Devulcanized Rubber (PHR)")
    # FILLERS
    CB_N330: float = Field(0, ge=0, le=80, description="Carbon Black N330 (PHR)")
    CB_N550: float = Field(0, ge=0, le=80, description="Carbon Black N550 (PHR)")
    CB_N660: float = Field(0, ge=0, le=80, description="Carbon Black N660 (PHR)")
    Silica: float = Field(0, ge=0, le=80, description="Silica (PHR)")
    Clay_CaCO3: float = Field(0, ge=0, le=60, description="Clay/CaCO3 (PHR)")
    # OILS
    Aromatic_Oil: float = Field(0, ge=0, le=40, description="Aromatic Oil (PHR)")
    Paraffinic_Oil: float = Field(0, ge=0, le=40, description="Paraffinic Oil (PHR)")
    Naphthenic_Oil: float = Field(0, ge=0, le=40, description="Naphthenic Oil (PHR)")
    # CURE SYSTEM
    Sulfur: float = Field(2.0, ge=0.5, le=4.0, description="Sulfur (PHR)")
    CBS: float = Field(0.8, ge=0, le=3.0, description="CBS Accelerator (PHR)")
    MBTS: float = Field(0, ge=0, le=2.0, description="MBTS Accelerator (PHR)")
    TMTD: float = Field(0, ge=0, le=1.5, description="TMTD Accelerator (PHR)")
    ZnO: float = Field(5.0, ge=2, le=10, description="Zinc Oxide (PHR)")
    Stearic_Acid: float = Field(2.0, ge=1, le=3, description="Stearic Acid (PHR)")
    # ADDITIVES
    Antioxidant_6PPD: float = Field(1.5, ge=0, le=3, description="Antioxidant 6PPD (PHR)")
    Wax: float = Field(1.0, ge=0, le=3, description="Wax (PHR)")
    Resin: float = Field(0, ge=0, le=10, description="Resin (PHR)")
    Processing_Aid: float = Field(0, ge=0, le=5, description="Processing Aid (PHR)")
    # PROCESS PARAMS
    Mix_Temp: float = Field(150, ge=60, le=180, description="Mixing Temperature (°C)")
    Mix_Time: float = Field(8, ge=3, le=20, description="Mixing Time (min)")
    Cure_Temp: float = Field(160, ge=140, le=200, description="Curing Temperature (°C)")
    Cure_Time: float = Field(20, ge=5, le=60, description="Curing Time (min)")
    Pressure: float = Field(14, ge=5, le=20, description="Pressure (MPa)")
    # Model selection
    model: str = Field("xgboost", description="ML model to use: 'random_forest' or 'xgboost'")

class ReverseInput(BaseModel):
    target_tensile: float = Field(None, description="Desired Tensile Strength (MPa)")
    target_hardness: float = Field(None, description="Desired Hardness (Shore A)")
    target_elongation: float = Field(None, description="Desired Elongation at Break (%)")
    base_polymer: str = Field("NR", description="Preferred base polymer: NR/SBR/NBR/EPDM")
    model: str = Field("xgboost")

# ============================================================
# VALIDATION ENGINE
# ============================================================
def validate_formulation(data: dict) -> List[dict]:
    warnings = []
    total_polymer = sum(data.get(k, 0) for k in ["NR","SBR","BR","EPDM","NBR","Reclaimed","Devulcanized"])
    total_filler  = sum(data.get(k, 0) for k in ["CB_N330","CB_N550","CB_N660","Silica","Clay_CaCO3"])
    total_oil     = sum(data.get(k, 0) for k in ["Aromatic_Oil","Paraffinic_Oil","Naphthenic_Oil"])
    total_acc     = sum(data.get(k, 0) for k in ["CBS","MBTS","TMTD"])
    
    if total_polymer < 50:
        warnings.append({"severity":"error","field":"polymers","message":
            f"Total polymer content is {total_polymer:.1f} PHR. Minimum 50 PHR recommended."})
    if total_polymer > 115:
        warnings.append({"severity":"warning","field":"polymers","message":
            f"Total polymer content is {total_polymer:.1f} PHR. Typically 100 PHR total."})
    if total_filler > 100:
        warnings.append({"severity":"warning","field":"fillers","message":
            f"Total filler {total_filler:.1f} PHR is very high. Risk of poor dispersion."})
    if total_oil > total_filler * 0.6 and total_filler > 0:
        warnings.append({"severity":"warning","field":"oil","message":
            f"Oil/Filler ratio is high ({total_oil:.1f}/{total_filler:.1f}). May bleed or low tensile."})
    if data.get("Sulfur", 0) < 0.5:
        warnings.append({"severity":"error","field":"Sulfur","message":"Sulfur too low for adequate vulcanization."})
    if total_acc < 0.2:
        warnings.append({"severity":"warning","field":"accelerator","message":"No accelerator! Cure will be very slow."})
    if data.get("ZnO", 0) < 2:
        warnings.append({"severity":"warning","field":"ZnO","message":"ZnO too low. 3-5 PHR recommended for activation."})
    if data.get("Reclaimed",0) + data.get("Devulcanized",0) > 50:
        warnings.append({"severity":"warning","field":"reclaimed","message":
            "High reclaimed/devulcanized content (>50 PHR) may significantly reduce tensile strength."})
    if data.get("EPDM",0) > 0 and (data.get("NR",0) + data.get("SBR",0) + data.get("BR",0) + data.get("NBR",0)) > 0:
        warnings.append({"severity":"info","field":"EPDM","message":
            "EPDM co-cures poorly with NR/SBR/NBR. Consider separate phase or compatibilizer."})
    if data.get("Cure_Temp",160) > 185:
        warnings.append({"severity":"warning","field":"Cure_Temp","message":
            "Cure temperature >185°C risks reversion in NR compounds."})
    return warnings

# ============================================================
# SUGGESTION ENGINE
# ============================================================
def generate_suggestions(inputs: dict, outputs: dict) -> List[dict]:
    suggestions = []
    total_filler = sum(inputs.get(k,0) for k in ["CB_N330","CB_N550","CB_N660","Silica","Clay_CaCO3"])
    total_oil    = sum(inputs.get(k,0) for k in ["Aromatic_Oil","Paraffinic_Oil","Naphthenic_Oil"])
    
    tensile  = outputs.get("Tensile_MPa", 0)
    hardness = outputs.get("Hardness_ShoreA", 0)
    mooney   = outputs.get("Mooney_Viscosity", 0)
    t90      = outputs.get("Cure_T90", 0)
    
    if tensile < 15 and total_filler < 55:
        delta = min(10, 80 - inputs.get("CB_N330",0))
        suggestions.append({"type":"improve","icon":"⬆","property":"Tensile Strength",
            "action":f"Increase Carbon Black N330 by {delta:.0f} PHR",
            "effect":f"Tensile Strength +{delta*0.25:.1f}–{delta*0.40:.1f} MPa"})
    if tensile < 15 and inputs.get("NR",0) < 60:
        suggestions.append({"type":"improve","icon":"⬆","property":"Tensile Strength",
            "action":"Increase NR content (strain crystallization effect)",
            "effect":"Tensile Strength +3–6 MPa if NR → 70+ PHR"})
    if tensile < 12 and inputs.get("Reclaimed",0) > 20:
        suggestions.append({"type":"caution","icon":"⚠","property":"Tensile Strength",
            "action":"Reduce Reclaimed rubber content below 20 PHR",
            "effect":"Tensile Strength +2–4 MPa"})
    if hardness < 50 and total_filler < 40:
        suggestions.append({"type":"improve","icon":"⬆","property":"Hardness",
            "action":"Increase Carbon Black loading by 10–15 PHR",
            "effect":f"Hardness +4–6 Shore A"})
    if hardness > 75 and total_oil < 10:
        suggestions.append({"type":"info","icon":"ℹ","property":"Hardness",
            "action":"Add 5–10 PHR process oil to soften compound",
            "effect":"Hardness –3–5 Shore A, improved processability"})
    if hardness < 50:
        suggestions.append({"type":"improve","icon":"⬆","property":"Hardness",
            "action":"Increase Sulfur by 0.5 PHR and add 2 PHR Resin",
            "effect":"Hardness +3–4 Shore A"})
    if mooney > 90:
        suggestions.append({"type":"improve","icon":"⬇","property":"Processability",
            "action":"Add 2–3 PHR Processing Aid or increase oil by 5 PHR",
            "effect":f"Mooney Viscosity –10–15 MU"})
    if total_oil > 20:
        suggestions.append({"type":"caution","icon":"⚠","property":"Oil Content",
            "action":"Reduce total oil below 15 PHR",
            "effect":"Tensile +1–2 MPa, Hardness +2–4 Shore A"})
    if t90 > 30:
        suggestions.append({"type":"improve","icon":"⚡","property":"Cure Time",
            "action":"Add 0.2–0.5 PHR TMTD as secondary accelerator",
            "effect":f"T90 cure time –20–40%"})
    if inputs.get("Silica",0) > 30 and inputs.get("CBS",0) < 1.0:
        suggestions.append({"type":"caution","icon":"⚠","property":"Silica Cure",
            "action":"Increase CBS to 1.5 PHR for silica compounds (silica adsorbs accelerators)",
            "effect":"Better cure efficiency, improved tensile"})
    return suggestions

# ============================================================
# GRAPH DATA GENERATORS
# ============================================================
def generate_stress_strain(inputs: dict, outputs: dict) -> dict:
    """Generates stress-strain curve data points (Mooney-Rivlin model)."""
    tensile = outputs["Tensile_MPa"]
    elongation = outputs["Elongation_pct"] / 100  # convert to fraction
    m100 = outputs["Modulus_100"]
    m300 = outputs["Modulus_300"]
    
    strains = np.linspace(0, elongation, 60)
    stresses = []
    
    for e in strains:
        if e == 0:
            stresses.append(0)
            continue
        lambda_ = 1 + e
        # Modified Mooney-Rivlin: sigma = (2C1 + 2C2/lambda)(lambda - 1/lambda^2)
        C1 = m100 * 0.4
        C2 = m100 * 0.1
        sigma = (2*C1 + 2*C2/lambda_) * (lambda_ - 1/lambda_**2)
        
        # Strain crystallization boost for NR (sharp upturn near break)
        nr_fraction = inputs.get("NR",0) / max(
            inputs.get("NR",0)+inputs.get("SBR",0)+inputs.get("BR",0)+
            inputs.get("EPDM",0)+inputs.get("NBR",0), 1)
        upturn = 1 + 3 * nr_fraction * max(0, (e/elongation - 0.7))**2 * 5
        sigma *= upturn
        sigma = min(sigma, tensile)
        stresses.append(round(float(sigma), 3))
    
    return {
        "x": [round(e*100,1) for e in strains.tolist()],
        "y": stresses,
        "x_label": "Strain (%)",
        "y_label": "Stress (MPa)",
        "title": "Stress vs Strain Curve"
    }

def generate_cb_hardness_curve(base_inputs: dict, pipeline) -> dict:
    """Hardness vs Carbon Black loading curve."""
    cb_values = list(range(0, 81, 5))
    hardness_values = []
    for cb in cb_values:
        row = {k: base_inputs.get(k, 0) for k in INPUT_COLS}
        row["CB_N330"] = cb
        row["CB_N550"] = 0; row["CB_N660"] = 0
        X = np.array([[row[k] for k in INPUT_COLS]])
        pred = pipeline.predict(X)[0]
        idx = ["Tensile_MPa","Elongation_pct","Modulus_100","Modulus_300",
               "Hardness_ShoreA","Density","Abrasion_mm3","Compression_Set",
               "Mooney_Viscosity","Scorch_T5","Cure_T90"].index("Hardness_ShoreA")
        hardness_values.append(round(float(pred[idx]), 1))
    return {
        "x": cb_values, "y": hardness_values,
        "x_label": "Carbon Black N330 (PHR)",
        "y_label": "Hardness (Shore A)",
        "title": "Hardness vs Carbon Black Loading"
    }

def generate_filler_tensile_curve(base_inputs: dict, pipeline) -> dict:
    """Tensile Strength vs Total Filler content curve."""
    filler_values = list(range(0, 81, 5))
    tensile_n330 = []; tensile_silica = []; tensile_n660 = []
    target_idx = TARGET_COLS.index("Tensile_MPa")
    
    for f in filler_values:
        for ftype, target_list in [("CB_N330", tensile_n330),
                                    ("Silica",  tensile_silica),
                                    ("CB_N660", tensile_n660)]:
            row = {k: base_inputs.get(k, 0) for k in INPUT_COLS}
            for fc in ["CB_N330","CB_N550","CB_N660","Silica","Clay_CaCO3"]:
                row[fc] = 0
            row[ftype] = f
            X = np.array([[row[k] for k in INPUT_COLS]])
            pred = pipeline.predict(X)[0]
            target_list.append(round(float(pred[target_idx]), 2))
    return {
        "x": filler_values,
        "series": [
            {"name": "N330 Carbon Black", "data": tensile_n330},
            {"name": "Silica",            "data": tensile_silica},
            {"name": "N660 Carbon Black", "data": tensile_n660},
        ],
        "x_label": "Filler Content (PHR)",
        "y_label": "Tensile Strength (MPa)",
        "title": "Tensile Strength vs Filler Content"
    }

def generate_cure_curve(outputs: dict) -> dict:
    """Simulated rheometer cure curve (Torque vs Time)."""
    t90 = outputs["Cure_T90"]
    t5  = outputs["Scorch_T5"]
    m_min = 2.0 + outputs["Mooney_Viscosity"] * 0.03
    m_max = m_min + outputs["Tensile_MPa"] * 0.25 + outputs["Hardness_ShoreA"] * 0.05
    
    times = np.linspace(0, t90 * 1.5, 80)
    torques = []
    for t in times:
        if t < t5:
            torque = m_min + (t/t5) * 0.1  # flat scorch plateau
        elif t < t90:
            progress = (t - t5) / (t90 - t5)
            torque = m_min + (m_max - m_min) * (1 - np.exp(-3 * progress))
        else:
            # Slight reversion for NR (post-cure)
            reversion = 0.97 + 0.03 * np.exp(-(t - t90)/5)
            torque = (m_min + (m_max - m_min) * 0.98) * reversion
        torques.append(round(float(torque), 3))
    
    return {
        "x": [round(float(t), 2) for t in times],
        "y": torques,
        "markers": {"T5": t5, "T90": t90},
        "x_label": "Time (min)",
        "y_label": "Torque (dNm)",
        "title": "Cure Curve (Torque vs Time)"
    }

# ============================================================
# API ENDPOINTS
# ============================================================

@app.get("/")
def root():
    return {"message": "Rubber Formulation Predictor API", "version": "1.0.0",
            "endpoints": ["/predict","/reverse","/graphs","/validate","/health"]}

@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": list(pipelines.keys())}

@app.post("/predict")
def predict(data: FormulationInput):
    model_name = data.model if data.model in pipelines else "xgboost"
    if model_name not in pipelines:
        model_name = list(pipelines.keys())[0]
    
    pipeline = pipelines[model_name]
    inputs = data.dict()
    inputs.pop("model")
    
    # Validate
    warnings = validate_formulation(inputs)
    
    # Predict
    X = np.array([[inputs[k] for k in INPUT_COLS]])
    pred = pipeline.predict(X)[0]
    
    outputs = {TARGET_COLS[i]: round(float(pred[i]), 3) for i in range(len(TARGET_COLS))}
    
    # Suggestions
    suggestions = generate_suggestions(inputs, outputs)
    
    # Build response with units and categories
    mechanical = {
        "Tensile_MPa":     {"value": outputs["Tensile_MPa"],     "unit": "MPa",    "label": "Tensile Strength"},
        "Elongation_pct":  {"value": outputs["Elongation_pct"],  "unit": "%",      "label": "Elongation at Break"},
        "Modulus_100":     {"value": outputs["Modulus_100"],      "unit": "MPa",    "label": "100% Modulus"},
        "Modulus_300":     {"value": outputs["Modulus_300"],      "unit": "MPa",    "label": "300% Modulus"},
        "Hardness_ShoreA": {"value": outputs["Hardness_ShoreA"],  "unit": "Shore A","label": "Hardness"},
    }
    physical = {
        "Density":          {"value": outputs["Density"],          "unit": "g/cm³",  "label": "Density"},
        "Abrasion_mm3":     {"value": outputs["Abrasion_mm3"],     "unit": "mm³",    "label": "Abrasion Loss (DIN)"},
        "Compression_Set":  {"value": outputs["Compression_Set"],  "unit": "%",      "label": "Compression Set"},
    }
    processing = {
        "Mooney_Viscosity": {"value": outputs["Mooney_Viscosity"], "unit": "MU",     "label": "Mooney Viscosity"},
        "Scorch_T5":        {"value": outputs["Scorch_T5"],        "unit": "min",    "label": "Scorch Time (T5)"},
        "Cure_T90":         {"value": outputs["Cure_T90"],         "unit": "min",    "label": "Cure Time (T90)"},
    }
    
    return {
        "model_used": model_name,
        "mechanical_properties": mechanical,
        "physical_properties":   physical,
        "processing_properties": processing,
        "all_outputs_raw": outputs,
        "warnings": warnings,
        "suggestions": suggestions,
        "graph_data": {
            "stress_strain": generate_stress_strain(inputs, outputs),
            "cure_curve":    generate_cure_curve(outputs),
        }
    }

@app.post("/graphs/filler-curves")
def filler_curves(data: FormulationInput):
    model_name = data.model if data.model in pipelines else "xgboost"
    pipeline = pipelines.get(model_name) or list(pipelines.values())[0]
    inputs = data.dict(); inputs.pop("model")
    return generate_filler_tensile_curve(inputs, pipeline)

@app.post("/graphs/cb-hardness")
def cb_hardness(data: FormulationInput):
    model_name = data.model if data.model in pipelines else "xgboost"
    pipeline = pipelines.get(model_name) or list(pipelines.values())[0]
    inputs = data.dict(); inputs.pop("model")
    return generate_cb_hardness_curve(inputs, pipeline)

@app.post("/validate")
def validate(data: FormulationInput):
    inputs = data.dict(); inputs.pop("model")
    warnings = validate_formulation(inputs)
    total_polymer = sum(inputs.get(k,0) for k in ["NR","SBR","BR","EPDM","NBR","Reclaimed","Devulcanized"])
    total_filler  = sum(inputs.get(k,0) for k in ["CB_N330","CB_N550","CB_N660","Silica","Clay_CaCO3"])
    total_oil     = sum(inputs.get(k,0) for k in ["Aromatic_Oil","Paraffinic_Oil","Naphthenic_Oil"])
    return {
        "is_valid": not any(w["severity"] == "error" for w in warnings),
        "warnings": warnings,
        "summary": {"total_polymer_PHR": round(total_polymer,1),
                    "total_filler_PHR": round(total_filler,1),
                    "total_oil_PHR": round(total_oil,1),
                    "filler_polymer_ratio": round(total_filler/max(total_polymer,1),2)}
    }

@app.post("/reverse")
def reverse_predict(req: ReverseInput):
    """
    Reverse prediction: given desired properties, suggest a formulation.
    Uses optimization by iterating grid of filler/polymer values.
    """
    model_name = req.model if req.model in pipelines else "xgboost"
    pipeline = pipelines.get(model_name) or list(pipelines.values())[0]
    
    # Base formulation scaffold
    base = {k: 0.0 for k in INPUT_COLS}
    if req.base_polymer == "NR":    base["NR"] = 100
    elif req.base_polymer == "SBR": base["SBR"] = 75; base["BR"] = 25
    elif req.base_polymer == "NBR": base["NBR"] = 100
    elif req.base_polymer == "EPDM": base["EPDM"] = 100
    else:                            base["NR"] = 100
    
    base.update({"Sulfur":2.0,"CBS":0.8,"ZnO":5,"Stearic_Acid":2,
                 "Antioxidant_6PPD":1.5,"Wax":1,"Mix_Temp":150,
                 "Mix_Time":8,"Cure_Temp":160,"Cure_Time":20,"Pressure":14})
    
    best = None; best_score = float("inf")
    
    for cb in range(10, 75, 5):
        for oil in [0, 5, 10, 15, 20]:
            for sulfur in [1.5, 2.0, 2.5, 3.0]:
                row = {**base, "CB_N330": cb, "Aromatic_Oil": oil, "Sulfur": sulfur}
                X = np.array([[row[k] for k in INPUT_COLS]])
                pred = pipeline.predict(X)[0]
                result = {TARGET_COLS[i]: pred[i] for i in range(len(TARGET_COLS))}
                
                score = 0
                if req.target_tensile:
                    score += abs(result["Tensile_MPa"] - req.target_tensile)
                if req.target_hardness:
                    score += abs(result["Hardness_ShoreA"] - req.target_hardness) * 0.3
                if req.target_elongation:
                    score += abs(result["Elongation_pct"] - req.target_elongation) * 0.02
                
                if score < best_score:
                    best_score = score
                    best = (row, result)
    
    if not best:
        raise HTTPException(500, "Reverse prediction failed")
    
    best_row, best_result = best
    return {
        "suggested_formulation": {k: round(v,2) for k,v in best_row.items() if k in INPUT_COLS},
        "predicted_properties": {k: round(float(v),3) for k,v in best_result.items()},
        "match_score": round(best_score, 2),
        "note": "Approximate suggestion. Fine-tune manually for exact targets."
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
