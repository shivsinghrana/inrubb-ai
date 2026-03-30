"""
============================================================
RUBBER FORMULATION PREDICTOR — FastAPI BACKEND
Inrubb Engineered Polymers
============================================================
Full REST API serving:
  POST /predict          → Full property prediction
  POST /predict-ml       → ML model prediction
  POST /reverse          → Reverse formulation prediction
  GET  /graph/stress-strain → Stress-strain curve data
  GET  /graph/cure-curve → Cure curve data
  GET  /graph/hardness-vs-cb → Hardness vs CB loading
  GET  /graph/tensile-vs-filler → Tensile vs filler content
  POST /validate         → Formulation validation only
  GET  /suggestions/{property} → Optimization tips
  GET  /tooltips         → Chemical descriptions
  GET  /health           → API health check
============================================================
"""

import os
import sys
import json
import math
import traceback
from typing import Optional, List, Dict, Any
from datetime import datetime

# FastAPI imports
try:
    from fastapi import FastAPI, HTTPException, BackgroundTasks
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field, validator
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.prediction_engine import (
    FormulationInput, PredictedProperties,
    predict_properties, validate_formulation,
    reverse_predict, calculate_rheometer_params,
    hardness_vs_cb_curve, tensile_vs_filler_curve,
    generate_stress_strain_curve, generate_cure_curve
)


# ─────────────────────────────────────────────────────────
# PYDANTIC REQUEST / RESPONSE MODELS
# ─────────────────────────────────────────────────────────

class FormulationRequest(BaseModel):
    """Complete formulation input model with validation."""

    # Base Polymers (PHR)
    NR: float = Field(0.0, ge=0, le=200, description="Natural Rubber (PHR)")
    SBR: float = Field(0.0, ge=0, le=200, description="SBR (PHR)")
    BR: float = Field(0.0, ge=0, le=200, description="Polybutadiene Rubber (PHR)")
    EPDM: float = Field(0.0, ge=0, le=200, description="EPDM (PHR)")
    NBR: float = Field(0.0, ge=0, le=200, description="NBR (PHR)")
    Reclaimed: float = Field(0.0, ge=0, le=100, description="Reclaimed Rubber (PHR)")
    Devulcanized: float = Field(0.0, ge=0, le=100, description="Devulcanized Rubber (PHR)")

    # Fillers (PHR)
    CB_N330: float = Field(0.0, ge=0, le=150, description="Carbon Black N330 (PHR)")
    CB_N550: float = Field(0.0, ge=0, le=150, description="Carbon Black N550 (PHR)")
    CB_N660: float = Field(0.0, ge=0, le=150, description="Carbon Black N660 (PHR)")
    Silica: float = Field(0.0, ge=0, le=100, description="Precipitated Silica (PHR)")
    Clay_CaCO3: float = Field(0.0, ge=0, le=100, description="Clay/Calcium Carbonate (PHR)")

    # Process Oils (PHR)
    Aromatic_Oil: float = Field(0.0, ge=0, le=50, description="Aromatic Process Oil (PHR)")
    Paraffinic_Oil: float = Field(0.0, ge=0, le=50, description="Paraffinic Process Oil (PHR)")
    Naphthenic_Oil: float = Field(0.0, ge=0, le=50, description="Naphthenic Process Oil (PHR)")

    # Curing System (PHR)
    Sulfur: float = Field(0.0, ge=0, le=10, description="Sulfur (PHR)")
    CBS: float = Field(0.0, ge=0, le=5, description="Accelerator CBS (PHR)")
    MBTS: float = Field(0.0, ge=0, le=5, description="Accelerator MBTS (PHR)")
    TMTD: float = Field(0.0, ge=0, le=2, description="Accelerator TMTD (PHR)")
    ZnO: float = Field(0.0, ge=0, le=20, description="Zinc Oxide (PHR)")
    Stearic_Acid: float = Field(0.0, ge=0, le=10, description="Stearic Acid (PHR)")

    # Additives (PHR)
    Antioxidant_6PPD: float = Field(0.0, ge=0, le=5, description="Antioxidant 6PPD (PHR)")
    Wax: float = Field(0.0, ge=0, le=5, description="Protective Wax (PHR)")
    Resin: float = Field(0.0, ge=0, le=20, description="Resin (PHR)")
    Processing_Aid: float = Field(0.0, ge=0, le=10, description="Processing Aid (PHR)")

    # Process Parameters
    Mix_Temp_C: float = Field(60.0, ge=40, le=100, description="Mixing Temperature (°C)")
    Mix_Time_min: float = Field(8.0, ge=2, le=30, description="Mixing Time (min)")
    Cure_Temp_C: float = Field(150.0, ge=120, le=200, description="Curing Temperature (°C)")
    Cure_Time_min: float = Field(20.0, ge=5, le=120, description="Curing Time (min)")
    Pressure_MPa: float = Field(15.0, ge=1, le=50, description="Pressure (MPa)")

    class Config:
        schema_extra = {
            "example": {
                "NR": 100, "SBR": 0, "BR": 0, "EPDM": 0, "NBR": 0,
                "Reclaimed": 0, "Devulcanized": 0,
                "CB_N330": 45, "CB_N550": 0, "CB_N660": 0, "Silica": 0, "Clay_CaCO3": 0,
                "Aromatic_Oil": 5, "Paraffinic_Oil": 0, "Naphthenic_Oil": 0,
                "Sulfur": 2.5, "CBS": 0.7, "MBTS": 0, "TMTD": 0,
                "ZnO": 5, "Stearic_Acid": 2,
                "Antioxidant_6PPD": 1.5, "Wax": 1, "Resin": 0, "Processing_Aid": 1,
                "Mix_Temp_C": 60, "Mix_Time_min": 8,
                "Cure_Temp_C": 150, "Cure_Time_min": 20, "Pressure_MPa": 15
            }
        }


class ReverseRequest(BaseModel):
    target_tensile_MPa: float = Field(..., ge=5, le=35, description="Desired Tensile Strength (MPa)")
    target_hardness_ShoreA: float = Field(..., ge=30, le=90, description="Desired Hardness (Shore A)")
    base_polymer: str = Field("NR", description="Preferred base polymer")
    allow_reclaim: bool = Field(False, description="Allow reclaimed rubber")

    @validator("base_polymer")
    def validate_polymer(cls, v):
        allowed = ["NR", "SBR", "BR", "EPDM", "NBR"]
        if v not in allowed:
            raise ValueError(f"base_polymer must be one of {allowed}")
        return v


class GraphRequest(BaseModel):
    polymer: str = Field("NR", description="Base polymer for curve")
    filler: str = Field("CB_N330", description="Filler type for tensile curve")


class PredictionResponse(BaseModel):
    # Mechanical
    tensile_MPa: float
    elongation_pct: float
    modulus_100_MPa: float
    modulus_300_MPa: float
    hardness_ShoreA: float

    # Physical
    density_gcm3: float
    abrasion_mm3: float
    compression_set_pct: float

    # Processing
    mooney_viscosity_MU: float
    scorch_time_min: float
    cure_T90_min: float

    # Rheometer parameters
    rheometer: dict

    # Graph data
    stress_strain_curve: list
    cure_curve: list

    # Intelligence
    suggestions: List[str]
    warnings: List[str]
    validation_passed: bool
    confidence_level: str

    # Metadata
    prediction_timestamp: str
    model_version: str


# ─────────────────────────────────────────────────────────
# CHEMICAL TOOLTIPS DATABASE
# ─────────────────────────────────────────────────────────

CHEMICAL_TOOLTIPS = {
    # Base Polymers
    "NR": {
        "name": "Natural Rubber (cis-1,4-polyisoprene)",
        "description": "Highest tensile strength of all rubbers due to strain-induced crystallization. Excellent resilience and tear resistance. Primary use: tire sidewalls, inner liners, engineering mounts.",
        "typical_range_phr": "60–100",
        "key_property_impact": "Tensile: ↑↑↑, Elongation: ↑↑, Processing: ↑↑"
    },
    "SBR": {
        "name": "Styrene-Butadiene Rubber",
        "description": "Most widely used synthetic rubber. Better abrasion resistance and aging than NR. Lower tensile than NR (no strain crystallization). Used in tires, conveyor belts, footwear.",
        "typical_range_phr": "50–100",
        "key_property_impact": "Abrasion: ↑↑, Aging: ↑↑, Tensile: moderate"
    },
    "BR": {
        "name": "Polybutadiene Rubber",
        "description": "Excellent resilience and low-temperature flexibility. Very high abrasion resistance. Poor gum tensile — must be used in blends. Used in tires (tread) and golf balls.",
        "typical_range_phr": "20–50 (in blends)",
        "key_property_impact": "Abrasion: ↑↑↑, Resilience: ↑↑↑, Tensile (gum): ↓"
    },
    "EPDM": {
        "name": "Ethylene-Propylene-Diene Monomer",
        "description": "Outstanding ozone, weathering, and heat resistance. Saturated backbone = poor compatibility with sulfur-cured dienes. Not oil resistant. Used in automotive seals, roofing, cable insulation.",
        "typical_range_phr": "100 (rarely blended with NR/SBR)",
        "key_property_impact": "Ozone resistance: ↑↑↑, Heat aging: ↑↑, Oil resistance: ↓"
    },
    "NBR": {
        "name": "Nitrile Butadiene Rubber",
        "description": "Excellent oil and fuel resistance due to polar nitrile groups. ACN content (18–51%) determines oil vs. cold resistance balance. Used in fuel hoses, oil seals, gloves.",
        "typical_range_phr": "100",
        "key_property_impact": "Oil resistance: ↑↑↑, Hardness: ↑, Low-temp flex: ↓"
    },
    "Reclaimed": {
        "name": "Reclaimed Rubber",
        "description": "Devulcanized scrap rubber processed by pan, heater, or reclaimator process. Lower quality than virgin — used to reduce cost. Max 30 PHR for technical applications. Source: Patent US4104205A.",
        "typical_range_phr": "10–40",
        "key_property_impact": "Tensile: ↓ per part, Cost: ↓↓, Processability: ↑"
    },
    "Devulcanized": {
        "name": "Devulcanized Rubber",
        "description": "Higher quality reclaim where C-S and S-S bonds are selectively broken (preserving C-C backbone). Patents US6992116B2, US6548560B1. Can achieve 15-17.7 MPa tensile when optimized.",
        "typical_range_phr": "10–50",
        "key_property_impact": "Tensile: moderate loss, Better than reclaimed"
    },
    # Fillers
    "CB_N330": {
        "name": "Carbon Black N330 (HAF - High Abrasion Furnace)",
        "description": "Most versatile reinforcing carbon black. Particle size: 28nm, Surface area: 80 m²/g. Best balance of reinforcement, processability, and heat build-up. Standard tire tread and technical goods grade.",
        "typical_range_phr": "35–60",
        "key_property_impact": "Tensile: ↑↑↑, Hardness: ↑↑, Abrasion: ↑↑"
    },
    "CB_N550": {
        "name": "Carbon Black N550 (FEF - Fast Extrusion Furnace)",
        "description": "Medium reinforcing. Particle size: 40nm, Surface area: 42 m²/g. Good extrusion rate, smoother extrudates. Used in hoses, belts, footwear where processing ease is important.",
        "typical_range_phr": "40–70",
        "key_property_impact": "Tensile: ↑↑, Processing: ↑↑, Hardness: ↑"
    },
    "CB_N660": {
        "name": "Carbon Black N660 (GPF - General Purpose Furnace)",
        "description": "Low reinforcing. Particle size: 65nm, Surface area: 35 m²/g. Excellent for EPDM compounds. Good electrical properties. Used in EPDM seals, profiles, and wire insulation.",
        "typical_range_phr": "50–80",
        "key_property_impact": "Tensile: ↑, Low heat buildup: ↑↑, EPDM compatibility: ↑↑↑"
    },
    "Silica": {
        "name": "Precipitated Silica (SiO₂)",
        "description": "Surface area 175 m²/g. Requires silane coupling agent (Si69) for full reinforcement. Provides wet grip + low rolling resistance for tires (green tires). Better tensile than CB at equal loading with proper coupling.",
        "typical_range_phr": "15–60",
        "key_property_impact": "Wet grip: ↑↑↑, Rolling resistance: ↓↓, Tensile: ↑↑"
    },
    "Clay_CaCO3": {
        "name": "Clay / Calcium Carbonate",
        "description": "Semi-reinforcing to non-reinforcing filler. Used to reduce cost and control hardness. CaCO3 gives white color. Clay gives electrical resistivity. Very low reinforcement index.",
        "typical_range_phr": "10–50",
        "key_property_impact": "Cost: ↓↓↓, Tensile: slightly ↓, Hardness: ↑ slightly"
    },
    # Oils
    "Aromatic_Oil": {
        "name": "Aromatic Process Oil",
        "description": "High solvating power for NR/SBR. DA content > 15% (DMSO extract). May contain polycyclic aromatics (EU restricted for tires). Improves filler dispersion. Being replaced by TDAE/MES oils.",
        "typical_range_phr": "3–15",
        "key_property_impact": "Processability: ↑↑↑, Tensile: ↓, Hardness: ↓"
    },
    "Paraffinic_Oil": {
        "name": "Paraffinic Process Oil",
        "description": "Lowest solvating power but best compatibility with EPDM/EPR. Poor compatibility with NR/SBR (may bleed). Good low-temperature properties. Used in EPDM compounds.",
        "typical_range_phr": "5–20",
        "key_property_impact": "Low temp flex: ↑↑, EPDM process: ↑↑, NR process: ↓"
    },
    "Naphthenic_Oil": {
        "name": "Naphthenic Process Oil",
        "description": "Intermediate solvating power. Compatible with most rubbers. Good low temperature performance. Used in SBR, NBR, and NR blends. Better aging resistance than aromatic oils.",
        "typical_range_phr": "3–15",
        "key_property_impact": "Universal compatibility: ↑↑, Low temp: ↑, Aging: moderate"
    },
    # Curing System
    "Sulfur": {
        "name": "Elemental Sulfur (S₈)",
        "description": "Primary crosslinking agent. Forms polysulfide (-Sx-) bridges between polymer chains. Conventional: 2-3 PHR, Semi-EV: 1-1.5 PHR, EV: 0.3-0.8 PHR. Above 4 PHR → bloom, brittleness.",
        "typical_range_phr": "0.5–3.5",
        "key_property_impact": "Crosslink density: ↑, Compression set (high S): ↑, Heat aging: ↓"
    },
    "CBS": {
        "name": "CBS - N-Cyclohexylbenzothiazyl-2-sulfenamide",
        "description": "Primary accelerator. Safe processing (sulfenamide type). Long scorch, fast cure. Excellent for NR and SBR. Most widely used accelerator. OSHA safe. No nitrosamine concerns at low levels.",
        "typical_range_phr": "0.5–1.5",
        "key_property_impact": "Cure speed: ↑↑, Scorch safety: ↑↑, Universal use"
    },
    "MBTS": {
        "name": "MBTS - Dibenzothiazyl Disulfide",
        "description": "Thiazole accelerator. Slower than CBS. Good for EPDM and NBR. Used as primary or secondary accelerator. Lower scorch delay than sulfenamides. Good storage stability.",
        "typical_range_phr": "0.5–1.5",
        "key_property_impact": "Cure speed: moderate, EPDM/NBR: ↑↑, Scorch: moderate"
    },
    "TMTD": {
        "name": "TMTD - Tetramethylthiuram Disulfide",
        "description": "Ultra-fast secondary accelerator. Used at low levels (0.1-0.3 PHR) with CBS/MBTS. Can act as sulfur donor (EV systems). Risk of bloom and nitrosamine formation at high levels (>0.5 PHR).",
        "typical_range_phr": "0.05–0.3",
        "key_property_impact": "Cure speed: ↑↑↑, Scorch: ↓↓, Overcure risk: ↑"
    },
    "ZnO": {
        "name": "Zinc Oxide",
        "description": "Activator for sulfur vulcanization. Reacts with stearic acid to form zinc stearate (true activator). Standard dose: 5 PHR for conventional systems. Active ZnO (nano) effective at 1-2 PHR.",
        "typical_range_phr": "3–7",
        "key_property_impact": "Cure activation: essential, Hardness: slightly ↑"
    },
    "Stearic_Acid": {
        "name": "Stearic Acid",
        "description": "Co-activator with ZnO. Forms zinc stearate complex that activates accelerators. Also acts as processing aid (lubricant). Essential in all sulfur-cured systems. Typical 1-3 PHR.",
        "typical_range_phr": "1–3",
        "key_property_impact": "Cure activation: essential, Processing: ↑, Mold release: ↑"
    },
    # Additives
    "Antioxidant_6PPD": {
        "name": "6PPD - N-(1,3-Dimethylbutyl)-N'-phenyl-p-phenylenediamine",
        "description": "Most effective antiozonant and antioxidant for tire rubbers. Protects against ozone cracking, flex fatigue, and thermal oxidation. Required for outdoor/dynamic applications. Standard 1-2 PHR.",
        "typical_range_phr": "1–3",
        "key_property_impact": "Ozone resistance: ↑↑↑, Flex aging: ↑↑, Heat aging: ↑↑"
    },
    "Wax": {
        "name": "Protective Wax (Microcrystalline/Paraffin blend)",
        "description": "Blooms to rubber surface creating physical barrier against ozone attack in static conditions. Used with 6PPD for complete protection. Too much wax causes haze on surface.",
        "typical_range_phr": "1–3",
        "key_property_impact": "Static ozone: ↑↑↑, Surface appearance: slight effect"
    },
    "Resin": {
        "name": "Tackifying/Reinforcing Resin",
        "description": "Phenolic resins increase tack (processing adhesion) and can reinforce compounds. Methylene donors (HMT) or acceptors (resorcinol) for brass bonding systems. Also used for hardening compounds.",
        "typical_range_phr": "0–10",
        "key_property_impact": "Tack: ↑↑, Hardness: ↑, Modulus: ↑"
    },
    "Processing_Aid": {
        "name": "Processing Aid (fatty acid esters, synthetic lubricants)",
        "description": "Reduces mixing energy and Mooney viscosity. Improves extrusion/calendering. Types: fatty acid esters, peptizers (for NR), dispersing agents. Does not significantly affect vulcanizate properties.",
        "typical_range_phr": "0.5–3",
        "key_property_impact": "Mooney viscosity: ↓, Mixing energy: ↓, Process speed: ↑"
    },
}

# ─────────────────────────────────────────────────────────
# FASTAPI APP INITIALIZATION
# ─────────────────────────────────────────────────────────

if FASTAPI_AVAILABLE:
    app = FastAPI(
        title="Rubber Formulation Predictor API",
        description="AI-powered rubber compound property prediction for Inrubb Engineered Polymers",
        version="2.0.0",
        docs_url="/docs",
        redoc_url="/redoc"
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ──────────────────────────────────────────────────────
    # HEALTH CHECK
    # ──────────────────────────────────────────────────────

    @app.get("/health")
    async def health_check():
        return {
            "status": "healthy",
            "service": "Rubber Formulation Predictor",
            "version": "2.0.0",
            "timestamp": datetime.utcnow().isoformat(),
            "engine": "physics_empirical + random_forest",
        }

    # ──────────────────────────────────────────────────────
    # MAIN PREDICTION ENDPOINT
    # ──────────────────────────────────────────────────────

    @app.post("/predict", response_model=None)
    async def predict_endpoint(request: FormulationRequest):
        """
        Full rubber formulation prediction using physics-empirical engine.
        Returns all mechanical, physical, and processing properties.
        """
        try:
            # Convert Pydantic model to FormulationInput
            f = FormulationInput(**request.dict())

            # Run prediction
            results = predict_properties(f)
            rheometer = calculate_rheometer_params(results)

            # Determine confidence level
            total_rubber = (f.NR + f.SBR + f.BR + f.EPDM + f.NBR +
                            f.Reclaimed + f.Devulcanized)
            if not results.validation_passed:
                confidence = "LOW"
            elif total_rubber < 50 or total_rubber > 120:
                confidence = "MEDIUM"
            else:
                confidence = "HIGH"

            response = {
                "tensile_MPa": results.Tensile_Strength_MPa,
                "elongation_pct": results.Elongation_at_Break_pct,
                "modulus_100_MPa": results.Modulus_100_MPa,
                "modulus_300_MPa": results.Modulus_300_MPa,
                "hardness_ShoreA": results.Hardness_ShoreA,
                "density_gcm3": results.Density_gcm3,
                "abrasion_mm3": results.Abrasion_Resistance_mm3,
                "compression_set_pct": results.Compression_Set_pct,
                "mooney_viscosity_MU": results.Mooney_Viscosity_MU,
                "scorch_time_min": results.Scorch_Time_min,
                "cure_T90_min": results.Cure_T90_min,
                "rheometer": rheometer,
                "stress_strain_curve": [{"strain": p[0], "stress": p[1]}
                                         for p in results.stress_strain_curve],
                "cure_curve": [{"time": p[0], "torque": p[1]}
                                for p in results.cure_curve],
                "suggestions": results.suggestions,
                "warnings": results.warnings,
                "validation_passed": results.validation_passed,
                "confidence_level": confidence,
                "prediction_timestamp": datetime.utcnow().isoformat(),
                "model_version": "v2.0-physics-empirical",
            }
            return JSONResponse(content=response)

        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    # ──────────────────────────────────────────────────────
    # VALIDATION ENDPOINT
    # ──────────────────────────────────────────────────────

    @app.post("/validate")
    async def validate_endpoint(request: FormulationRequest):
        """Validate formulation without running full prediction."""
        f = FormulationInput(**request.dict())
        warnings, valid = validate_formulation(f)
        return {
            "validation_passed": valid,
            "warnings": warnings,
            "warning_count": len(warnings),
            "total_rubber_phr": (f.NR + f.SBR + f.BR + f.EPDM + f.NBR +
                                  f.Reclaimed + f.Devulcanized),
            "total_filler_phr": (f.CB_N330 + f.CB_N550 + f.CB_N660 +
                                  f.Silica + f.Clay_CaCO3),
            "total_oil_phr": f.Aromatic_Oil + f.Paraffinic_Oil + f.Naphthenic_Oil,
            "crosslink_type": _get_crosslink_type(f),
        }

    def _get_crosslink_type(f: FormulationInput) -> str:
        from models.prediction_engine import get_crosslink_type
        acc = f.CBS + f.MBTS + f.TMTD
        return get_crosslink_type(f.Sulfur, acc)

    # ──────────────────────────────────────────────────────
    # REVERSE PREDICTION ENDPOINT
    # ──────────────────────────────────────────────────────

    @app.post("/reverse")
    async def reverse_endpoint(request: ReverseRequest):
        """
        Reverse prediction: given desired properties, suggest formulation.
        """
        try:
            f = reverse_predict(
                target_tensile=request.target_tensile_MPa,
                target_hardness=request.target_hardness_ShoreA,
                base_polymer=request.base_polymer,
                allow_reclaim=request.allow_reclaim
            )

            # Verify prediction
            results = predict_properties(f)

            return {
                "suggested_formulation": {
                    "NR": f.NR, "SBR": f.SBR, "BR": f.BR,
                    "EPDM": f.EPDM, "NBR": f.NBR,
                    "Reclaimed": f.Reclaimed, "Devulcanized": f.Devulcanized,
                    "CB_N330": f.CB_N330, "CB_N550": f.CB_N550,
                    "CB_N660": f.CB_N660, "Silica": f.Silica,
                    "Clay_CaCO3": f.Clay_CaCO3,
                    "Aromatic_Oil": f.Aromatic_Oil,
                    "Sulfur": f.Sulfur, "CBS": f.CBS, "MBTS": f.MBTS,
                    "TMTD": f.TMTD, "ZnO": f.ZnO, "Stearic_Acid": f.Stearic_Acid,
                    "Antioxidant_6PPD": f.Antioxidant_6PPD, "Wax": f.Wax,
                    "Processing_Aid": f.Processing_Aid,
                    "Mix_Temp_C": f.Mix_Temp_C, "Mix_Time_min": f.Mix_Time_min,
                    "Cure_Temp_C": f.Cure_Temp_C, "Cure_Time_min": f.Cure_Time_min,
                    "Pressure_MPa": f.Pressure_MPa,
                },
                "predicted_properties": {
                    "tensile_MPa": results.Tensile_Strength_MPa,
                    "hardness_ShoreA": results.Hardness_ShoreA,
                    "elongation_pct": results.Elongation_at_Break_pct,
                    "modulus_100_MPa": results.Modulus_100_MPa,
                    "mooney_viscosity_MU": results.Mooney_Viscosity_MU,
                    "cure_T90_min": results.Cure_T90_min,
                },
                "target_vs_predicted": {
                    "target_tensile": request.target_tensile_MPa,
                    "predicted_tensile": results.Tensile_Strength_MPa,
                    "tensile_delta": round(results.Tensile_Strength_MPa - request.target_tensile_MPa, 2),
                    "target_hardness": request.target_hardness_ShoreA,
                    "predicted_hardness": results.Hardness_ShoreA,
                    "hardness_delta": round(results.Hardness_ShoreA - request.target_hardness_ShoreA, 1),
                },
                "suggestions": results.suggestions,
                "warnings": results.warnings,
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    # ──────────────────────────────────────────────────────
    # GRAPH ENDPOINTS
    # ──────────────────────────────────────────────────────

    @app.get("/graph/hardness-vs-cb")
    async def hardness_vs_cb_endpoint(polymer: str = "NR"):
        """Hardness vs Carbon Black N330 loading curve."""
        allowed = ["NR", "SBR", "BR", "EPDM", "NBR"]
        if polymer not in allowed:
            raise HTTPException(status_code=400, detail=f"polymer must be one of {allowed}")
        curve = hardness_vs_cb_curve(polymer)
        return {
            "polymer": polymer,
            "x_label": "Carbon Black N330 (PHR)",
            "y_label": "Hardness (Shore A)",
            "data": [{"cb_phr": p[0], "hardness": p[1]} for p in curve],
        }

    @app.get("/graph/tensile-vs-filler")
    async def tensile_vs_filler_endpoint(polymer: str = "NR", filler: str = "CB_N330"):
        """Tensile Strength vs Filler loading curve."""
        allowed_polymers = ["NR", "SBR", "BR", "EPDM", "NBR"]
        allowed_fillers = ["CB_N330", "CB_N550", "CB_N660", "Silica", "Clay_CaCO3"]
        if polymer not in allowed_polymers:
            raise HTTPException(status_code=400, detail=f"polymer must be one of {allowed_polymers}")
        if filler not in allowed_fillers:
            raise HTTPException(status_code=400, detail=f"filler must be one of {allowed_fillers}")
        curve = tensile_vs_filler_curve(polymer, filler)
        return {
            "polymer": polymer,
            "filler": filler,
            "x_label": f"{filler} Loading (PHR)",
            "y_label": "Tensile Strength (MPa)",
            "data": [{"filler_phr": p[0], "tensile_MPa": p[1]} for p in curve],
        }

    @app.post("/graph/stress-strain")
    async def stress_strain_endpoint(request: FormulationRequest):
        """Generate stress-strain curve for a given formulation."""
        f = FormulationInput(**request.dict())
        results = predict_properties(f)
        return {
            "x_label": "Elongation (%)",
            "y_label": "Stress (MPa)",
            "tensile_MPa": results.Tensile_Strength_MPa,
            "elongation_at_break_pct": results.Elongation_at_Break_pct,
            "data": [{"strain": p[0], "stress": p[1]}
                     for p in results.stress_strain_curve],
        }

    @app.post("/graph/cure-curve")
    async def cure_curve_endpoint(request: FormulationRequest):
        """Generate MDR cure curve for a given formulation."""
        f = FormulationInput(**request.dict())
        results = predict_properties(f)
        rheometer = calculate_rheometer_params(results)
        return {
            "x_label": "Time (min)",
            "y_label": "Torque (dN·m)",
            "rheometer_params": rheometer,
            "scorch_time_min": results.Scorch_Time_min,
            "cure_T90_min": results.Cure_T90_min,
            "data": [{"time": p[0], "torque": p[1]}
                     for p in results.cure_curve],
        }

    # ──────────────────────────────────────────────────────
    # TOOLTIPS ENDPOINT
    # ──────────────────────────────────────────────────────

    @app.get("/tooltips")
    async def get_tooltips():
        """Return all chemical tooltips for frontend display."""
        return CHEMICAL_TOOLTIPS

    @app.get("/tooltips/{chemical}")
    async def get_tooltip(chemical: str):
        """Return tooltip for a specific chemical."""
        if chemical not in CHEMICAL_TOOLTIPS:
            raise HTTPException(status_code=404, detail=f"No tooltip for '{chemical}'")
        return CHEMICAL_TOOLTIPS[chemical]

    # ──────────────────────────────────────────────────────
    # DEFAULT FORMULATIONS LIBRARY
    # ──────────────────────────────────────────────────────

    @app.get("/formulations/library")
    async def formulation_library():
        """Pre-defined standard formulations for common applications."""
        return {
            "NR_tire_tread": {
                "description": "Standard NR tire tread compound",
                "formulation": {
                    "NR": 100, "CB_N330": 45, "Aromatic_Oil": 5,
                    "Sulfur": 2.5, "CBS": 0.7, "ZnO": 5, "Stearic_Acid": 2,
                    "Antioxidant_6PPD": 1.5, "Wax": 1, "Processing_Aid": 1,
                    "Cure_Temp_C": 150, "Cure_Time_min": 20
                }
            },
            "SBR_passenger_tire": {
                "description": "SBR/NR blend for passenger tire tread",
                "formulation": {
                    "NR": 30, "SBR": 70, "CB_N330": 50, "Aromatic_Oil": 8,
                    "Sulfur": 1.8, "CBS": 0.7, "ZnO": 5, "Stearic_Acid": 2,
                    "Antioxidant_6PPD": 2, "Wax": 1.5, "Processing_Aid": 1,
                    "Cure_Temp_C": 150, "Cure_Time_min": 22
                }
            },
            "EPDM_automotive_seal": {
                "description": "EPDM for automotive door seals",
                "formulation": {
                    "EPDM": 100, "CB_N660": 60, "Paraffinic_Oil": 10,
                    "Sulfur": 1.5, "MBTS": 0.8, "TMTD": 0.3,
                    "ZnO": 5, "Stearic_Acid": 1,
                    "Antioxidant_6PPD": 1, "Wax": 1,
                    "Cure_Temp_C": 165, "Cure_Time_min": 20
                }
            },
            "NBR_oil_seal": {
                "description": "NBR compound for oil seals",
                "formulation": {
                    "NBR": 100, "CB_N330": 50, "Aromatic_Oil": 6,
                    "Sulfur": 1.5, "CBS": 1.0, "ZnO": 5, "Stearic_Acid": 1,
                    "Antioxidant_6PPD": 1.5, "Processing_Aid": 1,
                    "Cure_Temp_C": 160, "Cure_Time_min": 18
                }
            },
            "green_tire_silica": {
                "description": "Silica-reinforced NR/SBR green tire tread",
                "formulation": {
                    "NR": 30, "SBR": 70, "Silica": 60, "CB_N330": 10,
                    "Aromatic_Oil": 5, "Sulfur": 2.0, "CBS": 1.0,
                    "ZnO": 5, "Stearic_Acid": 2, "Antioxidant_6PPD": 2,
                    "Wax": 1.5, "Processing_Aid": 1.5,
                    "Cure_Temp_C": 158, "Cure_Time_min": 22
                }
            },
            "reclaimed_economic": {
                "description": "Economic compound with 30% reclaimed rubber",
                "formulation": {
                    "NR": 70, "Reclaimed": 30, "CB_N550": 45, "Aromatic_Oil": 5,
                    "Sulfur": 2.0, "CBS": 0.7, "ZnO": 5, "Stearic_Acid": 2,
                    "Processing_Aid": 2,
                    "Cure_Temp_C": 155, "Cure_Time_min": 22
                }
            }
        }


# ─────────────────────────────────────────────────────────
# FLASK FALLBACK (if FastAPI not available)
# ─────────────────────────────────────────────────────────

else:
    try:
        from flask import Flask, request as flask_request, jsonify
        from flask_cors import CORS
        app = Flask(__name__)
        CORS(app)

        @app.route("/health")
        def health_check():
            return jsonify({"status": "healthy", "engine": "flask-fallback"})

        @app.route("/predict", methods=["POST"])
        def predict_flask():
            data = flask_request.get_json()
            f = FormulationInput(**data)
            results = predict_properties(f)
            return jsonify({
                "tensile_MPa": results.Tensile_Strength_MPa,
                "hardness_ShoreA": results.Hardness_ShoreA,
                "elongation_pct": results.Elongation_at_Break_pct,
                "warnings": results.warnings,
                "suggestions": results.suggestions,
            })

        print("Running with Flask (FastAPI not available)")
    except ImportError:
        print("Neither FastAPI nor Flask available. Install with:")
        print("  pip install fastapi uvicorn  (recommended)")
        print("  OR: pip install flask flask-cors")


# ─────────────────────────────────────────────────────────
# STARTUP
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    if FASTAPI_AVAILABLE:
        import uvicorn
        uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
    else:
        app.run(host="0.0.0.0", port=8000, debug=True)
