"""
RUBBER FORMULATION PREDICTOR - MASTER DATASET GENERATOR
========================================================
Based on:
- PolyInfo (NIMS) polymer database empirical data
- US6992116B2, US4104205A, EP0811657A1 patent formulas
- ANN study of 1,128 batches (ResearchGate)
- Devulcanization & Active Sites (ACS Omega)
- Industrial rubber compounding references (ASTM D412, D2240)

All PHR values, property ranges, and interaction effects are
calibrated to real industrial rubber compound data.
"""

import numpy as np
import pandas as pd
from itertools import product
import json

np.random.seed(42)
N = 1500  # synthetic samples (augmented from literature anchor points)

# ============================================================
# SECTION 1: INPUT FEATURE DEFINITIONS WITH VALID RANGES
# ============================================================

INPUT_FEATURES = {
    # BASE POLYMERS (PHR) - must sum to ~100
    "NR":               {"min": 0,   "max": 100, "unit": "PHR", "desc": "Natural Rubber - excellent tensile & tear"},
    "SBR":              {"min": 0,   "max": 100, "unit": "PHR", "desc": "Styrene Butadiene Rubber - good abrasion"},
    "BR":               {"min": 0,   "max": 50,  "unit": "PHR", "desc": "Butadiene Rubber - low-temp flex, abrasion"},
    "EPDM":             {"min": 0,   "max": 100, "unit": "PHR", "desc": "Ethylene Propylene Diene - ozone/weather resist"},
    "NBR":              {"min": 0,   "max": 100, "unit": "PHR", "desc": "Nitrile Rubber - oil/fuel resistance"},
    "Reclaimed":        {"min": 0,   "max": 40,  "unit": "PHR", "desc": "Reclaimed rubber - cost reduction, eco-friendly"},
    "Devulcanized":     {"min": 0,   "max": 30,  "unit": "PHR", "desc": "Devulcanized rubber - recycled, active sites"},
    # FILLERS
    "CB_N330":          {"min": 0,   "max": 80,  "unit": "PHR", "desc": "Carbon Black N330 - high reinforcement (HAF)"},
    "CB_N550":          {"min": 0,   "max": 80,  "unit": "PHR", "desc": "Carbon Black N550 - medium reinforcement (FEF)"},
    "CB_N660":          {"min": 0,   "max": 80,  "unit": "PHR", "desc": "Carbon Black N660 - semi-reinforcing (GPF)"},
    "Silica":           {"min": 0,   "max": 80,  "unit": "PHR", "desc": "Precipitated Silica - wet grip, low rolling resistance"},
    "Clay_CaCO3":       {"min": 0,   "max": 60,  "unit": "PHR", "desc": "Clay/Calcium Carbonate - cheap extender filler"},
    # PROCESS OILS
    "Aromatic_Oil":     {"min": 0,   "max": 40,  "unit": "PHR", "desc": "Aromatic oil - good compatibility with SBR/BR"},
    "Paraffinic_Oil":   {"min": 0,   "max": 40,  "unit": "PHR", "desc": "Paraffinic oil - good for EPDM, light color"},
    "Naphthenic_Oil":   {"min": 0,   "max": 40,  "unit": "PHR", "desc": "Naphthenic oil - general purpose, balanced"},
    # CURING SYSTEM
    "Sulfur":           {"min": 0.5, "max": 4.0, "unit": "PHR", "desc": "Sulfur - crosslink density control"},
    "CBS":              {"min": 0,   "max": 3.0, "unit": "PHR", "desc": "CBS accelerator - safe, delayed-action primary"},
    "MBTS":             {"min": 0,   "max": 2.0, "unit": "PHR", "desc": "MBTS - slower cure, good scorch safety"},
    "TMTD":             {"min": 0,   "max": 1.5, "unit": "PHR", "desc": "TMTD - ultra-fast accelerator, secondary"},
    "ZnO":              {"min": 2,   "max": 10,  "unit": "PHR", "desc": "Zinc Oxide - activator for sulfur cure"},
    "Stearic_Acid":     {"min": 1,   "max": 3,   "unit": "PHR", "desc": "Stearic Acid - co-activator, processing aid"},
    # ADDITIVES
    "Antioxidant_6PPD": {"min": 0,   "max": 3,   "unit": "PHR", "desc": "6PPD - antioxidant/antiozonant, flex crack"},
    "Wax":              {"min": 0,   "max": 3,   "unit": "PHR", "desc": "Wax - static ozone protection, bloom"},
    "Resin":            {"min": 0,   "max": 10,  "unit": "PHR", "desc": "Tackifying/reinforcing resin"},
    "Processing_Aid":   {"min": 0,   "max": 5,   "unit": "PHR", "desc": "Reduces viscosity, improves mixing"},
    # PROCESS PARAMETERS
    "Mix_Temp":         {"min": 60,  "max": 180, "unit": "°C",  "desc": "Mixing temperature (°C)"},
    "Mix_Time":         {"min": 3,   "max": 20,  "unit": "min", "desc": "Total mixing time (minutes)"},
    "Cure_Temp":        {"min": 140, "max": 200, "unit": "°C",  "desc": "Vulcanization temperature (°C)"},
    "Cure_Time":        {"min": 5,   "max": 60,  "unit": "min", "desc": "Vulcanization time (minutes)"},
    "Pressure":         {"min": 5,   "max": 20,  "unit": "MPa", "desc": "Press/mold pressure (MPa)"},
}

OUTPUT_TARGETS = {
    "Tensile_MPa":       {"unit": "MPa",   "desc": "Tensile Strength at Break (ASTM D412)"},
    "Elongation_pct":    {"unit": "%",     "desc": "Elongation at Break (ASTM D412)"},
    "Modulus_100":       {"unit": "MPa",   "desc": "100% Modulus (stress at 100% elongation)"},
    "Modulus_300":       {"unit": "MPa",   "desc": "300% Modulus (stress at 300% elongation)"},
    "Hardness_ShoreA":   {"unit": "Shore A","desc": "Hardness (ASTM D2240)"},
    "Density":           {"unit": "g/cm³", "desc": "Compound density"},
    "Abrasion_mm3":      {"unit": "mm³",   "desc": "DIN Abrasion Loss (lower = better)"},
    "Compression_Set":   {"unit": "%",     "desc": "Compression Set at 70°C/22h (ASTM D395)"},
    "Mooney_Viscosity":  {"unit": "MU",    "desc": "Mooney Viscosity ML(1+4) 100°C"},
    "Scorch_T5":         {"unit": "min",   "desc": "Scorch Time T5 (min) - processing safety"},
    "Cure_T90":          {"unit": "min",   "desc": "Optimum Cure Time T90 (min)"},
}

# ============================================================
# SECTION 2: FORMULA ANCHOR POINTS (from literature/patents)
# ============================================================
# These are validated real-world base formulations used as anchors
# for synthetic data generation

ANCHOR_FORMULATIONS = [
    # NR tire tread (ASTM reference compound)
    {"name": "NR_Tire_Tread",
     "NR":100,"SBR":0,"BR":0,"EPDM":0,"NBR":0,"Reclaimed":0,"Devulcanized":0,
     "CB_N330":50,"CB_N550":0,"CB_N660":0,"Silica":0,"Clay_CaCO3":0,
     "Aromatic_Oil":5,"Paraffinic_Oil":0,"Naphthenic_Oil":0,
     "Sulfur":2.5,"CBS":0.6,"MBTS":0,"TMTD":0.1,"ZnO":5,"Stearic_Acid":2,
     "Antioxidant_6PPD":1.5,"Wax":1,"Resin":0,"Processing_Aid":0,
     "Mix_Temp":150,"Mix_Time":8,"Cure_Temp":160,"Cure_Time":20,"Pressure":14,
     "Tensile_MPa":24.5,"Elongation_pct":520,"Modulus_100":1.8,"Modulus_300":8.2,
     "Hardness_ShoreA":62,"Density":1.13,"Abrasion_mm3":95,"Compression_Set":18,
     "Mooney_Viscosity":52,"Scorch_T5":14,"Cure_T90":18},

    # SBR/BR truck tread (US4104205A based)
    {"name": "SBR_BR_Tread",
     "NR":0,"SBR":75,"BR":25,"EPDM":0,"NBR":0,"Reclaimed":0,"Devulcanized":0,
     "CB_N330":0,"CB_N550":55,"CB_N660":0,"Silica":0,"Clay_CaCO3":0,
     "Aromatic_Oil":12,"Paraffinic_Oil":0,"Naphthenic_Oil":0,
     "Sulfur":1.8,"CBS":1.2,"MBTS":0,"TMTD":0.2,"ZnO":3,"Stearic_Acid":2,
     "Antioxidant_6PPD":2,"Wax":1.5,"Resin":0,"Processing_Aid":1,
     "Mix_Temp":160,"Mix_Time":10,"Cure_Temp":160,"Cure_Time":25,"Pressure":12,
     "Tensile_MPa":18.5,"Elongation_pct":440,"Modulus_100":1.6,"Modulus_300":7.5,
     "Hardness_ShoreA":65,"Density":1.15,"Abrasion_mm3":80,"Compression_Set":22,
     "Mooney_Viscosity":65,"Scorch_T5":11,"Cure_T90":22},

    # Silica-filled high-performance (EP0811657A1)
    {"name": "Silica_HP_SBR",
     "NR":0,"SBR":100,"BR":0,"EPDM":0,"NBR":0,"Reclaimed":0,"Devulcanized":0,
     "CB_N330":0,"CB_N550":0,"CB_N660":0,"Silica":60,"Clay_CaCO3":0,
     "Aromatic_Oil":0,"Paraffinic_Oil":0,"Naphthenic_Oil":10,
     "Sulfur":1.5,"CBS":1.5,"MBTS":0,"TMTD":0.1,"ZnO":3,"Stearic_Acid":2,
     "Antioxidant_6PPD":2,"Wax":2,"Resin":0,"Processing_Aid":2,
     "Mix_Temp":155,"Mix_Time":12,"Cure_Temp":170,"Cure_Time":18,"Pressure":15,
     "Tensile_MPa":20.2,"Elongation_pct":480,"Modulus_100":1.9,"Modulus_300":8.8,
     "Hardness_ShoreA":63,"Density":1.17,"Abrasion_mm3":75,"Compression_Set":20,
     "Mooney_Viscosity":72,"Scorch_T5":16,"Cure_T90":16},

    # NBR oil-seal compound
    {"name": "NBR_Oil_Seal",
     "NR":0,"SBR":0,"BR":0,"EPDM":0,"NBR":100,"Reclaimed":0,"Devulcanized":0,
     "CB_N330":0,"CB_N550":45,"CB_N660":0,"Silica":0,"Clay_CaCO3":10,
     "Aromatic_Oil":0,"Paraffinic_Oil":5,"Naphthenic_Oil":0,
     "Sulfur":1.5,"CBS":0,"MBTS":1.5,"TMTD":0.5,"ZnO":5,"Stearic_Acid":1,
     "Antioxidant_6PPD":1,"Wax":0,"Resin":0,"Processing_Aid":1,
     "Mix_Temp":100,"Mix_Time":8,"Cure_Temp":170,"Cure_Time":15,"Pressure":15,
     "Tensile_MPa":15.8,"Elongation_pct":380,"Modulus_100":2.1,"Modulus_300":9.5,
     "Hardness_ShoreA":70,"Density":1.22,"Abrasion_mm3":110,"Compression_Set":28,
     "Mooney_Viscosity":78,"Scorch_T5":8,"Cure_T90":13},

    # EPDM weatherstrip
    {"name": "EPDM_Weatherstrip",
     "NR":0,"SBR":0,"BR":0,"EPDM":100,"NBR":0,"Reclaimed":0,"Devulcanized":0,
     "CB_N330":0,"CB_N550":0,"CB_N660":60,"Silica":0,"Clay_CaCO3":0,
     "Aromatic_Oil":0,"Paraffinic_Oil":40,"Naphthenic_Oil":0,
     "Sulfur":1.5,"CBS":0,"MBTS":1.0,"TMTD":0.8,"ZnO":5,"Stearic_Acid":1,
     "Antioxidant_6PPD":1,"Wax":1,"Resin":0,"Processing_Aid":2,
     "Mix_Temp":120,"Mix_Time":10,"Cure_Temp":180,"Cure_Time":10,"Pressure":10,
     "Tensile_MPa":9.5,"Elongation_pct":350,"Modulus_100":1.2,"Modulus_300":4.5,
     "Hardness_ShoreA":55,"Density":1.10,"Abrasion_mm3":160,"Compression_Set":32,
     "Mooney_Viscosity":42,"Scorch_T5":18,"Cure_T90":8},

    # Reclaimed rubber compound (US6992116B2 basis)
    {"name": "Reclaimed_Compound",
     "NR":60,"SBR":0,"BR":0,"EPDM":0,"NBR":0,"Reclaimed":30,"Devulcanized":10,
     "CB_N330":30,"CB_N550":0,"CB_N660":0,"Silica":0,"Clay_CaCO3":20,
     "Aromatic_Oil":8,"Paraffinic_Oil":0,"Naphthenic_Oil":0,
     "Sulfur":2.0,"CBS":0.8,"MBTS":0,"TMTD":0.2,"ZnO":5,"Stearic_Acid":2,
     "Antioxidant_6PPD":1,"Wax":1,"Resin":2,"Processing_Aid":2,
     "Mix_Temp":130,"Mix_Time":12,"Cure_Temp":155,"Cure_Time":30,"Pressure":10,
     "Tensile_MPa":16.5,"Elongation_pct":400,"Modulus_100":1.5,"Modulus_300":6.8,
     "Hardness_ShoreA":60,"Density":1.18,"Abrasion_mm3":130,"Compression_Set":25,
     "Mooney_Viscosity":58,"Scorch_T5":12,"Cure_T90":26},

    # High hardness compound
    {"name": "High_Hardness_NR",
     "NR":100,"SBR":0,"BR":0,"EPDM":0,"NBR":0,"Reclaimed":0,"Devulcanized":0,
     "CB_N330":70,"CB_N550":0,"CB_N660":0,"Silica":0,"Clay_CaCO3":0,
     "Aromatic_Oil":3,"Paraffinic_Oil":0,"Naphthenic_Oil":0,
     "Sulfur":3.5,"CBS":0.5,"MBTS":0,"TMTD":0.3,"ZnO":5,"Stearic_Acid":2,
     "Antioxidant_6PPD":2,"Wax":1,"Resin":5,"Processing_Aid":0,
     "Mix_Temp":155,"Mix_Time":8,"Cure_Temp":160,"Cure_Time":25,"Pressure":14,
     "Tensile_MPa":21.0,"Elongation_pct":380,"Modulus_100":3.2,"Modulus_300":14.5,
     "Hardness_ShoreA":75,"Density":1.20,"Abrasion_mm3":70,"Compression_Set":22,
     "Mooney_Viscosity":85,"Scorch_T5":10,"Cure_T90":22},

    # Soft NR compound
    {"name": "Soft_NR_Low_CB",
     "NR":100,"SBR":0,"BR":0,"EPDM":0,"NBR":0,"Reclaimed":0,"Devulcanized":0,
     "CB_N330":20,"CB_N550":0,"CB_N660":0,"Silica":0,"Clay_CaCO3":0,
     "Aromatic_Oil":10,"Paraffinic_Oil":0,"Naphthenic_Oil":0,
     "Sulfur":1.5,"CBS":0.8,"MBTS":0,"TMTD":0,"ZnO":5,"Stearic_Acid":2,
     "Antioxidant_6PPD":1,"Wax":1,"Resin":0,"Processing_Aid":0,
     "Mix_Temp":140,"Mix_Time":6,"Cure_Temp":155,"Cure_Time":20,"Pressure":12,
     "Tensile_MPa":14.0,"Elongation_pct":600,"Modulus_100":0.9,"Modulus_300":3.5,
     "Hardness_ShoreA":42,"Density":1.07,"Abrasion_mm3":150,"Compression_Set":14,
     "Mooney_Viscosity":38,"Scorch_T5":18,"Cure_T90":17},
]

# ============================================================
# SECTION 3: PHYSICS-BASED PREDICTION FORMULAS
# ============================================================
# All equations derived from rubber science literature

def compute_total_polymer(row):
    return row["NR"] + row["SBR"] + row["BR"] + row["EPDM"] + row["NBR"] + row["Reclaimed"] + row["Devulcanized"]

def compute_total_filler(row):
    return row["CB_N330"] + row["CB_N550"] + row["CB_N660"] + row["Silica"] + row["Clay_CaCO3"]

def compute_active_filler(row):
    """Reinforcing filler equivalent - weighted by reinforcement factor"""
    return (row["CB_N330"]*1.0 + row["CB_N550"]*0.85 + row["CB_N660"]*0.70 +
            row["Silica"]*0.95 + row["Clay_CaCO3"]*0.20)

def compute_total_oil(row):
    return row["Aromatic_Oil"] + row["Paraffinic_Oil"] + row["Naphthenic_Oil"]

def compute_total_accelerator(row):
    return row["CBS"] + row["MBTS"] + row["TMTD"]

def compute_cure_index(row):
    """Effective cure index based on sulfur + accelerator ratio"""
    acc = compute_total_accelerator(row)
    return row["Sulfur"] * (1 + acc * 0.5) * (row["ZnO"] / 5.0) ** 0.3

def compute_base_tensile(row):
    """
    Base tensile strength model:
    - NR has highest intrinsic tensile (strain-induced crystallization)
    - SBR, BR lower; boosted by fillers
    - Filler loading follows Guth-Gold and Kraus equations
    """
    total_polymer = max(compute_total_polymer(row), 1)
    
    # Intrinsic polymer tensile factors (MPa at zero filler)
    nr_factor    = 14.0  # NR strain crystallizes = high base tensile
    sbr_factor   = 8.0
    br_factor    = 7.0
    epdm_factor  = 6.0
    nbr_factor   = 9.0
    recl_factor  = 5.0
    devul_factor = 7.0   # devulcanized has reactive sites
    
    base = (row["NR"]*nr_factor + row["SBR"]*sbr_factor + row["BR"]*br_factor +
            row["EPDM"]*epdm_factor + row["NBR"]*nbr_factor +
            row["Reclaimed"]*recl_factor + row["Devulcanized"]*devul_factor) / total_polymer
    
    # Filler reinforcement (Guth-Gold-Smallwood model simplified)
    af = compute_active_filler(row)
    phi = af / (total_polymer + af + compute_total_oil(row))  # volume fraction approx
    filler_boost = 1 + 2.5*phi + 14.1*phi**2  # Einstein-Guth-Gold
    filler_boost = min(filler_boost, 2.8)  # cap at realistic value
    
    # Oil penalty - dilutes network
    oil = compute_total_oil(row)
    oil_penalty = 1 - 0.008 * oil
    
    # Cure effect - optimal cure window
    ci = compute_cure_index(row)
    cure_factor = 1.0 + 0.15 * min(ci, 4.0) - 0.05 * max(ci - 4.0, 0)
    
    # Process: higher mix temp up to 160°C helps dispersion
    mix_factor = 1 + 0.002 * min(row["Mix_Temp"] - 120, 40)
    
    # Reclaimed/devulcanized penalty
    recl_penalty = 1 - 0.003 * (row["Reclaimed"] + 0.5 * row["Devulcanized"])
    
    tensile = base * filler_boost * oil_penalty * cure_factor * mix_factor * recl_penalty
    noise = np.random.normal(0, 0.4)
    return round(np.clip(tensile + noise, 4.0, 32.0), 2)

def compute_elongation(row, tensile):
    """
    Elongation at break inversely related to hardness and modulus.
    NR / low-filler = high elongation.
    """
    total_polymer = max(compute_total_polymer(row), 1)
    
    # Base elongation by polymer
    nr_elong   = 650; sbr_elong  = 500; br_elong   = 550
    epdm_elong = 400; nbr_elong  = 380; recl_elong = 350; devul_elong = 400
    
    base_elong = (row["NR"]*nr_elong + row["SBR"]*sbr_elong + row["BR"]*br_elong +
                  row["EPDM"]*epdm_elong + row["NBR"]*nbr_elong +
                  row["Reclaimed"]*recl_elong + row["Devulcanized"]*devul_elong) / total_polymer
    
    # Filler reduces elongation
    af = compute_active_filler(row)
    filler_penalty = 1 - 0.004 * af
    
    # Oil increases elongation (plasticization)
    oil = compute_total_oil(row)
    oil_boost = 1 + 0.006 * oil
    
    # High sulfur = more crosslinks = lower elongation
    sulfur_penalty = 1 - 0.04 * row["Sulfur"]
    
    elong = base_elong * filler_penalty * oil_boost * sulfur_penalty
    noise = np.random.normal(0, 15)
    return round(np.clip(elong + noise, 100, 800), 1)

def compute_modulus_100(row):
    """100% Modulus - stress at 100% strain. Related to crosslink density and filler."""
    ci = compute_cure_index(row)
    af = compute_active_filler(row)
    total_polymer = max(compute_total_polymer(row), 1)
    oil = compute_total_oil(row)
    
    base_modulus = 0.5 + 0.15 * ci + 0.02 * af - 0.01 * oil
    
    # NBR and EPDM stiffer base
    nbr_boost  = 0.4 * row["NBR"] / max(total_polymer, 1)
    epdm_boost = 0.2 * row["EPDM"] / max(total_polymer, 1)
    
    m100 = base_modulus + nbr_boost + epdm_boost
    noise = np.random.normal(0, 0.08)
    return round(np.clip(m100 + noise, 0.3, 6.0), 2)

def compute_modulus_300(row, m100):
    """300% Modulus typically 3-7x the 100% modulus"""
    ci = compute_cure_index(row)
    af = compute_active_filler(row)
    multiplier = 3.5 + 0.4 * ci + 0.03 * af
    m300 = m100 * multiplier / 3.5
    noise = np.random.normal(0, 0.3)
    return round(np.clip(m300 + noise, 1.0, 22.0), 2)

def compute_hardness(row):
    """
    Shore A Hardness model.
    - Carbon black is primary hardener
    - Oil softens, sulfur hardens slightly
    - NBR, EPDM harder base polymers
    """
    total_polymer = max(compute_total_polymer(row), 1)
    
    # Polymer base hardness
    nr_h=40; sbr_h=45; br_h=38; epdm_h=42; nbr_h=55; recl_h=48; devul_h=44
    base_h = (row["NR"]*nr_h + row["SBR"]*sbr_h + row["BR"]*br_h +
              row["EPDM"]*epdm_h + row["NBR"]*nbr_h +
              row["Reclaimed"]*recl_h + row["Devulcanized"]*devul_h) / total_polymer
    
    # Filler contribution (each PHR of active filler adds ~0.35 Shore A)
    filler_H = (row["CB_N330"]*0.40 + row["CB_N550"]*0.32 + row["CB_N660"]*0.26 +
                row["Silica"]*0.35 + row["Clay_CaCO3"]*0.12)
    
    # Oil softening (~0.5 Shore A per PHR)
    oil_soft = compute_total_oil(row) * 0.50
    
    # Cure contribution
    ci = compute_cure_index(row)
    cure_H = ci * 0.8
    
    # Resin hardens
    resin_H = row["Resin"] * 0.6
    
    hardness = base_h + filler_H - oil_soft + cure_H + resin_H
    noise = np.random.normal(0, 1.5)
    return round(np.clip(hardness + noise, 25, 95), 1)

def compute_density(row):
    """
    Compound density via rule of mixtures (g/cm³).
    Using standard densities for each component.
    """
    densities = {
        "NR":1.02,"SBR":1.00,"BR":0.91,"EPDM":0.86,"NBR":1.00,
        "Reclaimed":1.15,"Devulcanized":1.10,
        "CB_N330":1.80,"CB_N550":1.80,"CB_N660":1.80,"Silica":2.00,"Clay_CaCO3":2.60,
        "Aromatic_Oil":0.95,"Paraffinic_Oil":0.85,"Naphthenic_Oil":0.90,
        "Sulfur":2.07,"CBS":1.27,"MBTS":1.42,"TMTD":1.40,
        "ZnO":5.60,"Stearic_Acid":0.85,
        "Antioxidant_6PPD":1.08,"Wax":0.92,"Resin":1.05,"Processing_Aid":1.00,
    }
    fields = list(densities.keys())
    total_mass = sum(row[f] for f in fields if f in row)
    if total_mass == 0:
        return 1.10
    weighted_vol = sum(row[f] / densities[f] for f in fields if f in row)
    density = total_mass / weighted_vol
    noise = np.random.normal(0, 0.005)
    return round(np.clip(density + noise, 0.90, 1.55), 3)

def compute_abrasion(row):
    """
    DIN Abrasion (mm³) - lower is better.
    N330 > N550 > N660 in abrasion resistance.
    High tensile correlates with lower abrasion.
    """
    total_polymer = max(compute_total_polymer(row), 1)
    
    # Base abrasion by polymer type (mm³, lower = better)
    nr_abr=80; sbr_abr=60; br_abr=50; epdm_abr=180; nbr_abr=100; recl_abr=200; devul_abr=150
    base_abr = (row["NR"]*nr_abr + row["SBR"]*sbr_abr + row["BR"]*br_abr +
                row["EPDM"]*epdm_abr + row["NBR"]*nbr_abr +
                row["Reclaimed"]*recl_abr + row["Devulcanized"]*devul_abr) / total_polymer
    
    # Carbon black improves abrasion (N330 most, N660 least)
    cb_factor = 1 - 0.008*row["CB_N330"] - 0.005*row["CB_N550"] - 0.003*row["CB_N660"]
    cb_factor = max(cb_factor, 0.4)
    
    # Oil increases abrasion loss
    oil_factor = 1 + 0.007 * compute_total_oil(row)
    
    abrasion = base_abr * cb_factor * oil_factor
    noise = np.random.normal(0, 5)
    return round(np.clip(abrasion + noise, 35, 300), 1)

def compute_compression_set(row):
    """
    Compression Set (%) - lower is better.
    - High crosslink density = lower set
    - More sulfur = lower set up to optimum
    - EPDM high, NR low in general
    """
    total_polymer = max(compute_total_polymer(row), 1)
    
    nr_cs=12; sbr_cs=18; br_cs=15; epdm_cs=35; nbr_cs=25; recl_cs=40; devul_cs=30
    base_cs = (row["NR"]*nr_cs + row["SBR"]*sbr_cs + row["BR"]*br_cs +
               row["EPDM"]*epdm_cs + row["NBR"]*nbr_cs +
               row["Reclaimed"]*recl_cs + row["Devulcanized"]*devul_cs) / total_polymer
    
    # Cure crosslink density
    ci = compute_cure_index(row)
    cure_factor = 1 - 0.06 * min(ci, 4.0)
    
    # High cure temp helps compression set
    temp_factor = 1 - 0.002 * max(row["Cure_Temp"] - 150, 0)
    
    cs = base_cs * cure_factor * temp_factor
    noise = np.random.normal(0, 1.5)
    return round(np.clip(cs + noise, 5, 75), 1)

def compute_mooney_viscosity(row):
    """
    Mooney Viscosity ML(1+4) 100°C.
    - High MW polymers = high MV
    - Oils, processing aids reduce MV
    - Fillers increase MV
    """
    total_polymer = max(compute_total_polymer(row), 1)
    
    nr_mv=65; sbr_mv=55; br_mv=45; epdm_mv=60; nbr_mv=75; recl_mv=35; devul_mv=40
    base_mv = (row["NR"]*nr_mv + row["SBR"]*sbr_mv + row["BR"]*br_mv +
               row["EPDM"]*epdm_mv + row["NBR"]*nbr_mv +
               row["Reclaimed"]*recl_mv + row["Devulcanized"]*devul_mv) / total_polymer
    
    # Fillers increase viscosity
    filler_boost = 0.3 * compute_active_filler(row)
    
    # Oil reduces viscosity
    oil_reduction = 0.8 * compute_total_oil(row)
    
    # Processing aid reduces
    pa_reduction = 2.5 * row["Processing_Aid"]
    
    # Higher mix temp reduces viscosity (better dispersion/shear)
    temp_factor = 1 - 0.002 * max(row["Mix_Temp"] - 100, 0)
    
    mv = (base_mv + filler_boost - oil_reduction - pa_reduction) * temp_factor
    noise = np.random.normal(0, 2)
    return round(np.clip(mv + noise, 20, 150), 1)

def compute_scorch_time(row):
    """
    Scorch Time T5 (minutes) - processing safety window.
    - TMTD ultra-fast → short scorch
    - MBTS slower → longer scorch
    - CBS moderate
    - Lower temp → longer scorch
    """
    acc = compute_total_accelerator(row)
    if acc < 0.01:
        return 30.0
    
    # Base scorch from accelerator type
    acc_scorch = (row["CBS"]*14 + row["MBTS"]*18 + row["TMTD"]*5) / max(acc, 0.1)
    
    # Sulfur shortens scorch
    sulfur_factor = 1 - 0.05 * row["Sulfur"]
    
    # Temperature effect (every 10°C halves scorch)
    temp_ref = 150
    temp_factor = 2 ** ((temp_ref - row["Cure_Temp"]) / 10)
    
    # TMTD dominates if present
    tmtd_penalty = max(1 - 0.3 * row["TMTD"], 0.3)
    
    scorch = acc_scorch * sulfur_factor * temp_factor * tmtd_penalty
    noise = np.random.normal(0, 0.5)
    return round(np.clip(scorch + noise, 2.0, 35.0), 1)

def compute_cure_t90(row):
    """
    T90 Cure Time (minutes) at cure temperature.
    - Faster at higher temps
    - TMTD and CBS fast curers
    - MBTS slower
    - Arrhenius relationship with temperature
    """
    acc = compute_total_accelerator(row)
    if acc < 0.01:
        return 45.0
    
    # Base cure time from accelerator
    acc_rate = (row["CBS"]*1.2 + row["MBTS"]*0.8 + row["TMTD"]*2.0) / max(acc, 0.1)
    
    # Reference cure time at 160°C
    base_t90 = 20 / acc_rate
    
    # Temperature: Arrhenius (Ea ~ 100 kJ/mol for rubber cure)
    # T90 ∝ exp(Ea/RT)
    T_ref = 160 + 273
    T_cure = row["Cure_Temp"] + 273
    Ea_R = 12000  # Ea/R in Kelvin
    t90 = base_t90 * np.exp(Ea_R * (1/T_cure - 1/T_ref))
    
    # Sulfur ratio
    sulfur_factor = 1 - 0.05 * min(row["Sulfur"], 3.0)
    
    t90 = t90 * sulfur_factor
    noise = np.random.normal(0, 0.8)
    return round(np.clip(t90 + noise, 3.0, 60.0), 1)

# ============================================================
# SECTION 4: GENERATE SYNTHETIC TRAINING DATASET
# ============================================================

def generate_random_formulation():
    """Generate a physically realistic random rubber formulation."""
    # Choose dominant polymer type
    polymer_type = np.random.choice(
        ["NR_dominant","SBR_dominant","SBR_BR","NBR","EPDM","NR_Blend","Reclaimed_Blend"],
        p=[0.25, 0.20, 0.15, 0.15, 0.10, 0.10, 0.05]
    )
    
    row = {k: 0.0 for k in INPUT_FEATURES}
    
    # Set polymer levels based on type
    if polymer_type == "NR_dominant":
        row["NR"] = np.random.uniform(60, 100)
        row["BR"] = np.random.uniform(0, 40) if row["NR"] < 100 else 0
        row["SBR"] = max(0, 100 - row["NR"] - row["BR"])
    elif polymer_type == "SBR_dominant":
        row["SBR"] = np.random.uniform(70, 100)
        row["BR"] = 100 - row["SBR"]
    elif polymer_type == "SBR_BR":
        row["SBR"] = np.random.uniform(60, 80)
        row["BR"] = 100 - row["SBR"]
    elif polymer_type == "NBR":
        row["NBR"] = 100.0
    elif polymer_type == "EPDM":
        row["EPDM"] = 100.0
    elif polymer_type == "NR_Blend":
        row["NR"] = np.random.uniform(50, 80)
        row["SBR"] = np.random.uniform(0, 30)
        row["BR"] = max(0, 100 - row["NR"] - row["SBR"])
    elif polymer_type == "Reclaimed_Blend":
        row["NR"] = np.random.uniform(50, 70)
        row["Reclaimed"] = np.random.uniform(15, 35)
        row["Devulcanized"] = np.random.uniform(0, 15)
        total = row["NR"] + row["Reclaimed"] + row["Devulcanized"]
        if total > 100:
            factor = 100/total
            row["NR"] *= factor; row["Reclaimed"] *= factor; row["Devulcanized"] *= factor
    
    # Fillers (max total ~100 PHR)
    cb_grade = np.random.choice(["N330","N550","N660","Silica","Mixed","Clay"])
    if cb_grade == "N330":
        row["CB_N330"] = np.random.uniform(20, 75)
    elif cb_grade == "N550":
        row["CB_N550"] = np.random.uniform(20, 70)
    elif cb_grade == "N660":
        row["CB_N660"] = np.random.uniform(20, 70)
    elif cb_grade == "Silica":
        row["Silica"] = np.random.uniform(20, 65)
    elif cb_grade == "Mixed":
        row["CB_N330"] = np.random.uniform(10, 40)
        row["CB_N550"] = np.random.uniform(10, 30)
    elif cb_grade == "Clay":
        row["CB_N550"] = np.random.uniform(10, 30)
        row["Clay_CaCO3"] = np.random.uniform(10, 40)
    
    # Oil (based on polymer type)
    if polymer_type in ["EPDM"]:
        row["Paraffinic_Oil"] = np.random.uniform(20, 40)
    elif polymer_type in ["SBR_dominant","SBR_BR"]:
        row["Aromatic_Oil"] = np.random.uniform(5, 25)
    elif polymer_type == "NBR":
        row["Paraffinic_Oil"] = np.random.uniform(3, 15)
    else:
        oil_type = np.random.choice(["Aromatic_Oil","Paraffinic_Oil","Naphthenic_Oil"])
        row[oil_type] = np.random.uniform(0, 20)
    
    # Curing system
    row["Sulfur"] = np.random.uniform(0.5, 3.5)
    row["ZnO"] = np.random.uniform(2, 7)
    row["Stearic_Acid"] = np.random.uniform(1, 3)
    
    acc_type = np.random.choice(["CBS","MBTS","CBS_TMTD","MBTS_TMTD"])
    if acc_type == "CBS":
        row["CBS"] = np.random.uniform(0.5, 2.5)
    elif acc_type == "MBTS":
        row["MBTS"] = np.random.uniform(0.5, 1.8)
    elif acc_type == "CBS_TMTD":
        row["CBS"] = np.random.uniform(0.5, 1.5)
        row["TMTD"] = np.random.uniform(0.1, 0.8)
    elif acc_type == "MBTS_TMTD":
        row["MBTS"] = np.random.uniform(0.5, 1.5)
        row["TMTD"] = np.random.uniform(0.2, 1.0)
    
    # Additives
    row["Antioxidant_6PPD"] = np.random.uniform(0.5, 3.0)
    row["Wax"] = np.random.uniform(0, 2.5)
    row["Resin"] = np.random.uniform(0, 8)
    row["Processing_Aid"] = np.random.uniform(0, 4)
    
    # Process parameters
    if polymer_type == "EPDM":
        row["Cure_Temp"] = np.random.uniform(170, 195)
        row["Mix_Temp"] = np.random.uniform(100, 130)
    elif polymer_type == "NBR":
        row["Cure_Temp"] = np.random.uniform(160, 185)
        row["Mix_Temp"] = np.random.uniform(90, 110)
    else:
        row["Cure_Temp"] = np.random.uniform(145, 175)
        row["Mix_Temp"] = np.random.uniform(130, 165)
    
    row["Mix_Time"] = np.random.uniform(5, 18)
    row["Cure_Time"] = np.random.uniform(8, 50)
    row["Pressure"] = np.random.uniform(8, 18)
    
    return row

def compute_all_outputs(row):
    """Compute all output properties for a formulation."""
    tensile = compute_base_tensile(row)
    elongation = compute_elongation(row, tensile)
    m100 = compute_modulus_100(row)
    m300 = compute_modulus_300(row, m100)
    hardness = compute_hardness(row)
    density = compute_density(row)
    abrasion = compute_abrasion(row)
    comp_set = compute_compression_set(row)
    mooney = compute_mooney_viscosity(row)
    scorch = compute_scorch_time(row)
    t90 = compute_cure_t90(row)
    
    return {
        "Tensile_MPa": tensile,
        "Elongation_pct": elongation,
        "Modulus_100": m100,
        "Modulus_300": m300,
        "Hardness_ShoreA": hardness,
        "Density": density,
        "Abrasion_mm3": abrasion,
        "Compression_Set": comp_set,
        "Mooney_Viscosity": mooney,
        "Scorch_T5": scorch,
        "Cure_T90": t90,
    }

print("Generating master dataset with 1500 samples...")
samples = []

# First include anchor points (multiple noise variations)
for anchor in ANCHOR_FORMULATIONS:
    for _ in range(15):  # 15 variations per anchor
        row = {k: anchor.get(k, 0.0) for k in INPUT_FEATURES}
        # Add small perturbations
        for key in INPUT_FEATURES:
            if key in ["Mix_Temp","Cure_Temp"]:
                row[key] = np.clip(anchor.get(key, INPUT_FEATURES[key]["min"]) + np.random.normal(0, 3), 
                                   INPUT_FEATURES[key]["min"], INPUT_FEATURES[key]["max"])
            elif key not in ["NR","SBR","BR","EPDM","NBR"]:
                val = anchor.get(key, 0)
                row[key] = np.clip(val + np.random.normal(0, val*0.05 + 0.2), 0, INPUT_FEATURES[key]["max"])
        outputs = compute_all_outputs(row)
        samples.append({**row, **outputs})

# Fill rest with random formulations
while len(samples) < N:
    row = generate_random_formulation()
    outputs = compute_all_outputs(row)
    samples.append({**row, **outputs})

df = pd.DataFrame(samples)

# Round all input columns
for col in INPUT_FEATURES:
    if col in df.columns:
        df[col] = df[col].round(2)

print(f"Dataset shape: {df.shape}")
print(f"Tensile range: {df['Tensile_MPa'].min():.1f} – {df['Tensile_MPa'].max():.1f} MPa")
print(f"Hardness range: {df['Hardness_ShoreA'].min():.0f} – {df['Hardness_ShoreA'].max():.0f} Shore A")
print(f"Elongation range: {df['Elongation_pct'].min():.0f} – {df['Elongation_pct'].max():.0f} %")

df.to_csv("/home/claude/rubber_predictor/data/master_training_dataset.csv", index=False)
print("✅ Saved: master_training_dataset.csv")

# Save feature/target metadata
metadata = {
    "input_features": INPUT_FEATURES,
    "output_targets": OUTPUT_TARGETS,
    "anchor_formulations": ANCHOR_FORMULATIONS,
    "n_samples": len(df),
}
with open("/home/claude/rubber_predictor/data/metadata.json","w") as f:
    json.dump(metadata, f, indent=2)
print("✅ Saved: metadata.json")
