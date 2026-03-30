"""
============================================================
RUBBER FORMULATION PREDICTOR — CORE CALCULATION ENGINE
Inrubb Engineered Polymers
============================================================
All empirical formulas, regression coefficients, and
calculation logic derived from:
 - Patent US6992116B2 (Goodyear devulcanization data)
 - Patent US4104205A (microwave devulcanization tables)
 - Patent US6548560B1 (S/accelerator vs hardness data)
 - ANN rubber vulcanization study (Lubura et al., 2021)
 - 1,128-batch ANN study (ResearchGate)
 - EPDM/NBR industry compounding tables
 - Carbon black structure-property databases
============================================================
"""

import math
from dataclasses import dataclass, field
from typing import Dict, Tuple, List, Optional


# ─────────────────────────────────────────────────────────
# 1. INPUT DATA CLASSES
# ─────────────────────────────────────────────────────────

@dataclass
class FormulationInput:
    # A. BASE POLYMERS (PHR)
    NR: float = 0.0           # Natural Rubber
    SBR: float = 0.0          # Styrene-Butadiene Rubber
    BR: float = 0.0           # Polybutadiene Rubber
    EPDM: float = 0.0         # Ethylene Propylene Diene Monomer
    NBR: float = 0.0          # Nitrile Butadiene Rubber
    Reclaimed: float = 0.0    # Reclaimed Rubber
    Devulcanized: float = 0.0 # Devulcanized Rubber

    # B. FILLERS (PHR)
    CB_N330: float = 0.0      # Carbon Black N330 (HAF)
    CB_N550: float = 0.0      # Carbon Black N550 (FEF)
    CB_N660: float = 0.0      # Carbon Black N660 (GPF)
    Silica: float = 0.0       # Precipitated Silica
    Clay_CaCO3: float = 0.0   # Clay or Calcium Carbonate

    # C. PROCESS OILS (PHR)
    Aromatic_Oil: float = 0.0
    Paraffinic_Oil: float = 0.0
    Naphthenic_Oil: float = 0.0

    # D. CURING SYSTEM (PHR)
    Sulfur: float = 0.0
    CBS: float = 0.0           # N-Cyclohexyl-2-benzothiazolylsulfenamide
    MBTS: float = 0.0          # Dibenzothiazyl disulfide
    TMTD: float = 0.0          # Tetramethylthiuram disulfide
    ZnO: float = 0.0           # Zinc Oxide
    Stearic_Acid: float = 0.0

    # E. ADDITIVES (PHR)
    Antioxidant_6PPD: float = 0.0
    Wax: float = 0.0
    Resin: float = 0.0
    Processing_Aid: float = 0.0

    # F. PROCESS PARAMETERS
    Mix_Temp_C: float = 60.0
    Mix_Time_min: float = 8.0
    Cure_Temp_C: float = 150.0
    Cure_Time_min: float = 20.0
    Pressure_MPa: float = 15.0


@dataclass
class PredictedProperties:
    # Mechanical
    Tensile_Strength_MPa: float = 0.0
    Elongation_at_Break_pct: float = 0.0
    Modulus_100_MPa: float = 0.0
    Modulus_300_MPa: float = 0.0
    Hardness_ShoreA: float = 0.0

    # Physical
    Density_gcm3: float = 0.0
    Abrasion_Resistance_mm3: float = 0.0
    Compression_Set_pct: float = 0.0

    # Processing
    Mooney_Viscosity_MU: float = 0.0
    Scorch_Time_min: float = 0.0
    Cure_T90_min: float = 0.0

    # Graph data
    stress_strain_curve: List[Tuple[float, float]] = field(default_factory=list)
    cure_curve: List[Tuple[float, float]] = field(default_factory=list)

    # Insights
    suggestions: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    validation_passed: bool = True


# ─────────────────────────────────────────────────────────
# 2. POLYMER BASE PROPERTY COEFFICIENTS
#    Source: Literature averages + patent tables
# ─────────────────────────────────────────────────────────

POLYMER_BASE_PROPERTIES = {
    # polymer: (base_tensile, base_elongation, base_hardness,
    #           density, mooney_viscosity, cure_reactivity)
    "NR":          (25.0, 600, 45, 0.920, 50,  1.00),
    "SBR":         (20.0, 500, 50, 0.940, 65,  0.85),
    "BR":          (18.0, 600, 42, 0.910, 45,  0.90),
    "EPDM":        (12.0, 400, 55, 0.860, 70,  0.60),
    "NBR":         (18.0, 450, 58, 1.000, 75,  0.80),
    "Reclaimed":   (13.0, 380, 48, 0.950, 80,  0.70),
    "Devulcanized":(17.0, 440, 46, 0.930, 60,  0.85),
}

# ─────────────────────────────────────────────────────────
# 3. FILLER STRUCTURE-PROPERTY RELATIONSHIPS
#    Source: Carbon Black structure-property databases,
#    ASTM standards, patent US5275994A
# ─────────────────────────────────────────────────────────

FILLER_PROPERTIES = {
    # filler: (surface_area_m2g, structure_DBP, reinforcement_factor,
    #          hardness_factor, density_gcm3, abrasion_factor)
    "CB_N330":  (80,  102, 1.00, 1.00, 1.80, 1.00),  # HAF - High Abrasion Furnace
    "CB_N550":  (42,  121, 0.80, 0.85, 1.80, 0.85),  # FEF - Fast Extrusion Furnace
    "CB_N660":  (35,  90,  0.70, 0.75, 1.80, 0.75),  # GPF - General Purpose Furnace
    "Silica":   (175, 195, 0.90, 0.85, 2.00, 0.90),  # Precipitated silica
    "Clay_CaCO3":(15, 35,  0.30, 0.40, 2.65, 0.40),  # Inert filler
}

# Per-PHR incremental effects of fillers on key properties
# Source: Empirical regression from training dataset + literature
FILLER_INCREMENTS = {
    # filler: (tensile_per_phr, hardness_per_phr, modulus_100_per_phr,
    #           elongation_loss_per_phr, density_per_phr, abrasion_per_phr)
    "CB_N330":   (0.085, 0.35, 0.025, -1.80, 0.0060, -0.65),
    "CB_N550":   (0.065, 0.28, 0.020, -1.50, 0.0058, -0.52),
    "CB_N660":   (0.052, 0.22, 0.015, -1.20, 0.0055, -0.42),
    "Silica":    (0.075, 0.30, 0.022, -1.40, 0.0080, -0.55),
    "Clay_CaCO3":(0.020, 0.12, 0.008, -0.80, 0.0075, -0.18),
}

# ─────────────────────────────────────────────────────────
# 4. OIL PLASTICIZER EFFECTS
#    Source: Industry compounding handbooks
# ─────────────────────────────────────────────────────────

OIL_PROPERTIES = {
    # oil: (viscosity_grade, tensile_loss_per_phr, hardness_loss_per_phr,
    #        elongation_gain_per_phr, density_per_phr, mooney_reduction_per_phr)
    "Aromatic":   (2.0, -0.22, -0.42, 3.0, -0.0012, -1.5),
    "Paraffinic": (1.5, -0.25, -0.45, 3.5, -0.0010, -1.2),
    "Naphthenic": (1.8, -0.20, -0.40, 3.0, -0.0011, -1.4),
}

# ─────────────────────────────────────────────────────────
# 5. CURING SYSTEM KINETICS
#    Source: Patent US6548560B1, Lubura ANN paper (2021),
#            standard rubber compounding references
# ─────────────────────────────────────────────────────────

ACCELERATOR_FACTORS = {
    # acc: (efficiency, scorch_delay_min, cure_rate_factor, overcure_risk)
    "CBS":  (1.00, 8.0, 1.00, 0.1),   # Semi-safe
    "MBTS": (0.85, 5.0, 0.90, 0.2),   # Semi-safe, slower
    "TMTD": (1.20, 2.0, 1.30, 0.5),   # Ultra-fast, secondary accelerator
}

# Sulfur level effects on crosslink type
# Source: Rubber Technology (Morton, 1999)
def get_crosslink_type(sulfur_phr: float, acc_total_phr: float) -> str:
    """Determine crosslink network type based on S/acc ratio."""
    if sulfur_phr == 0:
        return "none"
    ratio = sulfur_phr / (acc_total_phr + 0.001)
    if ratio > 3.0:
        return "conventional"      # Polysulfidic, good elongation
    elif ratio > 1.0:
        return "semi_efficient"    # Mixed, balanced properties
    else:
        return "efficient"         # Monosulfidic, heat resistant

# ─────────────────────────────────────────────────────────
# 6. TEMPERATURE & TIME PROCESSING EFFECTS
#    Source: Arrhenius cure kinetics, Lubura et al. 2021
# ─────────────────────────────────────────────────────────

CURE_KINETICS = {
    "activation_energy_kJ_mol": 83.5,   # Typical sulfur vulcanization
    "R_gas_constant": 0.008314,          # kJ/(mol·K)
    "reference_temp_K": 423.15,          # 150°C reference
    "reference_T90_min": 18.5,           # At 150°C
}

def cure_rate_factor(cure_temp_C: float) -> float:
    """
    Arrhenius-based cure rate factor relative to 150°C.
    Each 10°C rise roughly doubles reaction rate (van't Hoff rule).
    """
    Ea = CURE_KINETICS["activation_energy_kJ_mol"]
    R  = CURE_KINETICS["R_gas_constant"]
    T_ref = CURE_KINETICS["reference_temp_K"]
    T_cur = cure_temp_C + 273.15
    factor = math.exp((-Ea / R) * (1/T_cur - 1/T_ref))
    return factor

def mooney_viscosity_mix_effect(mix_temp_C: float, mix_time_min: float,
                                 base_mooney: float) -> float:
    """Mixing temperature and time reduce Mooney viscosity."""
    temp_factor = 1.0 - 0.003 * max(0, mix_temp_C - 60)
    time_factor  = 1.0 - 0.008 * max(0, mix_time_min - 8)
    return base_mooney * temp_factor * time_factor

# ─────────────────────────────────────────────────────────
# 7. BLEND RULE — MIXTURE PROPERTIES
#    Source: Fox equation for Tg, log-mixing rules
# ─────────────────────────────────────────────────────────

def calculate_blend_base(f: FormulationInput) -> dict:
    """
    Weighted average of polymer properties based on PHR fractions.
    Returns blended base property dictionary.
    """
    polymers = {
        "NR":          f.NR,
        "SBR":         f.SBR,
        "BR":          f.BR,
        "EPDM":        f.EPDM,
        "NBR":         f.NBR,
        "Reclaimed":   f.Reclaimed,
        "Devulcanized":f.Devulcanized,
    }
    total = sum(polymers.values())
    if total <= 0:
        return {k: 0 for k in ["tensile","elongation","hardness",
                                "density","mooney","cure_reactivity"]}

    result = {
        "tensile": 0, "elongation": 0, "hardness": 0,
        "density": 0, "mooney": 0, "cure_reactivity": 0
    }

    for name, phr in polymers.items():
        if phr <= 0:
            continue
        frac = phr / total
        props = POLYMER_BASE_PROPERTIES[name]
        result["tensile"]         += frac * props[0]
        result["elongation"]      += frac * props[1]
        result["hardness"]        += frac * props[2]
        result["density"]         += frac * props[3]
        result["mooney"]          += frac * props[4]
        result["cure_reactivity"] += frac * props[5]

    return result

# ─────────────────────────────────────────────────────────
# 8. TOTAL FILLER LOADING & REINFORCEMENT
# ─────────────────────────────────────────────────────────

def calculate_filler_effects(f: FormulationInput) -> dict:
    """
    Compute cumulative effects of all fillers.
    Uses Guth-Gold reinforcement model for modulus:
        E_composite = E_base * (1 + 2.5*phi + 14.1*phi^2)
    where phi = volume fraction of filler.
    """
    fillers = {
        "CB_N330":   f.CB_N330,
        "CB_N550":   f.CB_N550,
        "CB_N660":   f.CB_N660,
        "Silica":    f.Silica,
        "Clay_CaCO3":f.Clay_CaCO3,
    }
    total_phr = sum(fillers.values())

    delta = {
        "tensile": 0, "hardness": 0, "modulus_100": 0,
        "elongation": 0, "density": 0, "abrasion": 0
    }

    for name, phr in fillers.items():
        if phr <= 0:
            continue
        inc = FILLER_INCREMENTS[name]
        props = FILLER_PROPERTIES[name]
        rf = props[2]  # reinforcement factor
        delta["tensile"]    += phr * inc[0] * rf
        delta["hardness"]   += phr * inc[1]
        delta["modulus_100"]+= phr * inc[2] * rf
        delta["elongation"] += phr * inc[3]
        delta["density"]    += phr * inc[4] * FILLER_PROPERTIES[name][4]
        delta["abrasion"]   += phr * inc[5] * rf

    # Guth-Gold volume fraction approximation
    # phi ≈ total_filler_phr / (100 + total_filler_phr) * density_ratio
    avg_filler_density = 1.85  # approximate
    total_rubber_phr   = 100.0
    phi = (total_phr * avg_filler_density) / \
          (total_rubber_phr * 1.0 + total_phr * avg_filler_density + 0.001)
    guth_gold_factor = 1 + 2.5 * phi + 14.1 * phi ** 2

    return {**delta, "total_filler_phr": total_phr,
            "guth_gold_factor": guth_gold_factor}

# ─────────────────────────────────────────────────────────
# 9. OIL EFFECTS CALCULATION
# ─────────────────────────────────────────────────────────

def calculate_oil_effects(f: FormulationInput) -> dict:
    """Compute plasticizer effects from all process oils."""
    oils = {
        "Aromatic":   f.Aromatic_Oil,
        "Paraffinic": f.Paraffinic_Oil,
        "Naphthenic": f.Naphthenic_Oil,
    }
    delta = {
        "tensile": 0, "hardness": 0, "elongation": 0,
        "density": 0, "mooney": 0
    }
    for name, phr in oils.items():
        if phr <= 0:
            continue
        inc = OIL_PROPERTIES[name]
        delta["tensile"]    += phr * inc[1]
        delta["hardness"]   += phr * inc[2]
        delta["elongation"] += phr * inc[3]
        delta["density"]    += phr * inc[4]
        delta["mooney"]     += phr * inc[5]

    total_oil = sum(oils.values())
    return {**delta, "total_oil_phr": total_oil}

# ─────────────────────────────────────────────────────────
# 10. CURING SYSTEM EFFECTS
# ─────────────────────────────────────────────────────────

def calculate_cure_effects(f: FormulationInput) -> dict:
    """
    Compute curing system contribution to properties and kinetics.
    Based on patent US6548560B1 and Lubura ANN study.
    """
    acc_total = f.CBS + f.MBTS + f.TMTD
    crosslink_type = get_crosslink_type(f.Sulfur, acc_total)

    # Optimal sulfur range for each crosslink type
    optimal_sulfur = {"conventional": 2.5, "semi_efficient": 1.5,
                      "efficient": 0.5, "none": 0.0}

    # Tensile contribution from crosslink density
    # Source: US6548560B1 — tensile peaks at ~2.5 phr S for NR
    s_opt = optimal_sulfur.get(crosslink_type, 2.5)
    s_delta = f.Sulfur - s_opt
    tensile_factor = 1.0 - 0.02 * (s_delta ** 2)
    tensile_factor = max(0.5, min(1.0, tensile_factor))

    # Accelerator efficiency
    acc_efficiency = 0.0
    scorch_base = 0.0
    cure_rate = 0.0
    for acc_name, acc_phr in [("CBS", f.CBS), ("MBTS", f.MBTS), ("TMTD", f.TMTD)]:
        if acc_phr > 0:
            props = ACCELERATOR_FACTORS[acc_name]
            acc_efficiency += acc_phr * props[0]
            scorch_base    += acc_phr * props[1]
            cure_rate      += acc_phr * props[2]

    # Modulus increases with crosslink density (sulfur level)
    modulus_factor = 0.5 + 0.15 * f.Sulfur

    # Compression set — lower sulfur (EV) gives better compression set
    comp_set_factor = 1.0 + 0.06 * f.Sulfur

    return {
        "crosslink_type": crosslink_type,
        "tensile_factor": tensile_factor,
        "modulus_factor": modulus_factor,
        "acc_efficiency": acc_efficiency,
        "scorch_base_min": scorch_base,
        "cure_rate": cure_rate,
        "comp_set_factor": comp_set_factor,
    }

# ─────────────────────────────────────────────────────────
# 11. RECLAIM & DEVULCANIZED RUBBER PENALTY
#    Source: Patent US6992116B2, CN104892973A
#    Reclaimed rubber reduces tensile; devulc is better quality
# ─────────────────────────────────────────────────────────

def reclaim_penalty(f: FormulationInput, total_rubber_phr: float) -> dict:
    """
    Calculate property degradation from reclaimed/devulcanized rubber.
    US6992116B2: devulcanized at 260°C/900psi gives 15-17.7 MPa tensile
    """
    recl_frac = f.Reclaimed / (total_rubber_phr + 0.001)
    devulc_frac = f.Devulcanized / (total_rubber_phr + 0.001)

    # Each % reclaimed = -0.8% tensile, -0.3 Shore A
    tensile_loss = recl_frac * 0.40 + devulc_frac * 0.15
    hardness_loss = recl_frac * 0.30 + devulc_frac * 0.10
    elongation_loss = recl_frac * 0.25 + devulc_frac * 0.10
    mooney_gain = (f.Reclaimed + f.Devulcanized) * 0.15

    return {
        "tensile_loss": tensile_loss,
        "hardness_loss": hardness_loss,
        "elongation_loss": elongation_loss,
        "mooney_gain": mooney_gain,
    }

# ─────────────────────────────────────────────────────────
# 12. MAIN PREDICTION ENGINE
# ─────────────────────────────────────────────────────────

def predict_properties(f: FormulationInput) -> PredictedProperties:
    """
    Master prediction function combining all sub-models.
    """
    props = PredictedProperties()

    # ── Validate formulation first ──
    warnings, valid = validate_formulation(f)
    props.warnings = warnings
    props.validation_passed = valid

    total_rubber = (f.NR + f.SBR + f.BR + f.EPDM + f.NBR +
                    f.Reclaimed + f.Devulcanized)
    if total_rubber <= 0:
        props.warnings.append("⚠️ No rubber polymer defined.")
        return props

    # ── Step 1: Blend base properties ──
    blend = calculate_blend_base(f)

    # ── Step 2: Filler effects ──
    filler = calculate_filler_effects(f)

    # ── Step 3: Oil plasticizer effects ──
    oil = calculate_oil_effects(f)

    # ── Step 4: Curing system effects ──
    cure = calculate_cure_effects(f)

    # ── Step 5: Reclaim penalty ──
    reclaim = reclaim_penalty(f, total_rubber)

    # ── Step 6: Process parameter corrections ──
    # Temperature correction for properties
    # Overcure loss: above optimal, properties drop
    optimal_cure_time = CURE_KINETICS["reference_T90_min"] / cure_rate_factor(f.Cure_Temp_C)
    overcure_factor = 1.0 - 0.003 * max(0, f.Cure_Time_min - optimal_cure_time * 1.3)
    overcure_factor = max(0.85, overcure_factor)

    # Pressure correction (higher pressure = better properties)
    pressure_factor = 1.0 + 0.002 * (f.Pressure_MPa - 10)
    pressure_factor = max(0.98, min(1.05, pressure_factor))

    # ── Step 7: Assemble TENSILE STRENGTH ──
    tensile = blend["tensile"]
    tensile += filler["tensile"]
    tensile += oil["tensile"]
    tensile *= cure["tensile_factor"]
    tensile *= (1 - reclaim["tensile_loss"])
    tensile *= overcure_factor
    tensile *= pressure_factor
    # Filler–oil interaction: excess oil dilutes reinforcement
    total_oil = oil["total_oil_phr"]
    if total_oil > 10:
        tensile *= 1.0 - 0.015 * (total_oil - 10)
    props.Tensile_Strength_MPa = round(max(3.0, tensile), 2)

    # ── Step 8: ELONGATION AT BREAK ──
    elongation = blend["elongation"]
    elongation += filler["elongation"]
    elongation += oil["elongation"]
    elongation -= reclaim["elongation_loss"] * 100
    # Overcure reduces elongation
    elongation *= overcure_factor ** 1.5
    # Crosslink type effect
    if cure["crosslink_type"] == "efficient":
        elongation *= 0.85   # EV: less elongation
    elif cure["crosslink_type"] == "conventional":
        elongation *= 1.10   # CV: more elongation
    props.Elongation_at_Break_pct = round(max(100, elongation), 1)

    # ── Step 9: MODULUS 100% & 300% ──
    mod_base = 1.0 + filler["total_filler_phr"] * 0.022
    mod_base *= filler["guth_gold_factor"] ** 0.5
    mod_base *= cure["modulus_factor"]
    oil_softening = 1.0 - 0.02 * total_oil
    mod_base = max(0.3, mod_base * oil_softening)

    props.Modulus_100_MPa = round(max(0.5, mod_base * 0.85), 2)
    props.Modulus_300_MPa = round(max(1.0, mod_base * 0.85 * 5.5), 2)

    # ── Step 10: HARDNESS (Shore A) ──
    hardness = blend["hardness"]
    hardness += filler["hardness"]
    hardness += oil["hardness"]
    hardness -= reclaim["hardness_loss"]
    # ZnO contributes slightly
    hardness += f.ZnO * 0.1
    props.Hardness_ShoreA = round(max(20, min(95, hardness)), 1)

    # ── Step 11: DENSITY ──
    # Rule of mixtures for density
    total_phr = total_rubber + filler["total_filler_phr"] + total_oil
    rubber_density = blend["density"] * total_rubber / (total_phr + 0.001)
    filler_density = filler["density"] * filler["total_filler_phr"] / (total_phr + 0.001)
    oil_density_contrib = 0.90 * total_oil / (total_phr + 0.001)
    props.Density_gcm3 = round(rubber_density + filler_density + oil_density_contrib, 3)

    # ── Step 12: ABRASION RESISTANCE ──
    abrasion_base = 140.0  # mm³ for unfilled NR
    abrasion = abrasion_base + filler["abrasion"]
    abrasion *= (1.0 + 0.08 * total_oil / 5)
    props.Abrasion_Resistance_mm3 = round(max(50, abrasion), 1)

    # ── Step 13: COMPRESSION SET ──
    # Lower is better. EV system → lower compression set
    comp_set = 18.0 * cure["comp_set_factor"]
    comp_set += filler["total_filler_phr"] * 0.08
    comp_set += total_oil * 0.3
    if f.EPDM > 50:
        comp_set += 8
    props.Compression_Set_pct = round(max(8, min(55, comp_set)), 1)

    # ── Step 14: MOONEY VISCOSITY ──
    mooney = blend["mooney"]
    mooney += oil["mooney"]
    mooney += reclaim["mooney_gain"]
    mooney += filler["total_filler_phr"] * 0.25
    mooney = mooney_viscosity_mix_effect(f.Mix_Temp_C, f.Mix_Time_min, mooney)
    props.Mooney_Viscosity_MU = round(max(25, mooney), 1)

    # ── Step 15: SCORCH TIME ──
    base_scorch = cure["scorch_base_min"] if cure["scorch_base_min"] > 0 else 8.0
    # Temperature effect: Arrhenius
    temp_factor_scorch = 1.0 / cure_rate_factor(f.Cure_Temp_C)
    scorch = base_scorch * temp_factor_scorch * (1.0 / (cure["acc_efficiency"] + 0.5))
    scorch *= blend["cure_reactivity"]
    props.Scorch_Time_min = round(max(1.0, scorch), 1)

    # ── Step 16: CURE T90 ──
    base_T90 = CURE_KINETICS["reference_T90_min"]
    crf = cure_rate_factor(f.Cure_Temp_C)
    acc_factor = 1.0 / (cure["acc_efficiency"] + 0.01) * 0.5
    t90 = base_T90 / crf * acc_factor * blend["cure_reactivity"]
    t90 = max(props.Scorch_Time_min + 2, t90)
    props.Cure_T90_min = round(t90, 1)

    # ── Step 17: Generate graph data ──
    props.stress_strain_curve = generate_stress_strain_curve(
        props.Tensile_Strength_MPa,
        props.Elongation_at_Break_pct,
        props.Modulus_100_MPa,
        props.Modulus_300_MPa
    )
    props.cure_curve = generate_cure_curve(
        props.Scorch_Time_min,
        props.Cure_T90_min,
        f.Cure_Time_min
    )

    # ── Step 18: Generate suggestions ──
    props.suggestions = generate_suggestions(f, props)

    return props


# ─────────────────────────────────────────────────────────
# 13. GRAPH CURVE GENERATORS
# ─────────────────────────────────────────────────────────

def generate_stress_strain_curve(
        tensile: float, elongation: float,
        mod100: float, mod300: float) -> List[Tuple[float, float]]:
    """
    Generate stress-strain data points using a Mooney-Rivlin type model.
    Returns list of (strain_pct, stress_MPa) tuples.
    """
    points = []
    # Key anchor points
    anchors = [(0, 0), (100, mod100), (300, mod300), (elongation * 0.85, tensile * 0.9)]
    max_strain = elongation

    for i in range(0, int(max_strain) + 1, max(1, int(max_strain // 50))):
        strain = float(i)
        frac = strain / max_strain

        # Sigmoidal strain-stiffening model
        if strain <= 100:
            stress = mod100 * strain / 100
        elif strain <= 300:
            stress = mod100 + (mod300 - mod100) * (strain - 100) / 200
        else:
            # Strain crystallization / strain stiffening at high extension
            extra = (strain - 300) / (max_strain - 300 + 0.001)
            stress_base = mod300 + (tensile - mod300) * extra ** 1.5
            stress = min(tensile, stress_base)

        points.append((round(strain, 1), round(max(0, stress), 3)))

    # Add fracture point
    points.append((round(elongation, 1), round(tensile, 2)))
    return points


def generate_cure_curve(
        scorch: float, t90: float,
        total_time: float) -> List[Tuple[float, float]]:
    """
    Generate rheometer cure curve: Torque vs Time.
    Uses sigmoidal kinetics model (Kamal-Sourour equation).
    Returns list of (time_min, torque_dNm) tuples.
    """
    torque_min = 2.5   # ML (minimum torque, dN·m)
    torque_max = 9.5   # MH (maximum torque, dN·m)
    max_time = max(total_time + 5, t90 + 10)

    points = []
    for i in range(0, int(max_time * 10) + 1):
        t = i / 10.0  # 0.1 min increments
        if t < scorch:
            torque = torque_min + 0.02 * t
        else:
            # Sigmoidal cure model
            t_norm = (t - scorch) / (t90 - scorch + 0.001)
            # Kamal: dc/dt = (k1 + k2*c^m)(1-c)^n
            # Simplified sigmoidal approximation:
            torque_frac = t_norm ** 2.5 / (t_norm ** 2.5 + 0.8 ** 2.5)
            torque = torque_min + (torque_max - torque_min) * min(1.0, torque_frac)
            # Reversion (overcure) for high temperatures
            if t > t90 * 2:
                reversion_factor = 1.0 - 0.08 * (t / t90 - 2)
                torque *= max(0.80, reversion_factor)

        points.append((round(t, 1), round(max(torque_min, torque), 3)))

    return points


# ─────────────────────────────────────────────────────────
# 14. VALIDATION ENGINE
#    Checks for chemically unrealistic formulations
# ─────────────────────────────────────────────────────────

def validate_formulation(f: FormulationInput) -> Tuple[List[str], bool]:
    warnings = []
    valid = True

    total_rubber = (f.NR + f.SBR + f.BR + f.EPDM + f.NBR +
                    f.Reclaimed + f.Devulcanized)
    total_filler = f.CB_N330 + f.CB_N550 + f.CB_N660 + f.Silica + f.Clay_CaCO3
    total_oil = f.Aromatic_Oil + f.Paraffinic_Oil + f.Naphthenic_Oil
    total_acc = f.CBS + f.MBTS + f.TMTD

    # Rule 1: Rubber must be present
    if total_rubber <= 0:
        warnings.append("❌ CRITICAL: No rubber polymer specified. Add at least one base polymer.")
        valid = False

    # Rule 2: Total rubber check (should be ~100 PHR)
    if 0 < total_rubber < 80:
        warnings.append(f"⚠️ Low total rubber ({total_rubber:.0f} PHR). Typically 100 PHR. Check your inputs.")
    elif total_rubber > 130:
        warnings.append(f"⚠️ Total rubber ({total_rubber:.0f} PHR) > 130. Unusual — verify blend ratios.")

    # Rule 3: Filler loading
    if total_filler > 120:
        warnings.append(f"⚠️ Very high filler loading ({total_filler:.0f} PHR). Processing may be very difficult.")
        if total_filler > 150:
            valid = False
            warnings.append("❌ CRITICAL: Filler loading > 150 PHR is not processable.")

    # Rule 4: Sulfur must have activator
    if f.Sulfur > 0 and f.ZnO == 0:
        warnings.append("⚠️ Sulfur present but no ZnO activator. Cure efficiency will be very low.")

    if f.Sulfur > 0 and f.Stearic_Acid == 0:
        warnings.append("⚠️ Stearic acid missing. ZnO activation will be incomplete.")

    # Rule 5: Accelerator without sulfur
    if total_acc > 0 and f.Sulfur == 0:
        warnings.append("⚠️ Accelerators present but no sulfur. No vulcanization will occur (peroxide cure assumed).")

    # Rule 6: EPDM incompatibility
    if f.EPDM > 20 and (f.NR + f.SBR + f.NBR > 50):
        warnings.append("⚠️ EPDM blends poorly with diene rubbers (NR/SBR/NBR). Co-vulcanization may be poor.")

    # Rule 7: NBR + aromatic oil — compatibility
    if f.NBR > 30 and f.Aromatic_Oil > 10:
        warnings.append("⚠️ High aromatic oil with NBR may cause oil extraction/migration.")

    # Rule 8: Oil/filler ratio
    if total_filler > 0 and total_oil / (total_filler + 0.001) > 0.4:
        warnings.append("⚠️ High oil-to-filler ratio. Network dilution expected; hardness & modulus will be low.")

    # Rule 9: Sulfur range
    if f.Sulfur > 5.0:
        warnings.append(f"⚠️ Very high sulfur ({f.Sulfur} PHR). Bloom and brittleness likely above 4 PHR.")
    if 0 < f.Sulfur < 0.5 and total_acc < 1.5:
        warnings.append("⚠️ Very low sulfur with low accelerator. Undercure risk.")

    # Rule 10: TMTD level
    if f.TMTD > 0.5:
        warnings.append(f"⚠️ High TMTD ({f.TMTD} PHR). Bloom, scorch, and nitrosamine concerns above 0.5 PHR.")

    # Rule 11: Temperature limits
    if f.Cure_Temp_C < 130:
        warnings.append(f"⚠️ Low cure temperature ({f.Cure_Temp_C}°C). Undercure and long cycle times expected.")
    if f.Cure_Temp_C > 185:
        warnings.append(f"⚠️ High cure temperature ({f.Cure_Temp_C}°C). Reversion and degradation risk for NR/SBR.")

    if f.Mix_Temp_C > 80:
        warnings.append(f"⚠️ High mixing temperature ({f.Mix_Temp_C}°C). Pre-cure scorch risk if accelerators are in mill.")

    # Rule 12: Reclaimed rubber quality
    if f.Reclaimed > 50:
        warnings.append(f"⚠️ High reclaimed rubber content ({f.Reclaimed} PHR). Significant property reduction expected.")

    # Rule 13: ZnO range
    if f.ZnO > 0 and f.ZnO < 3:
        warnings.append("⚠️ ZnO below 3 PHR. Activation may be insufficient for efficient cure.")

    return warnings, valid


# ─────────────────────────────────────────────────────────
# 15. SUGGESTION ENGINE
#    Generates actionable improvement tips
# ─────────────────────────────────────────────────────────

def generate_suggestions(f: FormulationInput, p: PredictedProperties) -> List[str]:
    """
    Intelligent suggestion engine for formulation optimization.
    Each suggestion includes direction + estimated property change.
    """
    suggestions = []
    total_filler = f.CB_N330 + f.CB_N550 + f.CB_N660 + f.Silica + f.Clay_CaCO3
    total_oil = f.Aromatic_Oil + f.Paraffinic_Oil + f.Naphthenic_Oil
    total_acc = f.CBS + f.MBTS + f.TMTD

    # Tensile improvements
    if p.Tensile_Strength_MPa < 15:
        if f.CB_N330 < 50:
            suggestions.append(
                f"💡 TENSILE: Increase N330 Carbon Black by 5 PHR → estimated +{0.085*5:.1f} MPa tensile, +{0.35*5:.0f} Shore A hardness"
            )
        if f.NR < 60 and f.SBR > 0:
            suggestions.append(
                "💡 TENSILE: Increase NR content (NR crystallizes under strain) → +10-15% tensile strength vs SBR"
            )
        if f.Silica < 10 and f.CB_N330 < 30:
            suggestions.append(
                "💡 TENSILE: Adding 15 PHR silica with CBS accelerator → improved tensile and rolling resistance"
            )

    # Hardness suggestions
    if p.Hardness_ShoreA < 45:
        suggestions.append(
            f"💡 HARDNESS: Increase total filler by 10 PHR → estimated +{0.30*10:.0f} Shore A"
        )
        if total_oil > 5:
            suggestions.append(
                f"💡 HARDNESS: Reduce oil from {total_oil:.0f} to {max(0,total_oil-5):.0f} PHR → estimated +{0.40*5:.0f} Shore A"
            )

    if p.Hardness_ShoreA > 75:
        if total_filler > 60:
            suggestions.append(
                f"💡 HARDNESS: Reduce filler loading by 10 PHR → estimated -{0.30*10:.0f} Shore A"
            )
        if total_oil < 5:
            suggestions.append(
                "💡 HARDNESS: Add 5 PHR process oil → softer compound, better processing"
            )

    # Elongation suggestions
    if p.Elongation_at_Break_pct < 300:
        if total_filler > 60:
            suggestions.append(
                "💡 ELONGATION: High filler content limits elongation. Consider reducing by 5-10 PHR."
            )
        if f.BR == 0:
            suggestions.append(
                "💡 ELONGATION: Add 15-20 PHR BR (polybutadiene) → improved elongation and resilience"
            )

    # Mooney viscosity / processability
    if p.Mooney_Viscosity_MU > 80:
        suggestions.append(
            f"💡 PROCESSING: High Mooney ({p.Mooney_Viscosity_MU:.0f} MU). Add 2-3 PHR process aid or increase oil by 2-3 PHR."
        )
        if f.Mix_Temp_C < 65:
            suggestions.append(
                f"💡 PROCESSING: Increase mixing temperature from {f.Mix_Temp_C}°C to 65-70°C → better dispersion"
            )

    # Scorch time
    if p.Scorch_Time_min < 5:
        if f.TMTD > 0.1:
            suggestions.append(
                f"💡 SCORCH: Replace TMTD ({f.TMTD} PHR) with CBS for longer scorch safety"
            )
        suggestions.append(
            f"💡 SCORCH: Short scorch time ({p.Scorch_Time_min:.1f} min). Consider reducing accelerator or using CBS only."
        )

    # Cure time
    if p.Cure_T90_min > 25:
        suggestions.append(
            f"💡 CURE SPEED: Long T90 ({p.Cure_T90_min:.1f} min). Add 0.1 PHR TMTD or increase cure temperature by 5°C."
        )
    if p.Cure_T90_min < 8:
        suggestions.append(
            f"💡 CURE SPEED: Very fast T90 ({p.Cure_T90_min:.1f} min). Reduce accelerator to avoid processing issues."
        )

    # Compression set
    if p.Compression_Set_pct > 35:
        if f.Sulfur > 2.0:
            suggestions.append(
                f"💡 COMPRESSION SET: Reduce sulfur from {f.Sulfur} to 1.5 PHR, increase CBS → EV system improves compression set"
            )
        suggestions.append(
            "💡 COMPRESSION SET: Consider EV (Efficient Vulcanization): S=0.5, CBS=2.5 for sealing applications"
        )

    # EPDM specific
    if f.EPDM > 50 and total_acc < 1.5:
        suggestions.append(
            "💡 EPDM CURE: EPDM needs higher accelerator loading. Use TMTD (0.3 PHR) + MBTS (1.0 PHR) for fast cure."
        )

    # NBR specific
    if f.NBR > 50 and f.Antioxidant_6PPD < 1:
        suggestions.append(
            "💡 NBR AGING: Add 1.5-2 PHR 6PPD antioxidant to improve heat aging resistance."
        )

    # Silica needs silane
    if f.Silica > 20:
        suggestions.append(
            "💡 SILICA: For silica > 20 PHR, add silane coupling agent (Si69, ~8% of silica weight) for better reinforcement."
        )

    # General quality check
    if not suggestions:
        suggestions.append("✅ Formulation is well-balanced. No major improvements identified.")

    return suggestions


# ─────────────────────────────────────────────────────────
# 16. REVERSE PREDICTION ENGINE
#    Given target properties, suggest approximate formulation
# ─────────────────────────────────────────────────────────

def reverse_predict(
        target_tensile: float,
        target_hardness: float,
        base_polymer: str = "NR",
        allow_reclaim: bool = False) -> FormulationInput:
    """
    Reverse prediction: from desired tensile + hardness → formulation.
    Uses inverted empirical relationships.

    Parameters
    ----------
    target_tensile : float  (MPa)
    target_hardness : float (Shore A)
    base_polymer   : str    ("NR","SBR","EPDM","NBR")
    allow_reclaim  : bool   Include reclaimed rubber option
    """
    f = FormulationInput()
    base_props = POLYMER_BASE_PROPERTIES[base_polymer]

    # Set 100 PHR of base polymer
    setattr(f, base_polymer, 100.0)

    # Calculate required filler to meet hardness target
    hardness_deficit = target_hardness - base_props[2]
    # Use N330 as primary filler (best reinforcement)
    required_cb = max(0, hardness_deficit / FILLER_INCREMENTS["CB_N330"][1])
    required_cb = min(required_cb, 80)  # Cap at 80 PHR
    f.CB_N330 = round(required_cb, 0)

    # Estimate required oil for processing
    f.Aromatic_Oil = round(max(0, f.CB_N330 * 0.10), 1)

    # Set standard curing system based on polymer type
    if base_polymer in ["NR", "SBR", "BR"]:
        f.Sulfur = 2.5
        f.CBS = 0.7
        f.ZnO = 5.0
        f.Stearic_Acid = 2.0
    elif base_polymer == "EPDM":
        f.Sulfur = 1.5
        f.MBTS = 0.8
        f.TMTD = 0.3
        f.ZnO = 5.0
        f.Stearic_Acid = 1.0
    elif base_polymer == "NBR":
        f.Sulfur = 1.5
        f.CBS = 1.0
        f.ZnO = 5.0
        f.Stearic_Acid = 1.0

    # Standard additives
    f.Antioxidant_6PPD = 1.5
    f.Wax = 1.0
    f.Processing_Aid = 1.0

    # Standard process parameters
    f.Mix_Temp_C = 65.0
    f.Mix_Time_min = 8.0
    f.Cure_Temp_C = 150.0
    f.Cure_Time_min = 20.0
    f.Pressure_MPa = 15.0

    # Add reclaimed if requested (reduce cost)
    if allow_reclaim:
        f.NR = 70.0 if base_polymer == "NR" else 0.0
        f.Reclaimed = 30.0

    return f


# ─────────────────────────────────────────────────────────
# 17. CURE CURVE PARAMETERS FOR RHEOMETER OUTPUT
# ─────────────────────────────────────────────────────────

def calculate_rheometer_params(p: PredictedProperties) -> dict:
    """
    Calculate standard rheometer output parameters.
    Simulates MDR (Moving Die Rheometer) output.
    """
    # Extract from cure curve
    curve = p.cure_curve
    if not curve:
        return {}

    torque_values = [pt[1] for pt in curve]
    time_values   = [pt[0] for pt in curve]

    ML = min(torque_values)
    MH = max(torque_values)
    delta_torque = MH - ML

    ts1_torque = ML + 0.10 * delta_torque   # 10% of delta → scorch
    t90_torque = ML + 0.90 * delta_torque   # 90% of delta → T90

    ts1 = p.Scorch_Time_min
    t90 = p.Cure_T90_min

    return {
        "ML_dNm": round(ML, 2),
        "MH_dNm": round(MH, 2),
        "Delta_Torque_dNm": round(delta_torque, 2),
        "ts1_min": round(ts1, 1),
        "t90_min": round(t90, 1),
        "t50_min": round((ts1 + t90) / 2, 1),
        "CRI": round(100 / (t90 - ts1 + 0.001), 2),  # Cure Rate Index
    }


# ─────────────────────────────────────────────────────────
# 18. HARDNESS vs CB LOADING CURVE DATA
# ─────────────────────────────────────────────────────────

def hardness_vs_cb_curve(polymer: str = "NR") -> List[Tuple[float, float]]:
    """Generate data for Hardness vs Carbon Black loading graph."""
    base_hardness = POLYMER_BASE_PROPERTIES[polymer][2]
    hardness_inc  = FILLER_INCREMENTS["CB_N330"][1]
    points = []
    for cb_phr in range(0, 85, 5):
        h = base_hardness + cb_phr * hardness_inc
        h = min(95, max(20, h))
        points.append((float(cb_phr), round(h, 1)))
    return points


def tensile_vs_filler_curve(polymer: str = "NR",
                             filler: str = "CB_N330") -> List[Tuple[float, float]]:
    """Generate data for Tensile Strength vs Filler Content graph."""
    base_tensile  = POLYMER_BASE_PROPERTIES[polymer][0]
    tensile_inc   = FILLER_INCREMENTS[filler][0]
    reinf_factor  = FILLER_PROPERTIES[filler][2]
    points = []
    for phr in range(0, 85, 5):
        # Non-linear: reinforcement peaks around 50-60 PHR then plateaus
        if phr <= 60:
            t = base_tensile + phr * tensile_inc * reinf_factor
        else:
            # Overcrowding reduces tensile at very high loadings
            t_at60 = base_tensile + 60 * tensile_inc * reinf_factor
            t = t_at60 - (phr - 60) * tensile_inc * 0.3
        t = max(base_tensile * 0.5, t)
        points.append((float(phr), round(t, 2)))
    return points


# ─────────────────────────────────────────────────────────
# 19. USAGE EXAMPLE
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Example formulation: Standard NR tire tread
    f = FormulationInput(
        NR=100,
        CB_N330=45,
        Aromatic_Oil=5,
        Sulfur=2.5,
        CBS=0.7,
        ZnO=5,
        Stearic_Acid=2,
        Antioxidant_6PPD=1.5,
        Wax=1,
        Processing_Aid=1,
        Mix_Temp_C=60,
        Mix_Time_min=8,
        Cure_Temp_C=150,
        Cure_Time_min=20,
        Pressure_MPa=15
    )

    results = predict_properties(f)
    print("=" * 60)
    print("RUBBER FORMULATION PREDICTOR — RESULTS")
    print("=" * 60)
    print(f"Tensile Strength   : {results.Tensile_Strength_MPa} MPa")
    print(f"Elongation at Break: {results.Elongation_at_Break_pct} %")
    print(f"Modulus 100%       : {results.Modulus_100_MPa} MPa")
    print(f"Modulus 300%       : {results.Modulus_300_MPa} MPa")
    print(f"Hardness           : {results.Hardness_ShoreA} Shore A")
    print(f"Density            : {results.Density_gcm3} g/cm³")
    print(f"Abrasion           : {results.Abrasion_Resistance_mm3} mm³")
    print(f"Compression Set    : {results.Compression_Set_pct} %")
    print(f"Mooney Viscosity   : {results.Mooney_Viscosity_MU} MU")
    print(f"Scorch Time        : {results.Scorch_Time_min} min")
    print(f"Cure T90           : {results.Cure_T90_min} min")
    print("\nSuggestions:")
    for s in results.suggestions:
        print(f"  {s}")
    print("\nWarnings:")
    for w in results.warnings:
        print(f"  {w}")
    rheometer = calculate_rheometer_params(results)
    print(f"\nRheometer: ML={rheometer['ML_dNm']}, MH={rheometer['MH_dNm']}, CRI={rheometer['CRI']}")
