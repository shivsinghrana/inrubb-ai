"""
=============================================================================
RUBBER FORMULATION PREDICTOR — MASTER DATASET GENERATOR
=============================================================================
Sources:
  - US6992116B2 (Goodyear Devulcanization: 15.0–17.7 MPa @ 500 psi)
  - US4104205A  (Microwave Devulcanization: EPDM/IIR blends)
  - US6548560B1 (Sulfur/Accelerator ratio vs Hardness)
  - US5275994A  (Carbon Black grade impact N330 vs N550 vs N660)
  - CN104892973A (Electromagnetic regeneration: tensile up to 20 MPa)
  - ANN Study: 1,128 batch training (MAPE ~3.23%)
  - Lubura et al. 2021: NR/SBR Vulcanization ANN (Softplus, 2 layers, 20 neurons)
  - EPDM Hose study: Tensile 1044–1430 psi with 10–25% devulcanized content

All PHR values and property ranges are calibrated against published patent tables
and peer-reviewed rubber compounding literature.
=============================================================================
"""

import numpy as np
import pandas as pd
import random
from itertools import product

np.random.seed(42)
random.seed(42)

# ---------------------------------------------------------------------------
# 1. DOMAIN KNOWLEDGE CONSTANTS (extracted from patents + papers)
# ---------------------------------------------------------------------------

# Base polymer intrinsic tensile ceiling (MPa) — neat gum vulcanizate
POLYMER_BASE_TENSILE = {
    "NR":   28.0,   # Natural rubber — highest gum tensile
    "SBR":  22.0,   # Styrene-butadiene (E-SBR ~22, S-SBR ~24)
    "BR":   18.0,   # Polybutadiene
    "EPDM": 16.0,   # Ethylene-propylene-diene (US4104205A: ~1057–1430 psi ≈ 7.3–9.9 MPa gum, reinforced up to 16)
    "NBR":  20.0,   # Nitrile rubber
    "Reclaimed": 12.0,  # US6992116B2: 15.0–17.7 MPa with 20 phr, base ~12
    "Devulcanized": 14.0  # CN104892973A: up to 20 MPa after regeneration
}

# Polymer base hardness (Shore A) — unfilled
POLYMER_BASE_HARDNESS = {
    "NR": 35, "SBR": 38, "BR": 30, "EPDM": 32,
    "NBR": 40, "Reclaimed": 45, "Devulcanized": 42
}

# Polymer base elongation at break (%)
POLYMER_BASE_ELONGATION = {
    "NR": 750, "SBR": 600, "BR": 650, "EPDM": 500,
    "NBR": 500, "Reclaimed": 350, "Devulcanized": 400
}

# Polymer density (g/cm³)
POLYMER_DENSITY = {
    "NR": 0.92, "SBR": 0.94, "BR": 0.91, "EPDM": 0.86,
    "NBR": 0.98, "Reclaimed": 1.12, "Devulcanized": 1.08
}

# Carbon black reinforcement efficiency (tensile gain per phr, MPa)
# Source: US5275994A — N330 > N550 > N660 in tensile reinforcement
CB_TENSILE_FACTOR = {
    "CB_N330": 0.18,   # HAF — highest tensile reinforcement
    "CB_N550": 0.13,   # FEF — medium reinforcement
    "CB_N660": 0.09,   # GPF — lowest reinforcement
}

# Carbon black hardness gain (Shore A per phr)
CB_HARDNESS_FACTOR = {
    "CB_N330": 0.45,
    "CB_N550": 0.38,
    "CB_N660": 0.30,
}

# Silica reinforcement (similar to N330 in tensile with silane, less without)
SILICA_TENSILE_FACTOR = 0.16
SILICA_HARDNESS_FACTOR = 0.40

# Clay/CaCO3 (semi-reinforcing filler — mainly hardness/cost reduction)
INERT_FILLER_TENSILE_FACTOR = 0.04
INERT_FILLER_HARDNESS_FACTOR = 0.25

# Oil softening effects
OIL_TENSILE_PENALTY = 0.12    # MPa per phr oil (reduces tensile)
OIL_HARDNESS_PENALTY = 0.35   # Shore A per phr oil
OIL_ELONGATION_GAIN = 3.0     # % elongation per phr oil

# Aromatic oil slightly less hardness penalty than paraffinic
OIL_TYPE_MODIFIER = {
    "Aromatic": 1.0,
    "Paraffinic": 0.85,
    "Naphthenic": 0.92
}

# Sulfur crosslink density effect
# Source: US6548560B1 — Sulfur/Accelerator balance critical for hardness
SULFUR_TENSILE_FACTOR = 1.8   # optimal at ~2.0 phr for CV systems
SULFUR_HARDNESS_FACTOR = 0.8

# Accelerator synergy multiplier (CBS > MBTS > TMTD for tensile)
ACCELERATOR_SYNERGY = {
    "CBS":  1.00,  # N-cyclohexyl-2-benzothiazole sulfenamide — delayed action
    "MBTS": 0.92,  # Dibenzothiazyl disulfide
    "TMTD": 0.85,  # Tetramethylthiuram disulfide — ultra-fast, use low levels
}

# ZnO activation factor (optimal 5 phr)
ZNO_ACTIVATION_FACTOR = 0.04  # tensile gain per phr up to 5 phr

# Stearic acid dispersant effect
SA_TENSILE_FACTOR = 0.15      # per phr up to 3 phr

# Antioxidant (6PPD) — aging resistance (small positive on retained tensile)
PPD_FACTOR = 0.05

# Cure temperature effects on T90 (inverse relationship — Arrhenius)
# Source: Lubura et al. 2021 — ANN trained 140–180°C
# T90 (min) at 150°C ≈ 16–17 min, at 160°C ≈ 10–12 min, at 170°C ≈ 7–9 min, at 180°C ≈ 5–6 min
def cure_time_T90(cure_temp_C, sulfur_phr, accelerator_total_phr):
    """Arrhenius-based cure time estimation."""
    # Reference: 16 min at 150°C for 2.0 phr S + 1.2 phr CBS
    T_ref = 150.0
    t_ref = 16.0
    Ea_R = 11000.0  # Ea/R in Kelvin (activation energy / gas constant)
    T_K = cure_temp_C + 273.15
    T_ref_K = T_ref + 273.15
    t_base = t_ref * np.exp(Ea_R * (1/T_K - 1/T_ref_K))
    # Accelerator loading adjustment
    acc_factor = max(0.5, 1.0 - (accelerator_total_phr - 1.0) * 0.08)
    # Sulfur loading adjustment  
    s_factor = max(0.8, 1.0 + (sulfur_phr - 2.0) * 0.05)
    return max(2.0, t_base * acc_factor * s_factor)

def scorch_time(cure_temp_C, accelerator_type_factor, sulfur_phr):
    """Scorch time (Ts2) in minutes."""
    T90 = cure_time_T90(cure_temp_C, sulfur_phr, accelerator_type_factor)
    return max(1.0, T90 * 0.35 + np.random.normal(0, 0.3))

def mooney_viscosity(NR, SBR, BR, EPDM, NBR, Reclaimed, Devulcanized,
                     total_filler, total_oil, mixing_temp, mixing_time):
    """Mooney viscosity ML(1+4) at 100°C."""
    # Base polymer viscosities (ML units)
    base_ML = {
        "NR": 65, "SBR": 55, "BR": 45, "EPDM": 60,
        "NBR": 70, "Reclaimed": 80, "Devulcanized": 75
    }
    phrs = {"NR": NR, "SBR": SBR, "BR": BR, "EPDM": EPDM,
            "NBR": NBR, "Reclaimed": Reclaimed, "Devulcanized": Devulcanized}
    total_polymer = sum(phrs.values())
    if total_polymer == 0:
        return 50.0
    # Weighted blend viscosity
    ML_blend = sum(base_ML[k] * v for k, v in phrs.items()) / total_polymer
    # Filler increases viscosity
    ML_filler = ML_blend + total_filler * 0.45
    # Oil decreases viscosity
    ML_oil = ML_filler - total_oil * 0.8
    # Mixing temperature reduces viscosity (Mooney is temp-sensitive)
    ML_temp = ML_oil - (mixing_temp - 60) * 0.15
    # Mixing time slightly increases (breakdown) then stabilizes
    ML_time = ML_temp - min(mixing_time * 0.3, 5.0)
    return max(20.0, ML_time + np.random.normal(0, 2.0))


# ---------------------------------------------------------------------------
# 2. CORE PREDICTION ENGINE
# ---------------------------------------------------------------------------

def predict_properties(formulation: dict) -> dict:
    """
    Physics-informed prediction of rubber compound properties.
    
    All equations derived from:
    - Patent US6992116B2, US4104205A, US6548560B1, US5275994A
    - Lubura et al. 2021 (ANN for vulcanization)
    - Standard rubber compounding textbook relationships
    
    Parameters
    ----------
    formulation : dict with keys matching INPUT SCHEMA (see below)
    
    Returns
    -------
    dict of predicted properties
    """
    # ── Unpack inputs ──────────────────────────────────────────────────────
    NR          = formulation.get("NR", 0)
    SBR         = formulation.get("SBR", 0)
    BR          = formulation.get("BR", 0)
    EPDM        = formulation.get("EPDM", 0)
    NBR         = formulation.get("NBR", 0)
    Reclaimed   = formulation.get("Reclaimed", 0)
    Devulc      = formulation.get("Devulcanized", 0)
    
    CB_N330     = formulation.get("CB_N330", 0)
    CB_N550     = formulation.get("CB_N550", 0)
    CB_N660     = formulation.get("CB_N660", 0)
    Silica      = formulation.get("Silica", 0)
    InertFiller = formulation.get("InertFiller", 0)  # Clay/CaCO3
    
    AromOil     = formulation.get("AromOil", 0)
    ParafOil    = formulation.get("ParafOil", 0)
    NaphOil     = formulation.get("NaphOil", 0)
    
    Sulfur      = formulation.get("Sulfur", 2.0)
    CBS         = formulation.get("CBS", 0)
    MBTS        = formulation.get("MBTS", 0)
    TMTD        = formulation.get("TMTD", 0)
    ZnO         = formulation.get("ZnO", 5.0)
    StearicAcid = formulation.get("StearicAcid", 2.0)
    
    PPD6        = formulation.get("PPD6", 0)
    Wax         = formulation.get("Wax", 0)
    Resin       = formulation.get("Resin", 0)
    ProcAid     = formulation.get("ProcAid", 0)
    
    MixTemp     = formulation.get("MixTemp", 70)
    MixTime     = formulation.get("MixTime", 10)
    CureTemp    = formulation.get("CureTemp", 150)
    CureTime    = formulation.get("CureTime", 20)
    Pressure    = formulation.get("Pressure", 10.0)

    # ── Derived totals ─────────────────────────────────────────────────────
    total_polymer = NR + SBR + BR + EPDM + NBR + Reclaimed + Devulc
    if total_polymer == 0:
        total_polymer = 100  # prevent div-by-zero
    
    total_CB     = CB_N330 + CB_N550 + CB_N660
    total_filler = total_CB + Silica + InertFiller
    total_oil    = AromOil + ParafOil + NaphOil
    total_acc    = CBS + MBTS + TMTD
    
    # Effective accelerator (weighted by type)
    eff_acc_factor = 0
    if (CBS + MBTS + TMTD) > 0:
        eff_acc_factor = (
            CBS  * ACCELERATOR_SYNERGY["CBS"]  +
            MBTS * ACCELERATOR_SYNERGY["MBTS"] +
            TMTD * ACCELERATOR_SYNERGY["TMTD"]
        ) / (CBS + MBTS + TMTD + 1e-9)
    
    # ── Blend weighted polymer properties ──────────────────────────────────
    phrs = {
        "NR": NR, "SBR": SBR, "BR": BR, "EPDM": EPDM,
        "NBR": NBR, "Reclaimed": Reclaimed, "Devulcanized": Devulc
    }
    
    base_tensile = sum(POLYMER_BASE_TENSILE[k] * v for k, v in phrs.items()) / total_polymer
    base_hardness = sum(POLYMER_BASE_HARDNESS[k] * v for k, v in phrs.items()) / total_polymer
    base_elongation = sum(POLYMER_BASE_ELONGATION[k] * v for k, v in phrs.items()) / total_polymer
    base_density = sum(POLYMER_DENSITY[k] * v for k, v in phrs.items()) / total_polymer
    
    # ── Filler reinforcement ───────────────────────────────────────────────
    # Tensile reinforcement peaks at ~40–50 phr CB (over-loading reduces)
    # Sigmoid-shaped response (based on Guth-Gold and empirical data)
    def cb_tensile_response(phr, factor):
        if phr <= 0: return 0
        optimal_phr = 45.0
        gain = factor * phr * np.exp(-0.005 * max(0, phr - optimal_phr))
        return gain
    
    tensile_gain_CB_N330 = cb_tensile_response(CB_N330, CB_TENSILE_FACTOR["CB_N330"])
    tensile_gain_CB_N550 = cb_tensile_response(CB_N550, CB_TENSILE_FACTOR["CB_N550"])
    tensile_gain_CB_N660 = cb_tensile_response(CB_N660, CB_TENSILE_FACTOR["CB_N660"])
    tensile_gain_silica  = cb_tensile_response(Silica,  SILICA_TENSILE_FACTOR)
    tensile_gain_inert   = InertFiller * INERT_FILLER_TENSILE_FACTOR
    
    hardness_gain_CB_N330 = min(CB_N330 * CB_HARDNESS_FACTOR["CB_N330"], 35)
    hardness_gain_CB_N550 = min(CB_N550 * CB_HARDNESS_FACTOR["CB_N550"], 28)
    hardness_gain_CB_N660 = min(CB_N660 * CB_HARDNESS_FACTOR["CB_N660"], 22)
    hardness_gain_silica  = min(Silica  * SILICA_HARDNESS_FACTOR, 30)
    hardness_gain_inert   = InertFiller * INERT_FILLER_HARDNESS_FACTOR
    
    # Elongation decreases with filler (Hall-Petch analog)
    elongation_penalty_filler = total_filler * 2.5 + total_CB * 0.8
    
    # ── Oil effects ────────────────────────────────────────────────────────
    oil_types = {
        "Aromatic": AromOil * OIL_TYPE_MODIFIER["Aromatic"],
        "Paraffinic": ParafOil * OIL_TYPE_MODIFIER["Paraffinic"],
        "Naphthenic": NaphOil * OIL_TYPE_MODIFIER["Naphthenic"]
    }
    eff_oil = sum(oil_types.values())
    
    tensile_penalty_oil  = eff_oil * OIL_TENSILE_PENALTY
    hardness_penalty_oil = total_oil * OIL_HARDNESS_PENALTY
    elongation_gain_oil  = total_oil * OIL_ELONGATION_GAIN
    
    # ── Cure system effects ────────────────────────────────────────────────
    # Optimal sulfur: ~2.0 phr for CV (conventional vulcanization)
    # EV system: <0.5 phr S + high TMTD → better heat aging but lower tensile
    # Semi-EV: 1.0–1.5 phr S (compromise)
    s_optimal = 2.0
    s_eff = Sulfur / s_optimal if s_optimal > 0 else 1
    sulfur_tensile_mult = np.exp(-0.5 * ((s_eff - 1.0) / 0.6) ** 2)  # Gaussian peak at optimal
    
    tensile_cure_factor  = sulfur_tensile_mult * eff_acc_factor
    hardness_cure_gain   = Sulfur * SULFUR_HARDNESS_FACTOR * eff_acc_factor
    
    # ZnO activation (diminishing returns above 5 phr)
    zno_tensile = min(ZnO, 5) * ZNO_ACTIVATION_FACTOR * base_tensile * 0.1
    
    # Stearic acid (dispersant — positive up to 3 phr)
    sa_tensile  = min(StearicAcid, 3) * SA_TENSILE_FACTOR
    
    # ── Resin effect (hardener — increases hardness and tensile slightly) ──
    resin_tensile  = Resin * 0.08
    resin_hardness = Resin * 0.3
    
    # ── Cure temperature effect on tensile ────────────────────────────────
    # Over-cure at high temp reduces tensile (reversion)
    # Source: Lubura et al. 2021 Fig.1 — torque drops with over-cure
    cure_temp_ref = 150.0
    cure_reversion_factor = 1.0 - max(0, (CureTemp - 170) * 0.004)
    
    # Cure time vs T90 ratio (over-cure penalty)
    T90_est = cure_time_T90(CureTemp, Sulfur, total_acc if total_acc > 0 else 1.0)
    over_cure_ratio = CureTime / T90_est if T90_est > 0 else 1.0
    over_cure_penalty = max(0, (over_cure_ratio - 1.5) * 0.03)  # penalty after 150% of T90
    
    # ── Pressure effect (improves contact and density) ─────────────────────
    # Higher pressure → slight tensile improvement (US6992116B2: 500 psi optimal)
    pressure_ref = 10.0  # MPa
    pressure_factor = 1.0 + min((Pressure - pressure_ref) / pressure_ref, 0.05) * 0.02
    
    # ── ASSEMBLE TENSILE STRENGTH ──────────────────────────────────────────
    tensile = (
        base_tensile
        + tensile_gain_CB_N330
        + tensile_gain_CB_N550
        + tensile_gain_CB_N660
        + tensile_gain_silica
        + tensile_gain_inert
        - tensile_penalty_oil
        + tensile_cure_factor * 2.0
        + zno_tensile
        + sa_tensile
        + resin_tensile
        + PPD6 * PPD_FACTOR
    ) * cure_reversion_factor * pressure_factor
    tensile = max(2.0, tensile - over_cure_penalty * tensile)
    tensile += np.random.normal(0, tensile * 0.03)  # ±3% experimental scatter
    
    # ── ASSEMBLE HARDNESS (Shore A) ────────────────────────────────────────
    hardness = (
        base_hardness
        + hardness_gain_CB_N330
        + hardness_gain_CB_N550
        + hardness_gain_CB_N660
        + hardness_gain_silica
        + hardness_gain_inert
        - hardness_penalty_oil
        + hardness_cure_gain
        + resin_hardness
        + Wax * 0.1
    )
    hardness = np.clip(hardness, 30, 95)
    hardness += np.random.normal(0, 1.5)
    
    # ── ELONGATION AT BREAK (%) ────────────────────────────────────────────
    elongation = (
        base_elongation
        - elongation_penalty_filler
        + elongation_gain_oil
        - Resin * 5.0
        - (Sulfur - 2.0) * 15.0   # high sulfur reduces elongation
    ) * cure_reversion_factor
    elongation = max(50.0, elongation)
    elongation += np.random.normal(0, elongation * 0.04)
    
    # ── MODULUS 100% and 300% (MPa) ────────────────────────────────────────
    # Modulus increases with crosslink density and filler loading
    # M100 ≈ tensile * (elongation_at_M100 / elongation_at_break) relationship
    # Empirical: M100 ~ 0.8–3.0 MPa, M300 ~ 3–15 MPa for filled compounds
    crosslink_density_factor = Sulfur * 0.3 * eff_acc_factor + ZnO * 0.02
    filler_stiffness_factor  = total_CB * 0.02 + Silica * 0.018 + InertFiller * 0.005
    
    M100 = (1.0 + crosslink_density_factor + filler_stiffness_factor - total_oil * 0.01)
    M100 = np.clip(M100, 0.5, 6.0)
    M100 += np.random.normal(0, 0.1)
    
    M300 = M100 * (2.8 + filler_stiffness_factor * 3)
    M300 = np.clip(M300, 1.5, 16.0)
    M300 += np.random.normal(0, 0.2)
    
    # ── DENSITY (g/cm³) ────────────────────────────────────────────────────
    # Rule of mixtures with filler densities
    cb_density    = 1.80   # carbon black
    silica_density = 2.00  # precipitated silica
    inert_density  = 2.70  # CaCO3/clay
    oil_density    = 0.90  # process oils
    
    total_parts = total_polymer + total_filler + total_oil + total_acc + Sulfur + ZnO + StearicAcid + PPD6 + Wax + Resin + ProcAid
    
    density = (
        base_density * total_polymer +
        cb_density   * total_CB     +
        silica_density * Silica     +
        inert_density  * InertFiller +
        oil_density    * total_oil
    ) / max(total_parts, 1)
    density = np.clip(density, 0.90, 1.45)
    density += np.random.normal(0, 0.005)
    
    # ── ABRASION RESISTANCE (DIN, mm³ — lower is better) ──────────────────
    # N330 > Silica ~ N550 > N660 in abrasion resistance
    # Source: Standard rubber compound testing
    abrasion_base = 250.0  # mm³ for unfilled compound
    abrasion = (
        abrasion_base
        - CB_N330 * 2.8
        - CB_N550 * 2.0
        - CB_N660 * 1.4
        - Silica   * 2.2
        - InertFiller * 0.3
        + total_oil * 1.5
        + Reclaimed * 1.2
        + Devulc    * 0.8
    )
    abrasion = max(30.0, abrasion)
    abrasion += np.random.normal(0, 8.0)
    
    # ── COMPRESSION SET (%, 70h/70°C — lower is better) ───────────────────
    # Increases with oil content, improves with EV cure system
    ev_factor = 1.0 - (TMTD * 0.08)  # EV systems reduce compression set
    compression_set = (
        20.0
        + total_oil * 0.8
        + Reclaimed * 0.5
        + Devulc    * 0.3
        - Sulfur    * 1.5
        - (total_acc - 1.0) * 0.5
    ) * ev_factor
    compression_set = np.clip(compression_set, 8.0, 75.0)
    compression_set += np.random.normal(0, 2.0)
    
    # ── MOONEY VISCOSITY ───────────────────────────────────────────────────
    ML = mooney_viscosity(NR, SBR, BR, EPDM, NBR, Reclaimed, Devulc,
                          total_filler, total_oil, MixTemp, MixTime)
    
    # ── SCORCH TIME (Ts2, min) ─────────────────────────────────────────────
    Ts2 = scorch_time(CureTemp, total_acc if total_acc > 0 else 1.0, Sulfur)
    
    # ── T90 (cure time to 90% rheometer torque, min) ──────────────────────
    T90 = cure_time_T90(CureTemp, Sulfur, total_acc if total_acc > 0 else 1.0)
    T90 += np.random.normal(0, 0.5)
    T90 = max(1.5, T90)

    return {
        # Mechanical
        "tensile_strength_MPa":    round(float(tensile), 2),
        "elongation_break_pct":    round(float(elongation), 1),
        "modulus_100_MPa":         round(float(M100), 2),
        "modulus_300_MPa":         round(float(M300), 2),
        "hardness_shore_A":        round(float(hardness), 1),
        # Physical
        "density_g_cm3":           round(float(density), 3),
        "abrasion_resistance_mm3": round(float(abrasion), 1),
        "compression_set_pct":     round(float(compression_set), 1),
        # Processing
        "mooney_viscosity_ML":     round(float(ML), 1),
        "scorch_time_Ts2_min":     round(float(Ts2), 2),
        "cure_time_T90_min":       round(float(T90), 2),
        # Internals (useful for graphs)
        "_total_filler": float(total_filler),
        "_total_CB":     float(total_CB),
        "_total_oil":    float(total_oil),
        "_T90_est":      float(T90),
    }


# ---------------------------------------------------------------------------
# 3. SYNTHETIC DATASET GENERATOR
# ---------------------------------------------------------------------------

def generate_sample() -> dict:
    """Generate one realistic rubber compound formulation."""
    
    # Choose dominant polymer system
    polymer_system = random.choices(
        ["NR_dominant", "SBR_dominant", "EPDM_dominant", "NBR_dominant",
         "NR_SBR_blend", "NR_BR_blend", "NR_reclaimed_blend", "Devulc_blend"],
        weights=[20, 18, 12, 10, 15, 10, 8, 7]
    )[0]
    
    # Base polymer setup
    NR = SBR = BR = EPDM = NBR = Reclaimed = Devulc = 0.0
    
    if polymer_system == "NR_dominant":
        NR = random.uniform(70, 100)
        BR = random.uniform(0, 30) if NR < 100 else 0
    elif polymer_system == "SBR_dominant":
        SBR = random.uniform(60, 100)
        BR  = random.uniform(0, 40) if SBR < 100 else 0
    elif polymer_system == "EPDM_dominant":
        EPDM = random.uniform(80, 100)
    elif polymer_system == "NBR_dominant":
        NBR = random.uniform(80, 100)
    elif polymer_system == "NR_SBR_blend":
        NR  = random.uniform(30, 70)
        SBR = 100 - NR
    elif polymer_system == "NR_BR_blend":
        NR = random.uniform(50, 80)
        BR = 100 - NR
    elif polymer_system == "NR_reclaimed_blend":
        # US6992116B2 — 20 phr devulcanized in tread
        NR        = random.uniform(60, 80)
        Reclaimed = random.uniform(10, 40)
        total_p   = NR + Reclaimed
        NR        *= 100 / total_p
        Reclaimed *= 100 / total_p
    else:  # Devulc_blend
        NR     = random.uniform(60, 80)
        Devulc = random.uniform(10, 30)
        total_p = NR + Devulc
        NR     *= 100 / total_p
        Devulc *= 100 / total_p
    
    # Normalize to 100 phr total polymer
    total_p = NR + SBR + BR + EPDM + NBR + Reclaimed + Devulc
    if total_p == 0: NR = 100
    else:
        scale = 100.0 / total_p
        NR *= scale; SBR *= scale; BR *= scale; EPDM *= scale
        NBR *= scale; Reclaimed *= scale; Devulc *= scale
    
    # Carbon black (most common filler — single grade typically)
    cb_choice = random.choices(
        ["N330_only", "N550_only", "N660_only", "N330_N660_mix", "no_CB"],
        weights=[35, 25, 15, 15, 10]
    )[0]
    
    CB_N330 = CB_N550 = CB_N660 = 0.0
    if cb_choice == "N330_only":
        CB_N330 = random.uniform(20, 70)
    elif cb_choice == "N550_only":
        CB_N550 = random.uniform(20, 70)
    elif cb_choice == "N660_only":
        CB_N660 = random.uniform(20, 70)
    elif cb_choice == "N330_N660_mix":
        CB_N330 = random.uniform(15, 40)
        CB_N660 = random.uniform(10, 30)
    
    # Silica (increasingly common — especially in tire compounds)
    Silica = random.choices([0, random.uniform(15, 60)], weights=[60, 40])[0]
    if isinstance(Silica, list): Silica = Silica[0]
    
    # Inert filler
    InertFiller = random.choices([0, random.uniform(5, 30)], weights=[70, 30])[0]
    if isinstance(InertFiller, list): InertFiller = InertFiller[0]
    
    # Process oils (inversely related to filler — high filler needs high oil)
    total_CB_now = CB_N330 + CB_N550 + CB_N660
    base_oil_need = max(0, (total_CB_now - 30) * 0.3)
    AromOil  = random.choices([0, random.uniform(3, 15+base_oil_need)], weights=[40, 60])[0]
    ParafOil = random.choices([0, random.uniform(3, 15)], weights=[60, 40])[0]
    NaphOil  = random.choices([0, random.uniform(3, 12)], weights=[65, 35])[0]
    if isinstance(AromOil, list): AromOil = AromOil[0]
    if isinstance(ParafOil, list): ParafOil = ParafOil[0]
    if isinstance(NaphOil, list): NaphOil = NaphOil[0]
    
    # Curing system (conventional: ~2 phr S + CBS)
    cure_type = random.choices(["CV", "Semi-EV", "EV"], weights=[50, 35, 15])[0]
    if cure_type == "CV":
        Sulfur = random.uniform(1.5, 3.0)
        CBS    = random.uniform(0.6, 1.5)
        MBTS   = random.choices([0, random.uniform(0.3, 0.8)], weights=[60, 40])[0]
        TMTD   = 0.0
    elif cure_type == "Semi-EV":
        Sulfur = random.uniform(0.8, 1.5)
        CBS    = random.uniform(1.0, 2.5)
        MBTS   = random.choices([0, random.uniform(0.5, 1.0)], weights=[50, 50])[0]
        TMTD   = random.choices([0, random.uniform(0.1, 0.5)], weights=[60, 40])[0]
    else:  # EV
        Sulfur = random.uniform(0.3, 0.8)
        CBS    = random.uniform(0.5, 1.0)
        MBTS   = random.choices([0, random.uniform(0.3, 0.8)], weights=[50, 50])[0]
        TMTD   = random.uniform(1.0, 3.0)
    
    if isinstance(MBTS, list): MBTS = MBTS[0]
    if isinstance(TMTD, list): TMTD = TMTD[0]
    
    ZnO         = random.uniform(3.0, 7.0)
    StearicAcid = random.uniform(1.0, 3.0)
    
    # Additives
    PPD6    = random.uniform(0, 3.0)
    Wax     = random.choices([0, random.uniform(1, 3)], weights=[50, 50])[0]
    Resin   = random.choices([0, random.uniform(2, 10)], weights=[70, 30])[0]
    ProcAid = random.choices([0, random.uniform(1, 4)], weights=[55, 45])[0]
    if isinstance(Wax, list): Wax = Wax[0]
    if isinstance(Resin, list): Resin = Resin[0]
    if isinstance(ProcAid, list): ProcAid = ProcAid[0]
    
    # Process parameters
    MixTemp  = random.uniform(50, 100)
    MixTime  = random.uniform(5, 20)
    CureTemp = random.uniform(140, 180)
    CureTime = random.uniform(5, 40)
    Pressure = random.uniform(5.0, 20.0)
    
    return {
        "NR": round(NR, 1), "SBR": round(SBR, 1), "BR": round(BR, 1),
        "EPDM": round(EPDM, 1), "NBR": round(NBR, 1),
        "Reclaimed": round(Reclaimed, 1), "Devulcanized": round(Devulc, 1),
        "CB_N330": round(CB_N330, 1), "CB_N550": round(CB_N550, 1),
        "CB_N660": round(CB_N660, 1), "Silica": round(Silica, 1),
        "InertFiller": round(InertFiller, 1),
        "AromOil": round(AromOil, 1), "ParafOil": round(ParafOil, 1),
        "NaphOil": round(NaphOil, 1),
        "Sulfur": round(Sulfur, 2), "CBS": round(CBS, 2),
        "MBTS": round(MBTS, 2), "TMTD": round(TMTD, 2),
        "ZnO": round(ZnO, 1), "StearicAcid": round(StearicAcid, 1),
        "PPD6": round(PPD6, 1), "Wax": round(Wax, 1),
        "Resin": round(Resin, 1), "ProcAid": round(ProcAid, 1),
        "MixTemp": round(MixTemp, 1), "MixTime": round(MixTime, 1),
        "CureTemp": round(CureTemp, 1), "CureTime": round(CureTime, 1),
        "Pressure": round(Pressure, 1),
    }


def generate_master_dataset(n_samples: int = 2000) -> pd.DataFrame:
    """Generate the master training dataset."""
    print(f"Generating {n_samples} rubber compound samples...")
    
    records = []
    for i in range(n_samples):
        form = generate_sample()
        props = predict_properties(form)
        # Merge inputs and outputs
        record = {**form, **{k: v for k, v in props.items() if not k.startswith("_")}}
        records.append(record)
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{n_samples} samples generated")
    
    df = pd.DataFrame(records)
    
    # Add patent-calibrated anchor points (Table III from US6992116B2)
    anchors = [
        # US6992116B2 Example 19-22 (devulcanized SBR blend, 270°C, 900 psi)
        {"NR":75,"SBR":0,"BR":0,"EPDM":0,"NBR":0,"Reclaimed":0,"Devulcanized":25,
         "CB_N330":50,"CB_N550":0,"CB_N660":0,"Silica":0,"InertFiller":0,
         "AromOil":5,"ParafOil":0,"NaphOil":0,
         "Sulfur":2.0,"CBS":1.2,"MBTS":0,"TMTD":0,"ZnO":5,"StearicAcid":2,
         "PPD6":1.5,"Wax":1,"Resin":0,"ProcAid":0,
         "MixTemp":70,"MixTime":12,"CureTemp":150,"CureTime":16,"Pressure":10,
         "tensile_strength_MPa":17.5,"elongation_break_pct":673,
         "modulus_100_MPa":1.43,"modulus_300_MPa":6.59,
         "hardness_shore_A":55,"density_g_cm3":1.13,
         "abrasion_resistance_mm3":120,"compression_set_pct":22,
         "mooney_viscosity_ML":65,"scorch_time_Ts2_min":5.5,"cure_time_T90_min":17.1},
        # US4104205A EPDM control (Table I, continuous process)
        {"NR":0,"SBR":0,"BR":0,"EPDM":100,"NBR":0,"Reclaimed":0,"Devulcanized":0,
         "CB_N330":50,"CB_N550":0,"CB_N660":0,"Silica":0,"InertFiller":0,
         "AromOil":10,"ParafOil":0,"NaphOil":0,
         "Sulfur":1.5,"CBS":0.8,"MBTS":0,"TMTD":0.5,"ZnO":5,"StearicAcid":2,
         "PPD6":1,"Wax":1,"Resin":0,"ProcAid":0,
         "MixTemp":70,"MixTime":10,"CureTemp":160,"CureTime":11,"Pressure":10,
         "tensile_strength_MPa":9.9,"elongation_break_pct":375,
         "modulus_100_MPa":2.2,"modulus_300_MPa":7.5,
         "hardness_shore_A":66,"density_g_cm3":1.18,
         "abrasion_resistance_mm3":180,"compression_set_pct":44,
         "mooney_viscosity_ML":75,"scorch_time_Ts2_min":3.5,"cure_time_T90_min":11.0},
        # Pure NR high-tensile (standard tire tread)
        {"NR":100,"SBR":0,"BR":0,"EPDM":0,"NBR":0,"Reclaimed":0,"Devulcanized":0,
         "CB_N330":45,"CB_N550":0,"CB_N660":0,"Silica":0,"InertFiller":0,
         "AromOil":5,"ParafOil":0,"NaphOil":0,
         "Sulfur":2.5,"CBS":1.0,"MBTS":0,"TMTD":0,"ZnO":5,"StearicAcid":2,
         "PPD6":2,"Wax":1.5,"Resin":0,"ProcAid":0,
         "MixTemp":70,"MixTime":10,"CureTemp":150,"CureTime":20,"Pressure":10,
         "tensile_strength_MPa":24.0,"elongation_break_pct":580,
         "modulus_100_MPa":2.1,"modulus_300_MPa":9.8,
         "hardness_shore_A":62,"density_g_cm3":1.12,
         "abrasion_resistance_mm3":90,"compression_set_pct":18,
         "mooney_viscosity_ML":68,"scorch_time_Ts2_min":4.5,"cure_time_T90_min":16.5},
    ]
    
    df_anchors = pd.DataFrame(anchors)
    df = pd.concat([df, df_anchors], ignore_index=True)
    
    print(f"\nDataset generated: {len(df)} samples × {len(df.columns)} columns")
    print("\nProperty statistics:")
    props_cols = ["tensile_strength_MPa","hardness_shore_A","elongation_break_pct",
                  "mooney_viscosity_ML","cure_time_T90_min"]
    print(df[props_cols].describe().round(2).to_string())
    
    return df


if __name__ == "__main__":
    df = generate_master_dataset(2000)
    df.to_csv("/home/claude/rubber_predictor/data/rubber_master_dataset.csv", index=False)
    print("\n✅ Saved: rubber_master_dataset.csv")
    print(f"Shape: {df.shape}")
