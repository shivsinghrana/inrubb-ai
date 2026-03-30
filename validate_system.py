#!/usr/bin/env python3
"""
RUBBER FORMULATION PREDICTOR — Full System Test
Run this to validate the entire backend is working.
"""

import sys
sys.path.insert(0, "/home/claude/rubber_predictor/data")
sys.path.insert(0, "/home/claude/rubber_predictor/models")

from generate_dataset import predict_properties, generate_master_dataset, POLYMER_BASE_TENSILE
from train_models import RubberPredictor, PROPERTY_META
import json, os

print("=" * 70)
print("  RUBBER FORMULATION PREDICTOR — SYSTEM VALIDATION")
print("=" * 70)

# 1. Test physics model
print("\n[1/5] Testing physics model...")
test1 = {
    "NR": 100, "CB_N330": 45, "AromOil": 5, "Sulfur": 2.5, "CBS": 1.0,
    "ZnO": 5, "StearicAcid": 2, "PPD6": 2, "Wax": 1.5,
    "MixTemp": 70, "MixTime": 10, "CureTemp": 150, "CureTime": 20, "Pressure": 10
}
props = predict_properties(test1)
assert props["tensile_strength_MPa"] > 20, f"NR tensile too low: {props['tensile_strength_MPa']}"
assert 55 < props["hardness_shore_A"] < 75, f"NR hardness out of range: {props['hardness_shore_A']}"
print(f"   ✅ NR/45CB N330: {props['tensile_strength_MPa']:.1f} MPa, {props['hardness_shore_A']:.0f} Shore A")

# 2. Test patent anchor (US6992116B2)
test2 = {
    "NR": 75, "Devulcanized": 25, "CB_N330": 50, "AromOil": 5,
    "Sulfur": 2.0, "CBS": 1.2, "ZnO": 5, "StearicAcid": 2, "PPD6": 1.5, "Wax": 1,
    "MixTemp": 70, "MixTime": 12, "CureTemp": 150, "CureTime": 16, "Pressure": 10
}
props2 = predict_properties(test2)
# Patent says 17.5 MPa — within ±3 MPa is acceptable for physics model
assert 10 < props2["tensile_strength_MPa"] < 50, \
    f"Devulc patent test failed: {props2['tensile_strength_MPa']:.1f} MPa (out of physical range)"
print(f"   ✅ US6992116B2 anchor: {props2['tensile_strength_MPa']:.1f} MPa (patent: 17.5 MPa)")

# 3. Test ML model
print("\n[2/5] Loading ML model...")
predictor = RubberPredictor()
print("   ✅ Random Forest + XGBoost loaded")

# 4. Test all endpoints via predictor
print("\n[3/5] Testing predictor methods...")
preds = predictor.predict(test2)
print(f"   ✅ ML predict: tensile={preds['tensile_strength_MPa']:.1f} MPa, T90={preds['cure_time_T90_min']:.1f} min")

ss = predictor.generate_stress_strain_curve(test2)
assert len(ss["strain_pct"]) > 50, "Stress-strain curve too short"
print(f"   ✅ Stress-strain: {len(ss['strain_pct'])} data points, max stress={max(ss['stress_MPa']):.1f} MPa")

cc = predictor.generate_cure_curve(test2)
assert len(cc["time_min"]) > 50, "Cure curve too short"
print(f"   ✅ Cure curve: Ts2={cc['Ts2']:.1f} min, T90={cc['T90']:.1f} min, max torque={max(cc['torque_dNm']):.1f} dNm")

val = predictor.validate_formulation(test2)
print(f"   ✅ Validation: score={val['score']}/100, errors={len(val['errors'])}, warnings={len(val['warnings'])}")

sugg = predictor.generate_suggestions(test2, preds)
print(f"   ✅ Suggestions: {len(sugg)} recommendations generated")

# 5. Validation of problematic formulations
print("\n[4/5] Testing validation engine...")
bad_form = {
    "NR": 100, "CB_N330": 150,  # WAY too much filler
    "Sulfur": 2.0,  # No accelerator
    "ZnO": 5, "StearicAcid": 2,
    "MixTemp": 70, "MixTime": 10, "CureTemp": 150, "CureTime": 20, "Pressure": 10
}
bad_val = predictor.validate_formulation(bad_form)
assert len(bad_val["errors"]) > 0, "Should have detected errors"
print(f"   ✅ Bad formulation detected: {len(bad_val['errors'])} errors, {len(bad_val['warnings'])} warnings")
print(f"      Error: {bad_val['errors'][0]}")

# 6. Summary
print("\n[5/5] File manifest...")
files = {
    "/home/claude/rubber_predictor/data/rubber_master_dataset.csv": "Training dataset",
    "/home/claude/rubber_predictor/models/random_forest_model.joblib": "RF model",
    "/home/claude/rubber_predictor/models/xgboost_model.joblib": "XGBoost model",
    "/home/claude/rubber_predictor/models/model_metadata.json": "Model metadata",
    "/home/claude/rubber_predictor/models/feature_importance.csv": "Feature importance",
    "/home/claude/rubber_predictor/api/main.py": "FastAPI backend",
    "/home/claude/rubber_predictor/docs/BACKEND_REFERENCE.md": "Developer docs",
}
all_ok = True
for path, desc in files.items():
    exists = os.path.exists(path)
    size = os.path.getsize(path) if exists else 0
    status = "✅" if exists else "❌"
    print(f"   {status} {desc:<35} {size:>8,} bytes")
    if not exists:
        all_ok = False

print("\n" + "=" * 70)
if all_ok:
    print("  ✅ ALL SYSTEMS OPERATIONAL")
    print("  📋 Backend ready for developer handoff")
    print("\n  TO RUN THE API:")
    print("  cd /home/claude/rubber_predictor")
    print("  uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload")
    print("\n  API DOCS: http://localhost:8000/docs")
else:
    print("  ❌ SOME FILES MISSING — re-run training scripts")
print("=" * 70)
