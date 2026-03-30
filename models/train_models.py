"""
RUBBER FORMULATION PREDICTOR - ML MODEL TRAINER
"""
import numpy as np
import pandas as pd
import json, joblib, os
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.multioutput import MultiOutputRegressor

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

DATA_PATH  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/master_training_dataset.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved")
os.makedirs(OUTPUT_DIR, exist_ok=True)

INPUT_COLS = ["NR","SBR","BR","EPDM","NBR","Reclaimed","Devulcanized",
    "CB_N330","CB_N550","CB_N660","Silica","Clay_CaCO3",
    "Aromatic_Oil","Paraffinic_Oil","Naphthenic_Oil",
    "Sulfur","CBS","MBTS","TMTD","ZnO","Stearic_Acid",
    "Antioxidant_6PPD","Wax","Resin","Processing_Aid",
    "Mix_Temp","Mix_Time","Cure_Temp","Cure_Time","Pressure"]

TARGET_COLS = ["Tensile_MPa","Elongation_pct","Modulus_100","Modulus_300",
    "Hardness_ShoreA","Density","Abrasion_mm3","Compression_Set",
    "Mooney_Viscosity","Scorch_T5","Cure_T90"]

df = pd.read_csv(DATA_PATH)
X = df[INPUT_COLS].fillna(0).values
y = df[TARGET_COLS].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

models_config = {
    "random_forest": RandomForestRegressor(n_estimators=300, max_depth=20, 
        min_samples_split=4, min_samples_leaf=2, max_features="sqrt", n_jobs=-1, random_state=42),
}
if HAS_XGB:
    models_config["xgboost"] = XGBRegressor(n_estimators=300, max_depth=8, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=3, random_state=42, verbosity=0)
else:
    models_config["xgboost"] = GradientBoostingRegressor(n_estimators=200, max_depth=6, 
        learning_rate=0.08, random_state=42)

all_results = {}
for model_name, base_model in models_config.items():
    print(f"\nTraining {model_name}...")
    multi_model = MultiOutputRegressor(base_model, n_jobs=-1)
    pipeline = Pipeline([("scaler", StandardScaler()), ("model", multi_model)])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    metrics = {}
    print(f"  {'Target':<22} {'MAE':>8} {'R²':>8}")
    for i, t in enumerate(TARGET_COLS):
        mae = mean_absolute_error(y_test[:,i], y_pred[:,i])
        r2  = r2_score(y_test[:,i], y_pred[:,i])
        metrics[t] = {"mae": round(float(mae),3), "r2": round(float(r2),3)}
        print(f"  {t:<22} {mae:>8.3f} {r2:>8.3f}")
    avg_r2 = np.mean([v["r2"] for v in metrics.values()])
    print(f"  Avg R²: {avg_r2:.3f}")
    all_results[model_name] = metrics
    joblib.dump(pipeline, os.path.join(OUTPUT_DIR, f"{model_name}_pipeline.pkl"))
    print(f"  Saved {model_name}_pipeline.pkl")

json.dump({"input_cols": INPUT_COLS,"target_cols": TARGET_COLS,
    "available_models": list(models_config.keys()),"evaluation_metrics": all_results},
    open(os.path.join(OUTPUT_DIR,"model_metadata.json"),"w"), indent=2)
print("\n✅ All models trained and saved!")
