"""
============================================================
RUBBER FORMULATION PREDICTOR — ML MODEL TRAINER
Inrubb Engineered Polymers
============================================================
Trains Random Forest and XGBoost regression models on the
master dataset. Saves trained models to disk for API use.

Architecture follows:
 - Lubura ANN study (Softplus, 2 hidden layers, 20 neurons)
 - 1,128-batch ANN study — 3.23% MAPE target
 - Random Forest (scikit-learn) as primary model
 - XGBoost as upgrade option
============================================================
"""

import os
import sys
import json
import pickle
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

try:
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.preprocessing import StandardScaler, RobustScaler
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                                  r2_score, mean_absolute_percentage_error)
    from sklearn.impute import SimpleImputer
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("scikit-learn not installed. Run: pip install scikit-learn")

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# ─────────────────────────────────────────────────────────
# FEATURE & TARGET COLUMN DEFINITIONS
# ─────────────────────────────────────────────────────────

FEATURE_COLUMNS = [
    "NR_phr", "SBR_phr", "BR_phr", "EPDM_phr", "NBR_phr",
    "Reclaimed_phr", "Devulcanized_phr",
    "CB_N330_phr", "CB_N550_phr", "CB_N660_phr", "Silica_phr", "Clay_CaCO3_phr",
    "Aromatic_Oil_phr", "Paraffinic_Oil_phr", "Naphthenic_Oil_phr",
    "Sulfur_phr", "CBS_phr", "MBTS_phr", "TMTD_phr",
    "ZnO_phr", "Stearic_Acid_phr",
    "Antioxidant_6PPD_phr", "Wax_phr", "Resin_phr", "Processing_Aid_phr",
    "Mix_Temp_C", "Mix_Time_min", "Cure_Temp_C", "Cure_Time_min", "Pressure_MPa",
]

TARGET_COLUMNS = [
    "Tensile_MPa",
    "Elongation_pct",
    "Modulus_100_MPa",
    "Modulus_300_MPa",
    "Hardness_ShoreA",
    "Density_gcm3",
    "Abrasion_mm3",
    "Compression_Set_pct",
    "Mooney_Viscosity_MU",
    "Scorch_Time_min",
    "Cure_T90_min",
]

# ─────────────────────────────────────────────────────────
# ENGINEERED FEATURES
# These derived features improve model accuracy significantly
# ─────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features from raw inputs.
    Improves model accuracy by encoding domain knowledge.
    """
    df = df.copy()

    # Total polymer content
    df["total_rubber_phr"] = (df["NR_phr"] + df["SBR_phr"] + df["BR_phr"] +
                               df["EPDM_phr"] + df["NBR_phr"] +
                               df["Reclaimed_phr"] + df["Devulcanized_phr"])

    # Fraction of each polymer
    for col in ["NR_phr","SBR_phr","BR_phr","EPDM_phr","NBR_phr",
                "Reclaimed_phr","Devulcanized_phr"]:
        df[f"{col}_frac"] = df[col] / (df["total_rubber_phr"] + 0.001)

    # Total filler
    df["total_filler_phr"] = (df["CB_N330_phr"] + df["CB_N550_phr"] +
                               df["CB_N660_phr"] + df["Silica_phr"] + df["Clay_CaCO3_phr"])

    # Total oil
    df["total_oil_phr"] = (df["Aromatic_Oil_phr"] + df["Paraffinic_Oil_phr"] +
                            df["Naphthenic_Oil_phr"])

    # Filler/rubber ratio (key reinforcement parameter)
    df["filler_rubber_ratio"] = df["total_filler_phr"] / (df["total_rubber_phr"] + 0.001)

    # Oil/rubber ratio
    df["oil_rubber_ratio"] = df["total_oil_phr"] / (df["total_rubber_phr"] + 0.001)

    # Total accelerator
    df["total_acc_phr"] = df["CBS_phr"] + df["MBTS_phr"] + df["TMTD_phr"]

    # Sulfur/accelerator ratio (crosslink density indicator)
    df["S_acc_ratio"] = df["Sulfur_phr"] / (df["total_acc_phr"] + 0.001)

    # Guth-Gold volume fraction approximation
    avg_filler_density = 1.85
    df["phi_filler"] = (df["total_filler_phr"] * avg_filler_density /
                         (df["total_rubber_phr"] + df["total_filler_phr"] * avg_filler_density + 0.001))
    df["guth_gold"] = 1 + 2.5 * df["phi_filler"] + 14.1 * df["phi_filler"] ** 2

    # Carbon black grade mix — weighted surface area index
    # N330: 80 m²/g, N550: 42, N660: 35, Silica: 175
    df["cb_sa_index"] = (df["CB_N330_phr"] * 80 + df["CB_N550_phr"] * 42 +
                          df["CB_N660_phr"] * 35 + df["Silica_phr"] * 175) / \
                         (df["total_filler_phr"] + 0.001)

    # Cure temperature factor (Arrhenius proxy)
    import math
    def arr_factor(T_C):
        Ea = 83.5; R = 0.008314; T_ref = 423.15
        return math.exp((-Ea / R) * (1/(T_C + 273.15) - 1/T_ref))
    df["cure_rate_factor"] = df["Cure_Temp_C"].apply(arr_factor)

    # Effective cure index = rate * time
    df["cure_index"] = df["cure_rate_factor"] * df["Cure_Time_min"] * df["total_acc_phr"]

    # Reclaim + devulcanized fraction
    df["secondary_rubber_frac"] = ((df["Reclaimed_phr"] + df["Devulcanized_phr"]) /
                                    (df["total_rubber_phr"] + 0.001))

    # Natural rubber fraction (strain crystallization indicator)
    df["NR_frac"] = df["NR_phr"] / (df["total_rubber_phr"] + 0.001)

    # EPDM flag
    df["is_EPDM_dominant"] = (df["EPDM_phr"] > 50).astype(int)

    # NBR flag
    df["is_NBR_compound"] = (df["NBR_phr"] > 30).astype(int)

    return df


# ─────────────────────────────────────────────────────────
# MODEL CONFIGURATIONS
# ─────────────────────────────────────────────────────────

RF_CONFIG = {
    "n_estimators": 300,
    "max_depth": 12,
    "min_samples_split": 3,
    "min_samples_leaf": 2,
    "max_features": "sqrt",
    "random_state": 42,
    "n_jobs": -1,
    "oob_score": True,
}

XGB_CONFIG = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "min_child_weight": 3,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
}

GBM_CONFIG = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.08,
    "subsample": 0.8,
    "min_samples_split": 4,
    "random_state": 42,
}


# ─────────────────────────────────────────────────────────
# TRAINING PIPELINE
# ─────────────────────────────────────────────────────────

class RubberMLPipeline:
    """
    Complete ML training and inference pipeline.
    Trains separate model per target property for best accuracy.
    Alternatively uses MultiOutputRegressor for efficiency.
    """

    def __init__(self, model_type: str = "rf", per_target: bool = True):
        """
        model_type: "rf" (Random Forest) or "xgb" (XGBoost)
        per_target: Train separate model per output target
        """
        self.model_type = model_type
        self.per_target = per_target
        self.models = {}          # target → fitted model
        self.scaler = RobustScaler()
        self.imputer = SimpleImputer(strategy="median")
        self.feature_names = None
        self.metrics = {}
        self.is_fitted = False

    def _make_base_model(self):
        if self.model_type == "xgb" and XGBOOST_AVAILABLE:
            return XGBRegressor(**XGB_CONFIG)
        elif self.model_type == "gbm":
            return GradientBoostingRegressor(**GBM_CONFIG)
        else:
            return RandomForestRegressor(**RF_CONFIG)

    def fit(self, X: pd.DataFrame, y: pd.DataFrame, verbose: bool = True) -> None:
        """Train models on features X and targets y."""
        if verbose:
            print(f"\n{'='*60}")
            print(f"Training {self.model_type.upper()} Model — {len(X)} samples")
            print(f"Features: {X.shape[1]}  |  Targets: {y.shape[1]}")
            print(f"{'='*60}")

        self.feature_names = list(X.columns)

        # Impute and scale
        X_imp = self.imputer.fit_transform(X)
        X_scaled = self.scaler.fit_transform(X_imp)

        if self.per_target:
            # Train one model per target (better accuracy)
            for target in y.columns:
                y_t = y[target].values
                model = self._make_base_model()
                model.fit(X_scaled, y_t)
                self.models[target] = model

                # Evaluate on training set (in-bag)
                y_pred = model.predict(X_scaled)
                mae = mean_absolute_error(y_t, y_pred)
                mape = mean_absolute_percentage_error(y_t + 0.001, y_pred + 0.001) * 100
                r2  = r2_score(y_t, y_pred)
                self.metrics[target] = {"MAE": round(mae, 3),
                                         "MAPE_pct": round(mape, 2),
                                         "R2": round(r2, 4)}
                if verbose:
                    print(f"  {target:<25}: MAE={mae:.3f}, MAPE={mape:.1f}%, R²={r2:.4f}")
        else:
            model = MultiOutputRegressor(self._make_base_model(), n_jobs=-1)
            model.fit(X_scaled, y.values)
            self.models["multi"] = model

        self.is_fitted = True
        if verbose:
            print(f"\n✅ Training complete. {len(self.models)} model(s) fitted.")

    def predict(self, X: pd.DataFrame) -> dict:
        """Run inference. Returns dict of property → predicted value."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call .fit() first.")

        X_imp = self.imputer.transform(X)
        X_scaled = self.scaler.transform(X_imp)

        results = {}
        if self.per_target:
            for target, model in self.models.items():
                pred = model.predict(X_scaled)
                results[target] = float(pred[0]) if len(pred) == 1 else pred.tolist()
        else:
            preds = self.models["multi"].predict(X_scaled)
            for i, target in enumerate(TARGET_COLUMNS):
                results[target] = float(preds[0, i])

        return results

    def predict_with_uncertainty(self, X: pd.DataFrame) -> dict:
        """
        For RandomForest: predict with confidence intervals
        using per-tree predictions (ensemble uncertainty).
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted.")

        X_imp = self.imputer.transform(X)
        X_scaled = self.scaler.transform(X_imp)

        results = {}
        for target, model in self.models.items():
            if hasattr(model, "estimators_"):  # RandomForest
                tree_preds = np.array([t.predict(X_scaled) for t in model.estimators_])
                mean = float(np.mean(tree_preds))
                std  = float(np.std(tree_preds))
                results[target] = {
                    "mean": round(mean, 3),
                    "std":  round(std, 3),
                    "ci_low":  round(max(0, mean - 1.96 * std), 3),
                    "ci_high": round(mean + 1.96 * std, 3),
                }
            else:
                pred = float(model.predict(X_scaled)[0])
                results[target] = {"mean": pred, "std": None,
                                    "ci_low": None, "ci_high": None}
        return results

    def feature_importance(self) -> dict:
        """Return feature importances for each target model."""
        importances = {}
        for target, model in self.models.items():
            if hasattr(model, "feature_importances_"):
                fi = dict(zip(self.feature_names, model.feature_importances_))
                # Sort descending
                fi_sorted = dict(sorted(fi.items(), key=lambda x: x[1], reverse=True))
                importances[target] = fi_sorted
        return importances

    def cross_validate(self, X: pd.DataFrame, y: pd.DataFrame,
                        cv: int = 5) -> dict:
        """Run k-fold cross-validation. Returns CV metrics per target."""
        X_imp = self.imputer.fit_transform(X)
        X_scaled = self.scaler.fit_transform(X_imp)

        cv_results = {}
        for target in y.columns:
            model = self._make_base_model()
            scores = cross_val_score(model, X_scaled, y[target].values,
                                     cv=cv, scoring="r2", n_jobs=-1)
            cv_results[target] = {
                "cv_r2_mean": round(float(np.mean(scores)), 4),
                "cv_r2_std":  round(float(np.std(scores)), 4),
            }
            print(f"  {target:<25}: CV R² = {np.mean(scores):.4f} ± {np.std(scores):.4f}")
        return cv_results

    def save(self, path: str) -> None:
        """Serialize pipeline to disk."""
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"✅ Model saved to: {path}")

    @classmethod
    def load(cls, path: str) -> "RubberMLPipeline":
        """Load serialized pipeline from disk."""
        with open(path, "rb") as f:
            return pickle.load(f)


# ─────────────────────────────────────────────────────────
# DATASET LOADER & AUGMENTATION
# ─────────────────────────────────────────────────────────

def load_dataset(csv_path: str) -> tuple:
    """Load, validate, and split the training dataset."""
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} samples, {df.shape[1]} columns")

    # Check required columns
    missing_feat = [c for c in FEATURE_COLUMNS if c not in df.columns]
    missing_targ = [c for c in TARGET_COLUMNS if c not in df.columns]
    if missing_feat:
        print(f"WARNING: Missing feature columns: {missing_feat}")
    if missing_targ:
        print(f"WARNING: Missing target columns: {missing_targ}")

    # Engineer features
    df = engineer_features(df)

    # Get extended feature list (original + engineered)
    engineered_cols = [c for c in df.columns if c not in FEATURE_COLUMNS +
                       TARGET_COLUMNS + ["sample_id", "application_type"]]
    all_features = FEATURE_COLUMNS + engineered_cols

    X = df[[c for c in all_features if c in df.columns]].fillna(0)
    y = df[[c for c in TARGET_COLUMNS if c in df.columns]].fillna(0)

    return X, y


def augment_data(X: pd.DataFrame, y: pd.DataFrame,
                  factor: int = 3, noise_pct: float = 0.02) -> tuple:
    """
    Data augmentation: add Gaussian noise to create synthetic samples.
    Reference: SMOTE / NNI augmentation from master reference document.
    """
    X_aug = [X.copy()]
    y_aug = [y.copy()]

    for _ in range(factor - 1):
        X_noisy = X.copy()
        for col in X.columns:
            if X[col].std() > 0:
                noise = np.random.normal(0, noise_pct * X[col].std(), len(X))
                X_noisy[col] = (X[col] + noise).clip(lower=0)

        y_noisy = y.copy()
        for col in y.columns:
            noise = np.random.normal(0, noise_pct * y[col].std(), len(y))
            y_noisy[col] = (y[col] + noise).clip(lower=0)

        X_aug.append(X_noisy)
        y_aug.append(y_noisy)

    return pd.concat(X_aug, ignore_index=True), pd.concat(y_aug, ignore_index=True)


# ─────────────────────────────────────────────────────────
# MAIN TRAINING SCRIPT
# ─────────────────────────────────────────────────────────

def train_and_save_models(data_path: str, output_dir: str) -> None:
    """Full training pipeline: load → augment → train → evaluate → save."""
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "="*60)
    print("RUBBER FORMULATION PREDICTOR — MODEL TRAINING")
    print("="*60)

    # Load dataset
    X, y = load_dataset(data_path)
    print(f"\nDataset shape: X={X.shape}, y={y.shape}")

    # Augment data (3x)
    print("\nAugmenting dataset (3x with 2% Gaussian noise)...")
    X_aug, y_aug = augment_data(X, y, factor=3, noise_pct=0.02)
    print(f"Augmented: X={X_aug.shape}, y={y_aug.shape}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_aug, y_aug, test_size=0.2, random_state=42)

    # ── Train Random Forest ──
    print("\n[1/2] Training Random Forest Regressor...")
    rf_pipeline = RubberMLPipeline(model_type="rf", per_target=True)
    rf_pipeline.fit(X_train, y_train, verbose=True)

    # Evaluate on test set
    print("\n  Test Set Evaluation (Random Forest):")
    test_metrics = {}
    for target in y_test.columns:
        X_t = X_test.copy()
        X_t_imp = rf_pipeline.imputer.transform(X_t)
        X_t_scaled = rf_pipeline.scaler.transform(X_t_imp)
        y_pred = rf_pipeline.models[target].predict(X_t_scaled)
        y_true = y_test[target].values
        mae  = mean_absolute_error(y_true, y_pred)
        mape = mean_absolute_percentage_error(y_true + 0.001, y_pred + 0.001) * 100
        r2   = r2_score(y_true, y_pred)
        test_metrics[target] = {"test_MAE": round(mae, 3),
                                 "test_MAPE_pct": round(mape, 2),
                                 "test_R2": round(r2, 4)}
        print(f"    {target:<25}: MAE={mae:.3f}, MAPE={mape:.1f}%, R²={r2:.4f}")

    rf_pipeline.save(os.path.join(output_dir, "rf_model.pkl"))

    # ── Train XGBoost if available ──
    if XGBOOST_AVAILABLE:
        print("\n[2/2] Training XGBoost Regressor...")
        xgb_pipeline = RubberMLPipeline(model_type="xgb", per_target=True)
        xgb_pipeline.fit(X_train, y_train, verbose=True)
        xgb_pipeline.save(os.path.join(output_dir, "xgb_model.pkl"))
    else:
        print("\n[2/2] XGBoost not available. Training GBM fallback...")
        gbm_pipeline = RubberMLPipeline(model_type="gbm", per_target=True)
        gbm_pipeline.fit(X_train, y_train, verbose=True)
        gbm_pipeline.save(os.path.join(output_dir, "gbm_model.pkl"))

    # Save feature names and metrics
    meta = {
        "feature_columns": list(X.columns),
        "target_columns": TARGET_COLUMNS,
        "n_train_samples": len(X_aug),
        "test_metrics": test_metrics,
        "model_type": "random_forest",
    }
    with open(os.path.join(output_dir, "model_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "="*60)
    print("✅ All models trained and saved to:", output_dir)
    print("="*60)


# ─────────────────────────────────────────────────────────
# INFERENCE ADAPTER — connects ML model to prediction engine
# ─────────────────────────────────────────────────────────

class MLInferenceAdapter:
    """
    Wraps RubberMLPipeline for API use.
    Converts FormulationInput → feature vector → predictions.
    """

    def __init__(self, model_path: str):
        self.pipeline = RubberMLPipeline.load(model_path)

    def formulation_to_features(self, f) -> pd.DataFrame:
        """Convert FormulationInput dataclass to engineered feature DataFrame."""
        row = {
            "NR_phr": f.NR, "SBR_phr": f.SBR, "BR_phr": f.BR,
            "EPDM_phr": f.EPDM, "NBR_phr": f.NBR,
            "Reclaimed_phr": f.Reclaimed, "Devulcanized_phr": f.Devulcanized,
            "CB_N330_phr": f.CB_N330, "CB_N550_phr": f.CB_N550,
            "CB_N660_phr": f.CB_N660, "Silica_phr": f.Silica,
            "Clay_CaCO3_phr": f.Clay_CaCO3,
            "Aromatic_Oil_phr": f.Aromatic_Oil,
            "Paraffinic_Oil_phr": f.Paraffinic_Oil,
            "Naphthenic_Oil_phr": f.Naphthenic_Oil,
            "Sulfur_phr": f.Sulfur, "CBS_phr": f.CBS,
            "MBTS_phr": f.MBTS, "TMTD_phr": f.TMTD,
            "ZnO_phr": f.ZnO, "Stearic_Acid_phr": f.Stearic_Acid,
            "Antioxidant_6PPD_phr": f.Antioxidant_6PPD,
            "Wax_phr": f.Wax, "Resin_phr": f.Resin,
            "Processing_Aid_phr": f.Processing_Aid,
            "Mix_Temp_C": f.Mix_Temp_C, "Mix_Time_min": f.Mix_Time_min,
            "Cure_Temp_C": f.Cure_Temp_C, "Cure_Time_min": f.Cure_Time_min,
            "Pressure_MPa": f.Pressure_MPa,
        }
        df = pd.DataFrame([row])
        df = engineer_features(df)
        # Keep only features the model was trained on
        trained_features = self.pipeline.feature_names
        for col in trained_features:
            if col not in df.columns:
                df[col] = 0.0
        return df[trained_features]

    def predict(self, f) -> dict:
        X = self.formulation_to_features(f)
        return self.pipeline.predict(X)

    def predict_with_ci(self, f) -> dict:
        X = self.formulation_to_features(f)
        return self.pipeline.predict_with_uncertainty(X)


# ─────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    data_path   = os.path.join(os.path.dirname(__file__), "../data/master_training_dataset.csv")
    output_dir  = os.path.join(os.path.dirname(__file__), "../models/saved/")
    train_and_save_models(data_path, output_dir)
