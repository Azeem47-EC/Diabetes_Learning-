"""Pima Indians Diabetes dataset loader, clinical feature engineering, and preprocessing X-ray."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass
class FeatureSpec:
    name: str
    label: str
    kind: str  # "numeric" or "derived"
    description: str
    min_val: float
    max_val: float
    step: float
    default: float
    unit: str = ""
    zero_as_missing: bool = False
    modifiable: bool = False
    clinical_ref: str = ""
    formula: str = ""


@dataclass
class DatasetBundle:
    dataset_id: str
    name: str
    kaggle_ref: str
    description: str
    target_name: str
    positive_label: str
    negative_label: str
    raw_feature_specs: list[FeatureSpec]
    feature_specs: list[FeatureSpec]  # raw + derived model features
    model_feature_names: list[str]
    presets: list[dict[str, Any]]
    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    imputation_values: dict[str, float]
    scaler_means: np.ndarray
    scaler_stds: np.ndarray
    raw_df_summary: dict[str, Any]

    def impute_raw_dict(self, raw_sample: dict[str, Any]) -> tuple[dict[str, float], dict[str, tuple[bool, str, float | None]]]:
        """Impute missing/physiological-zero values using training medians."""
        imputed: dict[str, float] = {}
        audit: dict[str, tuple[bool, str, float | None]] = {}

        for spec in self.raw_feature_specs:
            val = raw_sample.get(spec.name, spec.default)
            raw_num: float | None = None
            is_missing = val is None or val == ""
            if not is_missing:
                raw_num = float(val)
                if np.isnan(raw_num):
                    is_missing = True
                    raw_num = None
                elif spec.zero_as_missing and raw_num == 0.0:
                    is_missing = True

            if is_missing:
                imputed_val = float(self.imputation_values[spec.name])
                reason = (
                    "Physiological 0 treated as missing -> train median"
                    if (raw_num == 0.0 and spec.zero_as_missing)
                    else "Missing value -> train median"
                )
                audit[spec.name] = (True, reason, raw_num)
            else:
                imputed_val = float(raw_num)
                audit[spec.name] = (False, "", raw_num)

            imputed[spec.name] = imputed_val

        return imputed, audit

    @staticmethod
    def compute_derived_values(imputed_raw: dict[str, float]) -> dict[str, float]:
        """Compute clinical biomarkers from imputed measurements."""
        glucose = imputed_raw["Glucose"]
        insulin = imputed_raw["Insulin"]
        bmi = imputed_raw["BMI"]
        return {
            "HOMA_IR_Proxy": (glucose * insulin) / 405.0,
            "Metabolic_Load": (glucose * bmi) / 1000.0,
        }

    def transform_sample_with_trace(self, raw_sample: dict[str, Any]) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Transform one patient sample through Imputation -> Clinical Engineering -> Z-Score Scaling."""
        imputed_raw, audit = self.impute_raw_dict(raw_sample)
        derived = self.compute_derived_values(imputed_raw)
        combined = {**imputed_raw, **derived}

        steps: list[dict[str, Any]] = []
        scaled_vector: list[float] = []

        for idx, spec in enumerate(self.feature_specs):
            val = float(combined[spec.name])
            mean = float(self.scaler_means[idx])
            std = float(self.scaler_stds[idx])
            z_val = (val - mean) / std
            scaled_vector.append(z_val)

            if spec.kind == "derived":
                steps.append({
                    "feature": spec.name,
                    "label": spec.label,
                    "stage": "Engineered Clinical Index",
                    "raw_value": spec.formula,
                    "was_imputed": False,
                    "imputed_reason": "",
                    "imputed_value": round(val, 4),
                    "encoded_value": round(val, 4),
                    "mean": round(mean, 4),
                    "std": round(std, 4),
                    "scaled_value": round(z_val, 4),
                    "clinical_ref": spec.clinical_ref,
                })
            else:
                was_imp, reason, raw_num = audit[spec.name]
                steps.append({
                    "feature": spec.name,
                    "label": spec.label,
                    "stage": "Measured Input",
                    "raw_value": raw_num,
                    "was_imputed": was_imp,
                    "imputed_reason": reason,
                    "imputed_value": round(val, 4),
                    "encoded_value": round(val, 4),
                    "mean": round(mean, 4),
                    "std": round(std, 4),
                    "scaled_value": round(z_val, 4),
                    "clinical_ref": spec.clinical_ref,
                })

        return np.array(scaled_vector, dtype=np.float64), steps

    def to_raw_units(self, feature_idx: int, scaled_value: float) -> float:
        return float(scaled_value * self.scaler_stds[feature_idx] + self.scaler_means[feature_idx])

    def to_scaled_units(self, feature_idx: int, raw_value: float) -> float:
        return float((raw_value - self.scaler_means[feature_idx]) / self.scaler_stds[feature_idx])


def load_diabetes_dataset(test_size: float = 0.2, random_state: int = 42) -> DatasetBundle:
    df = pd.read_csv(DATA_DIR / "diabetes.csv")

    raw_specs = [
        FeatureSpec(
            name="Pregnancies",
            label="Pregnancies",
            kind="numeric",
            description="Number of prior pregnancies",
            min_val=0, max_val=17, step=1, default=2,
            modifiable=False,
            clinical_ref="Non-modifiable obstetric history",
        ),
        FeatureSpec(
            name="Glucose",
            label="Plasma Glucose",
            kind="numeric",
            description="2-hour OGTT plasma glucose concentration (mg/dL); 0s imputed with training median",
            min_val=44, max_val=200, step=1, default=120, unit="mg/dL",
            zero_as_missing=True, modifiable=True,
            clinical_ref="Normal < 140 | Prediabetes 140-199 mg/dL",
        ),
        FeatureSpec(
            name="BloodPressure",
            label="Blood Pressure",
            kind="numeric",
            description="Diastolic blood pressure (mm Hg); 0s imputed with training median",
            min_val=30, max_val=122, step=1, default=72, unit="mmHg",
            zero_as_missing=True, modifiable=True,
            clinical_ref="Normal diastolic < 80 mmHg",
        ),
        FeatureSpec(
            name="SkinThickness",
            label="Skin Thickness",
            kind="numeric",
            description="Triceps skin fold thickness (mm); 0s imputed with training median",
            min_val=7, max_val=99, step=1, default=29, unit="mm",
            zero_as_missing=True, modifiable=False,
            clinical_ref="Subcutaneous adiposity proxy",
        ),
        FeatureSpec(
            name="Insulin",
            label="Serum Insulin",
            kind="numeric",
            description="2-hour serum insulin (µU/mL); 0s imputed with training median",
            min_val=14, max_val=600, step=5, default=125, unit="µU/mL",
            zero_as_missing=True, modifiable=True,
            clinical_ref="Hyperinsulinemia indicator when elevated",
        ),
        FeatureSpec(
            name="BMI",
            label="BMI",
            kind="numeric",
            description="Body mass index (kg/m²); 0s imputed with training median",
            min_val=18, max_val=60, step=0.5, default=32.0, unit="kg/m²",
            zero_as_missing=True, modifiable=True,
            clinical_ref="Healthy 18.5-24.9 | Obese >= 30.0",
        ),
        FeatureSpec(
            name="DiabetesPedigreeFunction",
            label="Pedigree Score",
            kind="numeric",
            description="Genetic diabetes pedigree likelihood score",
            min_val=0.08, max_val=2.4, step=0.02, default=0.47,
            modifiable=False,
            clinical_ref="Familial genetic risk weight",
        ),
        FeatureSpec(
            name="Age",
            label="Age",
            kind="numeric",
            description="Patient age in years",
            min_val=21, max_val=81, step=1, default=33, unit="yrs",
            modifiable=False,
            clinical_ref="Non-modifiable demographic risk",
        ),
    ]

    derived_specs = [
        FeatureSpec(
            name="HOMA_IR_Proxy",
            label="HOMA-IR Index",
            kind="derived",
            description="Clinical insulin resistance proxy: (Glucose × Insulin) / 405",
            min_val=1.0, max_val=250.0, step=0.5, default=37.0,
            modifiable=False,
            formula="(Glucose × Insulin) / 405",
            clinical_ref="Insulin resistance rises sharply > 2.5 (fasting scale)",
        ),
        FeatureSpec(
            name="Metabolic_Load",
            label="Glycemic-BMI Load",
            kind="derived",
            description="Combined glycemic and adiposity burden: (Glucose × BMI) / 1000",
            min_val=1.0, max_val=12.0, step=0.1, default=3.84,
            modifiable=False,
            formula="(Glucose × BMI) / 1000",
            clinical_ref="Captures compounding BMI + Glucose risk",
        ),
    ]

    all_specs = [*raw_specs, *derived_specs]
    raw_names = [s.name for s in raw_specs]

    X_raw_df = df[raw_names].copy()
    y = df["Outcome"].astype(int).to_numpy()

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw_df, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train_raw = X_train_raw.reset_index(drop=True)
    X_test_raw = X_test_raw.reset_index(drop=True)

    imputation_values: dict[str, float] = {}
    missing_counts: dict[str, int] = {}

    X_train_clean = pd.DataFrame(index=X_train_raw.index)
    X_test_clean = pd.DataFrame(index=X_test_raw.index)

    for spec in raw_specs:
        col = spec.name
        tr_col = pd.to_numeric(X_train_raw[col], errors="coerce")
        te_col = pd.to_numeric(X_test_raw[col], errors="coerce")
        if spec.zero_as_missing:
            missing_counts[col] = int((df[col] == 0).sum() + df[col].isna().sum())
            tr_col = tr_col.replace(0, np.nan)
            te_col = te_col.replace(0, np.nan)
        else:
            missing_counts[col] = int(df[col].isna().sum())

        med = float(tr_col.median())
        imputation_values[col] = med
        X_train_clean[col] = tr_col.fillna(med).astype(float)
        X_test_clean[col] = te_col.fillna(med).astype(float)

    # Engineer clinical biomarkers on both splits
    for frame in (X_train_clean, X_test_clean):
        frame["HOMA_IR_Proxy"] = (frame["Glucose"] * frame["Insulin"]) / 405.0
        frame["Metabolic_Load"] = (frame["Glucose"] * frame["BMI"]) / 1000.0

    X_train_num = X_train_clean.to_numpy(dtype=np.float64)
    X_test_num = X_test_clean.to_numpy(dtype=np.float64)

    means = X_train_num.mean(axis=0)
    stds = X_train_num.std(axis=0)
    stds = np.where(stds < 1e-8, 1.0, stds)

    X_train_scaled = (X_train_num - means) / stds
    X_test_scaled = (X_test_num - means) / stds

    presets = [
        {
            "name": "High Metabolic Risk",
            "description": "Elevated glucose (168 mg/dL), high BMI (36.5), elevated insulin resistance",
            "values": {"Pregnancies": 6, "Glucose": 168, "BloodPressure": 78, "SkinThickness": 35, "Insulin": 190, "BMI": 36.5, "DiabetesPedigreeFunction": 0.72, "Age": 49},
        },
        {
            "name": "Healthy Baseline",
            "description": "Normal OGTT glucose (92 mg/dL), healthy BMI (23.5)",
            "values": {"Pregnancies": 1, "Glucose": 92, "BloodPressure": 68, "SkinThickness": 22, "Insulin": 85, "BMI": 23.5, "DiabetesPedigreeFunction": 0.25, "Age": 26},
        },
        {
            "name": "Borderline Prediabetic",
            "description": "Near decision boundary: moderate glucose (128 mg/dL) + elevated pedigree",
            "values": {"Pregnancies": 3, "Glucose": 128, "BloodPressure": 74, "SkinThickness": 30, "Insulin": 130, "BMI": 31.0, "DiabetesPedigreeFunction": 0.85, "Age": 36},
        },
        {
            "name": "Zero-Imputation Audit",
            "description": "Demonstrates physiological 0s in Glucose/Insulin/BMI cleaned via train medians",
            "values": {"Pregnancies": 2, "Glucose": 0, "BloodPressure": 0, "SkinThickness": 0, "Insulin": 0, "BMI": 30.5, "DiabetesPedigreeFunction": 0.55, "Age": 38},
        },
    ]

    return DatasetBundle(
        dataset_id="diabetes",
        name="Clinical Diabetes Risk (Pima Indians)",
        kaggle_ref="kaggle/uciml/pima-indians-diabetes-database (768 patients)",
        description="Clinical ML pipeline predicting Type-2 Diabetes onset with physiological zero-imputation, HOMA-IR insulin resistance indexing, counterfactual clinical recourse, and threshold calibration.",
        target_name="Outcome",
        positive_label="Diabetes Positive",
        negative_label="Diabetes Negative",
        raw_feature_specs=raw_specs,
        feature_specs=all_specs,
        model_feature_names=[s.name for s in all_specs],
        presets=presets,
        X_train_raw=X_train_clean,
        X_test_raw=X_test_clean,
        X_train=X_train_scaled,
        X_test=X_test_scaled,
        y_train=y_train,
        y_test=y_test,
        imputation_values=imputation_values,
        scaler_means=means,
        scaler_stds=stds,
        raw_df_summary={
            "total_rows": int(len(df)),
            "train_rows": int(len(y_train)),
            "test_rows": int(len(y_test)),
            "positive_rate": round(float(df["Outcome"].mean()), 4),
            "missing_counts": missing_counts,
            "sample_rows": df.head(8).to_dict(orient="records"),
        },
    )


def load_dataset(dataset_id: str = "diabetes") -> DatasetBundle:
    if dataset_id != "diabetes":
        raise ValueError(f"Unknown dataset '{dataset_id}'. This clinical studio uses 'diabetes'.")
    return load_diabetes_dataset()
