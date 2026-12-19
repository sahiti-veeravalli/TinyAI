"""
Dataset loaders and leakage-free tabular benchmarks for TinyAI.

Supports:
1. Optional loading of verified local CSV benchmark files (when placed in `data/`)
   with SHA-256 provenance tracking and leakage-free splitting/preprocessing.
2. Deterministic, leakage-free synthetic tabular benchmark generators matching the
   schema, class imbalance, split strategy, and cost asymmetry of:
   - Credit Card Fraud (30 continuous features, extreme imbalance, chronological split)
   - Census Income / Adult (mixed numerical/categorical, fairness sensitive attributes)
   - Home Credit Default Risk (20 credit-risk features, ~8% default rate, asymmetric cost)
   - Bank Marketing (16 features, ~11.7% conversion, chronological/stratified split)
"""

from dataclasses import dataclass
from typing import Tuple, Dict, Any, List, Optional
import hashlib
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler, RobustScaler


DATASET_PROVENANCE_SPECS: Dict[str, Dict[str, Any]] = {
    "credit_card_fraud": {
        "canonical_id": "credit_card_fraud",
        "paper_name": "Credit Card Fraud Detection",
        "reference_source": "ULB / Worldline European Cardholder Transactions [32]",
        "reference_version": "Kaggle / OpenML creditcard.csv (2013-09)",
        "reference_license": "DbCL v1.0",
        "download_url": "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
        "expected_local_file": "data/creditcard.csv",
        "target_definition": "Class == 1 indicates fraudulent cardholder transaction",
        "split_justification": "Chronological 70/15/15 split ordered by Time to reflect deployment temporal progression without future leakage",
        "preprocessing_notes": "RobustScaler on Time and Amount fitted strictly on training partition; zero leakage",
    },
    "census_income": {
        "canonical_id": "census_income",
        "paper_name": "Adult / Census Income",
        "reference_source": "UCI Machine Learning Repository Adult Extraction [33]",
        "reference_version": "UCI Adult (1996 extraction)",
        "reference_license": "CC BY 4.0",
        "download_url": "https://archive.ics.uci.edu/dataset/2/adult",
        "expected_local_file": "data/adult.csv",
        "target_definition": "income > 50K USD annual income binary indicator",
        "split_justification": "Stratified 70/15/15 split preserving class prevalence for independent cross-sectional census records",
        "preprocessing_notes": "Train-only median/mode imputation, ordinal categorical encoding, and StandardScaler on numerical features",
    },
    "home_credit": {
        "canonical_id": "home_credit",
        "paper_name": "Home Credit Default Risk",
        "reference_source": "Home Credit Group Kaggle Competition [34]",
        "reference_version": "Kaggle application_train.csv (2018)",
        "reference_license": "Kaggle Competition Rules / Research Use",
        "download_url": "https://www.kaggle.com/c/home-credit-default-risk",
        "expected_local_file": "data/home_credit.csv",
        "target_definition": "TARGET == 1 indicates payment difficulties / loan default",
        "split_justification": "Entity-grouped (by SK_ID_CURR when present) or stratified 70/15/15 split ensuring no entity crosses partitions",
        "preprocessing_notes": "Train-only imputation and StandardScaler; auxiliary table joins require explicit entity aggregation before split",
    },
    "default_credit": {
        "canonical_id": "default_credit",
        "paper_name": "Default of Credit Card Clients",
        "reference_source": "UCI Default of Credit Card Clients (Yeh & Lien, 2009; OpenML 42477)",
        "reference_version": "OpenML data_id=42477 (30,000 rows, 23 features)",
        "reference_license": "CC BY 4.0",
        "download_url": "https://www.openml.org/d/42477",
        "expected_local_file": "data/default_credit.csv",
        "target_definition": "y == 1 indicates default payment next month",
        "split_justification": "Stratified 70/15/15 split preserving ~22.1% default prevalence; identifier column 'id' dropped prior to modeling",
        "preprocessing_notes": "Train-only median/mode imputation and StandardScaler on numerical features; id dropped",
    },
    "bank_marketing": {
        "canonical_id": "bank_marketing",
        "paper_name": "Bank Marketing",
        "reference_source": "UCI Bank Marketing (Moro et al., 2014; OpenML 1461)",
        "reference_version": "OpenML data_id=1461 (bank-full, 45,211 rows)",
        "reference_license": "CC BY 4.0",
        "download_url": "https://www.openml.org/d/1461",
        "expected_local_file": "data/bank.csv",
        "target_definition": "Class == 2 indicates client term deposit subscription (remapped to 1; Class == 1 -> 0)",
        "split_justification": "Stratified 70/15/15 split preserving ~11.7% conversion prevalence; post-call leakage column V12 (duration) excluded",
        "preprocessing_notes": "V12 (call duration) dropped to prevent post-outcome leakage; train-only StandardScaler and ordinal encoding",
    },
}


@dataclass
class DatasetBundle:
    name: str
    description: str
    feature_names: List[str]
    target_name: str
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    categorical_indices: List[int]
    numerical_indices: List[int]
    cost_fn_ratio: float  # Cost of False Negative vs False Positive (e.g. missed fraud = 50x false alarm)
    sensitive_features: Optional[Dict[str, np.ndarray]] = None  # For fairness audit (e.g. sex, race)
    metadata: Optional[Dict[str, Any]] = None


def _compute_array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def build_dataset_provenance(dataset_id: str, bundle: DatasetBundle) -> Dict[str, Any]:
    """Builds complete auditable provenance metadata for a loaded DatasetBundle."""
    spec = DATASET_PROVENANCE_SPECS.get(dataset_id, {})
    meta = dict(bundle.metadata or {})
    is_real = meta.get("data_source") == "real_csv"
    y_all = np.concatenate([bundle.y_train, bundle.y_val, bundle.y_test])
    n_pos = int(np.sum(y_all == 1))
    n_neg = int(np.sum(y_all == 0))
    return {
        "dataset_id": dataset_id,
        "display_name": bundle.name,
        "data_source": meta.get("data_source", "synthetic_benchmark"),
        "is_synthetic": not is_real,
        "synthetic_disclaimer": (
            None
            if is_real
            else (
                "SYNTHETIC BENCHMARK GENERATOR: Original public CSV not present in data/; "
                "reproduces schema, imbalance, and split rules for verification only."
            )
        ),
        "reference_source": spec.get("reference_source", "Custom"),
        "reference_version": spec.get("reference_version", "Custom"),
        "reference_license": spec.get("reference_license", "Unknown"),
        "download_url": spec.get("download_url", ""),
        "expected_local_file": spec.get("expected_local_file", ""),
        "file_sha256": meta.get("file_sha256", "synthetic_deterministic"),
        "row_count": int(len(y_all)),
        "feature_count": int(bundle.X_train.shape[1]),
        "target_definition": spec.get("target_definition", bundle.target_name),
        "class_distribution": {
            "negative_0": n_neg,
            "positive_1": n_pos,
            "positive_rate": round(float(n_pos / max(len(y_all), 1)), 6),
            "train_positive_rate": round(float(np.mean(bundle.y_train)), 6),
            "val_positive_rate": round(float(np.mean(bundle.y_val)), 6),
            "test_positive_rate": round(float(np.mean(bundle.y_test)), 6),
        },
        "duplicate_rows_detected": int(meta.get("duplicate_rows", 0)),
        "missing_cells_detected": int(meta.get("missing_cells", 0)),
        "split_methodology": meta.get("split_strategy", "70_15_15"),
        "split_justification": spec.get("split_justification", ""),
        "preprocessing_decisions": spec.get("preprocessing_notes", ""),
        "split_counts": {
            "train": int(len(bundle.y_train)),
            "val": int(len(bundle.y_val)),
            "test": int(len(bundle.y_test)),
        },
        "split_fingerprint": meta.get("split_fingerprint", _compute_array_sha256(bundle.X_test)),
        "random_seed": meta.get("random_seed", 42),
        "leakage_free": bool(meta.get("leakage_free", True)),
    }


def _fit_transform_train_only(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    cols: List[int],
    scaler_cls: Any = StandardScaler,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fits scaler strictly on X_train[cols] and applies to train, val, and test splits."""
    X_tr = X_train.copy()
    X_va = X_val.copy()
    X_te = X_test.copy()
    if cols:
        scaler = scaler_cls()
        X_tr[:, cols] = scaler.fit_transform(X_tr[:, cols])
        X_va[:, cols] = scaler.transform(X_va[:, cols])
        X_te[:, cols] = scaler.transform(X_te[:, cols])
    return X_tr.astype(np.float32), X_va.astype(np.float32), X_te.astype(np.float32)


def generate_credit_card_fraud(n_samples: int = 10000, random_state: int = 42) -> DatasetBundle:
    """
    Generates a leakage-free credit card fraud detection benchmark.
    - 28 PCA-like features (V1-V28), Time, and Amount (30 continuous features)
    - ~1.5% fraud rate for statistically stable multi-seed evaluation
    - Cost asymmetry: Missed fraud (FN) = 50x false alarm (FP)
    - Chronological 70/15/15 split by Time before fitting RobustScaler on train only
    """
    rng = np.random.RandomState(random_state)
    fraud_rate = 0.015
    n_fraud = max(12, int(n_samples * fraud_rate))
    n_legit = n_samples - n_fraud

    v_legit = rng.normal(loc=0.0, scale=1.0, size=(n_legit, 28))
    amt_legit = np.exp(rng.normal(loc=3.2, scale=1.1, size=(n_legit, 1)))
    time_legit = np.sort(rng.uniform(0, 172800, size=(n_legit, 1)), axis=0)

    # Shifted & overlapping fraud manifold so PR-AUC, calibration, and pruning sensitivity are non-trivial
    v_fraud = rng.normal(loc=0.0, scale=1.2, size=(n_fraud, 28))
    v_fraud[:, 3] += rng.normal(2.2, 1.3, size=n_fraud)   # V4
    v_fraud[:, 10] += rng.normal(1.9, 1.2, size=n_fraud)  # V11
    v_fraud[:, 11] -= rng.normal(2.1, 1.3, size=n_fraud)  # V12
    v_fraud[:, 13] -= rng.normal(2.5, 1.4, size=n_fraud)  # V14
    v_fraud[:, 16] -= rng.normal(1.8, 1.3, size=n_fraud)  # V17
    amt_fraud = np.exp(rng.normal(loc=4.1, scale=1.4, size=(n_fraud, 1)))
    time_fraud = rng.uniform(0, 172800, size=(n_fraud, 1))

    X_legit = np.hstack([time_legit, v_legit, amt_legit])
    X_fraud = np.hstack([time_fraud, v_fraud, amt_fraud])
    y_legit = np.zeros(n_legit, dtype=np.int64)
    y_fraud = np.ones(n_fraud, dtype=np.int64)

    X_all = np.vstack([X_legit, X_fraud])
    y_all = np.concatenate([y_legit, y_fraud])

    # Chronological sort by Time (Feature 0) before splitting
    sort_idx = np.argsort(X_all[:, 0])
    X_all = X_all[sort_idx]
    y_all = y_all[sort_idx]

    n_train = int(0.70 * n_samples)
    n_val = int(0.15 * n_samples)

    X_train_raw, y_train = X_all[:n_train], y_all[:n_train]
    X_val_raw, y_val = X_all[n_train:n_train + n_val], y_all[n_train:n_train + n_val]
    X_test_raw, y_test = X_all[n_train + n_val:], y_all[n_train + n_val:]

    # Fit RobustScaler ONLY on training split
    X_train, X_val, X_test = _fit_transform_train_only(
        X_train_raw, X_val_raw, X_test_raw, cols=[0, 29], scaler_cls=RobustScaler
    )

    feature_names = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    return DatasetBundle(
        name="Credit Card Fraud",
        description="Cardholder transaction fraud benchmark with extreme class imbalance and 30 continuous features.",
        feature_names=feature_names,
        target_name="Class (Fraud=1)",
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        categorical_indices=[],
        numerical_indices=list(range(30)),
        cost_fn_ratio=50.0,
        metadata={
            "data_source": "synthetic_benchmark",
            "fraud_rate": float(np.mean(y_all)),
            "temporal_split": True,
            "split_strategy": "chronological_70_15_15",
            "random_seed": random_state,
            "leakage_free": True,
            "split_fingerprint": _compute_array_sha256(X_test),
        },
    )


def generate_census_income(n_samples: int = 10000, random_state: int = 42) -> DatasetBundle:
    """
    Generates a leakage-free Census Income / Adult dataset with demographic and financial features.
    Binary classification: Income > $50K.
    """
    rng = np.random.RandomState(random_state)

    age = rng.normal(38.5, 13.5, size=n_samples).clip(17, 85)
    education_num = rng.choice(
        np.arange(1, 17),
        size=n_samples,
        p=[0.01, 0.01, 0.02, 0.03, 0.04, 0.05, 0.05, 0.07, 0.32, 0.06, 0.05, 0.03, 0.16, 0.06, 0.02, 0.02],
    )
    hours_per_week = rng.normal(40.4, 12.3, size=n_samples).clip(1, 99)
    capital_gain = rng.choice([0, 2000, 5000, 10000, 25000], size=n_samples, p=[0.90, 0.04, 0.03, 0.02, 0.01])
    capital_loss = rng.choice([0, 1000, 1800, 2400], size=n_samples, p=[0.95, 0.02, 0.02, 0.01])

    workclass = rng.choice(np.arange(6), size=n_samples, p=[0.70, 0.10, 0.06, 0.05, 0.05, 0.04])
    occupation = rng.choice(np.arange(8), size=n_samples)
    marital_status = rng.choice(np.arange(5), size=n_samples, p=[0.45, 0.35, 0.12, 0.05, 0.03])

    sex = rng.choice([0, 1], size=n_samples, p=[0.33, 0.67])
    race = rng.choice([0, 1, 2], size=n_samples, p=[0.85, 0.10, 0.05])

    logits = (
        -3.8
        + 0.045 * (age - 35)
        + 0.32 * (education_num - 9)
        + 0.035 * (hours_per_week - 40)
        + 0.00018 * capital_gain
        + 0.00025 * capital_loss
        + 0.55 * (marital_status == 0)
        + 0.25 * sex
    )
    prob = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(0, 1, size=n_samples) < prob).astype(np.int64)

    feature_matrix = np.column_stack([
        age, education_num, hours_per_week, capital_gain, capital_loss,
        workclass, occupation, marital_status, sex, race,
    ])
    feature_names = [
        "Age", "EducationNum", "HoursPerWeek", "CapitalGain", "CapitalLoss",
        "Workclass", "Occupation", "MaritalStatus", "Sex", "Race",
    ]
    num_idx = [0, 1, 2, 3, 4]
    cat_idx = [5, 6, 7, 8, 9]

    # Split BEFORE scaling
    X_train_val, X_test_raw, y_train_val, y_test, sex_tv, sex_test = train_test_split(
        feature_matrix, y, sex, test_size=0.15, random_state=random_state, stratify=y
    )
    val_frac = 0.15 / 0.85
    X_train_raw, X_val_raw, y_train, y_val, _, _ = train_test_split(
        X_train_val, y_train_val, sex_tv, test_size=val_frac, random_state=random_state, stratify=y_train_val
    )

    X_train, X_val, X_test = _fit_transform_train_only(
        X_train_raw, X_val_raw, X_test_raw, cols=num_idx, scaler_cls=StandardScaler
    )

    return DatasetBundle(
        name="Census Income (Adult)",
        description="Demographic survey predicting >$50K income with 10 mixed features and fairness attributes.",
        feature_names=feature_names,
        target_name="Income >50K",
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        categorical_indices=cat_idx,
        numerical_indices=num_idx,
        cost_fn_ratio=1.0,
        sensitive_features={"Sex": sex_test},
        metadata={
            "data_source": "synthetic_benchmark",
            "base_rate": float(np.mean(y)),
            "split_strategy": "stratified_70_15_15",
            "random_seed": random_state,
            "leakage_free": True,
            "split_fingerprint": _compute_array_sha256(X_test),
        },
    )


def generate_home_credit(n_samples: int = 10000, random_state: int = 42) -> DatasetBundle:
    """
    Generates a leakage-free Home Credit Default Risk benchmark.
    - 20 financial & demographic features
    - ~8% default rate
    - Asymmetric loan loss cost ratio: FN default cost = 5x false refusal (FP)
    """
    rng = np.random.RandomState(random_state)
    default_rate = 0.080
    n_default = max(15, int(n_samples * default_rate))
    n_clean = n_samples - n_default

    ext_source_clean = rng.normal(0.62, 0.17, size=(n_clean, 3)).clip(0.01, 0.99)
    income_clean = rng.lognormal(11.5, 0.5, size=(n_clean, 1))
    credit_clean = income_clean * rng.uniform(2.5, 6.0, size=(n_clean, 1))
    annuity_clean = credit_clean / rng.uniform(15, 30, size=(n_clean, 1))
    days_birth_clean = -rng.uniform(7300, 23000, size=(n_clean, 1))
    days_employed_clean = -rng.uniform(365, 7000, size=(n_clean, 1))
    other_clean = rng.normal(0, 1, size=(n_clean, 12))

    X_clean = np.hstack([
        ext_source_clean, income_clean, credit_clean, annuity_clean,
        days_birth_clean, days_employed_clean, other_clean,
    ])
    y_clean = np.zeros(n_clean, dtype=np.int64)

    ext_source_def = rng.normal(0.42, 0.18, size=(n_default, 3)).clip(0.01, 0.99)
    income_def = rng.lognormal(11.2, 0.6, size=(n_default, 1))
    credit_def = income_def * rng.uniform(3.2, 8.0, size=(n_default, 1))
    annuity_def = credit_def / rng.uniform(12, 22, size=(n_default, 1))
    days_birth_def = -rng.uniform(7300, 18000, size=(n_default, 1))
    days_employed_def = -rng.uniform(100, 3000, size=(n_default, 1))
    other_def = rng.normal(0.3, 1.1, size=(n_default, 12))

    X_def = np.hstack([
        ext_source_def, income_def, credit_def, annuity_def,
        days_birth_def, days_employed_def, other_def,
    ])
    y_def = np.ones(n_default, dtype=np.int64)

    X_all = np.vstack([X_clean, X_def])
    y_all = np.concatenate([y_clean, y_def])

    feature_names = [
        "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
        "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
        "DAYS_BIRTH", "DAYS_EMPLOYED",
    ] + [f"CREDIT_RATIO_{i}" for i in range(1, 13)]

    # Split BEFORE scaling
    X_train_val, X_test_raw, y_train_val, y_test = train_test_split(
        X_all, y_all, test_size=0.15, random_state=random_state, stratify=y_all
    )
    val_frac = 0.15 / 0.85
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_frac, random_state=random_state, stratify=y_train_val
    )

    X_train, X_val, X_test = _fit_transform_train_only(
        X_train_raw, X_val_raw, X_test_raw, cols=list(range(20)), scaler_cls=StandardScaler
    )

    return DatasetBundle(
        name="Home Credit Default Risk",
        description="Retail credit underwriting with 20 debt & behavioral indicators and 5x risk cost asymmetry.",
        feature_names=feature_names,
        target_name="TARGET (Default=1)",
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        categorical_indices=[],
        numerical_indices=list(range(20)),
        cost_fn_ratio=5.0,
        metadata={
            "data_source": "synthetic_benchmark",
            "default_rate": float(np.mean(y_all)),
            "split_strategy": "stratified_70_15_15",
            "random_seed": random_state,
            "leakage_free": True,
            "split_fingerprint": _compute_array_sha256(X_test),
        },
    )


def generate_bank_marketing(n_samples: int = 8000, random_state: int = 42) -> DatasetBundle:
    """
    Generates a leakage-free Bank Marketing benchmark (telemarketing term deposit conversion).
    16 features, ~11.7% conversion, chronological 70/15/15 split.
    """
    rng = np.random.RandomState(random_state)
    n_features = 16
    X = rng.normal(0, 1, size=(n_samples, n_features))
    # Non-linear interaction + linear drivers
    logits = (
        -2.35
        + 1.15 * X[:, 0]
        + 0.65 * X[:, 1]
        - 0.45 * np.abs(X[:, 2])
        + 0.35 * X[:, 3]
        + 0.25 * (X[:, 0] * X[:, 4])
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(0, 1, size=n_samples) < probs).astype(np.int64)

    feature_names = [f"BankFeat_{i}" for i in range(n_features)]

    # Chronological order split (70/15/15) before fitting StandardScaler on train only
    n_train = int(0.70 * n_samples)
    n_val = int(0.15 * n_samples)

    X_train_raw, y_train = X[:n_train], y[:n_train]
    X_val_raw, y_val = X[n_train:n_train + n_val], y[n_train:n_train + n_val]
    X_test_raw, y_test = X[n_train + n_val:], y[n_train + n_val:]

    X_train, X_val, X_test = _fit_transform_train_only(
        X_train_raw, X_val_raw, X_test_raw, cols=list(range(n_features)), scaler_cls=StandardScaler
    )

    return DatasetBundle(
        name="Bank Marketing (OpenML)",
        description="Direct marketing campaign response prediction across 16 client engagement signals.",
        feature_names=feature_names,
        target_name="Deposit (Yes=1)",
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        categorical_indices=[],
        numerical_indices=list(range(n_features)),
        cost_fn_ratio=2.0,
        metadata={
            "data_source": "synthetic_benchmark",
            "conversion_rate": float(np.mean(y)),
            "temporal_split": True,
            "split_strategy": "chronological_70_15_15",
            "random_seed": random_state,
            "leakage_free": True,
            "split_fingerprint": _compute_array_sha256(X_test),
        },
    )


def _try_load_real_csv(
    dataset_id: str,
    data_dir: Optional[str],
    random_state: int,
    max_rows: Optional[int] = None,
) -> Optional[DatasetBundle]:
    """
    Loads a verified real dataset CSV from `data_dir` if present, applying strict
    leakage-free splitting and train-only preprocessing.
    """
    if not data_dir or not os.path.isdir(data_dir):
        return None

    file_map = {
        "credit_card_fraud": ("creditcard.csv", "Class", 50.0, "Time", "Credit Card Fraud"),
        "census_income": ("adult.csv", "class", 1.0, None, "Census Income (Adult)"),
        "home_credit": ("home_credit.csv", "TARGET", 5.0, None, "Home Credit Default Risk"),
        "default_credit": ("default_credit.csv", "y", 5.0, None, "Default of Credit Card Clients"),
        "bank_marketing": ("bank.csv", "Class", 2.0, None, "Bank Marketing (UCI)"),
    }
    if dataset_id not in file_map:
        return None
    fname, default_target, cost_ratio, time_col, display_name = file_map[dataset_id]
    csv_path = os.path.join(data_dir, fname)
    if not os.path.exists(csv_path):
        return None

    with open(csv_path, "rb") as f:
        file_sha256 = hashlib.sha256(f.read()).hexdigest()

    df = pd.read_csv(csv_path)
    duplicate_rows = int(df.duplicated().sum())
    missing_cells = int(df.isnull().sum().sum())
    if duplicate_rows > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # Dataset-specific anti-leakage column drops
    leakage_dropped: List[str] = []
    if dataset_id == "bank_marketing" and "V12" in df.columns:
        df = df.drop(columns=["V12"])
        leakage_dropped.append("V12 (call duration)")
    if dataset_id == "default_credit" and "id" in df.columns:
        df = df.drop(columns=["id"])
        leakage_dropped.append("id")

    target_col = default_target if default_target in df.columns else df.columns[-1]
    if time_col and time_col in df.columns:
        df = df.sort_values(time_col).reset_index(drop=True)

    if max_rows is not None and len(df) > max_rows:
        if time_col and time_col in df.columns:
            # Preserve exact temporal prevalence with evenly spaced window or tail slice
            # Using chronological suffix/slice? Even better: take every k-th sorted row
            # or stratify? For strict chronological split, take a contiguous suffix or prefix;
            # choose deterministic evenly-strided indices preserving chronological order and prevalence.
            idx_sub = np.linspace(0, len(df) - 1, max_rows, dtype=int)
            df = df.iloc[idx_sub].reset_index(drop=True)
        else:
            y_tmp = df[target_col]
            sub_idx, _ = train_test_split(
                np.arange(len(df)),
                train_size=max_rows,
                random_state=random_state,
                stratify=y_tmp,
            )
            df = df.iloc[np.sort(sub_idx)].reset_index(drop=True)

    entity_col = next((c for c in ("SK_ID_CURR", "customer_id", "entity_id") if c in df.columns), None)

    y_raw = df[target_col]
    if dataset_id == "bank_marketing" and set(pd.unique(y_raw.dropna())).issubset({1, 2, "1", "2"}):
        # OpenML 1461 encodes no=1, yes=2
        y_all = (y_raw.astype(int).to_numpy() == 2).astype(np.int64)
    elif pd.api.types.is_numeric_dtype(y_raw):
        y_all = (y_raw.to_numpy() > 0).astype(np.int64)
    else:
        y_all = y_raw.astype(str).str.contains("1|yes|>50K|true", case=False, regex=True).astype(np.int64).to_numpy()

    drop_cols = [target_col] + ([entity_col] if entity_col else [])
    X_df = df.drop(columns=drop_cols).copy()
    feature_names = list(X_df.columns)
    num_cols = [c for c in feature_names if pd.api.types.is_numeric_dtype(X_df[c])]
    cat_cols = [c for c in feature_names if c not in num_cols]
    num_idx = [feature_names.index(c) for c in num_cols]
    cat_idx = [feature_names.index(c) for c in cat_cols]

    n = len(df)
    if time_col and time_col in df.columns:
        n_train = int(0.70 * n)
        n_val = int(0.15 * n)
        tr_idx = np.arange(0, n_train)
        va_idx = np.arange(n_train, n_train + n_val)
        te_idx = np.arange(n_train + n_val, n)
        split_strategy = "chronological_70_15_15"
    elif entity_col:
        groups = df[entity_col].to_numpy()
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=random_state)
        tr_va_idx, te_idx = next(gss1.split(X_df, y_all, groups=groups))
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=random_state)
        rel_tr, rel_va = next(gss2.split(X_df.iloc[tr_va_idx], y_all[tr_va_idx], groups=groups[tr_va_idx]))
        tr_idx = tr_va_idx[rel_tr]
        va_idx = tr_va_idx[rel_va]
        split_strategy = f"entity_grouped_{entity_col}_70_15_15"
    else:
        all_idx = np.arange(n)
        tr_va_idx, te_idx = train_test_split(all_idx, test_size=0.15, random_state=random_state, stratify=y_all)
        tr_idx, va_idx = train_test_split(
            tr_va_idx, test_size=0.15 / 0.85, random_state=random_state, stratify=y_all[tr_va_idx]
        )
        split_strategy = "stratified_70_15_15"

    # Fit imputation, ordinal encoding, and scaling STRICTLY on training partition
    X_tr_df = X_df.iloc[tr_idx].copy()
    X_va_df = X_df.iloc[va_idx].copy()
    X_te_df = X_df.iloc[te_idx].copy()

    for c in num_cols:
        med = float(X_tr_df[c].median()) if X_tr_df[c].dropna().shape[0] > 0 else 0.0
        mean = float(X_tr_df[c].mean()) if X_tr_df[c].dropna().shape[0] > 0 else 0.0
        std = float(X_tr_df[c].std()) if X_tr_df[c].dropna().shape[0] > 1 else 1.0
        std = std if std > 1e-8 else 1.0
        for part in (X_tr_df, X_va_df, X_te_df):
            part[c] = (part[c].fillna(med).astype(np.float32) - mean) / std

    for c in cat_cols:
        mode_s = X_tr_df[c].dropna().mode()
        mode_val = str(mode_s.iloc[0]) if not mode_s.empty else "missing"
        cats = {str(v): float(i) for i, v in enumerate(X_tr_df[c].dropna().astype(str).unique())}
        for part in (X_tr_df, X_va_df, X_te_df):
            part[c] = part[c].fillna(mode_val).astype(str).map(cats).fillna(-1.0).astype(np.float32)

    X_train = X_tr_df[feature_names].to_numpy(dtype=np.float32)
    X_val = X_va_df[feature_names].to_numpy(dtype=np.float32)
    X_test = X_te_df[feature_names].to_numpy(dtype=np.float32)

    return DatasetBundle(
        name=display_name,
        description=f"Verified local CSV dataset loaded from {fname} (SHA-256: {file_sha256[:12]}).",
        feature_names=feature_names,
        target_name=target_col,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_all[tr_idx],
        y_val=y_all[va_idx],
        y_test=y_all[te_idx],
        categorical_indices=cat_idx,
        numerical_indices=num_idx,
        cost_fn_ratio=cost_ratio,
        metadata={
            "data_source": "real_csv",
            "source_file": fname,
            "file_sha256": file_sha256,
            "duplicate_rows": duplicate_rows,
            "missing_cells": missing_cells,
            "leakage_dropped_columns": leakage_dropped,
            "split_strategy": split_strategy,
            "random_seed": random_state,
            "leakage_free": True,
            "split_fingerprint": _compute_array_sha256(X_test),
            "split_indices_sha256": hashlib.sha256(
                f"{tr_idx.tolist()}|{va_idx.tolist()}|{te_idx.tolist()}".encode("utf-8")
            ).hexdigest(),
        },
    )


def load_benchmark_dataset(
    dataset_id: str,
    n_samples: int = 6000,
    random_state: int = 42,
    data_dir: Optional[str] = None,
    max_rows: Optional[int] = None,
) -> DatasetBundle:
    """Factory function for benchmark datasets with multi-seed and optional real CSV support."""
    norm_id = dataset_id.lower().replace("-", "_").replace(" ", "_")
    if "fraud" in norm_id or "credit_card" in norm_id:
        canon_id = "credit_card_fraud"
    elif "census" in norm_id or "adult" in norm_id:
        canon_id = "census_income"
    elif "default_credit" in norm_id or "taiwan" in norm_id:
        canon_id = "default_credit"
    elif "home" in norm_id or "default" in norm_id:
        canon_id = "home_credit"
    elif "bank" in norm_id or "openml" in norm_id:
        canon_id = "bank_marketing"
    else:
        raise ValueError(f"Unknown dataset ID: {dataset_id}")

    default_data_dir = data_dir or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
    real_bundle = _try_load_real_csv(canon_id, default_data_dir, random_state=random_state, max_rows=max_rows)
    if real_bundle is not None:
        return real_bundle

    if canon_id == "credit_card_fraud":
        return generate_credit_card_fraud(n_samples=n_samples, random_state=random_state)
    elif canon_id == "census_income":
        return generate_census_income(n_samples=n_samples, random_state=random_state)
    elif canon_id == "home_credit":
        return generate_home_credit(n_samples=n_samples, random_state=random_state)
    else:
        return generate_bank_marketing(n_samples=n_samples, random_state=random_state)
