"""
Skrypt offline (scikit-learn + pandas + numpy) do wyuczenia globalnych modeli bazowych
dla aplikacji CycleTracker oraz eksportu parametrów do app/src/main/assets/global_models.json.

Wykorzystywane zbiory danych:
1. FedCycleData071012 (2).csv
   -> Porównanie i eksport 3 globalnych modeli długości cyklu:
      - Ridge (regresja liniowa L2)
      - RandomForestRegressor
      - GradientBoostingRegressor
   -> Statystyki populacyjne (średni cykl, faza lutealna, długość miesiączki).
2. temperature_ovulation_dataset.csv
   -> Globalny detektor fazy poowulacyjnej na podstawie skoku temperatury BBT:
      - LogisticRegression (eksportowane wagi + bias do inferencji w Kotlinie)
      - RandomForestClassifier (porównanie jakości)
      - Prosty próg heurystyczny Δ BBT

Metodologia (bez wycieku danych):
- GroupShuffleSplit po osobach (ClientID / person_id): train (70%) / val (15%) / test (15%).
- Kalibracja hiperparametrów wyłącznie na train -> wybór na val.
- Połączenie train + val -> ostateczna, bezstronna ocena na nietkniętym zbiorze test.
- Trening końcowych modeli na 100% danych i zapis wag / drzew do JSON.

Instalacja zależności i uruchomienie:
    pip install -r scripts/requirements.txt
    python scripts/train_global_models.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupShuffleSplit, ParameterGrid


# ============================================================================
# 1. FUNKCJE POMOCNICZE: GROUP SPLIT, METRYKI I EKSPORT DRZEW DO JSON
# ============================================================================

def group_train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Podział 70% train / 15% val / 15% test z zachowaniem grup (ClientID / person_id).
    Wszystkie cykle jednej kobiety trafiają w całości do jednego podzbioru.
    """
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_val_idx, test_idx = next(gss_test.split(X, y, groups=groups))

    relative_val_size = val_size / (1.0 - test_size)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=relative_val_size, random_state=seed + 1)
    rel_train_idx, rel_val_idx = next(
        gss_val.split(X[train_val_idx], y[train_val_idx], groups=groups[train_val_idx])
    )

    train_idx = train_val_idx[rel_train_idx]
    val_idx = train_val_idx[rel_val_idx]
    return train_idx, val_idx, test_idx


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Oblicza MAE, RMSE i R² dla modeli regresyjnych."""
    y_clipped = np.clip(y_pred, 15.0, 60.0)
    return {
        "mae": float(mean_absolute_error(y_true, y_clipped)),
        "rmse": float(root_mean_squared_error(y_true, y_clipped)),
        "r2": float(r2_score(y_true, y_clipped)),
    }


def classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Oblicza Accuracy, Precision, Recall, F1 i ROC AUC."""
    y_pred = (y_prob >= threshold).astype(int)
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": auc,
    }


def export_sklearn_tree(tree_obj: Any, node_id: int = 0) -> Dict[str, Any]:
    """
    Serializuje pojedyncze drzewo decyzyjne CART z scikit-learn do lekkiego słownika JSON,
    który można łatwo odtworzyć w Kotlinie bez zewnętrznych bibliotek ML.
    """
    left_id = int(tree_obj.children_left[node_id])
    right_id = int(tree_obj.children_right[node_id])

    if left_id == right_id:  # Liść
        return {"value": round(float(tree_obj.value[node_id][0][0]), 6)}

    return {
        "feature": int(tree_obj.feature[node_id]),
        "threshold": round(float(tree_obj.threshold[node_id]), 6),
        "left": export_sklearn_tree(tree_obj, left_id),
        "right": export_sklearn_tree(tree_obj, right_id),
    }


# ============================================================================
# 2. MODUŁ 1: GLOBALNE MODELE DŁUGOŚCI CYKLU (FedCycleData)
# ============================================================================

def train_fedcycle_global_models(csv_path: Path, seed: int = 42) -> Dict[str, Any]:
    """
    Trenuje i porównuje 3 globalne modele długości cyklu (Ridge, Random Forest,
    Gradient Boosting) z kalibracją hiperparametrów na train -> val oraz ostatecznym
    sprawdzeniem po połączeniu train + val na zbiorze test.
    """
    df = pd.read_csv(csv_path)

    df["ClientID"] = df["ClientID"].astype(str).str.strip()
    for col in ["CycleNumber", "LengthofCycle", "LengthofLutealPhase", "LengthofMenses"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    valid_cycles = df.dropna(subset=["ClientID", "CycleNumber", "LengthofCycle"]).copy()
    valid_cycles = valid_cycles[valid_cycles["LengthofCycle"].between(15, 60)]
    valid_cycles = valid_cycles.sort_values(["ClientID", "CycleNumber"])

    # Budowa próbek: [len(t-3)/30, len(t-2)/30, len(t-1)/30] -> len(t)
    # Skalowanie / 30.0 jest w 100% zgodne z CycleFeatureExtractor.kt w aplikacji Android.
    features_list: List[List[float]] = []
    targets_list: List[float] = []
    groups_list: List[str] = []

    for client_id, group in valid_cycles.groupby("ClientID", sort=False):
        cycle_nums = group["CycleNumber"].to_numpy(dtype=int)
        lengths = group["LengthofCycle"].to_numpy(dtype=float)

        for i in range(3, len(lengths)):
            if (
                cycle_nums[i] - cycle_nums[i - 1] == 1
                and cycle_nums[i - 1] - cycle_nums[i - 2] == 1
                and cycle_nums[i - 2] - cycle_nums[i - 3] == 1
            ):
                features_list.append([
                    lengths[i - 3] / 30.0,
                    lengths[i - 2] / 30.0,
                    lengths[i - 1] / 30.0,
                ])
                targets_list.append(float(lengths[i]))
                groups_list.append(str(client_id))

    X = np.asarray(features_list, dtype=float)
    y = np.asarray(targets_list, dtype=float)
    groups = np.asarray(groups_list)

    # Podział po kobietach (ClientID): 70% train / 15% val / 15% test
    train_idx, val_idx, test_idx = group_train_val_test_split(X, y, groups, seed=seed)
    train_val_idx = np.concatenate([train_idx, val_idx])

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Siatki hiperparametrów dla 3 modeli (spójne z architekturą w aplikacji Android)
    model_specs = {
        "linear_ridge": (
            lambda p: Ridge(alpha=p["alpha"]),
            list(ParameterGrid({"alpha": [0.0001, 0.001, 0.01, 0.1, 1.0, 5.0, 10.0, 25.0, 50.0]})),
        ),
        "random_forest": (
            lambda p: RandomForestRegressor(
                n_estimators=p["n_estimators"],
                max_depth=p["max_depth"],
                min_samples_leaf=p["min_samples_leaf"],
                random_state=seed,
                n_jobs=-1,
            ),
            list(
                ParameterGrid(
                    {
                        "n_estimators": [30, 50],
                        "max_depth": [2, 3, 4],
                        "min_samples_leaf": [2, 5, 10],
                    }
                )
            ),
        ),
        "gradient_boosting": (
            lambda p: GradientBoostingRegressor(
                n_estimators=p["n_estimators"],
                learning_rate=p["learning_rate"],
                max_depth=p["max_depth"],
                min_samples_leaf=p["min_samples_leaf"],
                random_state=seed,
            ),
            list(
                ParameterGrid(
                    {
                        "n_estimators": [30, 50, 80],
                        "learning_rate": [0.03, 0.05, 0.1],
                        "max_depth": [1, 2, 3],
                        "min_samples_leaf": [2, 5],
                    }
                )
            ),
        ),
    }

    results_by_model: Dict[str, Any] = {}
    final_fitted_models: Dict[str, Any] = {}

    for model_key, (builder, grid) in model_specs.items():
        # KROK A: Kalibracja hiperparametrów wyłącznie na train -> wybór na val
        best_params = grid[0]
        best_val_mae = float("inf")
        best_val_metrics: Dict[str, float] = {}

        for params in grid:
            candidate = builder(params)
            candidate.fit(X_train, y_train)
            val_metrics = regression_metrics(y_val, candidate.predict(X_val))
            if val_metrics["mae"] < best_val_mae:
                best_val_mae = val_metrics["mae"]
                best_params = params
                best_val_metrics = val_metrics

        # KROK B: Łączenie train + val i ostateczna ocena na nietkniętym zbiorze test
        test_model = builder(best_params)
        test_model.fit(X[train_val_idx], y[train_val_idx])
        test_metrics = regression_metrics(y_test, test_model.predict(X_test))

        # KROK C: Model końcowy na 100% danych
        final_model = builder(best_params)
        final_model.fit(X, y)
        final_fitted_models[model_key] = final_model

        results_by_model[model_key] = {
            "best_params": best_params,
            "tested_combinations": len(grid),
            "validation_metrics": best_val_metrics,
            "test_metrics": test_metrics,
        }

    # Zwycięzcę wybieramy wyłącznie na podstawie zbioru WALIDACYJNEGO (nie TEST!)
    best_model_key = min(
        results_by_model.keys(),
        key=lambda k: results_by_model[k]["validation_metrics"]["mae"],
    )

    # Model referencyjny (średnia z 3 poprzednich cykli) na zbiorze test
    baseline_test_pred = np.mean(X_test * 30.0, axis=1)
    baseline_test_metrics = regression_metrics(y_test, baseline_test_pred)

    # Eksport parametrów modeli do JSON
    ridge_final: Ridge = final_fitted_models["linear_ridge"]
    rf_final: RandomForestRegressor = final_fitted_models["random_forest"]
    gb_final: GradientBoostingRegressor = final_fitted_models["gradient_boosting"]

    kotlin_8_weights = [
        float(ridge_final.coef_[0]),
        float(ridge_final.coef_[1]),
        float(ridge_final.coef_[2]),
        0.0,  # predictionDay / 30.0
        0.0,  # recentCentered
        0.0,  # temperatureDifference
        0.0,  # hasRecent
        0.0,  # hasBaseline
    ]

    # Statystyki populacyjne (do fazy lutealnej i zimnego startu)
    luteal_values = valid_cycles["LengthofLutealPhase"].dropna()
    luteal_values = luteal_values[luteal_values.between(7, 20)]
    menses_values = valid_cycles["LengthofMenses"].dropna()
    menses_values = menses_values[menses_values.between(1, 12)]

    return {
        "dataset": csv_path.name,
        "samples_total": int(len(y)),
        "unique_clients_used": int(len(np.unique(groups))),
        "split_samples": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "best_model_by_val_mae": best_model_key,
        "baseline_test_metrics": baseline_test_metrics,
        "models_evaluation": results_by_model,
        "exported_models": {
            "feature_names": ["prev_cycle_3_div_30", "prev_cycle_2_div_30", "prev_cycle_1_div_30"],
            "linear_ridge": {
                "weights_3": [float(w) for w in ridge_final.coef_],
                "weights_8_kotlin": kotlin_8_weights,
                "bias": float(ridge_final.intercept_),
            },
            "random_forest": {
                "n_estimators": len(rf_final.estimators_),
                "trees": [export_sklearn_tree(est.tree_) for est in rf_final.estimators_],
            },
            "gradient_boosting": {
                "initial_prediction": float(gb_final.init_.constant_[0][0]),
                "learning_rate": float(gb_final.learning_rate),
                "n_estimators": len(gb_final.estimators_),
                "trees": [export_sklearn_tree(est[0].tree_) for est in gb_final.estimators_],
            },
        },
        "population_priors": {
            "mean_cycle_length": float(valid_cycles["LengthofCycle"].mean()),
            "std_cycle_length": float(valid_cycles["LengthofCycle"].std(ddof=0)),
            "median_cycle_length": float(valid_cycles["LengthofCycle"].median()),
            "mean_luteal_phase": float(luteal_values.mean()),
            "std_luteal_phase": float(luteal_values.std(ddof=0)),
            "mean_menses_length": float(menses_values.mean()),
        },
    }


# ============================================================================
# 3. MODUŁ 2: DETEKTOR FAZY POOWULACYJNEJ BBT (temperature_ovulation_dataset)
# ============================================================================

def train_bbt_ovulation_detector(csv_path: Path, seed: int = 42) -> Dict[str, Any]:
    """
    Wyznacza dzienną poranną temperaturę BBT (05:00-08:00), buduje cechy
    zgodne z CycleFeatureExtractor.kt (recent_centered, delta_bbt) i porównuje
    LogisticRegression, RandomForestClassifier oraz prosty próg Δ BBT.
    """
    df = pd.read_csv(csv_path)
    df["subject_id"] = df["subject_id"].astype(str).str.strip()
    df["person_id"] = df["subject_id"].str.split("_").str[0]
    df["ts"] = pd.to_datetime(df["measurement_timestamp"], errors="coerce")
    df["ovulation_date"] = pd.to_datetime(df["ovulation_timestamp"], errors="coerce").dt.normalize()
    df["temperature_celsius"] = pd.to_numeric(df["temperature_celsius"], errors="coerce")

    df = df.dropna(subset=["subject_id", "ts", "ovulation_date", "temperature_celsius"])
    df = df[df["temperature_celsius"].between(34.0, 40.0)]

    # Poranne okno BBT (05:00-08:00), najwcześniejszy pomiar danego dnia
    morning = df[df["ts"].dt.hour.between(5, 8)].sort_values("ts").copy()
    morning["date"] = morning["ts"].dt.normalize()
    daily = (
        morning.groupby(["subject_id", "person_id", "ovulation_date", "date"], as_index=False)
        .first()[["subject_id", "person_id", "ovulation_date", "date", "temperature_celsius"]]
        .sort_values(["subject_id", "date"])
    )

    features_list: List[List[float]] = []
    labels_list: List[int] = []
    groups_list: List[str] = []

    for (_, person_id, ovulation_date), cycle_df in daily.groupby(
        ["subject_id", "person_id", "ovulation_date"], sort=False
    ):
        cycle_df = cycle_df.sort_values("date")
        dates = cycle_df["date"].to_list()
        temps = cycle_df["temperature_celsius"].to_numpy(dtype=float)

        if len(dates) < 10:
            continue

        cycle_start = dates[0]

        for idx, current_date in enumerate(dates):
            baseline_end = min(cycle_start + pd.Timedelta(days=6), current_date)
            baseline_vals = [
                temps[j] for j in range(idx + 1) if cycle_start <= dates[j] <= baseline_end
            ]

            recent_start = max(cycle_start, current_date - pd.Timedelta(days=2))
            recent_vals = [
                temps[j] for j in range(idx + 1) if recent_start <= dates[j] <= current_date
            ]

            if len(baseline_vals) < 2 or len(recent_vals) < 2:
                continue

            baseline_mean = float(np.mean(baseline_vals))
            recent_mean = float(np.mean(recent_vals))

            features_list.append([recent_mean - 36.5, recent_mean - baseline_mean])
            labels_list.append(1 if current_date > ovulation_date else 0)
            groups_list.append(str(person_id))

    X = np.asarray(features_list, dtype=float)
    y = np.asarray(labels_list, dtype=int)
    groups = np.asarray(groups_list)

    # Podział po osobach (person_id): 70% train / 15% val / 15% test
    train_idx, val_idx, test_idx = group_train_val_test_split(X, y, groups, seed=seed)
    train_val_idx = np.concatenate([train_idx, val_idx])

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # 1) Kalibracja LogisticRegression (C + próg prawdopodobieństwa) na train -> val
    c_grid = [0.05, 0.1, 0.5, 1.0, 5.0, 10.0]
    thr_grid = [0.40, 0.45, 0.50, 0.55, 0.60]

    best_c = 1.0
    best_thr = 0.50
    best_log_val_f1 = -1.0
    best_log_val_metrics: Dict[str, float] = {}

    for c_val in c_grid:
        clf = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_val)[:, 1]
        for thr in thr_grid:
            metrics = classification_metrics(y_val, probs, threshold=thr)
            if metrics["f1"] > best_log_val_f1:
                best_log_val_f1 = metrics["f1"]
                best_c = c_val
                best_thr = thr
                best_log_val_metrics = metrics

    # Ostateczny test LogisticRegression po train + val
    log_test_clf = LogisticRegression(C=best_c, max_iter=1000, random_state=seed)
    log_test_clf.fit(X[train_val_idx], y[train_val_idx])
    log_test_metrics = classification_metrics(
        y_test, log_test_clf.predict_proba(X_test)[:, 1], threshold=best_thr
    )

    # Model końcowy LogisticRegression na 100% danych
    log_final_clf = LogisticRegression(C=best_c, max_iter=1000, random_state=seed)
    log_final_clf.fit(X, y)

    # 2) Porównawczo RandomForestClassifier (kalibracja na train -> val, test na test)
    rf_grid = list(
        ParameterGrid({"n_estimators": [30, 50], "max_depth": [2, 3, 4], "min_samples_leaf": [2, 5]})
    )
    best_rf_params = rf_grid[0]
    best_rf_val_f1 = -1.0
    best_rf_val_metrics: Dict[str, float] = {}

    for params in rf_grid:
        rf_clf = RandomForestClassifier(random_state=seed, n_jobs=-1, **params)
        rf_clf.fit(X_train, y_train)
        metrics = classification_metrics(y_val, rf_clf.predict_proba(X_val)[:, 1], threshold=0.5)
        if metrics["f1"] > best_rf_val_f1:
            best_rf_val_f1 = metrics["f1"]
            best_rf_params = params
            best_rf_val_metrics = metrics

    rf_test_clf = RandomForestClassifier(random_state=seed, n_jobs=-1, **best_rf_params)
    rf_test_clf.fit(X[train_val_idx], y[train_val_idx])
    rf_test_metrics = classification_metrics(
        y_test, rf_test_clf.predict_proba(X_test)[:, 1], threshold=0.5
    )

    # 3) Prosty próg na delta_bbt (kalibrowany na val)
    delta_grid = np.round(np.arange(0.05, 0.45, 0.02), 2)
    best_delta_thr = 0.20
    best_delta_val_f1 = -1.0
    for d_thr in delta_grid:
        m = classification_metrics(y_val, (X_val[:, 1] >= d_thr).astype(float), threshold=0.5)
        if m["f1"] > best_delta_val_f1:
            best_delta_val_f1 = m["f1"]
            best_delta_thr = float(d_thr)

    delta_test_metrics = classification_metrics(
        y_test, (X_test[:, 1] >= best_delta_thr).astype(float), threshold=0.5
    )

    return {
        "dataset": csv_path.name,
        "daily_samples_total": int(len(y)),
        "unique_persons_used": int(len(np.unique(groups))),
        "split_samples": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "models_evaluation": {
            "logistic_regression": {
                "best_params": {"C": float(best_c), "threshold": float(best_thr)},
                "validation_metrics": best_log_val_metrics,
                "test_metrics": log_test_metrics,
            },
            "random_forest_classifier": {
                "best_params": best_rf_params,
                "validation_metrics": best_rf_val_metrics,
                "test_metrics": rf_test_metrics,
            },
            "simple_delta_bbt_rule": {
                "best_threshold_celsius": float(best_delta_thr),
                "test_metrics": delta_test_metrics,
            },
        },
        "exported_model": {
            "type": "logistic_regression",
            "feature_names": ["recent_bbt_minus_36_5", "delta_bbt_recent_minus_baseline"],
            "weights": [float(w) for w in log_final_clf.coef_[0]],
            "bias": float(log_final_clf.intercept_[0]),
            "threshold": float(best_thr),
            "simple_delta_bbt_threshold_celsius": float(best_delta_thr),
        },
    }


# ============================================================================
# 4. PUNKT WEJŚCIA CLI I RAPORT
# ============================================================================

def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    default_data_dir = project_root.parent

    parser = argparse.ArgumentParser(
        description="Trening offline globalnych modeli bazowych (scikit-learn) dla CycleTracker."
    )
    parser.add_argument(
        "--fedcycle",
        type=Path,
        default=default_data_dir / "FedCycleData071012 (2).csv",
        help="Ścieżka do pliku FedCycleData071012 (2).csv",
    )
    parser.add_argument(
        "--temp",
        type=Path,
        default=default_data_dir / "temperature_ovulation_dataset.csv",
        help="Ścieżka do pliku temperature_ovulation_dataset.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "app" / "src" / "main" / "assets" / "global_models.json",
        help="Ścieżka wyjściowa dla pliku JSON z parametrami modeli.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Ziarno losowości dla GroupShuffleSplit i modeli drzewiastych.",
    )
    return parser.parse_args()


def print_summary(payload: Dict[str, Any], output_path: Path) -> None:
    cycle = payload["cycle_length_global_models"]
    bbt = payload["bbt_post_ovulation_detector"]

    print("\n================ RAPORT TRENINGU OFFLINE (scikit-learn) ================\n")
    print("[1] Globalne modele długości cyklu (FedCycleData)")
    print(f"    Próbki (train/val/test): {cycle['split_samples']} "
          f"(kobiet: {cycle['unique_clients_used']})")
    print(f"    Najlepszy wg Val MAE:    {cycle['best_model_by_val_mae']}")
    print(f"    Baseline (śr. 3 cykli):  Test MAE={cycle['baseline_test_metrics']['mae']:.3f}, "
          f"RMSE={cycle['baseline_test_metrics']['rmse']:.3f}, "
          f"R2={cycle['baseline_test_metrics']['r2']:.3f}")
    for name, info in cycle["models_evaluation"].items():
        vm = info["validation_metrics"]
        tm = info["test_metrics"]
        print(
            f"    - {name:18s} | Val MAE={vm['mae']:.3f} | "
            f"Test MAE={tm['mae']:.3f}, RMSE={tm['rmse']:.3f}, R2={tm['r2']:.3f} | "
            f"params={info['best_params']}"
        )
    priors = cycle["population_priors"]
    print(f"    Faza lutealna (śr±SD):   {priors['mean_luteal_phase']:.2f} ± "
          f"{priors['std_luteal_phase']:.2f} dni\n")

    print("[2] Detektor fazy poowulacyjnej BBT (temperature_ovulation_dataset)")
    print(f"    Próbki (train/val/test): {bbt['split_samples']} "
          f"(osób: {bbt['unique_persons_used']})")
    for name, info in bbt["models_evaluation"].items():
        tm = info["test_metrics"]
        print(
            f"    - {name:24s} | Test Acc={tm['accuracy']:.3f}, "
            f"Prec={tm['precision']:.3f}, Rec={tm['recall']:.3f}, "
            f"F1={tm['f1']:.3f}, AUC={tm['roc_auc']:.3f}"
        )

    print(f"\nZapisano wyuczone parametry i drzewa do: {output_path}")
    print("========================================================================\n")


def main() -> None:
    args = parse_args()

    cycle_result = train_fedcycle_global_models(args.fedcycle, seed=args.seed)
    bbt_result = train_bbt_ovulation_detector(args.temp, seed=args.seed)

    payload = {
        "schema_version": 2,
        "seed": args.seed,
        "cycle_length_global_models": cycle_result,
        "bbt_post_ovulation_detector": bbt_result,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print_summary(payload, args.output)


if __name__ == "__main__":
    main()
