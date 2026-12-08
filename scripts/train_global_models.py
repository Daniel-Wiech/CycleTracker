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

Metodologia (bez wycieku danych, spójna z ModelTrainer.kt w Androidzie):
- GroupShuffleSplit po osobach (ClientID / person_id): train (80%) / test (20%).
- Kalibracja hiperparametrów przez GridSearchCV z GroupKFold(n_splits=5) wyłącznie na train.
- Ostateczna, bezstronna ocena zwycięskich modeli na nietkniętym zbiorze test.
- Trening końcowych modeli na 100% danych i zapis wag / drzew do JSON.

Aktywacja środowiska venv, instalacja zależności i uruchomienie (Windows PowerShell):
    .\.venv\Scripts\Activate.ps1
    pip install -r scripts/requirements.txt
    python scripts/train_global_models.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.base import clone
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
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    GroupShuffleSplit,
    cross_val_predict,
)


# ============================================================================
# 1. FUNKCJE POMOCNICZE: METRYKI I EKSPORT DRZEW DO JSON
# ============================================================================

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
    Gradient Boosting) za pomocą GridSearchCV + GroupKFold(n_splits=5).
    """
    # 1. Wczytanie i czyszczenie CSV (spacje automatycznie zamieniane na NaN)
    df = pd.read_csv(csv_path, na_values=[" ", ""], skipinitialspace=True)
    df["ClientID"] = df["ClientID"].astype(str).str.strip()

    numeric_cols = ["CycleNumber", "LengthofCycle", "LengthofLutealPhase", "LengthofMenses"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    valid_cycles = (
        df.dropna(subset=["ClientID", "CycleNumber", "LengthofCycle"])
        .query("15 <= LengthofCycle <= 60")
        .sort_values(["ClientID", "CycleNumber"])
        .copy()
    )

    # 2. Budowa cech metodą przesunięcia kolumn (.shift) dla każdej kobiety:
    #    [len(t-3)/30, len(t-2)/30, len(t-1)/30] -> len(t)
    #    Skalowanie / 30.0 jest w 100% zgodne z CycleFeatureExtractor.kt w aplikacji Android.
    by_woman = valid_cycles.groupby("ClientID", sort=False)
    valid_cycles["prev_3"] = by_woman["LengthofCycle"].shift(3) / 30.0
    valid_cycles["prev_2"] = by_woman["LengthofCycle"].shift(2) / 30.0
    valid_cycles["prev_1"] = by_woman["LengthofCycle"].shift(1) / 30.0

    # Zostawiamy tylko wiersze, gdzie 3 poprzednie cykle szły ściśle po kolei co 1
    is_consecutive = (
        (by_woman["CycleNumber"].diff(1) == 1)
        & (by_woman["CycleNumber"].diff(2) == 2)
        & (by_woman["CycleNumber"].diff(3) == 3)
    )
    samples = valid_cycles[is_consecutive]

    X = samples[["prev_3", "prev_2", "prev_1"]].to_numpy(dtype=float)
    y = samples["LengthofCycle"].to_numpy(dtype=float)
    groups = samples["ClientID"].astype(str).to_numpy()

    # 3. Jeden prosty podział po kobietach: 80% train / 20% test
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train, y_train, groups_train = X[train_idx], y[train_idx], groups[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # 4. Definicja modeli bazowych i siatek parametrów (bez funkcji lambda)
    model_specs = {
        "linear_ridge": (
            Ridge(),
            {"alpha": [0.0001, 0.001, 0.01, 0.1, 1.0, 5.0, 10.0, 25.0, 50.0]},
        ),
        "random_forest": (
            RandomForestRegressor(random_state=seed),
            {
                "n_estimators": [30, 50],
                "max_depth": [2, 3, 4],
                "min_samples_leaf": [2, 5, 10],
            },
        ),
        "gradient_boosting": (
            GradientBoostingRegressor(random_state=seed),
            {
                "n_estimators": [30, 50, 80],
                "learning_rate": [0.03, 0.05, 0.1],
                "max_depth": [1, 2, 3],
                "min_samples_leaf": [2, 5],
            },
        ),
    }

    results_by_model: Dict[str, Any] = {}
    final_fitted_models: Dict[str, Any] = {}

    for model_key, (base_model, param_grid) in model_specs.items():
        # GridSearchCV sam dzieli X_train na 5 podgrup kobiet (GroupKFold) i sam doucza zwycięzcę
        search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            scoring="neg_mean_absolute_error",
            cv=GroupKFold(n_splits=5),
        )
        search.fit(X_train, y_train, groups=groups_train)

        best_params = search.best_params_
        best_cv_mae = float(-search.best_score_)
        test_metrics = regression_metrics(y_test, search.predict(X_test))

        # Model końcowy na 100% danych do eksportu JSON
        final_model = clone(base_model).set_params(**best_params).fit(X, y)
        final_fitted_models[model_key] = final_model

        results_by_model[model_key] = {
            "best_params": best_params,
            "tested_combinations": len(search.cv_results_["params"]),
            "validation_metrics": {"mae": best_cv_mae},
            "test_metrics": test_metrics,
        }

    # Zwycięzcę wybieramy wyłącznie na podstawie błędu MAE z walidacji krzyżowej (nie TEST!)
    def get_validation_mae(name: str) -> float:
        return float(results_by_model[name]["validation_metrics"]["mae"])

    best_model_key = min(results_by_model, key=get_validation_mae)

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
            "test": int(len(test_idx)),
            "cv_folds": 5,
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
    df = pd.read_csv(csv_path, na_values=[" ", ""], skipinitialspace=True)
    df["subject_id"] = df["subject_id"].astype(str).str.strip()
    df["person_id"] = df["subject_id"].str.split("_").str[0]
    df["ts"] = pd.to_datetime(df["measurement_timestamp"], errors="coerce")
    df["ovulation_date"] = pd.to_datetime(df["ovulation_timestamp"], errors="coerce").dt.normalize()
    df["temperature_celsius"] = pd.to_numeric(df["temperature_celsius"], errors="coerce")

    df = (
        df.dropna(subset=["subject_id", "ts", "ovulation_date", "temperature_celsius"])
        .query("34.0 <= temperature_celsius <= 40.0")
    )

    # Poranne okno BBT (05:00-08:00) -> najwcześniejszy pomiar każdego dnia
    morning = df[df["ts"].dt.hour.between(5, 8)].sort_values("ts").copy()
    morning["date"] = morning["ts"].dt.normalize()
    daily = (
        morning.drop_duplicates(subset=["subject_id", "ovulation_date", "date"], keep="first")
        .sort_values(["subject_id", "date"])
    )

    features_list: List[List[float]] = []
    labels_list: List[int] = []
    groups_list: List[str] = []

    for (_, person_id, ovulation_date), cycle_df in daily.groupby(
        ["subject_id", "person_id", "ovulation_date"], sort=False
    ):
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

    # Jeden prosty podział po osobach: 80% train / 20% test
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train, y_train, groups_train = X[train_idx], y[train_idx], groups[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    cv_kfold = GroupKFold(n_splits=5)

    # 1) Kalibracja LogisticRegression przez GridSearchCV + dobór progu na predykcjach CV
    log_search = GridSearchCV(
        estimator=LogisticRegression(max_iter=1000, random_state=seed),
        param_grid={"C": [0.05, 0.1, 0.5, 1.0, 5.0, 10.0]},
        scoring="f1",
        cv=cv_kfold,
    )
    log_search.fit(X_train, y_train, groups=groups_train)
    best_c = float(log_search.best_params_["C"])

    cv_probs = cross_val_predict(
        log_search.best_estimator_,
        X_train,
        y_train,
        groups=groups_train,
        cv=cv_kfold,
        method="predict_proba",
    )[:, 1]

    best_thr = 0.50
    best_log_val_f1 = -1.0
    best_log_val_metrics: Dict[str, float] = {}
    for thr in [0.40, 0.45, 0.50, 0.55, 0.60]:
        metrics = classification_metrics(y_train, cv_probs, threshold=thr)
        if metrics["f1"] > best_log_val_f1:
            best_log_val_f1 = metrics["f1"]
            best_thr = thr
            best_log_val_metrics = metrics

    log_test_metrics = classification_metrics(
        y_test, log_search.predict_proba(X_test)[:, 1], threshold=best_thr
    )
    log_final_clf = LogisticRegression(C=best_c, max_iter=1000, random_state=seed).fit(X, y)

    # 2) Porównawczo RandomForestClassifier przez GridSearchCV
    rf_search = GridSearchCV(
        estimator=RandomForestClassifier(random_state=seed),
        param_grid={
            "n_estimators": [30, 50],
            "max_depth": [2, 3, 4],
            "min_samples_leaf": [2, 5],
        },
        scoring="f1",
        cv=cv_kfold,
    )
    rf_search.fit(X_train, y_train, groups=groups_train)
    best_rf_params = rf_search.best_params_
    best_rf_val_metrics = {"f1": float(rf_search.best_score_)}
    rf_test_metrics = classification_metrics(
        y_test, rf_search.predict_proba(X_test)[:, 1], threshold=0.5
    )

    # 3) Prosty próg na delta_bbt (kalibrowany na X_train, testowany na X_test)
    best_delta_thr = 0.20
    best_delta_val_f1 = -1.0
    for d_thr in np.round(np.arange(0.05, 0.45, 0.02), 2):
        m = classification_metrics(y_train, (X_train[:, 1] >= d_thr).astype(float), threshold=0.5)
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
            "test": int(len(test_idx)),
            "cv_folds": 5,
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
    print(f"    Próbki (train/test/CV):  {cycle['split_samples']} "
          f"(kobiet: {cycle['unique_clients_used']})")
    print(f"    Najlepszy wg CV MAE:     {cycle['best_model_by_val_mae']}")
    print(f"    Baseline (śr. 3 cykli):  Test MAE={cycle['baseline_test_metrics']['mae']:.3f}, "
          f"RMSE={cycle['baseline_test_metrics']['rmse']:.3f}, "
          f"R2={cycle['baseline_test_metrics']['r2']:.3f}")
    for name, info in cycle["models_evaluation"].items():
        vm = info["validation_metrics"]
        tm = info["test_metrics"]
        print(
            f"    - {name:18s} | CV MAE={vm['mae']:.3f} | "
            f"Test MAE={tm['mae']:.3f}, RMSE={tm['rmse']:.3f}, R2={tm['r2']:.3f} | "
            f"params={info['best_params']}"
        )
    priors = cycle["population_priors"]
    print(f"    Faza lutealna (śr±SD):   {priors['mean_luteal_phase']:.2f} ± "
          f"{priors['std_luteal_phase']:.2f} dni\n")

    print("[2] Detektor fazy poowulacyjnej BBT (temperature_ovulation_dataset)")
    print(f"    Próbki (train/test/CV):  {bbt['split_samples']} "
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
