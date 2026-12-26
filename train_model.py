import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from preprocess import LABELS

BASE_DIR = Path(__file__).parent
HAGRID_DATASET_PATH = BASE_DIR / "data" / "external" / "hagrid" / "gestures_hagrid.csv"
CUSTOM_DATASET_PATH = BASE_DIR / "data" / "gestures.csv"
MODEL_PATH = BASE_DIR / "models" / "gesture_classifier.joblib"


def resolve_dataset_path(cli_dataset: str | None) -> Path:
    if cli_dataset:
        path = Path(cli_dataset)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        return path
    if HAGRID_DATASET_PATH.exists():
        return HAGRID_DATASET_PATH
    if CUSTOM_DATASET_PATH.exists():
        return CUSTOM_DATASET_PATH
    raise FileNotFoundError("No dataset found. Run collect_data.py or convert_hagrid.py first.")


def prepare_data(dataset_path: Path):
    print(f"Loading dataset: {dataset_path}")
    df = pd.read_csv(dataset_path)

    feature_columns = []
    for i in range(21):
        feature_columns.append(f"x{i}")
        feature_columns.append(f"y{i}")

    X = df[feature_columns]
    y = df["label"]

    has_groups = "user_id" in df.columns and df["user_id"].nunique() >= 5

    if has_groups:
        groups = df["user_id"]
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        train_idx, val_idx = next(splitter.split(X, y, groups))
        train_users = set(groups.iloc[train_idx])
        val_users = set(groups.iloc[val_idx])
        assert len(train_users.intersection(val_users)) == 0
        groups_train = groups.iloc[train_idx]
        print("Split strategy: StratifiedGroupKFold (user overlap: 0)")
    else:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        train_idx, val_idx = next(splitter.split(X, y))
        groups_train = None
        print("Split strategy: StratifiedKFold (no user_id column)")

    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("\nTraining class distribution:")
    print(y_train.value_counts().sort_index())
    print("\nValidation class distribution:")
    print(y_val.value_counts().sort_index())

    return X_train, X_val, y_train, y_val, feature_columns, groups_train


def evaluate_model(name, model, X_train, X_val, y_train, y_val):
    print("\n" + "=" * 55)
    print("Training:", name)
    print("=" * 55)

    model.fit(X_train, y_train)
    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(y_val, predictions, average="macro", zero_division=0)
    recall = recall_score(y_val, predictions, average="macro", zero_division=0)
    f1 = f1_score(y_val, predictions, average="macro", zero_division=0)

    print(f"\nAccuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_val,
            predictions,
            labels=list(LABELS.keys()),
            target_names=list(LABELS.values()),
            zero_division=0,
        )
    )

    cm = confusion_matrix(y_val, predictions, labels=list(LABELS.keys()))
    print("Confusion Matrix (Rows = Actual, Columns = Predicted):")
    print(cm)

    return model, accuracy, f1


def main():
    parser = argparse.ArgumentParser(description="Train and compare GestureGroove ML classifiers.")
    parser.add_argument("--dataset", type=str, default=None, help="Path to CSV dataset.")
    args = parser.parse_args()

    dataset_path = resolve_dataset_path(args.dataset)
    X_train, X_val, y_train, y_val, feature_columns, groups_train = prepare_data(dataset_path)

    if groups_train is not None:
        cal_splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=43)
        calibration_cv = list(cal_splitter.split(X_train, y_train, groups_train))
    else:
        calibration_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=43)

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
        ),
        "SVM": CalibratedClassifierCV(
            estimator=Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", SVC(kernel="rbf", random_state=42)),
            ]),
            method="sigmoid",
            cv=calibration_cv,
            ensemble=False,
        ),
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                max_iter=1000,
                early_stopping=True,
                random_state=42,
            )),
        ]),
    }

    results = {}
    for name, model in models.items():
        trained_model, accuracy, f1 = evaluate_model(name, model, X_train, X_val, y_train, y_val)
        results[name] = {"model": trained_model, "accuracy": accuracy, "f1": f1}

    print("\n" + "=" * 55)
    print("FINAL MODEL COMPARISON")
    print("=" * 55)
    for name, result in results.items():
        print(f"{name:15s} Accuracy: {result['accuracy']:.4f} | F1: {result['f1']:.4f}")

    best_name = max(results, key=lambda n: (results[n]["f1"], results[n]["accuracy"]))
    best_model = results[best_name]["model"]
    print("\nBest model:", best_name)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "label_names": LABELS,
            "feature_columns": feature_columns,
            "model_name": best_name,
        },
        MODEL_PATH,
    )
    print("\nModel saved at:", MODEL_PATH)


if __name__ == "__main__":
    main()
