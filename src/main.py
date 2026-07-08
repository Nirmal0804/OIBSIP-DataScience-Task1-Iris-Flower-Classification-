"""Iris Flower Classification"""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder


DATA_DIRECTORY = Path("data")
OUTPUT_DIRECTORY = Path("outputs")
MODELS_DIRECTORY = Path("models")
DATA_FILENAME = "Iris.csv"

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_theme(style="whitegrid")


def ensure_output_directory() -> None:
    """Create the outputs directory if it does not exist."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)


def ensure_models_directory() -> None:
    """Create the models directory if it does not exist."""
    MODELS_DIRECTORY.mkdir(parents=True, exist_ok=True)


def load_dataset(data_directory: Path, file_name: str) -> pd.DataFrame:
    """Load the Iris dataset from the data directory."""
    dataset_path = data_directory / file_name

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. Change DATA_FILENAME in src/main.py if needed."
        )

    return pd.read_csv(dataset_path)


def get_target_column(dataframe: pd.DataFrame) -> str:
    """Detect the target column used for classification."""
    target_candidates = ("species", "class", "label", "target", "outcome")

    for column_name in dataframe.columns:
        if any(candidate in column_name.lower() for candidate in target_candidates):
            return column_name

    return dataframe.columns[-1]


def analyze_dataset(dataframe: pd.DataFrame) -> None:
    """Display the basic dataset-understanding checks."""
    target_column = get_target_column(dataframe)

    print("\n=== Dataset Understanding ===")
    print("info(): shows the column names, non-null counts, and data types.")
    dataframe.info()

    print("\ndescribe(): shows summary statistics for numeric columns and categorical counts where available.")
    print(dataframe.describe(include="all"))

    print("\nMissing values: show whether any column needs cleaning.")
    print(dataframe.isna().sum())

    duplicate_count = dataframe.duplicated().sum()
    print(f"\nDuplicate rows: {duplicate_count}")
    print("This tells us whether duplicate records are present and may need to be removed.")

    unique_classes = dataframe[target_column].nunique(dropna=True)
    print(f"\nUnique classes in '{target_column}': {unique_classes}")
    print("This confirms how many flower species are present in the target column.")

    print("\nClass distribution:")
    print(dataframe[target_column].value_counts(dropna=False))
    print("This shows whether the dataset is balanced across the species classes.")


def get_numeric_feature_columns(dataframe: pd.DataFrame, target_column: str) -> list[str]:
    """Return numeric feature columns excluding the identifier column."""
    numeric_columns = dataframe.select_dtypes(include="number").columns.tolist()
    return [column for column in numeric_columns if column.lower() != "id" and column != target_column]


def save_current_figure(file_name: str) -> Path:
    """Save the active matplotlib figure into the outputs directory."""
    ensure_output_directory()
    output_path = OUTPUT_DIRECTORY / file_name
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return output_path


def perform_eda(dataframe: pd.DataFrame) -> None:
    """Create and save the required exploratory data analysis visuals."""
    target_column = get_target_column(dataframe)
    numeric_columns = get_numeric_feature_columns(dataframe, target_column)

    print("\n=== Exploratory Data Analysis ===")

    print("Creating species count plot...")
    plt.figure(figsize=(8, 5))
    sns.countplot(data=dataframe, x=target_column, hue=target_column, legend=False)
    plt.title("Species Count Plot")
    plt.xlabel("Species")
    plt.ylabel("Count")
    output_path = save_current_figure("species_count_plot.png")
    print(f"Saved: {output_path}")
    print("Insight: this plot shows whether the classes are balanced across all species.")

    print("Creating histograms for numerical features...")
    histogram_axes = dataframe[numeric_columns].hist(bins=20, figsize=(12, 8), edgecolor="black")
    plt.suptitle("Histograms of Numerical Features", y=1.02)
    output_path = save_current_figure("histograms.png")
    print(f"Saved: {output_path}")
    print("Insight: histograms show how each measurement is distributed and whether any feature is skewed.")

    print("Creating box plots for outlier analysis...")
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=dataframe[numeric_columns])
    plt.title("Box Plots for Numerical Features")
    plt.xlabel("Features")
    plt.ylabel("Values")
    output_path = save_current_figure("box_plots.png")
    print(f"Saved: {output_path}")
    print("Insight: box plots help us spot outliers and compare the spread of each feature.")

    print("Creating pair plot...")
    pairplot = sns.pairplot(
        dataframe,
        hue=target_column,
        corner=True,
        diag_kind="hist",
        plot_kws={"alpha": 0.8, "s": 50},
    )
    pairplot.fig.suptitle("Pair Plot Colored by Species", y=1.02)
    pairplot.fig.savefig(OUTPUT_DIRECTORY / "pair_plot.png", dpi=300, bbox_inches="tight")
    plt.close(pairplot.fig)
    print(f"Saved: {OUTPUT_DIRECTORY / 'pair_plot.png'}")
    print("Insight: the pair plot shows which feature combinations separate the species most clearly.")

    print("Creating correlation heatmap...")
    plt.figure(figsize=(8, 6))
    correlation_matrix = dataframe[numeric_columns].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f", square=True)
    plt.title("Correlation Heatmap")
    output_path = save_current_figure("correlation_heatmap.png")
    print(f"Saved: {output_path}")
    print("Insight: the heatmap shows which measurements are strongly related to each other.")

    print("Creating scatter plots for important feature pairs...")
    scatter_pairs = [
        ("SepalLengthCm", "PetalLengthCm"),
        ("SepalLengthCm", "PetalWidthCm"),
        ("PetalLengthCm", "PetalWidthCm"),
    ]
    available_pairs = [
        (x_column, y_column)
        for x_column, y_column in scatter_pairs
        if x_column in dataframe.columns and y_column in dataframe.columns
    ]

    if available_pairs:
        figure, axes = plt.subplots(1, len(available_pairs), figsize=(6 * len(available_pairs), 5))
        if len(available_pairs) == 1:
            axes = [axes]

        for axis, (x_column, y_column) in zip(axes, available_pairs):
            sns.scatterplot(data=dataframe, x=x_column, y=y_column, hue=target_column, ax=axis, s=60)
            axis.set_title(f"{x_column} vs {y_column}")

        figure.tight_layout()
        figure.savefig(OUTPUT_DIRECTORY / "scatter_plots.png", dpi=300, bbox_inches="tight")
        plt.close(figure)
        print(f"Saved: {OUTPUT_DIRECTORY / 'scatter_plots.png'}")
        print("Insight: the scatter plots usually reveal that petal measurements separate species best.")
    else:
        print("Scatter plots were skipped because the expected columns were not found.")


def clean_dataset(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Remove unnecessary columns and clean common data quality issues."""
    cleaned_frame = dataframe.copy()
    target_column = get_target_column(cleaned_frame)

    print("\n=== Data Cleaning ===")
    print(f"Starting shape: {cleaned_frame.shape}")

    id_columns = [column for column in cleaned_frame.columns if column.lower() == "id" or column.lower().endswith("_id")]
    if id_columns:
        print(f"Removing ID-like column(s): {id_columns}")
        cleaned_frame = cleaned_frame.drop(columns=id_columns)
    else:
        print("No ID-like columns found.")

    duplicate_rows = cleaned_frame.duplicated().sum()
    if duplicate_rows > 0:
        print(f"Removing duplicate rows: {duplicate_rows}")
        cleaned_frame = cleaned_frame.drop_duplicates()
    else:
        print("No duplicate rows found.")

    missing_values = cleaned_frame.isna().sum()
    if missing_values.any():
        print("Missing values detected. Filling numeric columns with the median and categorical columns with the mode.")
        numeric_columns = cleaned_frame.select_dtypes(include="number").columns
        categorical_columns = [column for column in cleaned_frame.columns if column not in numeric_columns]

        for column in numeric_columns:
            if cleaned_frame[column].isna().any():
                cleaned_frame[column] = cleaned_frame[column].fillna(cleaned_frame[column].median())

        for column in categorical_columns:
            if cleaned_frame[column].isna().any():
                mode_values = cleaned_frame[column].mode(dropna=True)
                if not mode_values.empty:
                    cleaned_frame[column] = cleaned_frame[column].fillna(mode_values.iloc[0])
    else:
        print("No missing values found.")

    print(f"Cleaned shape: {cleaned_frame.shape}")
    return cleaned_frame


def prepare_features_and_target(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, LabelEncoder | None]:
    """Separate features and target and encode the target when needed."""
    target_column = get_target_column(dataframe)
    feature_frame = dataframe.drop(columns=[target_column])
    target_series = dataframe[target_column]

    print("\n=== Feature and Target Preparation ===")
    print(f"Target column: {target_column}")

    if not pd.api.types.is_numeric_dtype(target_series):
        print("Target labels are text, so label encoding is being applied.")
        encoder = LabelEncoder()
        encoded_target = pd.Series(encoder.fit_transform(target_series), name=target_column)
        print("Label mapping:")
        for class_index, class_name in enumerate(encoder.classes_):
            print(f"  {class_index} -> {class_name}")
    else:
        print("Target labels are already numeric. No encoding is required.")
        encoder = None
        encoded_target = target_series.copy()

    print(f"Feature matrix shape: {feature_frame.shape}")
    print(f"Target vector shape: {encoded_target.shape}")
    print("This separation prepares the data for model training.")

    return feature_frame, encoded_target, encoder


def split_train_test(
    features: pd.DataFrame,
    target: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split the dataset into training and testing subsets."""
    print("\n=== Train/Test Split ===")
    print("We use an 80/20 split so the model trains on most of the data and is tested on unseen examples.")
    print("random_state=42 keeps the split reproducible.")

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    print(f"Training features shape: {x_train.shape}")
    print(f"Testing features shape: {x_test.shape}")
    print(f"Training target shape: {y_train.shape}")
    print(f"Testing target shape: {y_test.shape}")

    return x_train, x_test, y_train, y_test


def train_models(
    x_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, object]:
    """Train the required classification models and return the fitted models."""
    print("\n=== Model Training ===")

    model_registry: dict[str, object] = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "KNN": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "SVM": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", SVC(kernel="rbf", random_state=42)),
            ]
        ),
    }

    trained_models: dict[str, object] = {}

    for model_name, model in model_registry.items():
        print(f"Training {model_name}...")
        model.fit(x_train, y_train)
        trained_models[model_name] = model
        print(f"{model_name} trained successfully.")

    print("All models have been trained.")
    return trained_models


def evaluate_models(
    trained_models: dict[str, object],
    x_test: pd.DataFrame,
    y_test: pd.Series,
    encoder: LabelEncoder | None,
) -> dict[str, float]:
    """Evaluate each model and print accuracy, confusion matrix, and classification report."""
    print("\n=== Model Evaluation ===")

    if encoder is not None:
        class_names = list(encoder.classes_)
        labels = list(range(len(class_names)))
    else:
        class_names = sorted(str(value) for value in pd.unique(y_test))
        labels = sorted(pd.unique(y_test))

    accuracy_results: dict[str, float] = {}

    for model_name, model in trained_models.items():
        print("\n" + "=" * 70)
        print(f"{model_name}")
        print("=" * 70)

        y_pred = model.predict(x_test)
        accuracy = accuracy_score(y_test, y_pred)
        accuracy_results[model_name] = accuracy

        print(f"Accuracy: {accuracy:.4f}")
        print("Confusion Matrix:")
        confusion_matrix_frame = confusion_matrix(y_test, y_pred, labels=labels)
        print(pd.DataFrame(confusion_matrix_frame, index=class_names, columns=class_names))
        print("Classification Report:")
        print(classification_report(y_test, y_pred, labels=labels, target_names=class_names, zero_division=0))

    return accuracy_results


def compare_models(accuracy_results: dict[str, float]) -> tuple[pd.DataFrame, str, float]:
    """Build a comparison table and identify the best-performing model."""
    print("\n=== Model Comparison ===")

    comparison_frame = pd.DataFrame(
        sorted(accuracy_results.items(), key=lambda item: item[1], reverse=True),
        columns=["Model", "Accuracy"],
    )

    print(comparison_frame)

    best_model_name = comparison_frame.iloc[0]["Model"]
    best_accuracy = float(comparison_frame.iloc[0]["Accuracy"])

    print(f"Best-performing model: {best_model_name}")
    print(f"Best accuracy: {best_accuracy:.4f}")

    return comparison_frame, best_model_name, best_accuracy


def get_feature_importance_values(model: object) -> pd.Series | None:
    """Extract feature importance values from a model when supported."""
    if hasattr(model, "feature_importances_"):
        return pd.Series(model.feature_importances_)

    if hasattr(model, "named_steps"):
        final_step = list(model.named_steps.values())[-1]
        if hasattr(final_step, "feature_importances_"):
            return pd.Series(final_step.feature_importances_)

    return None


def visualize_feature_importance(
    trained_models: dict[str, object],
    best_model_name: str,
    feature_names: list[str],
) -> None:
    """Plot feature importance for the best model or a tree-based fallback."""
    print("\n=== Feature Importance ===")

    selected_model_name = best_model_name
    selected_model = trained_models[best_model_name]
    importance_values = get_feature_importance_values(selected_model)

    if importance_values is None and "Random Forest" in trained_models:
        selected_model_name = "Random Forest"
        selected_model = trained_models["Random Forest"]
        importance_values = get_feature_importance_values(selected_model)

    if importance_values is None:
        print("The selected model does not support feature importance, and no fallback model was available.")
        return

    importance_frame = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": importance_values.values,
        }
    ).sort_values(by="Importance", ascending=False)

    ensure_output_directory()
    plt.figure(figsize=(8, 5))
    sns.barplot(data=importance_frame, x="Importance", y="Feature", color="#4C72B0")
    plt.title(f"Feature Importance - {selected_model_name}")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    output_path = OUTPUT_DIRECTORY / "feature_importance.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_path}")
    if selected_model_name != best_model_name:
        print(f"The best model ({best_model_name}) does not expose feature importance, so Random Forest was used as a fallback.")
    print("Insight: larger importance values indicate features that influence the model more strongly.")
    print(importance_frame)


def get_user_measurements() -> pd.DataFrame:
    """Collect Iris measurements from the user for prediction."""
    print("\n=== New Sample Prediction ===")
    print("Enter the flower measurements below.")

    sepal_length = float(input("Sepal Length: "))
    sepal_width = float(input("Sepal Width: "))
    petal_length = float(input("Petal Length: "))
    petal_width = float(input("Petal Width: "))

    return pd.DataFrame(
        [
            [sepal_length, sepal_width, petal_length, petal_width],
        ],
        columns=["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"],
    )


def make_prediction(
    best_model: object,
    encoder: LabelEncoder | None,
    feature_names: list[str],
) -> None:
    """Predict the Iris species for a user-provided sample."""
    sample_frame = get_user_measurements()
    sample_frame = sample_frame[feature_names]

    prediction = best_model.predict(sample_frame)[0]

    if encoder is not None:
        predicted_species = encoder.inverse_transform([prediction])[0]
    else:
        predicted_species = prediction

    print("\nPrediction Result")
    print(f"Predicted label: {prediction}")
    print(f"Predicted species: {predicted_species}")


def save_best_model(model: object, model_name: str) -> Path:
    """Save the best trained model to disk using joblib."""
    ensure_models_directory()
    safe_model_name = model_name.lower().replace(" ", "_")
    output_path = MODELS_DIRECTORY / f"{safe_model_name}_model.joblib"
    joblib.dump(model, output_path)
    print("\n=== Model Saving ===")
    print(f"Saved best model to: {output_path}")
    return output_path


def main() -> None:
    """Load, preview, understand, and clean the Iris dataset."""
    try:
        dataframe = load_dataset(DATA_DIRECTORY, DATA_FILENAME)
    except FileNotFoundError as error:
        print(f"Error: {error}")
        return

    print(f"Dataset loaded from: {DATA_DIRECTORY / DATA_FILENAME}")
    print("\nFirst 5 rows:")
    print(dataframe.head())
    print("\nLast 5 rows:")
    print(dataframe.tail())
    print(f"\nShape: {dataframe.shape}")
    print("\nColumn names:")
    print(list(dataframe.columns))

    analyze_dataset(dataframe)
    perform_eda(dataframe)

    cleaned_dataframe = clean_dataset(dataframe)
    features, target, encoder = prepare_features_and_target(cleaned_dataframe)

    x_train, x_test, y_train, y_test = split_train_test(features, target)
    trained_models = train_models(x_train, y_train)
    accuracy_results = evaluate_models(trained_models, x_test, y_test, encoder)
    comparison_frame, best_model_name, best_accuracy = compare_models(accuracy_results)
    visualize_feature_importance(trained_models, best_model_name, list(features.columns))
    make_prediction(trained_models[best_model_name], encoder, list(features.columns))
    save_best_model(trained_models[best_model_name], best_model_name)

    

if __name__ == "__main__":
    main()
