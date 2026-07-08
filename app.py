"""Streamlit app for Iris Flower Classification.

This web app loads the already trained model from models/svm_model.joblib and
lets users enter flower measurements to predict the Iris species.
"""

from pathlib import Path

import joblib
import streamlit as st


PROJECT_TITLE = "Iris Flower Classification"
MODEL_PATH = Path("models") / "svm_model.joblib"
CLASS_NAMES = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
PROJECT_INFO = {
    "Project Name": PROJECT_TITLE,
    "Machine Learning Algorithm Used": "Support Vector Machine (SVM)",
    "Best Accuracy": "0.9667",
    "Number of Classes": "3",
    "Number of Features": "4",
}
DEFAULT_VALUES = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}


def load_model(model_path: Path):
    """Load the saved model from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Make sure the trained model exists in the models folder."
        )

    return joblib.load(model_path)


def predict_species(model, sepal_length: float, sepal_width: float, petal_length: float, petal_width: float) -> str:
    """Predict the Iris species from the four flower measurements."""
    input_features = [[sepal_length, sepal_width, petal_length, petal_width]]
    predicted_label = model.predict(input_features)[0]

    if isinstance(predicted_label, str):
        return predicted_label

    try:
        return CLASS_NAMES[int(predicted_label)]
    except (ValueError, IndexError, TypeError):
        return str(predicted_label)


def show_sidebar() -> None:
    """Render project metadata in the sidebar."""
    st.sidebar.header("Project Information")
    for label, value in PROJECT_INFO.items():
        st.sidebar.write(f"**{label}:** {value}")


def show_optional_visuals() -> None:
    """Display saved plots if they exist in the outputs folder."""
    st.subheader("Saved Project Visuals")

    visuals = [
        ("Species Count Plot", Path("outputs") / "species_count_plot.png"),
        ("Pair Plot", Path("outputs") / "pair_plot.png"),
        ("Correlation Heatmap", Path("outputs") / "correlation_heatmap.png"),
        ("Feature Importance Plot", Path("outputs") / "feature_importance.png"),
    ]

    columns = st.columns(2)
    visual_index = 0

    for visual_name, visual_path in visuals:
        if visual_path.exists():
            with columns[visual_index % 2]:
                st.caption(visual_name)
                st.image(str(visual_path), use_container_width=True)
                visual_index += 1


def main() -> None:
    """Build the Streamlit interface."""
    st.set_page_config(page_title=PROJECT_TITLE, page_icon="🌸", layout="wide")

    st.title(PROJECT_TITLE)
    st.write(
        "Enter the flower measurements below to predict the Iris species using the trained machine learning model."
    )

    show_sidebar()

    left_column, right_column = st.columns([1, 1])

    with left_column:
        st.subheader("Enter Measurements")
        with st.form("prediction_form"):
            sepal_length = st.number_input(
                "Sepal Length (cm)",
                min_value=0.0,
                max_value=10.0,
                value=float(DEFAULT_VALUES["sepal_length"]),
                step=0.1,
            )
            sepal_width = st.number_input(
                "Sepal Width (cm)",
                min_value=0.0,
                max_value=10.0,
                value=float(DEFAULT_VALUES["sepal_width"]),
                step=0.1,
            )
            petal_length = st.number_input(
                "Petal Length (cm)",
                min_value=0.0,
                max_value=10.0,
                value=float(DEFAULT_VALUES["petal_length"]),
                step=0.1,
            )
            petal_width = st.number_input(
                "Petal Width (cm)",
                min_value=0.0,
                max_value=10.0,
                value=float(DEFAULT_VALUES["petal_width"]),
                step=0.1,
            )

            predict_button = st.form_submit_button("Predict")

    with right_column:
        st.subheader("Prediction Result")

        if predict_button:
            try:
                model = load_model(MODEL_PATH)
                predicted_species = predict_species(
                    model,
                    sepal_length,
                    sepal_width,
                    petal_length,
                    petal_width,
                )

                st.success(f"🌸 Predicted Species: {predicted_species}")
            except FileNotFoundError as error:
                st.error(str(error))
            except ValueError:
                st.error("Please enter valid numeric values for all four measurements.")
            except Exception as error:
                st.error(f"Prediction failed: {error}")
        else:
            st.info("Enter measurements and click Predict to see the species result.")

    st.divider()
    show_optional_visuals()


if __name__ == "__main__":
    main()