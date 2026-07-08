# Iris Flower Classification

## Project Description

This project is a complete machine learning application for classifying Iris flowers into one of three species based on four measurements: sepal length, sepal width, petal length, and petal width.

The project is built as a real Python application in VS Code, not as a notebook tutorial. It includes dataset loading, exploration, data cleaning, preprocessing, model training, evaluation, comparison, feature importance, interactive prediction, and model saving.

## Objective

The goal of this project is to build a reliable classification pipeline that can predict the species of a flower from its measurements and save the best-performing model for later use.

## Technologies Used

- Python 3
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- openpyxl
- joblib

## Folder Structure

```text
Iris-Flower-Classification/
├── data/
│   └── Iris.csv
├── models/
│   └── svm_model.joblib
├── outputs/
│   ├── box_plots.png
│   ├── correlation_heatmap.png
│   ├── feature_importance.png
│   ├── histograms.png
│   ├── pair_plot.png
│   ├── scatter_plots.png
│   └── species_count_plot.png
├── src/
│   └── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation Steps

1. Clone or open the project folder in VS Code.
2. Make sure Python 3 is installed.
3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
python src/main.py
```

## Workflow

1. Load the Iris dataset from `data/Iris.csv`.
2. Inspect the dataset using `info()`, `describe()`, missing value checks, duplicate checks, class counts, and class distribution.
3. Perform exploratory data analysis and save the charts in `outputs/`.
4. Clean the data by removing the ID column and duplicate rows.
5. Prepare features and target values, including label encoding for text labels.
6. Split the data into training and testing sets.
7. Train multiple models.
8. Evaluate every model using accuracy, confusion matrix, and classification report.
9. Compare the models and select the best-performing one.
10. Visualize feature importance using a tree-based fallback when needed.
11. Ask the user for new flower measurements and make a prediction.
12. Save the best model with `joblib`.

## Model Comparison

The following models were trained and evaluated:

- Logistic Regression
- K-Nearest Neighbors
- Decision Tree
- Random Forest
- Support Vector Machine

On the current split, the best-performing model was:

- SVM with accuracy of 0.9667

## Results

- The dataset is balanced across the three Iris species.
- Petal measurements provide the strongest separation between classes.
- SVM achieved the best accuracy in the final comparison.
- The trained best model was saved to `models/svm_model.joblib`.

## Future Improvements

- Add cross-validation for more stable performance estimates.
- Tune model hyperparameters with grid search or randomized search.
- Build a simple web interface or command-line interface for predictions.
- Add automated tests for the data pipeline and prediction flow.

## Notes

- The current project uses the CSV file available in `data/Iris.csv`.
- If you replace the dataset file, update `DATA_FILENAME` in `src/main.py`.
- To inspect the saved model, run `python src/inspect_model.py` from the project root, or pass a model path such as `python src/inspect_model.py models/svm_model.joblib`.