# Student ID: 13890433
# Name: 葉漢

# Build file paths that work on any computer
from pathlib import Path

# Load and handle tabular data
import pandas as pd
# Build the web app
import streamlit as st
# Tree-based models
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
# Linear model
from sklearn.linear_model import LogisticRegression
# Evaluation metrics
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
# Split data into training and test sets
from sklearn.model_selection import train_test_split
# Nearest-neighbour model
from sklearn.neighbors import KNeighborsClassifier
# Chain scaling and a model together
from sklearn.pipeline import make_pipeline
# Scale features to mean 0 and variance 1
from sklearn.preprocessing import StandardScaler
# Support vector machine model
from sklearn.svm import SVC

# The dataset sits next to this script
DATA_FILE = Path(__file__).parent / "winequality-white.csv"
# Names of the three quality groups, from worst to best
GROUPS = ["Low (3-5)", "Medium (6)", "High (7-9)"]


# Reuse the loaded data between page reruns
@st.cache_data
# Read the dataset and prepare the class labels
def load_data(grouped, drop_duplicates):
    # The file uses semicolons as separators
    data = pd.read_csv(DATA_FILE, sep=";")
    # Check whether repeated rows should be removed
    if drop_duplicates:
        # Remove them so the same wine is not in both train and test sets
        data = data.drop_duplicates(ignore_index=True)
    # Check whether the scores should be grouped
    if grouped:
        # Split the scores into 0-5, 6 and 7-10
        data["quality"] = pd.cut(data["quality"], [-1, 5, 6, 10], labels=GROUPS)
    # Store the labels as text because they are classes, not quantities
    data["quality"] = data["quality"].astype(str)
    # Return the prepared table
    return data


# List the classes from worst to best
def get_classes(data, grouped):
    # Groups have a fixed order, and single scores can be sorted
    return GROUPS if grouped else sorted(data["quality"].unique())


# Create the five untrained classifiers
def build_models(neighbours, svm_c, trees):
    # Map each display name to its model
    return {
        # Simple linear baseline
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        # Vote of the most similar wines, where closer ones count more
        "K-Nearest Neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(neighbours, weights="distance")),
        # Non-linear boundary with an RBF kernel
        "Support Vector Machine": make_pipeline(StandardScaler(), SVC(C=svm_c)),
        # Average of many decision trees
        "Random Forest": RandomForestClassifier(trees, random_state=42, n_jobs=-1),
        # Like a random forest, but with more random splits
        "Extra Trees": ExtraTreesClassifier(trees, random_state=42, n_jobs=-1),
    }


# Calculate the evaluation scores of one model
def evaluate(actual, predicted):
    # Weighted scores count each class by its size, and macro counts all classes equally
    return {
        # Share of correct predictions
        "Accuracy": accuracy_score(actual, predicted),
        # How often a predicted class is right
        "Precision": precision_score(actual, predicted, average="weighted", zero_division=0),
        # How many wines of each class are found
        "Recall": recall_score(actual, predicted, average="weighted", zero_division=0),
        # Balance of precision and recall
        "F1": f1_score(actual, predicted, average="weighted", zero_division=0),
        # F1 where rare classes matter as much as common ones
        "Macro F1": f1_score(actual, predicted, average="macro", zero_division=0),
    }


# Retrain only when a setting changes
@st.cache_resource(max_entries=5, show_spinner="Training models...")
# Train and evaluate every model
def train_models(grouped, drop_duplicates, test_size, neighbours, svm_c, trees):
    # Get the dataset
    data = load_data(grouped, drop_duplicates)
    # Use the 11 chemical attributes as inputs
    X = data.drop(columns="quality")
    # Use the quality as the class label
    y = data["quality"]
    # Split the data and keep the class proportions equal
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)
    # Create the classifiers
    models = build_models(neighbours, svm_c, trees)
    # Store the test predictions of each model
    predictions = {}
    # Go through the models one by one
    for name, model in models.items():
        # Train on the training set
        model.fit(X_train, y_train)
        # Predict the unseen test set
        predictions[name] = model.predict(X_test)
    # Put the scores in a table with one row per model
    scores = pd.DataFrame({name: evaluate(y_test, p) for name, p in predictions.items()}).T
    # Return everything the page needs
    return models, scores, y_test, predictions


# Draw the sidebar and return the chosen settings
def show_sidebar():
    # Title of the sidebar
    st.sidebar.header("Settings")
    # Choose between three groups and the original scores
    target = st.sidebar.radio("Classes to predict", ["3 quality groups", "Original scores (3-9)"])
    # Return the settings by name
    return {
        # True when the three groups are selected
        "grouped": target == "3 quality groups",
        # Data cleaning option
        "drop_duplicates": st.sidebar.checkbox("Remove duplicate rows", True, help="Duplicates inflate the scores."),
        # Share of data used for testing
        "test_size": st.sidebar.slider("Test set size", 0.1, 0.4, 0.2, 0.05),
        # Number of neighbours for KNN
        "neighbours": st.sidebar.slider("KNN: neighbours", 1, 30, 15),
        # Regularisation setting for SVM
        "svm_c": st.sidebar.slider("SVM: C", 0.1, 10.0, 1.0, 0.1),
        # Number of trees in both tree models
        "trees": st.sidebar.slider("Tree models: trees", 50, 500, 300, 50),
    }


# Show the dataset
def show_data(data, features, classes):
    # Summarise the dataset
    st.write(f"{len(data)} wines, {len(features)} attributes, {len(classes)} quality classes")
    # Show the first 100 rows
    st.dataframe(data.head(100))
    # Heading for the statistics table
    st.subheader("Statistics")
    # Show the mean, spread and range of each attribute
    st.dataframe(data[features].describe())
    # Heading for the class chart
    st.subheader("Wines per quality class")
    # Count the wines in each class, from worst to best
    counts = data["quality"].value_counts().reindex(classes)
    # Show how balanced the classes are
    st.bar_chart(counts, x_label="Quality", y_label="Wines", sort=False)
    # Choose an attribute to compare, starting with alcohol
    feature = st.selectbox("Average attribute value by quality", features, index=len(features) - 1)
    # Calculate its mean for each class
    means = data.groupby("quality")[feature].mean().reindex(classes)
    # Plot the means
    st.bar_chart(means, x_label="Quality", y_label=feature, sort=False)


# Show how well the models perform
def show_evaluation(models, scores, y_test, predictions, features, classes):
    # Announce the best model
    st.success(f"Best model by F1: {scores['F1'].idxmax()} ({scores['F1'].max():.3f})")
    # Compare the scores in a table
    st.dataframe(scores.style.format("{:.3f}").highlight_max(color="#8fd19e"))
    # Explain the metrics
    st.caption("Precision, Recall and F1 are weighted by class size. Macro F1 counts every class equally.")
    # Compare the scores in a figure
    st.bar_chart(scores[["Accuracy", "F1", "Macro F1"]], stack=False, y_label="Score")
    # Choose a model to inspect
    chosen = st.selectbox("Confusion matrix for", list(models), index=len(models) - 1)
    # Count actual versus predicted classes
    matrix = confusion_matrix(y_test, predictions[chosen], labels=classes)
    # Label the rows and columns
    table = pd.DataFrame(matrix, [f"Actual {c}" for c in classes], [f"Predicted {c}" for c in classes])
    # Show the matrix as a heatmap
    st.dataframe(table.style.background_gradient(cmap="Blues", axis=None))
    # Heading for the importance chart
    st.subheader("Random Forest feature importance")
    # Get the importance of each attribute
    importance = pd.Series(models["Random Forest"].feature_importances_, features)
    # Show which attributes matter most
    st.bar_chart(importance, horizontal=True, x_label="Importance", y_label="")


# Let the user enter a wine and classify it
def show_prediction(models, data, features):
    # Group the inputs so they are submitted together
    with st.form("wine"):
        # Arrange the inputs in three columns
        columns = st.columns(3)
        # Store the value entered for each attribute
        wine = {}
        # Create one input per attribute
        for i, name in enumerate(features):
            # Find the attribute's range and typical value
            low, high, middle = data[name].min(), data[name].max(), data[name].median()
            # Limit the input to the range in the data
            wine[name] = columns[i % 3].number_input(name, float(low), float(high), float(middle), format="%.4f")
        # Button that submits the form
        submitted = st.form_submit_button("Predict quality")
    # Continue only after the button is pressed
    if submitted:
        # Ask every model to classify the wine
        results = {name: model.predict(pd.DataFrame([wine]))[0] for name, model in models.items()}
        # Show the classification results
        st.table(pd.Series(results, name="Predicted quality"))


# Run the whole app
def main():
    # Configure the browser page
    st.set_page_config(page_title="White Wine Classifier", page_icon="🍷", layout="wide")
    # Show the page title
    st.title("🍷 White Wine Quality Classifier")
    # Get the settings chosen by the user
    settings = show_sidebar()
    # Load the selected version of the data
    data = load_data(settings["grouped"], settings["drop_duplicates"])
    # Get the names of the input attributes
    features = list(data.columns.drop("quality"))
    # Get the ordered class names
    classes = get_classes(data, settings["grouped"])
    # Train the models, or reuse the cached ones
    models, scores, y_test, predictions = train_models(**settings)
    # Create three page sections
    data_tab, evaluation_tab, prediction_tab = st.tabs(["Data", "Model evaluation", "Predict"])
    # Fill the data section
    with data_tab:
        # Show tables and charts of the dataset
        show_data(data, features, classes)
    # Fill the evaluation section
    with evaluation_tab:
        # Show the model scores
        show_evaluation(models, scores, y_test, predictions, features, classes)
    # Fill the prediction section
    with prediction_tab:
        # Show the prediction form
        show_prediction(models, data, features)


# Start the app when this file is run
if __name__ == "__main__":
    # Call the main function
    main()
