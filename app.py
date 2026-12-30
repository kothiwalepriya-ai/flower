import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

st.title("🌸 Iris Flower Prediction")
st.write("Supervised Machine Learning Project")

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X, y)

st.subheader("Enter Flower Measurements")

sepal_length = st.number_input("Sepal Length", 0.0, 10.0, 5.1)
sepal_width = st.number_input("Sepal Width", 0.0, 10.0, 3.5)
petal_length = st.number_input("Petal Length", 0.0, 10.0, 1.4)
petal_width = st.number_input("Petal Width", 0.0, 10.0, 0.2)

if st.button("Predict Flower"):
    prediction = model.predict([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    flower = iris.target_names[prediction[0]]

    st.success(f"Predicted Flower: {flower}")


    import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Iris Prediction", page_icon="🌸")

st.title("🌸 Iris Flower Prediction")
st.write("Supervised Machine Learning Project")

# Load Kaggle dataset
@st.cache_data
def load_data():
    return pd.read_csv("Iris.csv")

try:
    data = load_data()
except FileNotFoundError:
    st.error("Iris.csv not found. Place it in the project folder.")
    st.stop()

# Remove extra spaces from column names
data.columns = data.columns.str.strip()

# Dataset information
st.subheader("Dataset Preview")
st.dataframe(data.head(10))

st.subheader("Dataset Information")
st.write("Total Rows:", data.shape[0])
st.write("Total Columns:", data.shape[1])

st.subheader("Dataset Statistics")
st.write(data.describe())

# Select features and target
features = [
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm"
]

target = "Species"

# Check required columns
if not all(col in data.columns for col in features + [target]):
    st.error("Dataset columns do not match the expected Kaggle Iris format.")
    st.write("Available columns:", list(data.columns))
    st.stop()

X = data[features]
y = data[target]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

st.subheader("Model Accuracy")
st.success(f"Accuracy: {accuracy * 100:.2f}%")

# Prediction section
st.subheader("Predict Flower Species")

sepal_length = st.number_input("Sepal Length (cm)", 0.0, 10.0, 5.1)
sepal_width = st.number_input("Sepal Width (cm)", 0.0, 10.0, 3.5)
petal_length = st.number_input("Petal Length (cm)", 0.0, 10.0, 1.4)
petal_width = st.number_input("Petal Width (cm)", 0.0, 10.0, 0.2)

if st.button("Predict Flower"):
    input_data = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=features
    )

    result = model.predict(input_data)

    st.success(f"Predicted Flower: {result[0]}")



import gradio as gr
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load Kaggle dataset
data = pd.read_csv("Iris.csv")

# Features and target
features = [
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm"
]

X = data[features]
y = data["Species"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Accuracy
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

# Prediction function
def predict_flower(sepal_length, sepal_width,
                   petal_length, petal_width):

    input_data = pd.DataFrame(
        [[sepal_length, sepal_width,
          petal_length, petal_width]],
        columns=features
    )

    result = model.predict(input_data)

    return result[0]

# Gradio interface
with gr.Blocks(title="Iris Flower Prediction") as demo:

    gr.Markdown("# 🌸 Iris Flower Prediction")
    gr.Markdown("Supervised Machine Learning Project")

    gr.Markdown(f"### Model Accuracy: {accuracy * 100:.2f}%")

    gr.Markdown("### Enter Flower Measurements")

    sepal_length = gr.Number(label="Sepal Length", value=5.1)
    sepal_width = gr.Number(label="Sepal Width", value=3.5)
    petal_length = gr.Number(label="Petal Length", value=1.4)
    petal_width = gr.Number(label="Petal Width", value=0.2)

    predict_button = gr.Button("Predict Flower")

    output = gr.Textbox(label="Predicted Species")

    predict_button.click(
        fn=predict_flower,
        inputs=[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ],
        outputs=output
    )

    gr.Markdown("### Dataset Preview")
    gr.Dataframe(data.head(10))

# Launch application
demo.launch()