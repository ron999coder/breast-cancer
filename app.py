from flask import Flask, render_template, request
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

app = Flask(__name__)

# =====================
# Logistic Regression from Scratch
# =====================

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def initialize_weights_and_bias(dim):
    w = np.random.randn(dim, 1) * 0.01
    b = 0
    return w, b

def forward_backward(w, b, X, Y):
    m = X.shape[1]
    Z = np.dot(w.T, X) + b
    A = sigmoid(Z)

    cost = (-1/m) * np.sum(Y*np.log(A) + (1-Y)*np.log(1-A))
    dw = (1/m) * np.dot(X, (A - Y).T)
    db = (1/m) * np.sum(A - Y)

    return dw, db

def train_model(X, Y, lr=0.01, iterations=1000):
    w, b = initialize_weights_and_bias(X.shape[0])

    for _ in range(iterations):
        dw, db = forward_backward(w, b, X, Y)
        w -= lr * dw
        b -= lr * db

    return w, b

def predict(w, b, X):
    Z = sigmoid(np.dot(w.T, X) + b)
    return (Z > 0.5).astype(int)

# =====================
# Load & Train Model
# =====================

data = pd.read_csv("data.csv")
data.drop(['id', 'Unnamed: 32'], axis=1, inplace=True)
data['diagnosis'] = data['diagnosis'].map({'M': 1, 'B': 0})

Y = data['diagnosis'].values
X = data.drop('diagnosis', axis=1)

# Normalize
X = (X - X.min()) / (X.max() - X.min())

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.15, random_state=42
)

X_train = X_train.T
Y_train = Y_train.T

# Train once when app starts
import pickle

with open("breast_cancer_model.pkl", "rb") as f:
    model = pickle.load(f)

weights = model["weights"]
bias = model["bias"]


# =====================
# Routes
# =====================

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        values = [float(x) for x in request.form.values()]
        values = np.array(values).reshape(-1, 1)

        y_pred = predict(weights, bias, values)

        prediction = "Malignant (Cancerous)" if y_pred == 1 else "Benign (Non-Cancerous)"

    return render_template("index.html", prediction=prediction)
@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/model")
def model():
    return render_template("model.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
