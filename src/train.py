import pyarrow.parquet as pq
import pandas as pd
import numpy as np
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from scipy.sparse import vstack

from utils import clean_text
from model import create_model, train_model

np.random.seed(42)

BASE_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.dirname(BASE_DIR)

data_path = os.path.join(ROOT_DIR, "dataset_10M.parquet")
save_dir = os.path.join(ROOT_DIR, "final_models")

os.makedirs(save_dir, exist_ok=True)

pf = pq.ParquetFile(data_path)
df = pf.read_row_group(0).to_pandas()

df = df.sample(50000, random_state=42)
df["DATA"] = df["DATA"].apply(clean_text)

# Split (20-60-20)
train_df, temp_df = train_test_split(
    df,
    test_size=0.8,
    random_state=42,
    stratify=df["TOPIC"]
)

pool_df, test_df = train_test_split(
    temp_df,
    test_size=0.25,
    random_state=42,
    stratify=temp_df["TOPIC"]
)

print(f"Train Size: {len(train_df)}")
print(f"Pool Size: {len(pool_df)}")
print(f"Test Size: {len(test_df)}")

# TF-IDF
vectorizer = TfidfVectorizer(
    ngram_range=(1,2),
    max_features=15000,
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_train = vectorizer.fit_transform(train_df["DATA"])
y_train = train_df["TOPIC"]

X_pool = vectorizer.transform(pool_df["DATA"])
y_pool = pool_df["TOPIC"]

X_test = vectorizer.transform(test_df["DATA"])
y_test = test_df["TOPIC"]

def evaluate(model, X, y, title):
    y_pred = model.predict(X)

    acc = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y, y_pred, average="weighted", zero_division=0)

    print(f"\n{title}")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")

model = create_model()
model = train_model(model, X_train, y_train)

print("\nInitial Model")
evaluate(model, X_test, y_test, "Test Performance")

# Iterative Active Learning
num_iterations = 6
batch_size = 600

for i in range(num_iterations):
    print(f"\nIteration {i+1}")

    probs = model.predict_proba(X_pool)
    uncertainty = 1 - np.max(probs, axis=1)

    selected_idx = np.argsort(uncertainty)[-batch_size:]

    X_selected = X_pool[selected_idx]
    y_selected = y_pool.iloc[selected_idx]

    X_train = vstack([X_train, X_selected])
    y_train = pd.concat([y_train, y_selected])

    mask = np.ones(X_pool.shape[0], dtype=bool)
    mask[selected_idx] = False

    X_pool = X_pool[mask]
    y_pool = y_pool.iloc[mask]

    model = create_model()
    model = train_model(model, X_train, y_train)

    evaluate(model, X_test, y_test, f"Test Performance after Iteration {i+1}")

pickle.dump(model, open(os.path.join(save_dir, "model.pkl"), "wb"))
pickle.dump(vectorizer, open(os.path.join(save_dir, "vectorizer.pkl"), "wb"))

total_params = model.coef_.size + model.intercept_.size
print("Total Parameters:", total_params)