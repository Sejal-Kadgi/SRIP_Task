import pickle
import os
from utils import clean_text

BASE_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.dirname(BASE_DIR)

model_path = os.path.join(ROOT_DIR, "final_models", "model.pkl")
vectorizer_path = os.path.join(ROOT_DIR, "final_models", "vectorizer.pkl")

model = pickle.load(open(model_path, "rb"))
vectorizer = pickle.load(open(vectorizer_path, "rb"))

def predict(text):
    text = clean_text(text)
    X = vectorizer.transform([text])
    return model.predict(X)[0]

if __name__ == "__main__":
    text = input("Enter text: ")
    print("Predicted Topic:", predict(text))