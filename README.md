# Topic Classification Project
Built from scratch without using any pretrained models, as per the given constraints.

## Overview
This project is about building a text classification system that predicts the topic of a given text.  
All models used here are built from scratch (no pretrained models), following the given constraints.

---

## a. Setup Instructions

### Environment Setup

1. Create a virtual environment:
```bash
python -m venv venv
```

2. Activate the environment:

   - On Linux/Mac:
     ```bash
     source venv/bin/activate
     ```
   - On Windows:
     ```cmd
     venv\Scripts\activate
     ```
3. Dependencies Installation:
   Install all required dependencies using:
```bash
pip install -r requirements.txt
```

---

## Training

Run:
```bash
python src/train.py
```
Uses TF-IDF features.
Splits data (Train/Pool/Test).
Runs 6 Active Learning iterations.
Saves model and vectorizer in `final_models/`.

---

## Inference

Run:
```bash
python src/inference.py
```
Or use:
```python
def predict(text):
    from src.inference import predict as pred_func 
pred_func("sample text")
defaults to using the inference script for predictions.
```

---

## Input / Output

**Input:**
- A raw text string

**Output:**
- Predicted topic (string)

---

## Project Structure

```
project/
│── src/
│   ├── train.py
│   ├── inference.py
│   ├── model.py  
│   └── utils.py
│── final_models/
│── experiments.txt
│── report.pdf
│── requirements.txt
│── README.md
```

---

## Author

Sejal Kadgi