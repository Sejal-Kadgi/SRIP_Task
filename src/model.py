from sklearn.linear_model import LogisticRegression

def create_model():
    return LogisticRegression(max_iter=500)

def train_model(model, X, y):
    model.fit(X, y)
    return model