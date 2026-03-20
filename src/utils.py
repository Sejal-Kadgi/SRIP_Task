import re

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

def preprocess_dataframe(df):
    df = df.dropna()
    df["DATA"] = df["DATA"].apply(clean_text)
    return df

def describe_data(df):
    print("\nData Overview")
    print("Shape:", df.shape)
    print("Unique topics:", df["TOPIC"].nunique())
    