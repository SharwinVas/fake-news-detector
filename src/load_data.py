import pandas as pd

df = pd.read_csv("data/raw/WELFake_Dataset.csv")

#Drop rows with missing text
df = df.dropna(subset=["text"])
df = df.sample(frac=1, random_state=42).reset_index(drop=True)  #shuffle

df.to_csv("data/processed/combined.csv", index=False)
print(df.shape)
print(df["label"].value_counts())