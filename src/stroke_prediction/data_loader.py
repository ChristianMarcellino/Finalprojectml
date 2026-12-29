import pandas as pd

class DataLoader:
    def __init__(self, path):
        self.path = path
        self.df = None

    def load(self):
        self.df = pd.read_csv(self.path)
        return self.df

    def summary(self):
        print(self.df.shape)
        self.df.info()
        print(self.df["stroke"].value_counts())
        print(self.df.isna().sum())