from sklearn.preprocessing import LabelEncoder
from pathlib import Path
from stroke_prediction import config

class Preprocessor:
    CATEGORICAL = ["gender", "ever_married", "work_type",
                   "Residence_type", "smoking_status"]

    def __init__(self):
        self.encoders = {}
        self.bmi_means = {}

    def encode(self, df):
        df = df.copy()
        for col in self.CATEGORICAL:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            self.encoders[col] = le #Storing the encoder for future use
        return df

    def impute_bmi(self, df):
        df = df.copy()
        self.bmi_means = df.groupby("stroke")["bmi"].mean().to_dict()
        df["bmi"] = df["bmi"].fillna(df["stroke"].map(self.bmi_means))
        return df

    def save_processed_data(self, df, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)

    def split_xy(self, df):
        return df.drop(columns=["stroke", "id"]), df["stroke"]

    def run(self, df):
        df = self.impute_bmi(df)
        df = self.encode(df)
        self.save_processed_data(df, config.PROCESSED_DATA_PATH)
        return self.split_xy(df)