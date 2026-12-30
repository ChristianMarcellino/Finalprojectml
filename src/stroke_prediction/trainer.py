from pathlib import Path
from xgboost import XGBClassifier

class ModelTrainer:
    def __init__(self, experiments):
        self.experiments = experiments
        self.models = []

    def train(self, X_train, y_train):
        for p in self.experiments:
            model = XGBClassifier(**p)
            model.fit(X_train, y_train)
            self.models.append(model)
        return self.models

    def save(self, folder):
        Path("../" / folder).mkdir(parents=True, exist_ok=True)
        for i, m in enumerate(self.models):            
            m.save_model(Path("../" / folder) / f"xgb_experiment_{i+1}.json")