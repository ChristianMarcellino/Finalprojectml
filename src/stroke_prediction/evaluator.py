import matplotlib
matplotlib.use("Agg")            # no screen needed
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from xgboost import plot_tree

class Evaluator:
    def __init__(self, result_dir):
        self.result_dir = Path(result_dir)
        self.result_dir.mkdir(parents=True, exist_ok=True)

    def accuracy_table(self, models, X_test, y_test, paper_acc):
        self.paper_acc = []
        for i,m in enumerate(models,1):
            y_pred = m.predict(X_test)
            acc = round(accuracy_score(y_test, y_pred), 4)
            self.paper_acc.append({"experiment": i, "accuracy": acc, "paper_acc" : paper_acc})

            print(f"Experiment {i}: {acc}")
        df = pd.DataFrame(self.paper_acc)
        df.to_csv(self.result_dir / "experiment_accuracy.csv", index=False)
        return df

    def report(self, model, X_test, y_test, name):
        y_pred = model.predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=True)
        df = pd.DataFrame(report).transpose()
        df.to_csv(self.result_dir / f"{name}_classification_report.csv")
        
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot()
        plt.savefig(self.result_dir / f"{name}_confusion_matrix.png")
        plt.close()

    def tree(self, model, name):
        plot_tree(model, tree_idx=0)
        plt.gcf().set_size_inches(50, 20)
        plt.savefig(self.result_dir / f"{name}_tree.png", dpi=150)
        plt.close()