from sklearn.model_selection import train_test_split
from stroke_prediction import config
from stroke_prediction.data_loader import DataLoader
from stroke_prediction.preprocessor import Preprocessor
from stroke_prediction.trainer import ModelTrainer
from stroke_prediction.evaluator import Evaluator

def main():
    loader = DataLoader(config.DATA_PATH)
    df = loader.load()
    loader.summary()

    X, y = Preprocessor().run(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE, stratify=y)
    print(len(X_train), len(X_test))

    trainer = ModelTrainer(config.EXPERIMENTS)
    models = trainer.train(X_train, y_train)
    trainer.save(config.MODEL_DIR)

    ev = Evaluator(config.RESULT_DIR)
    table = ev.accuracy_table(models, X_test, y_test, config.PAPER_ACC)
    best = int(table["accuracy"].idxmax())      # paper's rule: best by accuracy
    ev.report(models[best], X_test, y_test, f"experiment_{best+1}")
    ev.tree(models[best], f"experiment_{best+1}")

if __name__ == "__main__":
    main()