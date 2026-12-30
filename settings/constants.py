import os

DATA_FOLDER = 'data'
TRAIN_CSV_PATH = os.path.join(DATA_FOLDER, "train.csv")
VAL_CSV_PATH = os.path.join(DATA_FOLDER, "val.csv")

SAVED_ESTIMATOR = os.path.join("models", "SVC.pickle")

SEED = 42