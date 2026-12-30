import numpy as np
# import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from settings.constants import SEED


class DataLoader(object):
    def __init__(self):
        self.dataset = None

    def fit(self, dataset):
        self.dataset = dataset.copy()

    def load_dataset(self):
        # missing values in "bmi"
        rand_numb_generator = np.random.RandomState(SEED)

        bmi_mean = self.dataset["bmi"].mean()
        bmi_std = self.dataset["bmi"].std()
        bmi_null_val_count = self.dataset["bmi"].isnull().sum()
        bmi_rand_val_list = rand_numb_generator.uniform(bmi_mean - bmi_std, bmi_mean + bmi_std,
                                                        size=bmi_null_val_count)
        self.dataset.loc[self.dataset["bmi"].isna(), "bmi"] = bmi_rand_val_list

        # mapping for "ever_married"
        self.dataset['ever_married'] = self.dataset['ever_married'].map({"Yes": 1, "No": 0})

        # encode labels
        label_enc = LabelEncoder()

        # LE for "gender"
        label_enc.fit(self.dataset["gender"])
        self.dataset["gender"] = label_enc.transform(self.dataset["gender"])

        # mapping and LE "work_type"
        self.dataset['work_type'] = self.dataset['work_type'].replace({"children": "Never_worked"})
        label_enc.fit(self.dataset["work_type"])
        self.dataset["work_type"] = label_enc.transform(self.dataset["work_type"])

        # LE for "Residence_type"
        label_enc.fit(self.dataset["Residence_type"])
        self.dataset["Residence_type"] = label_enc.transform(self.dataset["Residence_type"])

        # LE for "smoking_status"
        label_enc.fit(self.dataset["smoking_status"])
        self.dataset["smoking_status"] = label_enc.transform(self.dataset["smoking_status"])

        # standardization
        columns_to_scale = ['age', 'avg_glucose_level', 'bmi']

        scaler = StandardScaler()
        self.dataset[columns_to_scale] = scaler.fit_transform(self.dataset[columns_to_scale])

        # drop "id" column
        self.dataset.drop(columns=["id"], inplace=True)

        return self.dataset