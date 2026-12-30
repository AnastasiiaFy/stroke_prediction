import pandas as pd

class Dataset:
    def __init__(self, csv_file, label_col="stroke"):
        self.data = pd.read_csv(csv_file, index_col=0)
        self.label_col = label_col

    def __len__(self):
        return len(self.data)

    @property
    def columns(self):
        return [c for c in self.data.columns if c != self.label_col]

    def __getitem__(self, index):
        row = self.data.iloc[index]
        y = int(row[self.label_col])
        x = row.drop(self.label_col)
        return x, y

    def get_items(self, items_number):
        data = self.data.head(items_number)
        return data.drop(columns=[self.label_col]), data[self.label_col]