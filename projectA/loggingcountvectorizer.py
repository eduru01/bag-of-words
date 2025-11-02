from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd
import os

class LoggingCountVectorizer(BaseEstimator, TransformerMixin):
    def __init__(self, **kwargs):
        self.vectorizer = CountVectorizer(**kwargs)
        self.kwargs = kwargs

    def fit(self, X, y=None):
        self.vectorizer.fit(X)
        return self

    def transform(self, X):
        return self.vectorizer.transform(X)

    def get_params(self, deep=True):
        return self.kwargs 

    def set_params(self, **params):
        self.kwargs.update(params) 
        self.vectorizer = CountVectorizer(**self.kwargs)
        return self

def load_training_data(data_dir):
    x_train_df = pd.read_csv(os.path.join(data_dir, 'x_train.csv'))

    x_train_df['text'] =  x_train_df['text'].str.replace('_',' ')
    y_train_df = pd.read_csv(os.path.join(data_dir, 'y_train.csv'))
    return x_train_df, y_train_df