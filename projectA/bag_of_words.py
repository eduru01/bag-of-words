import numpy as np
import pandas as pd
import os
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

def load_data(data_dir):
    x_train_df = pd.read_csv(os.path.join(data_dir, 'x_train.csv'))
    x_train_df.replace('_', ' ', inplace=True)
    y_train_df = pd.read_csv(os.path.join(data_dir, 'y_train.csv'))
    x_test_df = pd.read_csv(os.path.join(data_dir, 'x_test.csv'))
    x_test_df.replace('_', ' ', inplace=True)
    return x_train_df, y_train_df, x_test_df


def create_vocab(x_train_df, max_df=1.0, min_df=1.0, max_features=10000, ngram_range=(1,1), stop_words='english'):
    vocab_preprocessor = CountVectorizer(ngram_range=ngram_range, min_df=min_df, max_df=max_df, max_features=max_features, binary=False, strip_accents='ascii', stop_words=stop_words)
    vocab_preprocessor.fit(x_train_df['text'])


    return vocab_preprocessor



if __name__ == '__main__':
    x_train_df, y_train_df, x_test_df = load_data('data_readinglevel')
    vocab = create_vocab(x_train_df=x_train_df, max_df=0.6, min_df=0.0, max_features=5000, ngram_range=(1,2), stop_words=None)
    x_train = vocab.transform(x_train_df['text'])
    x_test = vocab.transform(x_test_df['text'])
    classifier = LogisticRegression(solver='lbfgs', C=0.01, max_iter=10000)
    classifier.fit(x_train, y_train_df['Coarse Label'])
    prediction = classifier.predict_proba(x_test)

    np.savetxt('yproba1_test.txt', prediction[:,1])

