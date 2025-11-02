import numpy as np
import pandas as pd
import os
import sklearn.linear_model
import sklearn.pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


def load_data(data_dir):
    x_train_df = pd.read_csv(os.path.join(data_dir, 'x_train.csv'))
    x_train_df.replace('_', ' ', inplace=True)
    y_train_df = pd.read_csv(os.path.join(data_dir, 'y_train.csv'))
    return x_train_df, y_train_df


def create_vocab(x_train_df, max_df=1.0, min_df=1.0, max_features=10000, ngram_range=(1,1), stop_words='english'):
    vocab_preprocessor = CountVectorizer(ngram_range=ngram_range, min_df=min_df, max_df=max_df, max_features=max_features, binary=False, strip_accents='ascii', stop_words=stop_words)
    vocab_preprocessor.fit(x_train_df['text'])


    return vocab_preprocessor




if __name__ == '__main__':
    x_df, y_df = load_data('data_readinglevel')
    prng = np.random.RandomState(0)
    x_train_df, x_valid_df, y_train_df, y_valid_df = train_test_split(x_df, y_df, test_size=0.2, shuffle=True, random_state=prng)

    vocab = create_vocab(x_train_df=x_train_df, max_df=0.6, min_df=0.0, max_features=5000, ngram_range=(1,2), stop_words=None)
    x_train = vocab.transform(x_train_df['text'])
    classifier = LogisticRegression(solver='lbfgs', C=0.01, max_iter=10000)
    classifier.fit(x_train, y_train_df['Coarse Label'])

    x_valid = vocab.transform(x_valid_df['text'])

    y_pred = classifier.predict(x_valid)

    wrong = x_df.where(y_valid_df['Coarse Label'] != y_pred)
    wrong = wrong.dropna(how='all')
    wrong = wrong.sort_values(by='author')
    wrong.to_csv("wrong_results.csv", index=False)

    wrong_counts = wrong['author'].value_counts()

    wrong_counts.plot(kind='bar', title='Wrong counts by Genre')
    plt.xlabel('Category')
    plt.ylabel('Frequency')
    plt.show()




    '''
    cf = confusion_matrix(y_valid_df['Coarse Label'], y_pred, labels=classifier.classes_)
    disp = ConfusionMatrixDisplay(cf, display_labels=classifier.classes_)
    disp.plot()
    plt.show()
    '''

