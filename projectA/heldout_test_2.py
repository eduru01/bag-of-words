import numpy as np
import pandas as pd
import os

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier


def load_training_data(data_dir):
    npz_file_obj = np.load(os.path.join(data_dir, 'x_train_BERT_embeddings.npz'))
    arr = npz_file_obj.f.arr_0.copy()  # Rely on default name from np.savez
    npz_file_obj.close()
    y_train_df = pd.read_csv(os.path.join(data_dir, 'y_train.csv'))
    x_df = pd.read_csv(os.path.join(data_dir, 'x_train.csv'))
    return arr, y_train_df, x_df


if __name__ == '__main__':
    x, y, x_df = load_training_data('data_readinglevel')
    prng = np.random.RandomState(135)
    x_train_df, x_valid_df, y_train, y_valid = train_test_split(x_df, y, test_size=0.1, shuffle=True, random_state=prng)
    x_train, x_valid, y_train, y_valid = train_test_split(x, y, test_size=0.1, shuffle=True, random_state=prng)

    mlp = MLPClassifier(solver='adam', max_iter=10000, activation='relu', early_stopping=True, warm_start=True, random_state=prng, hidden_layer_sizes=[64,64], alpha=6.5)
    mlp.fit(x_train, y_train['Coarse Label'])

    y_pred = mlp.predict(x_valid)

    wrong = x_df.where(y_valid['Coarse Label'] != y_pred)
    wrong = wrong.dropna(how='all')
    print(np.mean(wrong['word_count']))
    wrong = wrong.sort_values(by='author')
    wrong.to_csv("wrong_results_prob2.csv", index=False)

    wrong_counts = wrong['author'].value_counts()

    wrong_counts.plot(kind='bar', title='Wrong counts by Author')
    plt.xlabel('Category')
    plt.ylabel('Frequency')
    plt.show()





    cf = confusion_matrix(y_valid['Coarse Label'], y_pred, labels=mlp.classes_)
    disp = ConfusionMatrixDisplay(cf, display_labels=mlp.classes_)
    disp.plot()
    plt.show()
