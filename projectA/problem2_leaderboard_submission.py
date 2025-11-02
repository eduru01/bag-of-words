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
    npz_file_obj = np.load(os.path.join(data_dir, 'x_test_BERT_embeddings.npz'))
    arr_test = npz_file_obj.f.arr_0.copy()  # Rely on default name from np.savez
    npz_file_obj.close()
    return arr, y_train_df, arr_test


if __name__ == '__main__':
    x_train, y_train, x_test = load_training_data('data_readinglevel')

    mlp = MLPClassifier(solver='adam', max_iter=10000, activation='relu', random_state=135, early_stopping=True, warm_start=True, hidden_layer_sizes=[64,64], alpha=6.5)
    mlp.fit(x_train, y_train['Coarse Label'])

    prediction = mlp.predict_proba(x_test)

    np.savetxt('yproba1_test.txt', prediction[:, 1])





