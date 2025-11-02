import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from joblib import Memory


def load_training_data(data_dir):
    npz_file_obj = np.load(os.path.join(data_dir, 'x_train_BERT_embeddings.npz'))
    arr = npz_file_obj.f.arr_0.copy()  # Rely on default name from np.savez
    npz_file_obj.close()
    y_train_df = pd.read_csv(os.path.join(data_dir, 'y_train.csv'))
    return arr, y_train_df


if __name__ == '__main__':
    x_train_BERT, y_train = load_training_data('data_readinglevel')

    x_train_final, x_test, y_train_final, y_test = train_test_split(
        x_train_BERT, y_train['Coarse Label'], test_size=0.2, random_state=42, stratify=y_train['Coarse Label']
    )

    memory = Memory(location='./cache', verbose=0)

    pipeline = Pipeline([
        ('classifier', MLPClassifier(solver='adam', max_iter=10000, activation='relu', early_stopping=True, random_state=135))
    ], memory=memory)

    best_params = {
        'classifier__hidden_layer_sizes': [64, 64],
        'classifier__alpha': 6.5
    }

    pipeline.set_params(**best_params)
    pipeline.fit(x_train_final, y_train_final)
    y_pred = pipeline.predict(x_test)

    conf_matrix = confusion_matrix(y_test, y_pred)
    labels = np.unique(y_train['Coarse Label'])

    print("Classification Report:\n", classification_report(y_test, y_pred, target_names=[str(label) for label in labels]))

    plt.figure(figsize=(10, 8))
    plt.imshow(conf_matrix, interpolation='nearest', cmap='Blues')
    plt.colorbar()

    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=45)
    plt.yticks(tick_marks, labels)

    for i in range(conf_matrix.shape[0]):
        for j in range(conf_matrix.shape[1]):
            plt.text(j, i, str(conf_matrix[i, j]), horizontalalignment="center", verticalalignment="center", color="black")

    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix for Best MLP Classifier')
    plt.tight_layout()
    plt.show()
