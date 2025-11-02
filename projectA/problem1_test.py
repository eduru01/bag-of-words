import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from loggingcountvectorizer import LoggingCountVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer

def load_training_data(data_dir):
    x_train_df = pd.read_csv(os.path.join(data_dir, 'x_train.csv'))
    x_train_df['text'] = x_train_df['text'].str.replace('_', ' ', regex=False)
    y_train_df = pd.read_csv(os.path.join(data_dir, 'y_train.csv'))
    return x_train_df, y_train_df

if __name__ == '__main__':
    C_values = np.logspace(-5, 5, num=11)
    x_train, y_train = load_training_data('data_readinglevel')

    x_train_final, x_test, y_train_final, y_test = train_test_split(
        x_train, y_train['Coarse Label'], test_size=0.2, random_state=42, stratify=y_train['Coarse Label']
    )

    text_column = 'text'

    preprocessor = ColumnTransformer(
        transformers=[
            ('text', LoggingCountVectorizer(), text_column)
        ]
    )

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(solver='lbfgs', max_iter=10000))
    ])

    best_params = {
        'preprocessor__text__max_df': 0.6,
        'preprocessor__text__max_features': 5000,
        'preprocessor__text__min_df': 0.0,
        'preprocessor__text__ngram_range': (1, 2),
        'preprocessor__text__stop_words': None
    }

    best_C_value = 0.01 
    pipeline.set_params(classifier__C=best_C_value, **best_params)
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
    plt.title('Confusion Matrix for Best Classifier')
    plt.show()

