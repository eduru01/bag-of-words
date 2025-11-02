import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_validate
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

    mean_train_scores = []
    mean_test_scores = []
    all_train_scores = []
    all_test_scores = []

    for C in C_values:
        pipeline.set_params(
            classifier__C=C,
            **best_params
        )

        scores = cross_validate(
            pipeline, 
            x_train, 
            y_train['Coarse Label'], 
            cv=5, 
            scoring='accuracy', 
            return_train_score=True,
            n_jobs=-1
        )

        mean_train_scores.append(np.mean(scores['train_score']))
        mean_test_scores.append(np.mean(scores['test_score']))
        all_train_scores.append(scores['train_score'])
        all_test_scores.append(scores['test_score'])

    # Find best mean validation score and its C value
    best_idx = np.argmax(mean_test_scores)
    best_C = C_values[best_idx]
    best_score = mean_test_scores[best_idx]

    # Plot
    plt.figure(figsize=(10, 6))

    for fold_idx in range(5):
        fold_train = [fold[fold_idx] for fold in all_train_scores]
        fold_test = [fold[fold_idx] for fold in all_test_scores]
        plt.semilogx(C_values, fold_train, color='blue', alpha=0.3, linestyle='--', label='Train (folds)' if fold_idx == 0 else "")
        plt.semilogx(C_values, fold_test, color='red', alpha=0.3, linestyle='--', label='Validation (folds)' if fold_idx == 0 else "")

    plt.semilogx(C_values, mean_train_scores, marker='o', color='blue', label='Mean Train Score')
    plt.semilogx(C_values, mean_test_scores, marker='o', color='red', label='Mean Validation Score')

    # Highlight the best mean validation score
    plt.scatter(best_C, best_score, color='black', zorder=5, label='Best Mean Validation Score')
    plt.text(best_C, best_score + 0.005, f'{best_score:.3f}', ha='center', fontsize=9)

    plt.xlabel('C Value (Inverse Regularization Strength, log scale)')
    plt.ylabel('Accuracy')
    plt.title('Model Complexity vs Performance (Logistic Regression)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.figtext(0.5, -0.05, 
                'Figure: Held-out accuracy as a function of regularization strength (C). Each dotted line shows a fold.\n'
                'As C increases, the model becomes more complex. The black marker shows the best mean validation score.',
                wrap=True, horizontalalignment='center', fontsize=10)

    plt.show()
