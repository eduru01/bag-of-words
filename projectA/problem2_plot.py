import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_validate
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

    memory = Memory(location='./cache', verbose=0)

    pipeline = Pipeline([
        ('classifier', MLPClassifier(solver='adam', max_iter=10000, activation='relu', early_stopping=True,
                                     hidden_layer_sizes=([64, 64]), random_state=135)) 
    ], memory=memory)

    alpha_values =  np.arange(0.125, 20.125, 0.125)

    mean_train_scores = []
    mean_test_scores = []
    all_train_scores = []
    all_test_scores = []

    for alpha in alpha_values:
        pipeline.set_params(classifier__alpha=alpha)

        scores = cross_validate(
            pipeline,
            x_train_BERT,
            y_train['Coarse Label'],
            cv=5,
            scoring='accuracy',
            return_train_score=True,
            verbose=True,
            n_jobs=-1
        )

        mean_train_scores.append(np.mean(scores['train_score']))
        mean_test_scores.append(np.mean(scores['test_score']))
        all_train_scores.append(scores['train_score'])
        all_test_scores.append(scores['test_score'])

    # Find best mean validation score and its alpha value
    best_idx = np.argmax(mean_test_scores)
    best_alpha = alpha_values[best_idx]
    best_score = mean_test_scores[best_idx]

    # Plot
    plt.figure(figsize=(10, 6))

    for fold_idx in range(5):
        fold_train = [fold[fold_idx] for fold in all_train_scores]
        fold_test = [fold[fold_idx] for fold in all_test_scores]
        plt.plot(alpha_values, fold_train, color='blue', alpha=0.3, linestyle='--', label='Train (folds)' if fold_idx == 0 else "")
        plt.plot(alpha_values, fold_test, color='red', alpha=0.3, linestyle='--', label='Validation (folds)' if fold_idx == 0 else "")

    plt.plot(alpha_values, mean_train_scores, marker='o', color='blue', label='Mean Train Score')
    plt.plot(alpha_values, mean_test_scores, marker='o', color='red', label='Mean Validation Score')

    # Highlight the best mean validation score
    plt.scatter(best_alpha, best_score, color='black', zorder=5, label='Best Mean Validation Score')
    plt.text(best_alpha, best_score + 0.005, f'{best_score:.3f}', ha='center', fontsize=9)

    plt.xlabel('Alpha (L2 regularization strength)')
    plt.ylabel('Accuracy')
    plt.title('Effect of Alpha on MLP Classifier Performance')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.figtext(0.5, -0.05,
                'Figure: Held-out accuracy as a function of L2 regularization strength (alpha). Each dotted line represents a CV fold.\n'
                'Lower alpha values imply less regularization (more complex model). The black marker highlights the best mean validation accuracy.',
                wrap=True, horizontalalignment='center', fontsize=10)

    plt.show()
