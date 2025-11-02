import os
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
import time
from joblib import Memory
from sklearn.model_selection import RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

def load_training_data(data_dir):
    npz_file_obj = np.load(os.path.join(data_dir, 'x_train_BERT_embeddings.npz'))
    arr = npz_file_obj.f.arr_0.copy()  # Rely on default name from np.savez
    npz_file_obj.close()
    y_train_df = pd.read_csv(os.path.join(data_dir, 'y_train.csv'))
    return arr, y_train_df


if __name__ == '__main__':
    time_start = time.time()

    x_train_BERT, y_train = load_training_data('data_readinglevel')


    memory = Memory(location='./cache', verbose=0)

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', MLPClassifier(solver='adam', max_iter=10000, activation='relu', early_stopping=True, warm_start=True, random_state=135))
    ], memory=memory)

    parameters = {
        'classifier__hidden_layer_sizes': [[32,], [32, 32], [64,], [64,64], [128,], [128, 128], [256,], [256, 256]],
        'classifier__alpha': np.arange(0.125, 20.125, 0.125)
    }

    searcher = RandomizedSearchCV(
        pipeline,
        parameters,
        scoring='accuracy',
        cv=10,
        n_iter=200, 
        n_jobs=-1,
        verbose=2,
        random_state=42
    )

    print("Starting training...")
    searcher.fit(x_train_BERT, y_train['Coarse Label'])

    best_model = searcher.best_estimator_
    best_params = searcher.best_params_

    print(f"Best Hyperparameters: {best_params}")
    print(f"Best Score: {searcher.best_score_}")

    print(f"Finished Training. Time Elapsed: {time.time() - time_start}")

    results_df = pd.DataFrame(searcher.cv_results_)
    gsearch_results_df = pd.DataFrame(searcher.cv_results_).copy()

    param_keys = ['param_' + key for key in parameters.keys()]

    gsearch_results_df.sort_values('rank_test_score', inplace=True)
    display_columns = param_keys + ['mean_test_score', 'std_test_score', 'rank_test_score']

    gsearch_results_df.to_csv("grid_search_results.csv", index=False)
    print("Results saved to grid_search_results.csv")