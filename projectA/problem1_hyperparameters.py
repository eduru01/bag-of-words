from loggingcountvectorizer import LoggingCountVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.compose import ColumnTransformer
import pandas as pd
import numpy as np
import os
import time
from joblib import Memory

def load_training_data(data_dir):
    x_train_df = pd.read_csv(os.path.join(data_dir, 'x_train.csv'))
    x_train_df['text'] = x_train_df['text'].str.replace('_', ' ', regex=False)
    y_train_df = pd.read_csv(os.path.join(data_dir, 'y_train.csv'))
    return x_train_df, y_train_df

if __name__ == '__main__':
    time_start = time.time()

    x_train, y_train = load_training_data('data_readinglevel')
    
    text_column = 'text'

    preprocessor = ColumnTransformer(
        transformers=[
            ('text', LoggingCountVectorizer(), text_column)
        ]
    )

    memory = Memory(location='./cache', verbose=0)

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(solver='lbfgs', max_iter=10000))
    ], memory=memory)

    parameters = {
        'preprocessor__text__max_df': np.linspace(0.6, 1.0, num=6),
        'preprocessor__text__min_df': np.linspace(0.0, 0.2, num=4),
        'preprocessor__text__ngram_range': [(1, 1), (1, 2), (1, 3)],
        'preprocessor__text__stop_words': [None, 'english'], 
        'preprocessor__text__max_features': [None, 5000, 10000], 
        'classifier__C': np.logspace(-5, 5, num=11)
    }

    grid_searcher = GridSearchCV(
        pipeline,
        parameters,
        scoring='accuracy',
        cv=5,
        n_jobs=-1,
        refit=True
    )

    print("Starting training...")
    grid_searcher.fit(x_train, y_train['Coarse Label'])
    
    best_model = grid_searcher.best_estimator_
    best_params = grid_searcher.best_params_
    
    print(f"Best Hyperparameters: {best_params}")
    print(f"Best Score: {grid_searcher.best_score_}")

    print(f"Finished Training. Time Elapsed: {time.time() - time_start}")

    results_df = pd.DataFrame(grid_searcher.cv_results_)
    gsearch_results_df = pd.DataFrame(grid_searcher.cv_results_).copy()

    param_keys = ['param_' + key for key in parameters.keys()]

    gsearch_results_df.sort_values('rank_test_score', inplace=True)
    display_columns = param_keys + ['mean_test_score', 'std_test_score', 'rank_test_score']

    gsearch_results_df.to_csv("grid_search_results.csv", index=False)
    print("Results saved to grid_search_results.csv")