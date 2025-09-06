import numpy as np
import pandas as pd
from src.GBM import DecisionTree, GBM # type: ignore
import os

def train():
    """
    Imports processed data and trains model.

    Steps
    -----
    1. Import data.
    2. Split into features and target.
    3. Build decision tree model.
    4. Report decision tree metrics.
    5. Build GBM model.
    6. Report GBM metrics.
    7. Save both models.
    """

    # Import data
    import_path = "data/processed_data"
    try:
        df_train = pd.read_csv(f"{import_path}/training_data.csv")
        df_val = pd.read_csv(f"{import_path}/validation_data.csv")
    
    except FileNotFoundError:
        print("preprocessing must be run before train")
        return
    
    # split into X and y
    y_train = df_train["dni_ratio"].to_numpy()
    X_train = df_train.drop(columns=["dni_ratio"]).to_numpy()
    y_val = df_val["dni_ratio"].to_numpy()
    X_val = df_val.drop(columns=["dni_ratio"]).to_numpy()

    # build decision tree model
    tree = DecisionTree(max_depth=5, min_samples_split=10, min_samples_leaf=20)
    tree.fit(X_train, y_train)
    predictions = tree.predict(X_val)
    tree_loss_RMSE = np.sqrt(tree.loss_MSE(predictions, y_val))
    r_squared = tree.score(predictions, y_val)

    print(f"Tree loss: {tree_loss_RMSE:.4f} | Tree R^2: {r_squared:.4f}")

    # build GBM model
    gbm = GBM(n_estimators=100, max_depth=5, min_samples_split=10, min_samples_leaf=20, learning_rate=0.1)
    gbm.fit(X_train, y_train)
    gbm_predictions = gbm.predict(X_val)
    gbm_loss_RMSE = np.sqrt(gbm.loss_MSE(gbm_predictions, y_val))
    gbm_r_squared = gbm.score(gbm_predictions, y_val)

    print(f"GBM loss: {gbm_loss_RMSE:.4f} | GBM R^2: {gbm_r_squared:.4f}")

    model_path = "models"
    os.makedirs(model_path, exist_ok=True)

    tree.save(f"{model_path}/decision_tree.pkl")
    gbm.save(f"{model_path}/GBM.pkl")

if __name__=="__main__":
    train()