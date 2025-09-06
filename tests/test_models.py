from src.GBM import DecisionTree, GBM # type: ignore
import pandas as pd
import numpy as np

def test():
    """
    Tests trained models.

    Steps
    -----
    1. Import processed data.
    2. Convert to numpy arrays.
    3. Test decision tree.
    4. Test GBM.
    """

    # import data
    import_path = "data/processed_data"
    try:
        df = pd.read_csv(f"{import_path}/testing_data.csv")
    except FileNotFoundError:
        print(f"path not found")
        return
    
    # split into features and target
    y_test = df["dni_ratio"].to_numpy()
    X_test = df.drop(columns=["dni_ratio"]).to_numpy()

    # test tree
    tree = DecisionTree.load("models/decision_tree.pkl")
    predictions = tree.predict(X_test)
    test_loss_tree_RMSE = np.sqrt(tree.loss_MSE(predictions, y_test))
    test_r_squared_tree = tree.score(predictions, y_test)

    # test GBM
    gbm = GBM.load("models/GBM.pkl")
    gbm_predictions = gbm.predict(X_test)
    test_loss_GBM_RMSE = gbm.loss_MSE(gbm_predictions, y_test)
    test_r_squared_gbm = gbm.score(gbm_predictions, y_test)

    print(f"Tree loss: {test_loss_tree_RMSE:.4f} | Tree R^2: {test_r_squared_tree:.4f}\n")
    print(f"GBM loss: {test_loss_GBM_RMSE:.4f} | Tree R^2: {test_r_squared_gbm:.4f}\n")

if __name__=="__main__":
    test()