import numpy as np
import pickle
import os

class DecisionTree:
    """
    Decision tree class.

    Attributes
    ----------
    max_depth : int
        max number of recursive calls.
    min_samples_split :int
        Minimum samples needed to be considered for a split.
    min_samples_leaf : int
        Minimum samples needed to form a valid node.
    root : None before fit is called else dict with keys:
        feature_index : int
            Index of feature used for splitting.
        threshold : float | int
            threshold used for splitting.
        left_tree : dict 
            Same keys as root.
        right_tree : dict 
            Same keys as root.

    Methods
    -------
    fit(X, y)
        Fits the tree to input features.
    loss_MSE(y_pred, y_true)
        Calculates the loss.
    split(X, y, feature_index, threshold)
        Splits data into left and right datasets.
    best_split(X, y)
        Determines best feature_index and threshold to split at.
    build_tree(X, y, depth)
        Builds tree structure recursively and returns predictions at leaf nodes.
    predict(X)
        Predicts values based on input features
    _traverse(row, node)
        Predict helper function used for navigating tree structure.
    score(y_pred, y_true)
        Calculates R squared value.
    save(path)
        Saves tree to path.
    load(path)
        Loads tree from path.
    """

    def __init__(self, max_depth: int, min_samples_split: int, min_samples_leaf: int) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fits tree to input features.

        Parameters
        ----------
        X : numpy.ndarray
            Input features. Shape (n_samples, n_features).
        y : numpy.ndarray
            True target values. Shape (n_samples,).

        Sets
        ----
        root : dict with keys:
            feature_index : int
                Index of feature used for splitting.
            threshold : float | int
                threshold used for splitting.
            left_tree : dict 
                Same keys as root.
            right_tree : dict 
                Same keys as root.
        """
        self.root = self.build_tree(X, y)

    def loss_MSE(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        calculates loss.

        Parameters
        ----------
        y_pred : numpy.ndarray
            Predicted target values. Shape (n_samples,).
        y_true : numpy.ndarray
            True target values. Shape (n_samples,).
        
        Returns
        -------
        loss : float
            Mean squared loss.
        """
        return np.mean((y_pred - y_true) ** 2)
    
    def split(self, X: np.ndarray, y: np.ndarray, feature_index: int, threshold: float | int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Splits data into left and right datasets.

        Parameters
        ----------
        X : numpy.ndarray
            Input features. Shape (n_samples, n_features).
        y : numpy.ndarray
            True target values. Shape (n_samples).
        feature_index : int
            index used for splitting
        threshold : int | float
            threshold used for splitting.

        Returns 
        -------
        X_left : numpy.ndarray
            Input features for left tree. Shape (n_samples, n_features).
        y_left : numpy.ndarray
            True target features for left tree. Shape (n_samples,).
        X_right : numpy.ndarray
            Input features for right tree. Shape (n_samples, n_features).
        y_right : numpy.ndarray
            True target features for right tree. Shape (n_samples,).
        """
        mask = X[:,feature_index] <= threshold

        X_left = X[mask]
        y_left = y[mask]
        X_right = X[~mask]
        y_right = y[~mask]

        split = (X_left, y_left, X_right, y_right)

        return split

    def best_split(self, X: np.ndarray, y: np.ndarray) -> tuple[int, float | int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """
        Determines best split.

        Parameters
        ----------
        X : numpy.ndarray
            Input features. Shape (n_samples, n_features).
        y : numpy.ndarray
            True target features. Shape (n_samples,).

        Returns 
        -------
        if no best split found:
            None
        else
            feature_index : int
                Index used for splitting.
            threshold: float | int
                Threshold used for splitting.
            X_left : numpy.ndarray
                Input features for left tree. Shape (n_samples, n_features).
            y_left : numpy.ndarray
                True target features for left tree. Shape (n_samples,).
            X_right : numpy.ndarray
                Input features for right tree. Shape (n_samples, n_features).
            y_right : numpy.ndarray
                True target features for right tree. Shape (n_samples,).
        """
        best_split = None
        best_loss = float('inf')

        for feature_index in range(X.shape[1]):
            
            values = np.unique(X[:,feature_index])
            counts = (values[:-1] + values[1:]) / 2
            
            for threshold in counts:

                X_left, y_left, X_right, y_right = self.split(X, y, feature_index, threshold)

                if len(X_left) < self.min_samples_leaf or len(X_right) < self.min_samples_leaf:
                    continue

                weighted_loss = len(X_left) / (len(X_left) + len(X_right)) * self.loss_MSE(y_left, np.mean(y_left)) + \
                                len(X_right) / (len(X_left) + len(X_right)) * self.loss_MSE(y_right, np.mean(y_right))
                
                if weighted_loss <= best_loss:
                    best_loss = weighted_loss
                    best_split = (feature_index, threshold, X_left, y_left, X_right, y_right)
        
        if best_split is None:
            return None
        
        return best_split
    
    def build_tree(self, X: np.ndarray, y: np.ndarray, depth: int = 0) -> dict[str : any] | float:
        """
        Builds tree recursively.

        Parameters
        ----------
        X : numpy.ndarray
            Input features. Shape (n_samples, n_features).
        y : numpy.ndarray
            True target values. Shape (n_samples,)
        depth : int
            Number of recursive calls made.

        Returns
        -------
        float if leaf node else dict with keys:
            feature_index : int
                Index used for splitting.
            threshold : int | float
                Threshold used for splitting
            left_tree : dict[str, any]
                Dict with same keys as build tree.
            right_tree : dict[str, any]
                Dict with same keys as build tree.
        """

        if depth >= self.max_depth:
            return np.mean(y)
        
        if len(X) <= self.min_samples_split:
            return np.mean(y)
        
        split = self.best_split(X, y)

        if split is None:
            return np.mean(y)
        
        feature_index, threshold, X_left, y_left, X_right, y_right = split

        left_tree = self.build_tree(X_left, y_left, depth = depth + 1)
        right_tree = self.build_tree(X_right, y_right, depth = depth + 1)

        return {
            "feature_index" : feature_index,
            "threshold" : threshold,
            "left_tree" : left_tree,
            "right_tree" : right_tree
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predicts target values.

        Parameters
        ----------
        X : numpy.ndarray
            Input features. Shape (n_samples, n_features).
        
        Returns
        -------
        predictions : numpy.ndarray
            Array of predicted values.
        """
        predictions = []

        for row in X:
            predictions.append(self._traverse(row, self.root))

        return np.array(predictions)

    def _traverse(self, row: np.ndarray, node: float | dict[str: any] ) -> float | dict[str : any]:
        """
        Helper function used to navigate tree structure.

        Parameters
        ----------
        row : numpy.ndarray
            Sample. Shape (1, n_features)
        node : float | dict[str, any]
            float if leaf node else dict with keys:
                feature_index : int
                    Index used for splitting.
                threshold : int | float
                    Threshold used for splitting
                left_tree : dict[str, any]
                    Dict with same keys as build tree.
                right_tree : dict[str, any]
                    Dict with same keys as build tree.
        Returns 
        -------
        node : float | dict[str, any]
            float if leaf node else dict with keys:
                feature_index : int
                    Index used for splitting.
                threshold : int | float
                    Threshold used for splitting
                left_tree : dict[str, any]
                    Dict with same keys as build tree.
                right_tree : dict[str, any]
                    Dict with same keys as build tree.
        """
        
        if isinstance(node, float):
            return node
        
        if row[node["feature_index"]] <= node["threshold"]:
            return self._traverse(row, node["left_tree"])
        
        else:
            return self._traverse(row, node["right_tree"])
    
    def score(self, y_pred, y_true):
        """
        calculates R squared.

        Parameters
        ----------
        y_pred : numpy.ndarray
            Predicted target values. Shape (n_samples,).
        y_true : numpy.ndarray
            True target values. Shape (n_samples,).

        Returns
        -------
        r_squared : float
            R squared value.
        """

        r_squared = 1 - (np.sum((y_pred - y_true)**2))/(np.sum((y_true - np.mean(y_true))**2))
        return r_squared
    
    def save(self, path: str) -> None:
        """
        Saves the model.

        Parameters
        ----------
        path : str
            Relative path to where the object is being saved.
        """
        with open(path, "wb") as f:
            pickle.dump(self, f)
            print(f"saving to {os.path.abspath(path)}")
    
    @staticmethod
    def load(path) -> "DecisionTree":
        """
        Loads the model.

        Parameters
        ----------
        path : str
            Relative path from which to load the model.
        """
        print(f"loading from {os.path.abspath(path)}")
        with open(path, "rb") as f:
            return pickle.load(f)
        
class GBM:
    """
    Regression GBM class.

    Attributes
    ----------
    n_estimators : int
        Number of gradient boosts.
    max_depth : int
        Number of recursive calls for each tree.
    min_samples_split : int
        Number of samples needed to be considered to split for each tree.
    min_samples_leaf : int
        Number of samples needed to form a valid node for each tree.
    learning_rate : float
        How fast the model learns.
    trees : list
        List of stored trees.
    baseline : float
        Baseline value for predictions and residuals.
    
    Methods
    -------
    fit(X, y)
        Trains each tree on input features in sequence.
    predict(X)
        Predicts target values given input features.
    loss_MSE(y_pred, y_true)
        Calculates the loss.
    score(y_pred, y_true)
        Calculates R squared value.
    save(path)
        Saves the model to the path.
    load(path)
        Loads the model from the path.
    """
    def __init__(self, n_estimators: int, max_depth: int, min_samples_split: int, min_samples_leaf: int, learning_rate: float) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.learning_rate = learning_rate
        self.trees = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fits the trees to input features in sequence.

        Parameters
        ----------
        X :numpy.ndarray
            Input features. Shape (n_samples, n_features).
        y : numpy.ndarray
            True target values. Shape (n_samples,).
        
        Sets
        ----
        trees : list
            Stored list of trained trees.
        """
        self.baseline = np.mean(y)
        y_pred = self.baseline
        residual = y - y_pred
        for _ in range(self.n_estimators):
            tree = DecisionTree(max_depth=self.max_depth, min_samples_split=self.min_samples_split, min_samples_leaf=self.min_samples_leaf)
            tree.fit(X, residual)
            y_pred += self.learning_rate * tree.predict(X)
            residual = y - y_pred
            self.trees.append(tree)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict target values given input features.

        Parameters
        ----------
        X : numpy.ndarray
            Input features. Shape (n_samples, n_features).
        
        Returns
        -------
        y_pred : numpy.ndarray
            Predicted values.
        """
        y_pred = self.baseline
        
        for tree in self.trees:
            y_pred += self.learning_rate * tree.predict(X)
        return y_pred
    
    def loss_MSE(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        calculates loss.

        Parameters
        ----------
        y_pred : numpy.ndarray
            Predicted target values. Shape (n_samples,).
        y_true : numpy.ndarray
            True target values. Shape (n_samples,).
        
        Returns
        -------
        loss : float
            Mean squared loss.
        """
        return np.mean((y_pred - y_true) ** 2)
    
    def score(self, y_pred, y_true):
        """
        calculates R squared.

        Parameters
        ----------
        y_pred : numpy.ndarray
            Predicted target values. Shape (n_samples,).
        y_true : numpy.ndarray
            True target values. Shape (n_samples,).

        Returns
        -------
        r_squared : float
            R squared value.
        """

        r_squared = 1 - (np.sum((y_pred - y_true)**2))/(np.sum((y_true - np.mean(y_true))**2))
        return r_squared

    def save(self, path: str) -> None:
        """
        Saves the model.

        Parameters
        ----------
        path : str
            Relative path to where the object is being saved.
        """
        with open(path, "wb") as f:
            pickle.dump(self, f)
            print(f"saving to {os.path.abspath(path)}")
    
    @staticmethod
    def load(path) -> "DecisionTree":
        """
        Loads the model.

        Parameters
        ----------
        path : str
            Relative path from which to load the model.
        """
        print(f"loading from {os.path.abspath(path)}")
        with open(path, "rb") as f:
            return pickle.load(f)