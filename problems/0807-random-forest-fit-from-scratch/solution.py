import numpy as np

def random_forest_fit_predict(X_train, y_train, X_test, n_trees: int = 5, max_depth: int = 3, max_features: int = 2, seed: int = 0):
    """
    Train a random forest classifier and predict on X_test.
    Returns a list of integer class predictions.
    """
    # Your code here
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    X_test = np.asarray(X_test, dtype=float)

    rng = np.random.RandomState(seed)
    N, D = X_train.shape

    def gini(y):
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)

        return 1 - np.sum(probabilities ** 2)

    def majority_class(y):
        values, counts = np.unique(y, return_counts=True)

        return int(values[np.argmax(counts)])

    def find_best_split(X, y, features):
        best_score = float("inf")
        best_feature = None
        best_threshold = None

        n = len(y)

        for feature in features:
            values = np.unique(X[:, feature])
            thresholds = (values[:-1] + values[1:]) / 2

            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask

                y_left = y[left_mask]
                y_right = y[right_mask]

                if len(y_left) == 0 or len(y_right) == 0:
                    continue

                score = (
                    len(y_left) / n * gini(y_left)
                    + len(y_right) / n * gini(y_right)
                )

                if score < best_score:
                    best_score = score
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold

    def build_tree(X, y, depth):
        # Base cases
        if (
            len(y) < 2
            or len(np.unique(y)) == 1
            or depth >= max_depth
        ):
            return majority_class(y)

        # Random feature subset
        features = rng.choice(
            D,
            size=min(max_features, D),
            replace=False
        )

        feature, threshold = find_best_split(X, y, features)

        if feature is None:
            return majority_class(y)

        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        return {
            "feature": feature,
            "threshold": threshold,
            "left": build_tree(
                X[left_mask], y[left_mask], depth + 1
            ),
            "right": build_tree(
                X[right_mask], y[right_mask], depth + 1
            )
        }

    def predict_tree(tree, x):
        # Leaf node
        if not isinstance(tree, dict):
            return tree

        if x[tree["feature"]] <= tree["threshold"]:
            return predict_tree(tree["left"], x)

        return predict_tree(tree["right"], x)

    # Train the forest
    forest = []

    for _ in range(n_trees):
        indices = rng.choice(N, size=N, replace=True)

        tree = build_tree(
            X_train[indices],
            y_train[indices],
            depth=0
        )

        forest.append(tree)

    # Majority voting
    predictions = []

    for x in X_test:
        votes = [
            predict_tree(tree, x)
            for tree in forest
        ]

        predictions.append(majority_class(votes))

    return predictions
