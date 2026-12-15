def random_forest_feature_importance(trees: list, n_features: int) -> list:
    """
    Calculate feature importance from a random forest using Mean Decrease in Impurity.
    
    Args:
        trees: List of trees, where each tree is a list of node splits.
               Each split is a dict with:
               - 'feature_index': int, the feature used for splitting
               - 'impurity_decrease': float, the weighted impurity decrease
        n_features: Total number of features in the dataset
    
    Returns:
        List of feature importances normalized to sum to 1.0
    """
    importances = [0.0] * n_features

    for tree in trees:
        for split in tree:
            feature = split["feature_index"]
            decrease = split["impurity_decrease"]

            importances[feature] += decrease

    total = sum(importances)

    if total == 0:
        return importances

    return [value / total for value in importances]