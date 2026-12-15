import numpy as np
import math

def adaboost_fit(X, y, n_clf):
    n_samples, n_features = np.shape(X)
    w = np.full(n_samples, (1 / n_samples))
    clfs = []

    # Your code here
    for _ in range(n_clf):
        best_error = float("inf")
        best_stump = None

        # Find the best decision stump
        for feature in range(n_features):
            thresholds = np.unique(X[:, feature])

            for threshold in thresholds:
                polarity = 1

                predictions = np.where(
                    X[:, feature] >= threshold, 1, -1
                )

                error = np.sum(w[predictions != y])

                # Flip polarity if necessary
                if error > 0.5:
                    polarity = -1
                    error = 1 - error

                # Keep the first stump in case of a tie
                if error < best_error:
                    best_error = error

                    best_stump = {
                        "polarity": polarity,
                        "threshold": threshold,
                        "feature_index": feature
                    }

        # Calculate classifier weight
        alpha = 0.5 * np.log(
            (1 - best_error) / (best_error + 1e-10)
        )

        best_stump["alpha"] = alpha

        # Predictions of the selected stump
        predictions = best_stump["polarity"] * np.where(
            X[:, best_stump["feature_index"]]
            >= best_stump["threshold"],
            1,
            -1
        )

        # Update and normalize sample weights
        w *= np.exp(-alpha * y * predictions)
        w /= np.sum(w)

        clfs.append(best_stump)

    return clfs
    