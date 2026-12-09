
import numpy as np

class MixedNaiveBayes:

    def fit(self, X, y):

        # Separate numerical and binary features
        self.numeric_features = ["height", "width", "aspect_ratio"]
        self.binary_features = [
            col for col in X.columns
            if col not in self.numeric_features
        ]

        self.classes = np.unique(y)

        self.means = {}
        self.variances = {}
        self.binary_probs = {}
        self.class_probs = {}

        # Calculate probabilities for each class
        for c in self.classes:

            X_class = X[y == c]

            # Prior probability P(C)
            self.class_probs[c] = len(X_class) / len(X)

            # Gaussian parameters for numerical features
            self.means[c] = X_class[self.numeric_features].mean()
            self.variances[c] = (
                X_class[self.numeric_features].var(ddof=0) + 1e-9
            )

            # Bernoulli probabilities for binary features
            self.binary_probs[c] = (
                (X_class[self.binary_features].sum() + 1)
                / (len(X_class) + 2)
            )

    def predict(self, X):

        predictions = []

        for _, row in X.iterrows():

            scores = {}

            for c in self.classes:

                # Start with prior probability
                score = np.log(self.class_probs[c])

                # Gaussian probability for numerical features
                for feature in self.numeric_features:

                    mean = self.means[c][feature]
                    variance = self.variances[c][feature]

                    value = row[feature]

                    score += -0.5 * np.log(2 * np.pi * variance)
                    score += -((value - mean) ** 2) / (2 * variance)

                # Bernoulli probability for binary features
                for feature in self.binary_features:

                    p = self.binary_probs[c][feature]
                    value = row[feature]

                    if value == 1:
                        score += np.log(p)
                    else:
                        score += np.log(1 - p)

                scores[c] = score

            predictions.append(max(scores, key=scores.get))

        return np.array(predictions)


