
class RuleBasedAdBlocker:

    def predict(self, X):

        predictions = []

        # Features associated with advertising services
        ad_features = [
            "googlesyndication",
            "googleadservices",
            "admonitor ",
            "leadboltads ",
            "monsterpops ",
            "clicktrade ",
            "adscience "
        ]

        # Keep only features that actually exist
        ad_features = [
            feature for feature in ad_features
            if feature in X.columns
        ]

        for _, row in X.iterrows():

            is_ad = False

            # Rule 1: Check for advertising-related indicators
            for feature in ad_features:
                if row[feature] == 1:
                    is_ad = True
                    break

            # Rule 2: Check for unusually large webpage elements
            if row["width"] > 300 and row["height"] > 50:
                is_ad = True

            predictions.append(1 if is_ad else 0)

        return predictions
