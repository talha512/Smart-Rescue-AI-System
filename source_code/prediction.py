
import joblib
import numpy as np
import pandas as pd
from tensorflow import keras


class RescuePrediction:

    def __init__(self, model_folder):

        self.risk_model = joblib.load(
            model_folder + "/best_rescue_knn_model.pkl"
        )

        self.regression_model = joblib.load(
            model_folder + "/rescue_knn_regressor.pkl"
        )

        self.reg_scaler = joblib.load(
            model_folder + "/rescue_reg_scaler.pkl"
        )

        self.kmeans_model = joblib.load(
            model_folder + "/rescue_kmeans.pkl"
        )

        self.scaler = joblib.load(
            model_folder + "/rescue_scaler.pkl"
        )

        self.label_encoder = joblib.load(
            model_folder + "/rescue_label_encoder.pkl"
        )

        self.ann_model = keras.models.load_model(
            model_folder + "/rescue_ann_model.keras"
        )

    def predict_emergency(self, distance, traffic, severity,
                          weather, road_condition):

        sample = pd.DataFrame(
            [[distance, traffic, severity, weather, road_condition]],
            columns=[
                "distance",
                "traffic",
                "severity",
                "weather",
                "road_condition"
            ]
        )

        # KNN Risk Prediction
        risk = self.risk_model.predict(sample)[0]

        # Response Time Prediction
        scaled_sample = self.reg_scaler.transform(sample)

        response_time = self.regression_model.predict(
            scaled_sample
        )[0]

        # K-Means Cluster Prediction
        cluster = self.kmeans_model.predict(
            sample[["distance", "traffic"]]
        )[0]

        # ANN Risk Prediction
        ann_input = sample.copy()
        ann_input["cluster"] = cluster

        ann_scaled = self.scaler.transform(ann_input)

        ann_result = self.ann_model.predict(
            ann_scaled, verbose=0
        )

        ann_class = np.argmax(ann_result, axis=1)

        ann_risk = self.label_encoder.inverse_transform(
            ann_class
        )[0]

        return risk, response_time, cluster, ann_risk
