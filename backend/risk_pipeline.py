import pandas as pd


class AFRIPRiskPipeline:

    def __init__(self):

        self.amount_bins = [0, 47.50, 196.07, 548.6261, None]

        self.amount_labels = [
            "Very Low",
            "Normal",
            "Very High",
            "Extreme"
        ]

        self.amount_risk_ratio = {
            "Very Low": 0.42,
            "Normal": 0.07,
            "Very High": 6.96,
            "Extreme": 48.12
        }

        self.hour_to_bin = {
            0: "High Risk",
            1: "High Risk",
            2: "High Risk",
            3: "High Risk",
            4: "Normal",
            5: "Normal",
            6: "Normal",
            7: "Normal",
            8: "Normal",
            9: "Normal",
            10: "Normal",
            11: "Normal",
            12: "Normal",
            13: "Normal",
            14: "Normal",
            15: "Normal",
            16: "Normal",
            17: "Normal",
            18: "Normal",
            19: "Normal",
            20: "Normal",
            21: "Normal",
            22: "Peak Risk",
            23: "Peak Risk"
        }

        self.time_risk_ratio = {
            "Normal": 0.199263,
            "High Risk": 2.555937,
            "Peak Risk": 4.940882
        }

        self.baseline_fraud_rate = 0.005789

    def _get_amount_risk(self, amt):

        bins = self.amount_bins
        labels = self.amount_labels

        level = "Very Low"

        for i in range(len(labels)):

            lower = bins[i]
            upper = bins[i + 1]

            if upper is None:

                if amt > lower:
                    level = labels[i]
                    break

            else:

                if lower < amt <= upper:
                    level = labels[i]
                    break

        return {
            "value": amt,
            "level": level,
            "risk_ratio": self.amount_risk_ratio[level]
        }

    def _get_time_risk(self, trans_date_trans_time):

        try:
            parsed_time = pd.to_datetime(
                trans_date_trans_time
            )

        except Exception:

            return {
                "value": trans_date_trans_time,
                "level": "Invalid",
                "risk_ratio": None,
                "error": "Could not parse trans_date_trans_time"
            }

        hour = parsed_time.hour
        level = self.hour_to_bin[hour]

        return {
            "value": hour,
            "level": level,
            "risk_ratio": self.time_risk_ratio[level]
        }

    def predict(self, raw_data):

        amt = raw_data["amt"]

        trans_date_trans_time = raw_data[
            "trans_date_trans_time"
        ]

        amount_result = self._get_amount_risk(amt)

        time_result = self._get_time_risk(
            trans_date_trans_time
        )

        return {
            "amount_risk": amount_result,
            "time_risk": time_result
        }