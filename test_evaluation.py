import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd


def test_outreach():
    notebook = Path(__file__).with_name("Customer_Churn_Prediction.ipynb")
    code = ["".join(c["source"]) for c in json.loads(notebook.read_text(encoding="utf8"))["cells"]
            if c["cell_type"] == "code"]
    rng = np.random.default_rng(123)
    data = pd.DataFrame({"customerID": range(200), "Churn": ["Yes", "No", "No", "No"] * 50,
                         "tenure": rng.integers(1, 72, 200), "MonthlyCharges": rng.random(200),
                         "TotalCharges": rng.random(200)})
    for col in ["Contract", "PaymentMethod", "InternetService", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "gender"]:
        data[col] = rng.choice(["a", "b"], 200)
    with tempfile.TemporaryDirectory() as folder:
        original = Path.cwd()
        try:
            os.chdir(folder)
            data.to_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv", index=False)
            scope = {}
            for cell in code[1:]:
                exec(cell, scope)
            assert not Path("churn_holdout.csv").exists()
            held = scope["df_full"]
            assert len(held) == 40 and set(held.customerID) == set(scope["y_test"].index)
            assert held.Churn_Prob.is_monotonic_decreasing
            assert pd.read_csv("outreach.csv").Contacts.tolist() == [2, 4, 8, 20, 40]
            assert scope["outreach"].iloc[-1].Lift == 1
            assert scope["preprocessor"].named_transformers_["numeric"].n_samples_seen_ == 160
        finally:
            os.chdir(original)


if __name__ == "__main__":
    test_outreach()
