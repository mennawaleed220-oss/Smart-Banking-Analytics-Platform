import sys
import pickle
from pathlib import Path

# Add the folder that contains the custom pipeline classes
sys.path.insert(
    0,
    str(Path(__file__).parent / "notebooks" / "fraud")
)

# Import the classes used when the pipelines were created
from afrip_pipeline_classes import (
    FeatureEngineeringTransformer,
    AFRIPRiskPipeline
)

models = [
    Path("models/fraud/afrip_fraud_pipelinee.pkl"),
    Path("models/fraud/afrip_risk_pipeline.pkl"),
    Path("models/loan/loan_model.pkl"),
]

for model_path in models:

    print("\n" + "=" * 70)
    print(f"Testing: {model_path}")
    print("=" * 70)

    try:
        with open(model_path, "rb") as f:
            model = pickle.load(f)

        print("✅ LOADED SUCCESSFULLY")
        print("Type:", type(model))

    except Exception as e:
        print("❌ FAILED")
        print("Error type:", type(e).__name__)
        print("Error:", e)