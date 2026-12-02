# PulmoGuard – Lung Cancer Risk Prediction (Flask + ML)

Supervised binary classification (lung_cancer 0/1) on `dataset_11000_with_missing_duplicates.csv`.

## Run
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py            # open http://127.0.0.1:5000
```

## Using your own `lungcancer.pkl`
Replace `model/lungcancer.pkl` with the file exported by your notebook (same dict format:
`model, scaler, encoder, categorical_columns, feature_columns`). The app reads the feature order
from the pickle, so no code change is needed. Use the same scikit-learn version as your notebook
(`pip install scikit-learn==<your version>`). To rebuild the bundled pickle: `python train_model.py`.

## Pipeline (from the notebook)
median/mode imputation → drop duplicates → IQR check on age → OrdinalEncoder(gender) →
drop weakest correlated features (allergy, anxiety) → 80/20 stratified split (seed 42) →
StandardScaler → compare LR / DT / RF / SVC → best F1 saved.

Inputs (13): age, gender, smoking, yellow_fingers, peer_pressure, chronic_disease, fatigue, wheezing,
alcohol, coughing, shortness_of_breath, swallowing_difficulty, chest_pain.

API: `POST /api/predict` (JSON of the 13 fields) → probability, risk level, top contributing factors.

Educational project – not a medical diagnosis.
