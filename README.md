# AI Customer Churn Prediction Dashboard

A Streamlit dashboard that loads a trained customer-churn classification model, accepts a CSV file, applies interactive filters, and displays churn predictions and customer risk information.

## Features
- Upload a customer dataset in CSV format.
- Filter records by categorical and numeric fields.
- Generate model predictions and churn probabilities.
- Compare actual and model-predicted churn rates when a numeric target column is present.
- Review high-risk customers and model feature-importance indicators.
- Explore customer segmentation and illustrative retention scenarios.

## Technology
Python · Streamlit · Pandas · NumPy · Plotly · Joblib · Scikit-learn model artifact

## Run locally
1. Clone this repository and open its folder.
2. Create and activate a Python virtual environment.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the app:
   ```bash
   streamlit run app.py
   ```
5. Upload a CSV whose columns and preprocessing are compatible with the saved model.

## Model and data notes
- The repository includes a serialized model file (`model.pkl`). Only load model artifacts from trusted sources.
- The app currently aligns uploaded data to the model's feature names and uses one-hot encoding; this must be checked against the exact preprocessing pipeline used during training.
- The encoder and scaler artifacts are present in the repository but are not currently integrated into the prediction flow.
- Retention scenario percentages are illustrative assumptions, not validated causal effects or guaranteed savings.
- Model performance, calibration, and prediction behavior have not been independently revalidated as part of this documentation update.

This is an analytics portfolio project, not a production decision system. Review data quality, privacy, model bias, and validation before using it with real customer data.
