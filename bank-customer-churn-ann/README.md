# Bank Customer Churn Prediction (ANN)

An end-to-end deep learning project that predicts whether a bank customer is likely to churn using an Artificial Neural Network (ANN), deployed locally as an interactive Streamlit application.

## Overview
- **Dataset:** `Churn_Modelling.csv` (10,000 customer records, split 80/20 into training and test sets).
- **Preprocessing:**
  - `LabelEncoder` for binary encoding `Gender` (`LabelEncoder_Gender.pkl`).
  - `OneHotEncoder` for encoding `Geography` (`OneHotEncoder_Geography.pkl`).
  - `StandardScaler` for scaling input features (`scaler.pkl`).
- **Model & Performance:** TensorFlow/Keras Sequential ANN saved as `model.h5`, achieving **86.05% validation accuracy** (`val_loss: 0.3374`). Training metrics and layer histograms were tracked using TensorBoard.
- **Web App:** `app.py` takes customer details (Geography, Gender, Age, Balance, Credit Score, Estimated Salary, Tenure, Number of Products, Credit Card status, and Active Member status) and outputs the churn probability along with a churn/stay prediction.

## Project Files

```text
bank-customer-churn-ann/
├── app.py                        # Streamlit web application
├── experiments.ipynb             # Data preprocessing, ANN training, and TensorBoard logging
├── prediction.ipynb              # Inference notebook for testing saved model & encoders
├── model.h5                      # Trained Keras ANN model
├── scaler.pkl                    # Fitted StandardScaler
├── LabelEncoder_Gender.pkl       # Fitted LabelEncoder for Gender
├── OneHotEncoder_Geography.pkl   # Fitted OneHotEncoder for Geography
├── Churn_Modelling.csv           # Dataset
├── requirements.txt              # Python dependencies
└── README.md
```

## Run Locally

1. Clone the repository and navigate to the project folder:
   ```bash
   git clone [https://github.com/Arpitchaudhary77/ML.git](https://github.com/Arpitchaudhary77/ML.git)
   cd ML/bank-customer-churn-ann
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Tech Stack
Python, TensorFlow/Keras, Scikit-learn, Pandas, NumPy, TensorBoard, Streamlit

## Acknowledgment
Built as a guided implementation while following the *Complete Generative AI Course* on Udemy.