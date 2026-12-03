# 📦 Vendor Invoice Intelligence System

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipelines-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Portal-FF4B4B?logo=streamlit&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Database-003B57?logo=sqlite&logoColor=white)

An end-to-end machine learning project and interactive **Streamlit** web application for automating vendor invoice operations:

1. **Freight Cost Prediction** — forecasts expected freight charges from invoice dollar amounts to support budgeting and vendor negotiations.
2. **Invoice Flagging System** — automatically classifies vendor invoices as **Safe for Auto-Approval** or **Flagged for Manual Approval** based on cost, quantity, and item-level anomalies.

---

## 🎯 Business Problem & Solution

Procurement and finance teams process thousands of vendor invoices where two recurring challenges cause delays and financial leakage:

- **Unpredictable Freight Costs:** Freight charges vary across shipments and are difficult to estimate accurately in advance.
- **Manual Invoice Auditing:** Manually verifying every invoice against purchase order line items to catch mismatches, anomalies, or abnormal receiving delays is slow and error-prone.

This system solves both problems with modular training pipelines, serialized inference modules, exploratory Jupyter notebooks, database ERD documentation, and a dark-themed **Vendor Invoice Intelligence Portal** (`app.py`).

---

## 🏗️ Project Structure

```text
Vendor-Invoice-Intelligence-System/
│
├── app.py                              # Streamlit web portal for real-time predictions
├── requirements.txt                    # Python dependencies
├── ERD_Diagram.md                      # Database schema & Entity Relationship Diagram
│
├── freight_cost_prediction/            # Regression pipeline (Dollars -> Freight)
│   ├── __init__.py
│   ├── data_preprocessing.py           # Loads vendor_invoice data & 80/20 train-test split
│   ├── model_evaluation.py             # Trains & evaluates Linear, Decision Tree, Random Forest
│   └── train.py                        # End-to-end training script (saves lowest-MAE model)
│
├── invoice_flagging/                   # Classification pipeline (Risky vs. Safe invoices)
│   ├── __init__.py
│   ├── data_preprocessing.py           # SQL PO-level join, risk labeling, StandardScaler
│   ├── model_evaluation.py             # RandomForestClassifier + 5-fold GridSearchCV (F1)
│   └── train.py                        # End-to-end training & evaluation script
│
├── inference/                          # Reusable inference modules used by app.py & CLI
│   ├── predict_freight.py              # Freight prediction wrapper (predict_freight_cost)
│   └── predict_invoice_flagging.py     # Risk flagging wrapper (predict_invoice_flag)
│
├── models/                             # Pre-trained serialized artifacts (Joblib)
│   ├── predict_freight_model.pkl       # Best freight cost regression model
│   ├── predict_flag_invoice.pkl        # Tuned invoice flagging classifier
│   └── scaler.pkl                      # StandardScaler fitted on training features
│
└── notebooks/                          # Exploratory data analysis & model experimentation
    ├── Predicting Freight Cost.ipynb
    └── flagginginvoice.ipynb
```

---

## 🧩 ML Pipelines

### 1. Freight Cost Prediction (Regression)
- **Goal:** Predict `Freight` cost from invoice `Dollars`.
- **Data Source:** `vendor_invoice` table in SQLite (`inventory.db`).
- **Models Evaluated:** `LinearRegression`, `DecisionTreeRegressor` (`max_depth=5`), `RandomForestRegressor` (`n_estimators=100`, `max_depth=6`).
- **Selection Criterion:** Lowest Mean Absolute Error (**MAE**), alongside **MSE** and **R² Score**.
- **Output:** `models/predict_freight_model.pkl`

### 2. Invoice Manual Approval Flagging (Classification)
- **Goal:** Classify invoices into `0` (**Safe for Auto-Approval**) or `1` (**Requires Manual Approval**).
- **Feature Engineering:** Aggregates `purchases` per `PONumber` (`total_brands`, `total_item_quantity`, `total_item_dollars`, `avg_receiving_delay`) and joins with `vendor_invoice`.
- **Risk Labeling Logic:** An invoice is flagged (`flag_invoice = 1`) when:
  - `|invoice_dollars - total_item_dollars| > 5` (invoice/PO item-total mismatch), **or**
  - `avg_receiving_delay > 10` days.
- **Model Features:** `invoice_quantity`, `invoice_dollars`, `Freight`, `total_item_quantity`, `total_item_dollars`.
- **Preprocessing & Model:** `StandardScaler` + `RandomForestClassifier` tuned with 5-fold `GridSearchCV` optimizing **F1-score**.
- **Evaluation:** Accuracy and full `classification_report` (Precision, Recall, F1-score).
- **Outputs:** `models/predict_flag_invoice.pkl` and `models/scaler.pkl`

---

## 🖥️ Streamlit Web Application (`app.py`)

The project includes an interactive **Vendor Invoice Intelligence Portal** powered by Streamlit with sidebar navigation between both models:

- **🚚 Freight Cost Prediction:** Enter invoice dollars to get an instant estimated freight cost.
- **🧾 Invoice Manual Approval Prediction:** Enter `invoice_quantity`, `invoice_dollars`, `Freight`, `total_item_quantity`, and `total_item_dollars` to evaluate whether the invoice is safe for auto-approval or requires manual review.

---

## ▶️ Getting Started

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/AmrutMahalkar/Vendor-Invoice-Intelligence-System.git
cd Vendor-Invoice-Intelligence-System
pip install -r requirements.txt
```

### 2. Launch the Streamlit Portal
Pre-trained model artifacts are already included in `models/`, so you can launch the web app immediately:
```bash
streamlit run app.py
```

### 3. Run Standalone Inference
```bash
python -m inference.predict_freight
python -m inference.predict_invoice_flagging
```

### 4. Retrain Models (Optional)
If you have the SQLite database (`inventory.db`, excluded from git via `.gitignore`), place it under `data/inventory.db` (and ensure the database path in `invoice_flagging/data_preprocessing.py` matches your local path), then run:
```bash
# Train freight cost prediction model
python -m freight_cost_prediction.train

# Train invoice flagging classifier
python -m invoice_flagging.train
```

---

## 🗄️ Database Architecture

See [ERD_Diagram.md](ERD_Diagram.md) for the complete entity-relationship diagram, table schemas (`PURCHASES`, `VENDOR_INVOICE`, `PURCHASE_PRICES`, and related inventory tables), key relationships, and feature-engineering data flow.

---

## 🛠️ Tech Stack

- **Python** — core language & modular ML packages
- **Streamlit & Plotly** — interactive analytics UI
- **Scikit-learn** — regression, classification, `StandardScaler`, `GridSearchCV`
- **Pandas & NumPy** — data manipulation & feature engineering
- **SQLite3** — relational invoice & purchase storage
- **Joblib** — model and scaler serialization
- **Jupyter Notebook** — exploratory analysis & prototyping

---

## 👤 Author

**Amrut Mahalkar**
- GitHub: [@AmrutMahalkar](https://github.com/AmrutMahalkar)
