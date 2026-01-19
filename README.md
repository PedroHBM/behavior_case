# Mock Project - Delta Max Prediction

This project aims to predict invoice payment delays (delta_max) using historical payment data and buyer behavior patterns.

## Project Structure

### Notebooks

#### 1. `main.ipynb`
**Purpose:** Initial data exploration and cleaning

- Exploratory Data Analysis (EDA) of raw invoice data
- Data quality assessment
- Initial data cleaning and preprocessing
- Understanding target variable distribution (delta_max)

#### 2. `installments.ipynb`
**Purpose:** Feature engineering

- Takes the cleaned dataset from `main.ipynb`
- Creates lag features based on historical payment patterns
- Generates aggregated buyer behavior metrics
- Prepares final modeling dataset with engineered features

#### 3. `modeling.ipynb`
**Purpose:** Regression model development

- Trains multiple regression models to predict delta_max
- Models tested: Linear Regression, Random Forest, Gradient Boosting, XGBoost, LightGBM
- Implements time-based train/validation/out-of-time (OOT) split
- Feature importance analysis and feature selection
- Model evaluation with MAE, RMSE, R² metrics
- Final model: LightGBM Regressor with filtered features

#### 4. `modeling_classifier.ipynb`
**Purpose:** Binary classification approach

- Converts delta_max into binary target (late vs not late)
- Trains Logistic Regression for classification
- Information Value (IV) analysis for feature selection
- Evaluates classification metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
- Provides alternative approach to the regression problem

## Workflow

```
main.ipynb → installments.ipynb → modeling.ipynb
                                 ↘ modeling_classifier.ipynb
```

1. **Data Exploration & Cleaning** (`main.ipynb`)
2. **Feature Engineering** (`installments.ipynb`)
3. **Model Training** (`modeling.ipynb` or `modeling_classifier.ipynb`)

## Key Features

- **Lag Features:** Historical payment delays (delta_max_1, delta_max_2, etc.)
- **Time Features:** Days since invoice creation and settlement
- **Derived Features:** Differences between consecutive lags

## Model Performance

### Regression (LightGBM)
- Best validation R²: ~0.18
- OOT performance shows temporal drift (lower R² on future data)

### Classification (Logistic Regression)
- Binary prediction: Late vs Not Late
- Evaluated on validation and OOT datasets

## Deployment

### `deploy/` Folder

The `deploy/` folder contains everything needed for production inference:

```
deploy/
├── main.py                    # Production inference script
├── lgbm_model.pkl            # Trained LightGBM regression model
├── lr_model.pkl              # Trained Logistic Regression classifier
├── binning_table.pkl         # WoE binning transformations
├── requirements.txt          # Python dependencies
└── README.md                 # Deployment instructions
```

#### Files Description

- **`main.py`**: 
  - Core inference logic
  - Loads historical data
  - Creates lag features dynamically
  - Applies both regression and classification models
  - Returns predictions in JSON format

- **`lgbm_model.pkl`**: 
  - Trained LightGBM regressor for delta_max prediction
  - Predicts continuous value (days of delay)

- **`lr_model.pkl`**: 
  - Trained Logistic Regression classifier
  - Predicts probability of late payment (>3 days)

- **`binning_table.pkl`**: 
  - OptimalBinning process for WoE transformations
  - Required for classifier preprocessing

- **`requirements.txt`**:
  ```
  pandas>=1.5.0
  numpy>=1.23.0
  lightgbm>=3.3.0
  scikit-learn>=1.2.0
  optbinning>=0.17.0
  joblib>=1.2.0
  ```

**Last Updated:** January 2026
