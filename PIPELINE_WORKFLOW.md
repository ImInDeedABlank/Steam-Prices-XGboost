# Steam Game Price Prediction Pipeline & Workflow

## Project Overview
This project builds a machine learning model to predict Steam game prices using XGBoost regression. The pipeline processes game metadata including genres, reviews, playtime statistics, developer/publisher information, and platform availability.

---

## Complete Pipeline Workflow

### **Phase 1: Data Loading & Initial Setup**

#### Input File
- `games_march2025_cleaned.csv` - Pre-cleaned Steam game dataset

#### Libraries Used
- **Data Processing**: pandas, numpy
- **Machine Learning**: scikit-learn, XGBoost
- **Progress Tracking**: tqdm
- **Visualization**: matplotlib

---

### **Phase 2: Feature Engineering**

#### 2.1 Temporal Features
- **`release_year`**: Extracted from `release_date` using datetime parsing
  - Handles missing/invalid dates with error coercion

#### 2.2 Genre Features
- **Input**: `genres` column (semicolon-separated values)
- **Processing**:
  - Fill missing values with empty string
  - Create dummy variables using semicolon separator
  - Select top 20 most frequent genres
  - Prefix with `genre_` (e.g., `genre_Action`, `genre_Adventure`)
- **Output**: 20 binary genre indicator columns

#### 2.3 Review-Based Features
- **`total_reviews`**: Sum of positive and negative reviews
  - `total_reviews = positive + negative`
- **`sentiment_ratio`**: Proportion of positive reviews
  - `sentiment_ratio = positive / (total_reviews + 1)`
  - Added +1 to prevent division by zero

#### 2.4 Genre Count
- **`genre_count`**: Number of genres per game
  - Handles empty genre strings correctly (returns 0)
  - Formula: `count(';') + 1` for non-empty strings

#### 2.5 Platform Features
- **Columns**: `windows`, `mac`, `linux`
- **Processing**:
  - Convert string "true"/"false" to binary 1/0
  - Handle missing values → default to 0
  - Ensure integer data type

#### 2.6 Engagement Metrics
- **`median_playtime_forever`**: Median player playtime (minutes)
- **`user_score`**: User rating score
- **`metacritic_score`**: Metacritic review score
- **Processing**: Convert to numeric, fill NaN → 0

#### 2.7 Developer Features
**Method**: Categorical encoding (in notebook) or One-Hot encoding (in main.py)
- Clean column: Remove special characters `[, ], <, >, ,`
- Identify top 15 developers by frequency
- Map all others to "Other" category
- **Notebook approach**: Create `developer_cat` as categorical codes
- **main.py approach**: Create `dev_*` dummy variables (16 columns including "Other")

#### 2.8 Publisher Features
**Method**: Categorical encoding (in notebook) or One-Hot encoding (in main.py)
- Clean column: Remove special characters `[, ], <, >, ,`
- Identify top 15 publishers by frequency
- Map all others to "Other" category
- **Notebook approach**: Create `publisher_cat` as categorical codes
- **main.py approach**: Create `pub_*` dummy variables (16 columns including "Other")

#### Feature Summary
**Total Features**: ~50-70 depending on approach
- Base features: 11
- Genre dummies: 20
- Developer encoding: 2 (categorical) or 16 (one-hot)
- Publisher encoding: 2 (categorical) or 16 (one-hot)

---

### **Phase 3: Data Preprocessing & Transformation**

#### 3.1 Target Variable Preparation
- **Original target**: `price` column
- **Filter**: Remove games with price ≤ 0 (free games)
- **Transformation**: Apply `log1p` (log(1 + price)) to handle skewed distribution
  - Reduces impact of high-priced outliers
  - Improves model performance

#### 3.2 Outlier Filtering
- **Notebook approach**: Filter to `log(price) ≤ 4.5`
  - Corresponds to price ≈ $90
  - Removes extreme outliers
- **Effect**: Improved model stability

#### 3.3 Feature Cleaning
- **XGBoost compatibility**: Remove characters `[, ], <, >` from feature names
- **Missing value handling**: Fill all remaining NaNs with 0
- **Categorical typing** (notebook only): 
  - Convert `developer_cat` and `publisher_cat` to 'category' dtype
  - Enables XGBoost's native categorical handling

---

### **Phase 4: Train-Test Split**

```
Dataset Split:
├── Training + Validation Set (80%)
│   └── Used for cross-validation and hyperparameter tuning
└── Test Set (20%)
    └── Final holdout set for unbiased evaluation
```

**Configuration**:
- Split ratio: 80/20
- Random state: 42 (for reproducibility)
- Stratification: None (continuous target)

---

### **Phase 5: Model Training & Hyperparameter Tuning**

#### 5.1 Model Selection: XGBoost Regressor

**Why XGBoost?**
- Handles mixed feature types (numerical + categorical)
- Robust to outliers and missing data
- Built-in regularization prevents overfitting
- Efficient for medium-sized datasets

#### 5.2 Hyperparameter Configuration

**Best Parameters (from tuning)**:
```python
{
    'n_estimators': 300,           # Number of boosting rounds
    'max_depth': 7,                # Maximum tree depth
    'learning_rate': 0.05,         # Shrinkage rate
    'subsample': 0.7,              # Row sampling ratio
    'colsample_bytree': 1.0,       # Column sampling ratio
    'min_child_weight': 5,         # Minimum sum of instance weight
}
```

**Additional Settings**:
- `tree_method='hist'`: Histogram-based tree construction (faster)
- `enable_categorical=True`: Native categorical feature support
- `random_state=42`: Reproducibility
- `n_jobs=-1`: Use all CPU cores

#### 5.3 Hyperparameter Tuning Process (main.py)

**Method**: GridSearchCV with K-Fold Cross-Validation

**Grid Search Space**:
```python
{
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 5, 7, 10],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.7, 0.8, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0],
    "min_child_weight": [1, 3, 5],
}
```

**Cross-Validation**:
- Method: K-Fold (5 splits)
- Scoring metric: Negative Root Mean Squared Error (RMSE)
- Shuffle: True (random_state=42)

**Search Configuration**:
- Total combinations tested: 3 × 4 × 3 × 3 × 3 × 3 = 972 models
- Parallel processing: All CPU cores
- Verbose output: Yes

---

### **Phase 6: Model Evaluation**

#### 6.1 Evaluation Metrics

**Primary Metrics**:
1. **RMSE (Root Mean Squared Error)**
   - Measures average prediction error magnitude
   - Same units as target (log-price or original price)
   - Penalizes large errors more heavily

2. **MAE (Mean Absolute Error)**
   - Average absolute prediction error
   - Less sensitive to outliers than RMSE

3. **MSE (Mean Squared Error)**
   - Squared prediction error average
   - Mathematically convenient for optimization

4. **R² Score (Coefficient of Determination)**
   - Proportion of variance explained
   - Range: -∞ to 1 (1 = perfect prediction)

#### 6.2 Evaluation Process

```
Evaluation Flow:
1. Train model on training+validation set (80%)
2. Generate predictions on test set (20%)
3. Clip negative predictions to 0 (price cannot be negative)
4. Calculate all metrics on log-transformed scale
5. For demo predictions: Transform back using expm1()
```

#### 6.3 Price Transformation for Predictions

**Notebook approach**:
```python
# Predict on log scale
log_predictions = model.predict(X_test)

# Convert back to original price scale
price_predictions = np.expm1(log_predictions)

# Apply .99 pricing convention
# Example: $19.5 → $20.99, $19.4 → $19.99
price_predictions = np.floor(price_predictions + 0.5) + 0.99
```

---

### **Phase 7: Results Export & Analysis**

#### 7.1 Model Performance Results
**File**: `model_results_kfold_gridsearch.csv`

**Contents**:
- Model name
- RMSE, MAE, MSE, R² metrics
- Best hyperparameters
- Cross-validation best RMSE
- Tuning/training time

#### 7.2 Demo Predictions
**File**: `demo_predictions_bestmodel.csv`

**Sample Size**: 150 games (random_state=313)

**Columns**:
- `name`: Game title
- `TruePrice`: Actual price
- `XGBoost_Pred`: Predicted price (transformed back, formatted as .99)
- `XGBoost_Error`: Prediction error (Predicted - True)

#### 7.3 Feature Importance Analysis
**File**: `model_feature_importances.csv`

**Contents**:
- Feature name
- Importance score (based on gain/split frequency)
- Sorted by importance (descending)

**Use Case**: Identify most predictive features

#### 7.4 Model Configuration Files
**Files**: 
- `model_parameters.csv`: Best hyperparameters
- `model_details.csv`: Model metadata (n_features, n_trees, sample counts)
- `model_info.csv`: Combined model information

---

### **Phase 8: Visualization & Analysis**

#### 8.1 Target Distribution Analysis
- **Histogram**: Original price distribution
  - Heavily right-skewed
  - Most games < $30
  - Long tail of expensive games

- **Log-transformed distribution**
  - More normal/symmetric
  - Better suited for linear modeling

#### 8.2 Feature Group Summary
Groups features by prefix:
- `base`: Core numerical features
- `genre`: Genre indicators
- `dev`: Developer dummies
- `pub`: Publisher dummies

---

## Key Design Decisions

### 1. Log Transformation
**Why**: Price data is heavily right-skewed
- Original: Mean >> Median
- Log-transformed: More symmetric distribution
- Better model convergence and performance

### 2. Top-N Genre/Developer/Publisher Selection
**Why**: Dimensionality reduction
- Prevents sparse feature space
- Reduces overfitting risk
- Improves training speed
- "Other" category captures rare values

### 3. Sentiment Ratio vs. Raw Review Counts
**Why**: Normalization across different popularity levels
- Raw counts biased toward popular games
- Ratio provides relative quality measure
- Added +1 smoothing prevents division by zero

### 4. K-Fold Cross-Validation
**Why**: Robust hyperparameter selection
- Reduces overfitting to single validation split
- Better estimate of generalization performance
- 5 folds balances bias-variance tradeoff

### 5. Holdout Test Set
**Why**: Unbiased final evaluation
- Never used during training or tuning
- Simulates real-world performance
- Prevents data leakage

---

## Workflow Comparison: Notebook vs. main.py

| Aspect | Model.ipynb | main.py |
|--------|-------------|---------|
| **Approach** | Interactive exploration | Automated pipeline |
| **Developer/Publisher** | Categorical encoding (codes) | One-hot encoding (dummies) |
| **Hyperparameters** | Pre-defined best params | GridSearchCV tuning |
| **Target Transform** | Log + outlier filter | Raw price (optional log) |
| **Categorical Handling** | XGBoost native | Manual encoding |
| **Outputs** | 4 CSV files + plots | 2 CSV files |
| **Use Case** | Experimentation & analysis | Production training |

---

## Pipeline Execution Steps

### Running in Notebook (Model.ipynb)
1. Execute cells sequentially
2. Visualize distributions
3. Filter outliers interactively
4. Train with best parameters
5. Export results and feature importances

### Running Script (main.py)
```bash
python main.py
```
**Process**:
1. Loads data automatically
2. Engineers features
3. Runs GridSearchCV (takes 30+ minutes)
4. Evaluates on test set
5. Exports results

---

## Output Files Summary

| File | Description | Source |
|------|-------------|--------|
| `model_results_kfold_gridsearch.csv` | Model performance metrics | Both |
| `demo_predictions_bestmodel.csv` | 150 sample predictions | Both |
| `model_feature_importances.csv` | Feature importance rankings | Notebook |
| `model_parameters.csv` | Best hyperparameters | Notebook |
| `model_details.csv` | Model metadata | Notebook |
| `model_info.csv` | Combined model info | Notebook |

---

## Performance Expectations

**Typical Results**:
- **R² Score**: 0.75 - 0.85
- **RMSE**: 0.3 - 0.5 (log scale) or $5-10 (original scale)
- **MAE**: 0.2 - 0.4 (log scale) or $3-7 (original scale)

**Training Time**:
- Feature engineering: < 1 minute
- GridSearchCV: 20-40 minutes (972 models × 5 folds)
- Single model training: 10-30 seconds

---

## Dependencies

```python
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
xgboost>=1.5.0
matplotlib>=3.4.0
tqdm>=4.62.0
```

---

## Future Enhancements

1. **Feature Engineering**:
   - Add language features (multi-language support)
   - Include game age at prediction time
   - Add seasonal/temporal trends

2. **Model Improvements**:
   - Ensemble methods (stack XGBoost + neural network)
   - Feature interactions
   - Automated feature selection

3. **Pipeline Automation**:
   - MLflow integration for experiment tracking
   - Automated retraining schedule
   - API deployment for predictions

4. **Validation**:
   - Time-based split (train on old games, test on new)
   - Price range stratified validation
   - Genre-specific model analysis

---

## Common Issues & Solutions

### Issue: XGBoost feature name error
**Cause**: Feature names contain `[, ], <, >`
**Solution**: Clean feature names in Phase 3.3

### Issue: Negative price predictions
**Cause**: Model predicts below zero
**Solution**: Clip predictions: `np.clip(preds, 0, None)`

### Issue: High RMSE on expensive games
**Cause**: Few training examples at high prices
**Solution**: Log transformation + outlier filtering

### Issue: Memory error during encoding
**Cause**: Too many dummy variables
**Solution**: Limit to top N categories, use "Other" bucket

---

## Conclusion

This pipeline provides a robust, end-to-end solution for predicting Steam game prices. The combination of careful feature engineering, log transformation, and XGBoost's gradient boosting creates a model that explains 75-85% of price variance across thousands of games.

**Key Strengths**:
- Handles mixed data types elegantly
- Robust to missing data and outliers
- Reproducible with fixed random seeds
- Well-documented with multiple output files

**Key Limitations**:
- Assumes price is deterministic (ignores sales/discounts)
- Top-N encoding loses some information
- Model may underperform on rare genres/developers
- Requires periodic retraining as market changes
