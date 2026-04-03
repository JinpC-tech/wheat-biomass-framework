import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from BorutaShap import BorutaShap
import warnings
warnings.filterwarnings('ignore')

# Read data from Excel file
# Expected structure: Year | spectral features | AGB
df = pd.read_excel('hyperspectral_phenology_data.xlsx')

# Ensure all column names are string type
df.columns = df.columns.astype(str)

# Filter data for training period (2012-2020)
df_train = df[df['Year'].between(2012, 2020)].copy()

# Prepare feature matrix X (exclude Year and AGB columns)
exclude_cols = ['Year', 'AGB']
feature_cols = [col for col in df_train.columns if col not in exclude_cols]

X = df_train[feature_cols]
y = df_train['AGB']

# Configure XGBoost model with GPU acceleration
xgb_model = XGBRegressor(
    tree_method='gpu_hist',
    gpu_id=0,
    random_state=42,
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6
)

# Initialize and run BorutaShap feature selector
Feature_Selector = BorutaShap(
    model=xgb_model,
    importance_measure='shap',
    classification=False,
    percentile=100,
    pvalue=0.05
)

Feature_Selector.fit(
    X=X, 
    y=y, 
    n_trials=100,
    random_state=42,
    sample=False
)

# Get selected features
selected_features = Feature_Selector.Subset()

# Get feature importance ranking
feature_ranks = pd.DataFrame(
    Feature_Selector.History.iloc[-1].values,
    columns=['Feature_Importance'],
    index=X.columns
)
feature_ranks = feature_ranks.sort_values('Feature_Importance', ascending=False)

# Save results
results_df = pd.DataFrame({
    'Feature': feature_ranks.index,
    'Importance': feature_ranks['Feature_Importance'],
    'Selected': [feature in selected_features for feature in feature_ranks.index]
})
results_df.to_excel('boruta_shap_results.xlsx', index=False)

# Save selected feature names
selected_importance = results_df[results_df['Selected']].sort_values('Importance', ascending=False)
selected_importance['Feature'].to_csv('selected_features.txt', index=False, header=False)

print(f"Total features: {X.shape[1]}")
print(f"Selected features: {len(selected_features)}")
print(f"Results saved to boruta_shap_results.xlsx and selected_features.txt")