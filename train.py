import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
from datetime import datetime

# ------------------------------
# Load data from local folder
# ------------------------------
def load_data():
    if not os.path.exists("data/car.csv"):
        raise FileNotFoundError("data/car.csv not found. Please place the car.csv file in the data/ folder.")
    df = pd.read_csv("data/car.csv")
    print("Dataset shape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nColumn info:")
    print(df.info())
    return df

# ------------------------------
# Feature Engineering
# ------------------------------
def feature_engineering(df):
    df_copy = df.copy()
    current_year = datetime.now().year
    if 'Year' in df_copy.columns:
        df_copy['Years_Service'] = current_year - df_copy['Year']
        df_copy.drop('Year', axis=1, inplace=True)
    else:
        raise KeyError("'Year' column missing. Check dataset columns.")
    
    if 'Car_Name' in df_copy.columns:
        df_copy.drop('Car_Name', axis=1, inplace=True)
    
    return df_copy

# ------------------------------
# EDA and visualization
# ------------------------------
def eda(df):
    print("\n--- Statistical Summary ---")
    print(df.describe())
    
    print("\nMissing values:\n", df.isnull().sum())
    
    plt.figure(figsize=(15, 10))
    num_cols = df.select_dtypes(include=np.number).columns
    for i, col in enumerate(num_cols, 1):
        plt.subplot(3, 3, i)
        sns.histplot(df[col], kde=True)
        plt.title(f'Distribution of {col}')
    plt.tight_layout()
    plt.savefig('eda_distributions.png')
    print("\nSaved EDA plots to eda_distributions.png")
    
    plt.figure(figsize=(10, 6))
    sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Correlation Matrix')
    plt.savefig('correlation_heatmap.png')
    print("Saved correlation heatmap to correlation_heatmap.png")

# ------------------------------
# Preprocessing and Training
# ------------------------------
def train_model(df):
    X = df.drop('Selling_Price', axis=1)
    y = df['Selling_Price']
    
    categorical_cols = ['Fuel_Type', 'Seller_Type', 'Transmission']
    numerical_cols = ['Present_Price', 'Kms_Driven', 'Years_Service', 'Owner']
    
    numerical_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(drop='first', handle_unknown='ignore')
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])
    
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(random_state=42))
    ])
    
    param_grid = {
        'regressor__n_estimators': [100, 200],
        'regressor__max_depth': [10, 20, None],
        'regressor__min_samples_split': [2, 5]
    }
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    grid_search = GridSearchCV(model, param_grid, cv=5, scoring='r2', n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)
    
    print("\nBest parameters:", grid_search.best_params_)
    best_model = grid_search.best_estimator_
    
    y_pred_train = best_model.predict(X_train)
    y_pred_test = best_model.predict(X_test)
    
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    
    print("\n--- Model Performance ---")
    print(f"Train R²: {train_r2:.4f}")
    print(f"Test R² : {test_r2:.4f}")
    print(f"Test MAE: {test_mae:.2f} (in lakhs)")
    print(f"Test RMSE: {test_rmse:.2f} (in lakhs)")
    
    # Feature importance
    preprocessor_fitted = best_model.named_steps['preprocessor']
    num_features = numerical_cols
    cat_features = preprocessor_fitted.named_transformers_['cat'].get_feature_names_out(categorical_cols)
    all_features = np.concatenate([num_features, cat_features])
    
    importances = best_model.named_steps['regressor'].feature_importances_
    feat_imp = pd.Series(importances, index=all_features).sort_values(ascending=False)
    print("\n--- Feature Importances ---")
    print(feat_imp)
    
    plt.figure(figsize=(10, 6))
    feat_imp.head(10).plot(kind='barh')
    plt.title('Top 10 Feature Importances')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(best_model, 'models/car_price_model.pkl')
    print("\nModel saved to models/car_price_model.pkl")
    
    with open('models/feature_columns.txt', 'w') as f:
        f.write(','.join(all_features))
    
    return best_model

# ------------------------------
# Main
# ------------------------------
if __name__ == "__main__":
    df = load_data()
    df_processed = feature_engineering(df)
    eda(df_processed)
    train_model(df_processed)
    print("\nTraining completed successfully!")