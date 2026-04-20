import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
import warnings
import os

warnings.filterwarnings('ignore')

def run_model(name, model, X_train, y_train, X_val, y_val, is_xgb=False):
    print(f"Training {name}...")
    if is_xgb:
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    else:
        model.fit(X_train, y_train)
        
    train_mae = mean_absolute_error(y_train, model.predict(X_train))
    val_mae = mean_absolute_error(y_val, model.predict(X_val))
    return model, train_mae, val_mae

def plot_enhanced_comparison(df_results):
    """
    Generates a high-quality comparison chart.
    Uses Seaborn for better aesthetics and includes Train MAE for context.
    """
    
    sns.set_theme(style="whitegrid")
    df_melted = df_results.melt(id_vars="Model", value_vars=["Train MAE", "Val MAE", "Test MAE"], 
                                var_name="Dataset", value_name="MAE")

    plt.figure(figsize=(14, 8))
    
    bar_plot = sns.barplot(data=df_melted, x="Model", y="MAE", hue="Dataset", palette="viridis")

    for container in bar_plot.containers:
        bar_plot.bar_label(container, fmt='%.2f', padding=3)

    plt.title('Model Performance Comparison (Lower MAE is Better)', fontsize=16, fontweight='bold')
    plt.ylabel('Mean Absolute Error', fontsize=12)
    plt.xlabel('Algorithm', fontsize=12)
    plt.legend(title="Metric Type", loc='upper right')
    
    best_test_mae = df_results['Test MAE'].min()
    plt.axhline(best_test_mae, color='red', linestyle='--', alpha=0.5, label=f'Best Test MAE: {best_test_mae:.2f}')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    models_to_run = {
        'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=15, n_jobs=-1, random_state=9),
        'Decision Tree': DecisionTreeRegressor(max_depth=12, random_state=7),
        'Linear Reg':    LinearRegression(),
        'XGBoost':       XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, 
                                     eval_metric='mae', objective='reg:absoluteerror', random_state=5)
    }
    
    candidates = ["Preprocessed_Dataset.csv", "processed_aqi_data.csv", "final3.csv"]
    file_path = next((f for f in candidates if os.path.exists(f)), None)

    if not file_path:
        print("Error: Dataset not found in current directory.")
    else:
        df = pd.read_csv(file_path)
        df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
        
        target = 'aqi'
        X = df.drop(columns=[target])
        y = df[target]
        
        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42)

        summary_results = []
        for name, model_obj in models_to_run.items():
            m, t_mae, v_mae = run_model(name, model_obj, X_train, y_train, X_val, y_val, (name == 'XGBoost'))
            ts_mae = mean_absolute_error(y_test, m.predict(X_test))
            
            summary_results.append({
                'Model': name, 
                'Train MAE': t_mae, 
                'Val MAE': v_mae, 
                'Test MAE': ts_mae
            })

        df_results = pd.DataFrame(summary_results).sort_values('Test MAE')
        print("\n--- PERFORMANCE SUMMARY ---")
        print(df_results.to_string(index=False))
        
        plot_enhanced_comparison(df_results)