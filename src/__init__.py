import matplotlib.pyplot as plt
import pandas as pd
import shap
import numpy as np
import os

def run_final_analysis(model, X, dataset_name):
    """
    Performs a comprehensive feature importance and SHAP bias audit.
    Automatically saves results to the /images directory.
    """
    # Ensure the images directory exists
    os.makedirs('images', exist_ok=True)
    safe_name = dataset_name.replace(" ", "_")

    # 1. Global Feature Importance Chart
    plt.figure(figsize=(10, 6))
    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values()
    importances.plot(kind='barh', color='#4c72b0', edgecolor='black')
    
    plt.title(f"Global Importance: {dataset_name}", fontsize=14, fontweight='bold')
    plt.xlabel("Importance Score", fontsize=12)
    plt.ylabel("Features", fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    # Save chart
    plt.savefig(f"images/{safe_name}_Import_Global.png", dpi=300)
    plt.show()

    # 2. SHAP Beeswarm Summary Plot
    print(f"Generating SHAP summary for {dataset_name}...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # Robust handling for different shap_values output formats
    if isinstance(shap_values, list):
        plot_values = shap_values[1] # Take positive class
    elif len(shap_values.shape) == 3:
        plot_values = shap_values.sum(axis=2) # Collapse interaction dimensions
    else:
        plot_values = shap_values

    # Force standard beeswarm plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(plot_values, X, plot_type="dot", show=False)
    
    plt.title(f"SHAP Summary: {dataset_name}", fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # Save chart
    plt.savefig(f"images/{safe_name}_SHAP_Summary.png", dpi=300)
    plt.show()

# ==============================================================================
# Usage Example (Add this to your notebook)
# ==============================================================================
# from src.utils import run_final_analysis
# run_final_analysis(model, X, "Healthcare Dataset 5")