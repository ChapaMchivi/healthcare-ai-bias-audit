import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import shap

def render_clean_plots(metric_frame, title_label, sensitive_col):
    # 1. Define and create the absolute path for the images folder
    output_dir = os.path.abspath("../images")
    os.makedirs(output_dir, exist_ok=True)
    
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle(f"Disparity Profile: {title_label} (by {sensitive_col})", fontsize=14, fontweight='bold', y=1.02)
    
    # 2. Data preparation
    df_plot = metric_frame.by_group.reset_index()
    if df_plot.columns[0] != sensitive_col:
        df_plot.rename(columns={df_plot.columns[0]: sensitive_col}, inplace=True)
    
    # 3. Plotting logic
    sns.barplot(data=df_plot, x=sensitive_col, y='Selection_Rate', hue=sensitive_col, ax=axes[0], palette='Blues_d', legend=False)
    axes[0].set_title("Demographic Parity: Allocation Rate")
    
    df_melted = df_plot.melt(id_vars=[sensitive_col], value_vars=['True_Positive_Rate', 'False_Positive_Rate'], var_name='Error_Metric', value_name='Rate')
    sns.barplot(data=df_melted, x=sensitive_col, y='Rate', hue='Error_Metric', ax=axes[1], palette='Set2')
    axes[1].set_title("Equalized Odds: Error Rate Consistency")
    
    plt.tight_layout()
    
    # 4. Save the plot to the absolute path
    clean_title = title_label.replace(' ', '_')
    filename = os.path.join(output_dir, f"disparity_{clean_title}_{sensitive_col}.png")
    plt.savefig(filename)
    
    print(f"Successfully saved disparity plot to: {filename}")
    plt.show()

def run_final_analysis(model, X, dataset_name):
    # Get the absolute path to the images folder
    # Assuming utils.py is in 'src', so '../images' is the correct path
    output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "images"))
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Global Importance Chart
    plt.figure(figsize=(10, 6))
    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values()
    importances.plot(kind='barh', color='#4c72b0', edgecolor='black')
    
    plt.title(f"Global Importance: {dataset_name}", fontsize=14, fontweight='bold')
    plt.xlabel("Importance Score", fontsize=12)
    plt.ylabel("Features", fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    # Save importance plot
    imp_filename = os.path.join(output_dir, f"importance_{dataset_name.replace(' ', '_')}.png")
    plt.savefig(imp_filename)
    print(f"Saved: {imp_filename}")
    plt.show()

    # 2. SHAP Beeswarm Summary Plot
    print(f"Generating SHAP summary for {dataset_name}...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # Handle SHAP output formats
    if isinstance(shap_values, list): plot_values = shap_values[1]
    elif len(shap_values.shape) == 3: plot_values = shap_values.sum(axis=2)
    else: plot_values = shap_values

    plt.figure(figsize=(10, 8))
    shap.summary_plot(plot_values, X, plot_type="dot", show=False)
    
    plt.title(f"SHAP Summary: {dataset_name}", fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # Save SHAP plot
    shap_filename = os.path.join(output_dir, f"shap_{dataset_name.replace(' ', '_')}.png")
    plt.savefig(shap_filename)
    print(f"Saved: {shap_filename}")
    plt.show()