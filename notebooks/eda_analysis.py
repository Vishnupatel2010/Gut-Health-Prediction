import os
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ['MPLCONFIGDIR'] = r"c:\Users\kodur\OneDrive\Desktop\VII Sem\Major project\model\gut-health-prediction\data\processed"

processed_dir = r"c:\Users\kodur\OneDrive\Desktop\VII Sem\Major project\model\gut-health-prediction\data\processed"
eda_viz_dir = r"c:\Users\kodur\OneDrive\Desktop\VII Sem\Major project\model\gut-health-prediction\visualizations\eda"
os.makedirs(eda_viz_dir, exist_ok=True)

df = pd.read_csv(os.path.join(processed_dir, "merged_dataset.csv"))
with open(os.path.join(processed_dir, "feature_schema.json")) as f:
    schema = json.load(f)

print(f"Loaded merged dataset: {df.shape}")

# Set styling
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': '#f8f9fa',
    'axes.grid': True,
    'grid.color': '#e9ecef',
    'grid.linestyle': '--',
    'font.size': 10
})

# 1. Target Distributions Plot
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# Bowel Movement Quality
bmq_counts = df['BOWEL_MOVEMENT_QUALITY'].value_counts(dropna=False)
categories = [str(x) if pd.notna(x) else 'Missing' for x in bmq_counts.index]
colors = ['#2b5c8f', '#e67e22', '#27ae60', '#95a5a6']
axes[0].bar(categories, bmq_counts.values, color=colors[:len(categories)], edgecolor='black', alpha=0.85)
axes[0].set_title("Bowel Movement Quality Distribution", fontweight='bold', fontsize=11)
axes[0].set_ylabel("Sample Count")
axes[0].tick_params(axis='x', rotation=15)
for i, v in enumerate(bmq_counts.values):
    axes[0].text(i, v + 8, str(v), ha='center', fontweight='bold')

# IBS
ibs_counts = df['IBS'].value_counts(dropna=False)
categories_ibs = [str(x) if pd.notna(x) else 'Missing' for x in ibs_counts.index]
axes[1].bar(categories_ibs, ibs_counts.values, color=['#2ecc71', '#e74c3c', '#95a5a6'][:len(categories_ibs)], edgecolor='black', alpha=0.85)
axes[1].set_title("IBS Diagnosis Distribution", fontweight='bold', fontsize=11)
axes[1].set_ylabel("Sample Count")
for i, v in enumerate(ibs_counts.values):
    axes[1].text(i, v + 8, str(v), ha='center', fontweight='bold')

# IBD
ibd_counts = df['IBD'].value_counts(dropna=False)
categories_ibd = [str(x) if pd.notna(x) else 'Missing' for x in ibd_counts.index]
axes[2].bar(categories_ibd, ibd_counts.values, color=['#3498db', '#e74c3c'][:len(categories_ibd)], edgecolor='black', alpha=0.85)
axes[2].set_title("IBD Diagnosis Distribution (DP5 Cohort)", fontweight='bold', fontsize=11)
axes[2].set_ylabel("Sample Count")
for i, v in enumerate(ibd_counts.values):
    axes[2].text(i, v + 8, str(v), ha='center', fontweight='bold')

plt.tight_layout()
target_fig_path = os.path.join(eda_viz_dir, "target_distributions.png")
plt.savefig(target_fig_path, dpi=200)
plt.close()
print(f"Saved: {target_fig_path}")

# 2. Alpha Diversity by Bowel Movement Quality
valid_bmq = df.dropna(subset=['BOWEL_MOVEMENT_QUALITY']).copy()
groups = valid_bmq['BOWEL_MOVEMENT_QUALITY'].unique()
group_order = ['Constipated (1-2)', 'Normal (3-4)', 'Diarrhea (5-7)']
group_order = [g for g in group_order if g in groups]

alpha_metrics = ['shannon', 'observed_otus', 'chao1', 'faith_pd']
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
axes = axes.flatten()

for i, metric in enumerate(alpha_metrics):
    data_by_group = [valid_bmq[valid_bmq['BOWEL_MOVEMENT_QUALITY'] == g][metric].dropna().values for g in group_order]
    bp = axes[i].boxplot(data_by_group, tick_labels=[g.split(' ')[0] for g in group_order], patch_artist=True)
    colors = ['#ff9999', '#66b3ff', '#99ff99']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    axes[i].set_title(f"Microbial {metric.capitalize()} by Bowel Transit", fontweight='bold')
    axes[i].set_ylabel(metric.replace('_', ' ').title())

plt.tight_layout()
alpha_fig_path = os.path.join(eda_viz_dir, "alpha_diversity_vs_bowel_movement.png")
plt.savefig(alpha_fig_path, dpi=200)
plt.close()
print(f"Saved: {alpha_fig_path}")

# 3. Top 20 Most Abundant Genera
genera_cols = schema['microbiome_genera']
genera_matrix = df[genera_cols].values
sample_sums = genera_matrix.sum(axis=1, keepdims=True)
sample_sums[sample_sums == 0] = 1.0
rel_abund_df = pd.DataFrame(genera_matrix / sample_sums, columns=genera_cols)

mean_abund = rel_abund_df.mean(axis=0).sort_values(ascending=False)
top_20 = mean_abund.head(20)

plt.figure(figsize=(11, 7.5))
clean_names = [g.split('_g_')[-1] if '_g_' in g else g for g in top_20.index]
y_pos = np.arange(len(top_20))
plt.barh(y_pos, top_20.values[::-1] * 100, color='#16a085', edgecolor='black', alpha=0.85)
plt.yticks(y_pos, clean_names[::-1])
plt.xlabel("Mean Relative Abundance (%)", fontweight='bold')
plt.title("Top 20 Most Abundant Microbial Genera Across Cohort", fontweight='bold', fontsize=12)
for i, v in enumerate(top_20.values[::-1] * 100):
    plt.text(v + 0.15, i, f"{v:.2f}%", va='center', fontsize=9)
plt.tight_layout()
top_genera_fig = os.path.join(eda_viz_dir, "top_20_genera_abundance.png")
plt.savefig(top_genera_fig, dpi=200)
plt.close()
print(f"Saved: {top_genera_fig}")

# 4. Dietary Intake vs Bowel Transit
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
diet_metrics = [('Total_Dietary_Fiber_in_g', 'Dietary Fiber (g/day)', '#8e44ad'),
                ('Vegetables', 'Vegetables (kcal/day)', '#27ae60'),
                ('Whole_cereals', 'Whole Cereals (kcal/day)', '#d35400')]

for i, (col, title, col_color) in enumerate(diet_metrics):
    data_by_group = [valid_bmq[valid_bmq['BOWEL_MOVEMENT_QUALITY'] == g][col].dropna().values for g in group_order]
    bp = axes[i].boxplot(data_by_group, tick_labels=[g.split(' ')[0] for g in group_order], patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor(col_color)
        patch.set_alpha(0.7)
    axes[i].set_title(title, fontweight='bold')
    axes[i].set_ylabel(title)

plt.tight_layout()
diet_fig_path = os.path.join(eda_viz_dir, "diet_vs_bowel_movement.png")
plt.savefig(diet_fig_path, dpi=200)
plt.close()
print(f"Saved: {diet_fig_path}")

# 5. Correlation Heatmap
nutr_cols = ['Total_Dietary_Fiber_in_g', 'Soluble_Dietary_Fiber_in_g', 'Insoluble_Dietary_Fiber_in_g',
             'Vegetable_Protein_in_g', 'Animal_Protein_in_g', 'Protein_Ratio', 'TotalScore',
             'Vegetables', 'Whole_cereals', 'Fresh_Fruits', 'Legumes']
div_cols = ['shannon', 'observed_otus', 'chao1', 'simpson', 'faith_pd']

corr_matrix = df[nutr_cols + div_cols].corr()
corr_sub = corr_matrix.loc[nutr_cols, div_cols].values

plt.figure(figsize=(9, 7))
im = plt.imshow(corr_sub, cmap='coolwarm', vmin=-0.3, vmax=0.3, aspect='auto')
plt.colorbar(im, fraction=0.046, pad=0.04, label="Pearson Correlation")
plt.xticks(np.arange(len(div_cols)), div_cols, rotation=30, ha='right')
plt.yticks(np.arange(len(nutr_cols)), [c.replace('_', ' ') for c in nutr_cols])
for y in range(corr_sub.shape[0]):
    for x in range(corr_sub.shape[1]):
        plt.text(x, y, f"{corr_sub[y, x]:.2f}", ha="center", va="center", color="black" if abs(corr_sub[y, x]) < 0.2 else "white", fontsize=8.5)
plt.title("Correlation: Dietary Intake vs Microbial Alpha Diversity", fontweight='bold', fontsize=11)
plt.tight_layout()
corr_fig_path = os.path.join(eda_viz_dir, "diet_diversity_correlation.png")
plt.savefig(corr_fig_path, dpi=200)
plt.close()
print(f"Saved: {corr_fig_path}")

# Save JSON summary
eda_summary = {
    "total_samples": int(len(df)),
    "target_counts": {
        "BOWEL_MOVEMENT_QUALITY": {str(k): int(v) for k, v in df['BOWEL_MOVEMENT_QUALITY'].value_counts(dropna=False).items()},
        "IBS": {str(k): int(v) for k, v in df['IBS'].value_counts(dropna=False).items()},
        "IBD": {str(k): int(v) for k, v in df['IBD'].value_counts(dropna=False).items()}
    },
    "alpha_diversity_summary": {
        col: {stat: float(round(val, 4)) for stat, val in df[col].describe().items()}
        for col in alpha_metrics
    },
    "top_5_abundant_genera": [
        {"genus": g.split('_g_')[-1] if '_g_' in g else g, "mean_pct": float(round(v * 100, 3))}
        for g, v in top_20.head(5).items()
    ]
}

eval_dir = r"c:\Users\kodur\OneDrive\Desktop\VII Sem\Major project\model\gut-health-prediction\evaluation"
os.makedirs(eval_dir, exist_ok=True)
with open(os.path.join(eval_dir, "eda_summary.json"), "w") as f:
    json.dump(eda_summary, f, indent=2)

print("EDA analysis executed and all 5 plots saved successfully!")
