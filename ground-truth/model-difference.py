"""
Script for comparing the output performance of two models. Before and after adding SuperAnimals to the dataset.
"""
import pandas as pd
import plotnine as p9

# Load both datasets
maze_models = pd.read_csv("/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/pck_values/maze-models-pck.csv")
maze_models_superanimal = pd.read_csv("/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/pck_values/maze-models-superanimal-pck.csv")
ofa_models = pd.read_csv("/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/pck_values/ofa-models-pck.csv")
ofa_models_superanimal = pd.read_csv("/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/pck_values/ofa-models-superanimal-pck.csv")

# Define model order
model_names = ['bu_dekr', 'td_defdetr_deeppose', 'td_defdetr_hrnet', 'td_retinanet_deeppose', 'td_retinanet_hrnet', 'td_yolo_deeppose', 'td_yolo_hrnet']

# Filter for PCK@0.5
maze_pck_05 = maze_models[maze_models["Threshold"] == 0.5].copy()
superanimal_pck_05 = maze_models_superanimal[maze_models_superanimal["Threshold"] == 0.5].copy()
ofa_pck_05 = ofa_models[ofa_models["Threshold"] == 0.5].copy()
superanimal_ofa_pck_05 = ofa_models_superanimal[ofa_models_superanimal["Threshold"] == 0.5].copy()

# Merge datasets on model name
comparison_df = pd.merge(maze_pck_05, superanimal_pck_05, on="Model", suffixes=("_original", "_superanimal"))
ofa_comparison_df = pd.merge(ofa_pck_05, superanimal_ofa_pck_05, on="Model", suffixes=("_original", "_superanimal"))

# Ensure model order
comparison_df["Model"] = pd.Categorical(comparison_df["Model"], categories=model_names, ordered=True)
ofa_comparison_df["Model"] = pd.Categorical(ofa_comparison_df["Model"], categories=model_names, ordered=True)

# Calculate percentage change
comparison_df["PCK_Percent_Change"] = (
    (comparison_df["PCK_superanimal"] - comparison_df["PCK_original"]) / comparison_df["PCK_original"]
) * 100

# Calculate percentage change for OFA models
ofa_comparison_df["PCK_Percent_Change"] = (
    (ofa_comparison_df["PCK_superanimal"] - ofa_comparison_df["PCK_original"]) / ofa_comparison_df["PCK_original"]
) * 100

# Create plot with plotnine
plot = (
    p9.ggplot(comparison_df)
    + p9.aes(x="Model", y="PCK_Percent_Change", fill="Model")
    + p9.geom_bar(stat="identity", alpha=0.8)
    + p9.ylim(-100, 100)
    + p9.geom_hline(yintercept=0, linetype="solid", color="black")
    + p9.scale_fill_brewer(type="qual", palette="Set1")
    + p9.theme_classic()
    + p9.theme(axis_text_x=p9.element_text(angle=45, hjust=1))
    + p9.labs(title="Performance Comparison with Superanimal Added",
              x="Model", y="Performance Change (%)")
)

# Save plot
plot.save("/projects/kumar-lab/choij/maze-gt-evaluation/plots/pck_comparison_plot_maze.svg")

# Create plot with plotnine for OFA models
plot_ofa = (
    p9.ggplot(ofa_comparison_df)
    + p9.aes(x="Model", y="PCK_Percent_Change", fill="Model")
    + p9.geom_bar(stat="identity", alpha=0.8)
    + p9.ylim(-100, 100)
    + p9.geom_hline(yintercept=0, linetype="solid", color="black")
    + p9.scale_fill_brewer(type="qual", palette="Set1")
    + p9.theme_classic()
    + p9.theme(axis_text_x=p9.element_text(angle=45, hjust=1))
    + p9.labs(title="Performance Comparison with Superanimal Added (OFA Models)",
              x="Model", y="Performance Change (%)")
)

# Save plot
plot_ofa.save("/projects/kumar-lab/choij/maze-gt-evaluation/plots/pck_comparison_plot_ofa.svg")
