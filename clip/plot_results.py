from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_category_prompt_barchart(
    csv_path="clip_results.csv",
    output_path="clip_category_prompt_barchart.png",
    score_prefix="logit::",
):
    df = pd.read_csv(csv_path)

    score_cols = [col for col in df.columns if col.startswith(score_prefix)]

    if not score_cols:
        raise ValueError(f"No columns found with prefix: {score_prefix}")

    # remove prefix
    prompt_names = [col.replace(score_prefix, "") for col in score_cols]

    # group by category
    grouped = df.groupby("category")[score_cols].mean()

    grouped.columns = prompt_names

    ax = grouped.plot(kind="bar", figsize=(14, 7))

    ax.set_title("Average CLIP Scores by Category and Prompt")
    ax.set_xlabel("Category")
    ax.set_ylabel("Average CLIP logit score")
    ax.legend(title="Prompt", bbox_to_anchor=(1.05, 1), loc="upper left")

    plt.xticks(rotation=0)
    plt.tight_layout()

    output_path = Path(output_path)
    plt.savefig(output_path, dpi=200)
    plt.show()

    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    plot_category_prompt_barchart()
    # plot_category_prompt_barchart(score_prefix="prob::")
