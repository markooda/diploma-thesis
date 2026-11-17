"""Plot per-image prompt rankings for CLIP and DCSM side by side."""

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def newest_results_csv(results_dir):
    candidates = sorted(results_dir.glob("clip_dcsm_results_*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No timestamped CLIP/DCSM result CSVs found in {results_dir}"
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def plot_prompt_rank_comparison(csv_path, output_dir="."):
    csv_path = Path(csv_path)
    output_dir = Path(output_dir)
    df = pd.read_csv(csv_path)

    clip_columns = [column for column in df.columns if column.startswith("logit::")]
    dcsm_columns = [column for column in df.columns if column.startswith("dcsm::")]
    if not clip_columns or not dcsm_columns:
        raise ValueError(
            "CSV must contain both 'logit::<prompt>' and 'dcsm::<prompt>' columns"
        )

    clip_prompts = [column.removeprefix("logit::") for column in clip_columns]
    dcsm_prompts = [column.removeprefix("dcsm::") for column in dcsm_columns]
    if clip_prompts != dcsm_prompts:
        raise ValueError("CLIP and DCSM prompt columns do not match or are out of order")

    # Rank prompts independently within each image/model. High scores rank first,
    # so rank 1 is always the model's preferred prompt for that image.
    model_ranks = {
        "CLIP": df[clip_columns].rank(axis=1, ascending=False, method="average"),
        "DCSM": df[dcsm_columns].rank(axis=1, ascending=False, method="average"),
    }
    for ranks in model_ranks.values():
        ranks.columns = clip_prompts

    categories = list(pd.unique(df["category"]))
    fig, axes = plt.subplots(
        1, len(categories), figsize=(5 * len(categories), 7), sharey=True
    )
    if len(categories) == 1:
        axes = [axes]

    offsets = {"CLIP": -0.12, "DCSM": 0.12}
    colors = {"CLIP": "#2878B5", "DCSM": "#D95319"}

    for category_index, (ax, category) in enumerate(zip(axes, categories)):
        category_mask = df["category"] == category
        for model_name, ranks_by_image in model_ranks.items():
            ranks = ranks_by_image.loc[category_mask]
            means = ranks.mean(axis=0)
            sem = ranks.sem(axis=0).fillna(0)
            y_positions = range(len(clip_prompts))
            ax.errorbar(
                means.to_numpy(),
                [position + offsets[model_name] for position in y_positions],
                xerr=sem.to_numpy(),
                fmt="o",
                markersize=6,
                capsize=2,
                color=colors[model_name],
                label=model_name,
            )

        ax.set_title(category.replace("_", " "))
        ax.set_xlim(len(clip_prompts) + 0.5, 0.5)
        ax.set_xticks(range(1, len(clip_prompts) + 1))
        ax.set_xlabel("Mean within-image prompt rank (1 = highest)")
        ax.grid(axis="x", alpha=0.25)
        if category_index == 0:
            ax.set_yticks(range(len(clip_prompts)))
            ax.set_yticklabels(clip_prompts)
            ax.invert_yaxis()

    fig.suptitle(
        "Prompt ranking by category: CLIP vs DCSM\n"
        "Points show mean rank; error bars show standard error across images"
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 0.91))

    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"clip_dcsm_prompt_ranks_{timestamp}.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved prompt-rank comparison to {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Compare CLIP and DCSM prompt rankings by image category."
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        help="Timestamped evaluation CSV (defaults to the most recently modified one).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    csv_path = args.csv_path or newest_results_csv(Path("."))
    plot_prompt_rank_comparison(csv_path, args.output_dir)


if __name__ == "__main__":
    main()
