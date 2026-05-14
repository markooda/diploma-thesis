import argparse
from pathlib import Path

import matplotlib.pyplot as plt


def plot_one_image_per_category(
    outputs_dir="outputs",
    output_path="dataset_samples.png",
    categories=("background", "hand_only", "held_object", "object_only"),
    image_names=None,
):
    outputs_dir = Path(outputs_dir)
    if image_names is None:
        image_names = {
            "background": "17_crop.png",
            "hand_only": "1_crop.png",
            "held_object": "8_crop.png",
            "object_only": "6_crop.png",
        }

    samples = []
    for category in categories:
        category_dir = outputs_dir / category
        if not category_dir.is_dir():
            raise ValueError(f"Category directory not found: {category_dir}")

        image_name = image_names.get(category)
        if image_name is None:
            raise ValueError(f"No image specified for category: {category}")

        image_path = category_dir / image_name
        if not image_path.is_file():
            raise ValueError(f"Image not found for category '{category}': {image_path}")

        samples.append((category, image_path))

    fig, axes = plt.subplots(1, 4, figsize=(8, 8))

    for ax, (category, image_path) in zip(axes.ravel(), samples):
        ax.imshow(plt.imread(image_path))
        ax.set_title(category)
        ax.axis("off")

    plt.tight_layout()

    output_path = Path(output_path)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved dataset sample plot to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot one selected image from each dataset category.")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--output-path", default="dataset_samples.png")
    parser.add_argument("--background", default="17_crop.png")
    parser.add_argument("--hand-only", default="1_crop.png")
    parser.add_argument("--held-object", default="8_crop.png")
    parser.add_argument("--object-only", default="6_crop.png")
    args = parser.parse_args()

    plot_one_image_per_category(
        outputs_dir=args.outputs_dir,
        output_path=args.output_path,
        image_names={
            "background": args.background,
            "hand_only": args.hand_only,
            "held_object": args.held_object,
            "object_only": args.object_only,
        },
    )
