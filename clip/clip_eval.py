from pathlib import Path
import csv

import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel


DATASET_DIR = Path("outputs")
RESULTS_CSV = "clip_results.csv"

PROMPTS = [
    "a hand holding an object",
    "an object held in a hand",
    "a handheld object",
    "a human hand",
    "an empty hand",
    "an object",
    "background",
]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_name = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(
        model_name,
        use_safetensors=True,
    ).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)

    rows = []

    image_paths = sorted(DATASET_DIR.glob("*/*.png"))

    # intuition 
    # what clip does internally is what i wanted to do 
    # image_features = normalize(image_embedding)
    # text_features = normalize(text_embedding)
    #
    # similarity = image_features @ text_features.T
    #
    # logits = similarity * scaling factor
    # probs = softmax(logits)
    # softmax is exponential => highly favors the winner 
    # logits might be useful metric for comparison
    #
    # also probs must add up to 1 
    # we could have nonsensical prompts like "cat/dog"
    # and probs could be 0.5 for both

    for image_path in image_paths:
        category = image_path.parent.name
        image = Image.open(image_path).convert("RGB")

        inputs = processor(
            text=PROMPTS,
            images=image,
            return_tensors="pt",
            padding=True,
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)

            # softmax
            probs = outputs.logits_per_image.softmax(dim=1)[0]

            # raw values
            logits = outputs.logits_per_image[0]

        row = {
            "image_path": str(image_path),
            "category": category,
        }

        for prompt, prob, logit in zip(PROMPTS, probs, logits):
            row[f"prob::{prompt}"] = float(prob.cpu())
            row[f"logit::{prompt}"] = float(logit.cpu())

        rows.append(row)

        print(f"\n{image_path} [{category}]")
        for prompt, prob in zip(PROMPTS, probs):
            print(f"  {prompt}: {float(prob.cpu()):.4f}")

    fieldnames = list(rows[0].keys())

    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved results to {RESULTS_CSV}")


if __name__ == "__main__":
    main()
