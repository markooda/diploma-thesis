import csv
import os
from pathlib import Path

import torch
from PIL import Image

import sam3
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


CSV_PATH = "samples.csv"
OUTPUT_DIR = Path("outputs")
# expand bbox by ratio
EXPAND_RATIO = 0.5  


def expand_box(box, image_width, image_height, expand_ratio=0.5):
    x0, y0, x1, y1 = box

    box_w = x1 - x0
    box_h = y1 - y0

    expand_x = box_w * expand_ratio / 2
    expand_y = box_h * expand_ratio / 2

    new_x0 = max(0, int(x0 - expand_x))
    new_y0 = max(0, int(y0 - expand_y))
    new_x1 = min(image_width, int(x1 + expand_x))
    new_y1 = min(image_height, int(y1 + expand_y))

    return new_x0, new_y0, new_x1, new_y1


def get_best_box(state):
    boxes = state.get("boxes", [])
    scores = state.get("scores", [])

    if len(boxes) == 0:
        return None, None

    scores_tensor = torch.stack(scores) if isinstance(scores, list) else scores
    best_idx = int(torch.argmax(scores_tensor).item())

    box = boxes[best_idx].detach().cpu().numpy()
    score = float(scores_tensor[best_idx].detach().cpu().item())

    return box, score


def crop_with_sam(processor, image_path, prompt):
    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = processor.set_image(image)
        state = processor.set_text_prompt(state=state, prompt=prompt)

    box, score = get_best_box(state)

    if box is None:
        return None, None, None

    expanded_box = expand_box(box, width, height, EXPAND_RATIO)
    crop = image.crop(expanded_box)

    return crop, expanded_box, score


def main():
    sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
    bpe_path = f"{sam3_root}/assets/bpe_simple_vocab_16e6.txt.gz"

    model = build_sam3_image_model(bpe_path=bpe_path)
    processor = Sam3Processor(model, confidence_threshold=0.5)

    OUTPUT_DIR.mkdir(exist_ok=True)

    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for i, row in enumerate(reader, start=1):
            image_path = row["image_path"]
            category = row["category"]
            sam_prompt = row["sam_prompt"]

            category_dir = OUTPUT_DIR / category
            category_dir.mkdir(parents=True, exist_ok=True)

            print(f"[{i}] Processing {image_path} | {category} | {sam_prompt}")

            # skip bg
            if category == "background":
                image = Image.open(image_path).convert("RGB")
                output_path = category_dir / f"{Path(image_path).stem}_crop.png"
                image.save(output_path)
                print(f"  saved background: {output_path}")
                continue

            crop, box, score = crop_with_sam(processor, image_path, sam_prompt)

            if crop is None:
                print(f"  WARNING: no mask/box found for {image_path}")
                continue

            output_path = category_dir / f"{Path(image_path).stem}_crop.png"
            crop.save(output_path)

            print(f"  saved: {output_path}")
            print(f"  box: {box}, score: {score:.3f}")


if __name__ == "__main__":
    main()
