"""Evaluate the crop prompts with standard CLIP and the local DCSM checkpoint."""

from datetime import datetime
from pathlib import Path
import csv

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPImageProcessor, CLIPModel, CLIPProcessor, CLIPTokenizer


DATASET_DIR = Path("outputs")
DCSM_REPO_DIR = Path(__file__).resolve().parent / "DCSM_Ideal_CLIP"
DCSM_CHECKPOINT = DCSM_REPO_DIR / "pretrained_models" / "dcsm_obja_ckpt.pt"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch16"
DCSM_CLIP_MODEL_NAME = "openai/clip-vit-base-patch16"

PROMPTS = [
    "a hand holding an object",
    "an object held in a hand",
    "a handheld object",
    "a human hand",
    "an empty hand",
    "an object",
    "background",
]

SPECIAL_WORDS = [
    "above",
    "below",
    "left",
    "right",
    "small",
    "big",
    "not",
    "no",
    "without",
    "but",
    "absent",
]


class CrossModalConvNetwork(nn.Module):
    """Scoring network architecture used by the DCSM checkpoint."""

    def __init__(self, img_seq=197, text_seq=30, hidden_dim=128):
        super().__init__()
        channels = hidden_dim // 32
        self.conv1 = nn.Conv2d(1, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.dropout1 = nn.Dropout2d(p=0)
        self.dropout2 = nn.Dropout2d(p=0)
        self.dropout3 = nn.Dropout(p=0)
        self.dropout4 = nn.Dropout(p=0)
        self.fc1 = nn.Linear(channels * text_seq * img_seq, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        batch_images, batch_texts = x.shape[:2]
        x = x.unsqueeze(2)
        x = x.reshape(batch_images * batch_texts, 1, x.shape[3], x.shape[4])
        x = self.dropout1(F.relu(self.conv1(x)))
        x = self.dropout2(F.relu(self.conv2(x)))
        x = x.reshape(batch_images * batch_texts, -1)
        x = self.dropout3(F.relu(self.fc1(x)))
        x = self.dropout4(self.fc2(x))
        return x.reshape(batch_images, batch_texts, 1)


def standardize(tensor):
    return (tensor - tensor.mean()) / tensor.std()


def load_dcsm(device):
    if not DCSM_CHECKPOINT.is_file():
        raise FileNotFoundError(f"DCSM checkpoint not found: {DCSM_CHECKPOINT}")

    model = CLIPModel.from_pretrained(DCSM_CLIP_MODEL_NAME).eval().to(device)
    tokenizer = CLIPTokenizer.from_pretrained(DCSM_CLIP_MODEL_NAME)
    image_processor = CLIPImageProcessor.from_pretrained(DCSM_CLIP_MODEL_NAME)

    scoring_network = CrossModalConvNetwork().to(device)
    checkpoint = torch.load(DCSM_CHECKPOINT, map_location=device, weights_only=False)
    scoring_network.load_state_dict(checkpoint["model_state_dict"])
    scoring_network.eval()
    special_word_embeddings = checkpoint["external_logic_token_embeddings"].to(device)
    return model, tokenizer, image_processor, scoring_network, special_word_embeddings


@torch.inference_mode()
def get_dcsm_scores(images, texts, dcsm_components, device):
    """Compute the DCSM score for each image/text pair in one batch."""
    model, tokenizer, image_processor, scoring_network, special_word_embeddings = (
        dcsm_components
    )

    vision_inputs = image_processor(images=images, return_tensors="pt").to(device)
    vision_outputs = model.vision_model(**vision_inputs)
    image_features = model.visual_projection(
        model.vision_model.post_layernorm(vision_outputs.last_hidden_state)
    )
    image_features = F.normalize(image_features, p=2, dim=-1)

    text_tokens = tokenizer(
        text=texts,
        padding="max_length",
        max_length=30,
        truncation=True,
        return_tensors="pt",
    ).to(device)
    text_features = model.text_model(**text_tokens).last_hidden_state
    text_features = model.text_projection(text_features)
    text_features = F.normalize(text_features, p=2, dim=-1)

    # Result shape: image batch x prompt batch x 197 image tokens x 30 text tokens.
    cosine_maps = torch.einsum(
        "bie,tje->btij", image_features, text_features
    )

    replaced_maps = []
    for prompt_index, text in enumerate(texts):
        prompt_map = cosine_maps[:, prompt_index]
        words = text.split(" ")
        for special_word in SPECIAL_WORDS:
            if special_word in words:
                token_position = words.index(special_word)
                word_index = SPECIAL_WORDS.index(special_word)
                fixed_code = special_word_embeddings(
                    torch.tensor([word_index], device=device)
                )
                fixed_code = fixed_code.unsqueeze(-1).expand(len(images), -1, -1)
                # Keep the replacement slice aligned with train.py and run_evals.py.
                prompt_map = torch.cat(
                    [
                        prompt_map[:, :, :token_position],
                        fixed_code,
                        prompt_map[:, :, token_position + 1 :],
                    ],
                    dim=-1,
                )
        replaced_maps.append(prompt_map)

    cosine_maps = standardize(torch.stack(replaced_maps, dim=1))
    scores = scoring_network(cosine_maps).squeeze(-1)
    return scores


@torch.inference_mode()
def get_clip_scores(images, texts, model, processor, device):
    inputs = processor(
        text=texts,
        images=images,
        return_tensors="pt",
        padding=True,
    ).to(device)
    outputs = model(**inputs)
    return outputs.logits_per_image, outputs.logits_per_image.softmax(dim=1)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError(
            "The DCSM evaluator currently requires CUDA; run this script in "
            "the dcsm_clip_env environment with CUDA available."
        )

    image_paths = sorted(DATASET_DIR.glob("*/*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No crop PNGs found under {DATASET_DIR}")

    # Load once and score the complete crop set as a batch, matching DCSM's
    # batch-level standardization and avoiding checkpoint/model reloads per image.
    images = [Image.open(path).convert("RGB") for path in image_paths]

    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).eval().to(device)
    clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    dcsm_components = load_dcsm(device)

    clip_logits, clip_probs = get_clip_scores(
        images, PROMPTS, clip_model, clip_processor, device
    )
    dcsm_scores = get_dcsm_scores(images, PROMPTS, dcsm_components, device)

    rows = []
    for image_index, image_path in enumerate(image_paths):
        row: dict[str, object] = {
            "image_path": str(image_path),
            "category": image_path.parent.name,
        }
        for prompt_index, prompt in enumerate(PROMPTS):
            row[f"prob::{prompt}"] = float(clip_probs[image_index, prompt_index].cpu())
            row[f"logit::{prompt}"] = float(clip_logits[image_index, prompt_index].cpu())
            row[f"dcsm::{prompt}"] = float(dcsm_scores[image_index, prompt_index].cpu())
        rows.append(row)

        print(f"\n{image_path} [{image_path.parent.name}]")
        for prompt_index, prompt in enumerate(PROMPTS):
            print(
                f"  {prompt}: CLIP={float(clip_probs[image_index, prompt_index]):.4f}, "
                f"DCSM={float(dcsm_scores[image_index, prompt_index]):.4f}"
            )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_csv = Path(f"clip_dcsm_results_{timestamp}.csv")
    with results_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved results to {results_csv}")
    print("Plot DCSM rankings with plot_results.py using score_prefix='dcsm::'.")


if __name__ == "__main__":
    main()
