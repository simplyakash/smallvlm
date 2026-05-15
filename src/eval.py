import argparse

import torch
from model import VLM

from dataset import ImageTextDataset
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import DistilBertTokenizer
from torch.utils.data import Subset


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained small VLM checkpoint.")
    parser.add_argument("--tuning", choices=["full", "lora", "qlora"], default="full")
    parser.add_argument("--checkpoint", default="vlm.pt")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-size", type=int, default=100)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    return parser.parse_args()


@torch.no_grad()
def get_embeddings(model, loader, device):
    img_embs, txt_embs = [], []

    for batch in loader:
        images = batch["image"].to(device)
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)

        img, txt = model(images, input_ids, attn)
        img_embs.append(img)
        txt_embs.append(txt)

    return torch.cat(img_embs), torch.cat(txt_embs)


def recall_at_k(sim, k):
    targets = torch.arange(sim.size(0)).to(sim.device)
    _, indices = sim.topk(k, dim=1)
    return (indices == targets.unsqueeze(1)).any(dim=1).float().mean().item()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    dataset = ImageTextDataset(
        csv_path="/home/akash/repos/flickr8k/captions.txt",
        image_dir="/home/akash/repos/flickr8k/Images/",
        tokenizer=tokenizer,
        transform=transform
    )
    subset = Subset(dataset, range(args.eval_size))
    loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2
    )

    model = VLM(
        tuning=args.tuning,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    if args.tuning == "qlora":
        model.move_non_text_modules_to(device)
    else:
        model.to(device)
    model.eval()

    img_embs, txt_embs = get_embeddings(model, loader, device)
    sim = img_embs @ txt_embs.T   # cosine similarity

    sim_t2i = sim.T
    for k in [1, 5, 10]:
        print(f"Image-to-text Recall@{k}: {recall_at_k(sim, k):.3f}")
        print(f"Text-to-image Recall@{k}: {recall_at_k(sim_t2i, k):.3f}")


if __name__ == "__main__":
    main()


# | Context          | R@1        |
# | ---------------- | ---------- |
# | Random           | ~0.01      |
# | Weak alignment   | 0.05       |
# | Your model       | **0.20** ✅ |
# | Strong small VLM | 0.30–0.40  |
# | Big CLIP         | 0.60+      |
#
# R@1  = 0.20
# R@5  = 0.50–0.70
# R@10 = 0.70–0.90


