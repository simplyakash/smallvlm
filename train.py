import argparse

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import DistilBertTokenizer
from tqdm import tqdm

from src.dataset import ImageTextDataset
from src.model import VLM
from src.loss import clip_loss

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def parse_args():
    parser = argparse.ArgumentParser(description="Train a small vision-language model.")
    parser.add_argument("--tuning", choices=["full", "lora", "qlora"], default="full")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output", default="vlm.pt")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--train-vision",
        action="store_true",
        help="Keep the ResNet encoder trainable in LoRA/QLoRA modes.",
    )
    return parser.parse_args()

def main():
    args = parse_args()

    """
    tokenizer nimralizes subwords , map token ids ,asss special tokens, pad truncate



    """
    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    """
    OTHER OPTIONS FOR TOKENIZERS:
    from transformers import BertTokenizer
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    
    from transformers import AutoTokenizer
    vtokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

    from transformers import CLIPTokenizer
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")

    from tokenizers import ByteLevelBPETokenizer


    """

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

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)

    model = VLM(
        tuning=args.tuning,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    if args.tuning in {"lora", "qlora"} and not args.train_vision:
        model.freeze_vision_encoder()

    if args.tuning == "qlora":
        model.move_non_text_modules_to(DEVICE)
    else:
        model.to(DEVICE)

    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.lr,
    )

    model.train()
    for epoch in range(args.epochs):
        pbar = tqdm(loader)
        for batch in pbar:
            images = batch["image"].to(DEVICE)
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)

            img_emb, txt_emb = model(images, input_ids, attention_mask)
            loss = clip_loss(img_emb, txt_emb, model.temperature)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pbar.set_description(f"Epoch {epoch} | Loss {loss.item():.4f}")

    torch.save(model.state_dict(), args.output)

if __name__ == "__main__":
    main()
