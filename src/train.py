import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import DistilBertTokenizer
from tqdm import tqdm

from dataset import ImageTextDataset
from model import VLM
from loss import clip_loss

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():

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

    loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=4)

    model = VLM().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    model.train()
    for epoch in range(10):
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

    torch.save(model.state_dict(), "vlm.pt")

if __name__ == "__main__":
    main()
