import torch
from model import VLM

from dataset import ImageTextDataset
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import DistilBertTokenizer
from torch.utils.data import Subset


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
subset = Subset(dataset, range(100))
loader = DataLoader(
    subset,
    batch_size=16,
    shuffle=False,
    num_workers=2
)
#loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=4)


device = "cuda" if torch.cuda.is_available() else "cpu"

model = VLM()
model.load_state_dict(torch.load("vlm.pt", map_location=device))
model.to(device)
model.eval()

@torch.no_grad()
def get_embeddings(loader):
    img_embs, txt_embs = [], []

    for batch in loader:
        images = batch["image"].to(device)
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)

        img, txt = model(images, input_ids, attn)
        img_embs.append(img)
        txt_embs.append(txt)

    return torch.cat(img_embs), torch.cat(txt_embs)

img_embs, txt_embs = get_embeddings(loader)
sim = img_embs @ txt_embs.T   # cosine similarity

def recall_at_k(sim, k):
    targets = torch.arange(sim.size(0)).to(sim.device)
    _, indices = sim.topk(k, dim=1)
    return (indices == targets.unsqueeze(1)).any(dim=1).float().mean().item()

sim_t2i = sim.T
for k in [1, 5, 10]:
    print(f"Recall@{k}: {recall_at_k(sim, k):.3f}")
    print(f"Recall@{k}: {recall_at_k(sim_t2i, k):.3f}")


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


