import torch
import torch.nn as nn
import torchvision.models as models
from transformers import DistilBertModel

class VLM(nn.Module):
    def __init__(self, embed_dim=512):
        super().__init__()

        # Vision encoder (ResNet50)
        vision = models.resnet50(weights="IMAGENET1K_V1")
        self.vision_encoder = nn.Sequential(*list(vision.children())[:-1])
        self.vision_proj = nn.Linear(2048, embed_dim)

        # Text encoder
        self.text_encoder = DistilBertModel.from_pretrained("distilbert-base-uncased")
        self.text_proj = nn.Linear(768, embed_dim)

        self.temperature = nn.Parameter(torch.tensor(0.07))

    def encode_image(self, images):
        x = self.vision_encoder(images).squeeze()
        x = self.vision_proj(x)
        return x / x.norm(dim=-1, keepdim=True)

    def encode_text(self, input_ids, attention_mask):
        x = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        ).last_hidden_state[:, 0]
        x = self.text_proj(x)
        return x / x.norm(dim=-1, keepdim=True)

    def forward(self, images, input_ids, attention_mask):
        img_emb = self.encode_image(images)
        txt_emb = self.encode_text(input_ids, attention_mask)
        return img_emb, txt_emb
