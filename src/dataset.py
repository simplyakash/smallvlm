import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd

class ImageTextDataset(Dataset):
    def __init__(self, csv_path, image_dir, tokenizer, transform, max_len=32):
        self.data = pd.read_csv(csv_path)
        self.image_dir = image_dir
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        #print(f"Fetching item at index: {self.data.head()}")
        row = self.data.iloc[idx]
        try:
            row

            #print(f"Processing row {idx}: {row}  {row}")
        except Exception as e:
            print(f"Error processing row {idx}: {e}")
            
        image = Image.open(f"{self.image_dir}/{row.image}").convert("RGB")
        image = self.transform(image)

        text = row.caption
        tokens = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )

        return {
            "image": image,
            "input_ids": tokens.input_ids.squeeze(0),
            "attention_mask": tokens.attention_mask.squeeze(0)
        }
