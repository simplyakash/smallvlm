import pandas as pd

df = pd.read_csv("/home/akash/repos/flickr8k/captions.txt", sep=",", header=None,
                 names=["image_id", "caption"])
df.to_csv("/home/akash/repos/flickr8k/captions.csv", index=False)