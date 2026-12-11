from datasets import load_dataset
import os

ds = load_dataset("c3rl/IIIT-INDIC-HW-WORDS-Hindi")
print(ds)

os.makedirs("samples", exist_ok=True)
with open("samples/labels.txt", "w", encoding="utf-8") as f:
    for i in range(20):
        item = ds["train"][i]
        item["image"].save(f"samples/{i}.png")
        f.write(f"{i}.png\t{item['text']}\n")

chars = sorted(set("".join(ds["train"]["text"])))
print("unique characters:", len(chars))
print("".join(chars))

print("image size of first sample:", ds["train"][0]["image"].size)