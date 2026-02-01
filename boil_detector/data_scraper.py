# Script to populate dataset
import os, requests
from duckduckgo_search import DDGS

def download_images(query, label, max_images=100):
    path = f"dataset/{label}"
    os.makedirs(path, exist_ok=True)
    with DDGS() as ddgs:
        results = ddgs.images(query, max_results=max_images)
        for i, res in enumerate(results):
            try:
                img = requests.get(res['image'], timeout=5).content
                with open(f"{path}/{label}_{i}.jpg", 'wb') as f: f.write(img)
            except: continue
    print(f"Downloaded {label}")

download_images("pot of water boiling over", "boiling", 100)
download_images("pot of water stove", "not_boiling", 100)
