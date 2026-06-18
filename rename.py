import os

def rename_images(directory, prefix="forklift_suzano"):
    files = [f for f in os.listdir(directory) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    files.sort()
    
    for i, filename in enumerate(files, 1):
        ext = os.path.splitext(filename)[1]
        new_name = f"{prefix}_{i:04d}{ext}"
        os.rename(os.path.join(directory, filename), os.path.join(directory, new_name))
        print(f"Renomeado: {filename} -> {new_name}")

rename_images("./src/images/train")