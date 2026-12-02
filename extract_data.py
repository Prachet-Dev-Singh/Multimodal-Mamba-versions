import os
import zipfile

def extract_zip(zip_path, extract_dir):
    if not os.path.exists(zip_path):
        return
    print(f"Extracting {zip_path} to {extract_dir}")
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)

base_dir = "c:/Users/prach/Downloads/CNN_vs_Mamba_UNet/data"
cityscapes_dir = os.path.join(base_dir, "cityscapes")

for split in ["train", "val"]:
    split_dir = os.path.join(base_dir, split)
    if not os.path.exists(split_dir):
        continue
    
    for file in os.listdir(split_dir):
        if file.endswith(".zip"):
            zip_path = os.path.join(split_dir, file)
            # Remove .zip and handle names like "depth (1).zip" -> "depth"
            folder_name = file.replace(".zip", "")
            if " (" in folder_name:
                folder_name = folder_name.split(" (")[0]
                
            extract_dir = os.path.join(cityscapes_dir, split, folder_name)
            extract_zip(zip_path, extract_dir)
            
print("Extraction complete!")
