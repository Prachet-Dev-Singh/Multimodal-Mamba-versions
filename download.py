import os
import zipfile
import subprocess
import sys

def main():
    subprocess.check_call([sys.executable, "-m", "pip", "install", "gdown", "--upgrade"])
    import gdown
    
    os.makedirs("data", exist_ok=True)
    zip_path = "data/cityscapes.zip"
    
    print(f"Downloading MTAN Cityscapes to {zip_path}...")
    file_id = "1qOYFVdyeiUXe6WrGDefeWaqbTS0uJRB1"
    
    # Using id directly and fuzzy=True to handle different google drive link formats
    gdown.download(id=file_id, output=zip_path, quiet=False)
    
    if not os.path.exists(zip_path) or os.path.getsize(zip_path) < 100000:
        print("Download failed or got quota exceeded page. Trying alternative method...")
        url = f"https://drive.google.com/uc?id={file_id}"
        gdown.download(url, zip_path, quiet=False, fuzzy=True)

    if not os.path.exists(zip_path) or os.path.getsize(zip_path) < 100000:
        print("Still failed. Please download manually from https://github.com/lorenmt/mtan (the Cityscapes link) and save as data/cityscapes.zip")
        sys.exit(1)
        
    print(f"Extracting to data/cityscapes...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall("data/cityscapes")
    
    print("Done!")

if __name__ == "__main__":
    main()
