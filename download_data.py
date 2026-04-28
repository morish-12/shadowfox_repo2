import gdown
import os

def download_dataset():
    # Google Drive file ID from the provided link
    file_id = "1yFuNVPXM5CH6g0TthYKcTGrZCCJo6n8Z"
    output_path = "data/car_data.csv"
    
    os.makedirs("data", exist_ok=True)
    
    # Download using gdown
    url = f"https://drive.google.com/uc?id={file_id}"
    gdown.download(url, output_path, quiet=False)
    print(f"Dataset downloaded to {output_path}")

if __name__ == "__main__":
    download_dataset()