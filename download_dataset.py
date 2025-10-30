"""Download dataset from the provided URL."""
import requests
import os

def download_file(url, output_path):
    """Download file from URL."""
    print(f"Downloading dataset from {url}...")
    
    try:
        response = requests.get(url, stream=True, allow_redirects=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        block_size = 8192
        downloaded = 0
        
        with open(output_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=block_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        print(f"\rProgress: {percent:.1f}%", end='')
        
        print(f"\n✓ Downloaded successfully to {output_path}")
        print(f"File size: {os.path.getsize(output_path) / (1024*1024):.2f} MB")
        return True
        
    except Exception as e:
        print(f"\n✗ Error downloading file: {e}")
        return False

if __name__ == "__main__":
    url = "https://in.docworkspace.com/d/sIMLvkufJAuGvjMgG?sa=601.1037"
    output_path = "food_dataset.zip"
    
    download_file(url, output_path)

