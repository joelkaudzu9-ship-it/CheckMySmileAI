import os
import urllib.request

# Classes and stable image URLs
images = {
    "healthy": "https://upload.wikimedia.org/wikipedia/commons/6/69/Healthy_teeth.jpg",
    "cavity": "https://upload.wikimedia.org/wikipedia/commons/2/2f/Dental_caries_01.jpg",
    "gingivitis": "https://upload.wikimedia.org/wikipedia/commons/5/56/Gingivitis.jpg",
    "plaque": "https://upload.wikimedia.org/wikipedia/commons/1/18/Dental_plaque.jpg",
    "bleeding_gums": "https://upload.wikimedia.org/wikipedia/commons/8/80/Bleeding_gums.jpg"
}

dataset_path = "dataset"


# Function to download with a user-agent
def download_image(url, path):
    req = urllib.request.Request(
        url,
        headers={'User-Agent': 'Mozilla/5.0'}
    )
    with urllib.request.urlopen(req) as response:
        with open(path, 'wb') as out_file:
            out_file.write(response.read())


# Create folders and download images
for label, url in images.items():
    folder = os.path.join(dataset_path, label)
    os.makedirs(folder, exist_ok=True)
    image_path = os.path.join(folder, f"{label}1.jpg")

    try:
        download_image(url, image_path)
        print(f"Downloaded {label} image to {image_path}")
    except Exception as e:
        print(f"Failed to download {label}: {e}")

print("All placeholder images downloaded!")
