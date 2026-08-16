import os
import requests
from bs4 import BeautifulSoup
from urllib.parse import quote
from PIL import Image
from io import BytesIO

# ==============================
# SETTINGS
# ==============================

DATASET = {
    "Fake": [
        "fake TWS earbuds",
        "fake wireless earbuds",
        "counterfeit earbuds"
    ],
    "Original": [
        "original TWS earbuds",
        "genuine wireless earbuds",
        "authentic wireless earbuds"
    ]
}

IMAGES_PER_SEARCH = 40

HEADERS = {
    "User-Agent": "Mozilla/5.0"
}


# ==============================
# DOWNLOAD FUNCTION
# ==============================

def download_images(search_term, folder, start_number):
    os.makedirs(folder, exist_ok=True)

    url = (
        "https://www.bing.com/images/search?"
        "q=" + quote(search_term) +
        "&form=HDRSC2"
    )

    print(f"\nSearching: {search_term}")

    try:
        response = requests.get(
            url,
            headers=HEADERS,
            timeout=20
        )

        response.raise_for_status()

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        image_urls = []

        for item in soup.select("a.iusc"):
            try:
                data = item.get("m")

                if not data:
                    continue

                import json

                info = json.loads(data)
                image_url = info.get("murl")

                if image_url:
                    image_urls.append(image_url)

            except Exception:
                continue

        print("Images found:", len(image_urls))

        downloaded = 0

        for image_url in image_urls:

            if downloaded >= IMAGES_PER_SEARCH:
                break

            try:
                image_response = requests.get(
                    image_url,
                    headers=HEADERS,
                    timeout=10
                )

                image = Image.open(
                    BytesIO(image_response.content)
                )

                image = image.convert("RGB")

                filename = os.path.join(
                    folder,
                    f"{start_number + downloaded:05d}.jpg"
                )

                image.save(
                    filename,
                    "JPEG"
                )

                downloaded += 1

                print(
                    f"Downloaded {downloaded}: {filename}"
                )

            except Exception:
                continue

        return downloaded

    except Exception as e:
        print("Search error:", e)
        return 0


# ==============================
# MAIN PROGRAM
# ==============================

print("=" * 50)
print("       FAKE EARBUDS DATASET")
print("       AUTOMATIC DOWNLOADER")
print("=" * 50)

for category, searches in DATASET.items():

    folder = os.path.join(
        "dataset",
        category
    )

    print(f"\n\n===== {category.upper()} =====")

    total = 0

    for search in searches:

        count = download_images(
            search,
            folder,
            total + 1
        )

        total += count

    print(
        f"\n{category} total images: {total}"
    )


print("\n" + "=" * 50)
print("        DATASET DOWNLOAD FINISHED")
print("=" * 50)