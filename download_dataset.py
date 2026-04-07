import os
import time
import urllib.request
import urllib.parse
import urllib.error
import json

# --- Config ---
BASE_DIR            = os.path.expanduser("~/projects/birdcam/dataset")
TRAIN_DIR           = os.path.join(BASE_DIR, "train")
VAL_DIR             = os.path.join(BASE_DIR, "val")
MAX_IMAGES_PER_BIRD = 120
IMAGES_PER_QUERY    = 60

# Each entry is (class_folder_name, [wikimedia search queries])
# Multiple queries per class ensures getting male, female, and varied shots

BIRDS = [
    ("northern_cardinal", [
        "Northern cardinal male",
        "Northern cardinal female",
        "Cardinalis cardinalis female",
    ]),
    ("blue_jay", [
        "Blue jay Cyanocitta cristata",
        "Blue jay bird feeder",
    ]),
    ("black_capped_chickadee", [
        "Black-capped chickadee Poecile atricapillus",
        "Black capped chickadee bird feeder",
    ]),
    ("downy_woodpecker", [
        "Downy woodpecker male Dryobates pubescens",
        "Downy woodpecker female",
    ]),
    ("house_sparrow", [
        "House sparrow male Passer domesticus",
        "House sparrow female",
    ]),
    ("mourning_dove", [
        "Mourning dove Zenaida macroura",
        "Mourning dove bird feeder",
    ]),
    ("house_finch", [
        "House finch male Haemorhous mexicanus",
        "House finch female bird feeder",
    ]),
    ("dark_eyed_junco", [
        "Dark-eyed junco Junco hyemalis",
        "Dark eyed junco bird feeder",
    ]),
    ("no_bird", [
        "Wooden fence backyard",
        "Empty bird feeder",
        "Backyard fence sky",
        "Squirrel backyard fence",
        "Tree branches backyard",
    ]),
]

def make_dirs(bird_name):
    for split in [TRAIN_DIR, VAL_DIR]:
        os.makedirs(os.path.join(split, bird_name), exist_ok=True)

def search_wikimedia(query, num_results=60):
    """Search Wikimedia Commons for images matching query."""
    urls = []
    encoded = urllib.parse.quote(query)
    api_url = (
        "https://commons.wikimedia.org/w/api.php"
        f"?action=query&generator=search&gsrnamespace=6"
        f"&gsrsearch={encoded}&gsrlimit={num_results}"
        f"&prop=imageinfo&iiprop=url&iiurlwidth=800&format=json"
    )
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": "BirdCamDataset/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
        pages = data.get("query", {}).get("pages", {})
        for page in pages.values():
            info = page.get("imageinfo", [])
            if info:
                # prefer thumburl (resized to 800px), fall back to full url
                url = info[0].get("thumburl") or info[0].get("url")
                if url:
                    urls.append(url)
    except Exception as e:
        print(f"  Search error: {e}")
    return urls

def download_image(url, filepath, retries=3):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "BirdCamDataset/1.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = resp.read()
            if len(data) < 5000:   # skip broken/tiny files
                return False
            with open(filepath, "wb") as f:
                f.write(data)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = 5 * (attempt + 1)  # 5s, 10s, 15s
                print(f"  Rate limited, waiting {wait}s...")
                time.sleep(wait)
            else:
                return False
        except Exception:
            return False
    return False

def search_and_download(bird_name, queries):
    make_dirs(bird_name)
    train_dir = os.path.join(TRAIN_DIR, bird_name)
    val_dir   = os.path.join(VAL_DIR,   bird_name)

    all_urls = []
    for query in queries:
        print(f"  Searching: '{query}'")
        urls = search_wikimedia(query, IMAGES_PER_QUERY)
        print(f"  Found {len(urls)} results")
        all_urls.extend(urls)
        time.sleep(1)

    # deduplicate and cap at MAX_IMAGES_PER_BIRD
    all_urls = list(dict.fromkeys(all_urls))[:MAX_IMAGES_PER_BIRD]
    print(f"  Total unique URLs to download: {len(all_urls)}")

    downloaded = 0
    for i, url in enumerate(all_urls):
        # every 5th image goes to val (20%), rest to train (80%)
        dest_dir = val_dir if (i % 5 == 0) else train_dir
        ext      = "png" if url.lower().endswith(".png") else "jpg"
        filename = os.path.join(dest_dir, f"{bird_name}_{i:04d}.{ext}")

        if download_image(url, filename):
            downloaded += 1
            split = "val" if (i % 5 == 0) else "train"
            print(f"  [{downloaded}/{len(all_urls)}] saved → {split}/{bird_name}/")

        time.sleep(4)   # delay to avoid rate limiting

    print(f"  Done: {downloaded} images downloaded for '{bird_name}'\n")

# --- Main ---
print("Starting dataset download from Wikimedia Commons...\n")
for bird_name, queries in BIRDS:
    print(f"=== {bird_name} ===")
    search_and_download(bird_name, queries)

print("\nAll done!")
print(f"Train: {TRAIN_DIR}")
print(f"Val:   {VAL_DIR}")
print("\nFinal counts:")
os.system(f"find {BASE_DIR} -type f | sed 's|/[^/]*$||' | sort | uniq -c")
