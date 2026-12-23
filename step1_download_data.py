"""Step 1 - Get the data.

Goal   : the same 2,000 labelled validation photos on every computer.
Input  : the official ADE20K SceneParse150 zip (967 MB).
How    : download it once, unpack only the validation part (89 MB), delete the zip.
Output : data/ADEChallengeData2016/
"""
import zipfile

import requests

import config as cfg

N_PHOTOS = 2000


def is_complete():
    photos = list((cfg.DATA / "images" / "validation").glob("*.jpg"))
    labels = list((cfg.DATA / "annotations" / "validation").glob("*.png"))
    return len(photos) == len(labels) == N_PHOTOS


def download(url, target):
    """Download to a .part file first, so a broken download is never mistaken for a full one."""
    partial = target.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers["content-length"])
        with open(partial, "wb") as file:
            for chunk in response.iter_content(chunk_size=2**20):
                file.write(chunk)
                print(f"\rDownloading: {file.tell() / total:4.0%} of {total / 1e6:.0f} MB", end="")
    print()
    partial.rename(target)


def main():
    if not is_complete():
        folder = cfg.DATA.parent
        folder.mkdir(exist_ok=True)
        zip_file = folder / "ADEChallengeData2016.zip"
        if not zip_file.exists():
            download(cfg.DATASET_URL, zip_file)
        with zipfile.ZipFile(zip_file) as archive:
            wanted = [name for name in archive.namelist()
                      if "/validation/" in name or name.endswith("objectInfo150.txt")]
            archive.extractall(folder, members=wanted)
        if not is_complete():
            raise RuntimeError(f"Expected {N_PHOTOS} photos and labels. Delete {folder} and try again.")
        zip_file.unlink()
    print(f"Data ready: {N_PHOTOS} photos and {N_PHOTOS} label maps in {cfg.DATA}")


if __name__ == "__main__":
    main()
