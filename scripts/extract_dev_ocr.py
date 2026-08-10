import json
import tarfile
from pathlib import Path

SUBSET_PATH = Path("data/sample/mp_docvqa_dev_100.json")
ARCHIVE_PATH = Path("data/raw/mp_docvqa/ocr.tar.gz")
OUTPUT_DIR = Path("data/processed/mp_docvqa_dev_ocr")


def main():
    with open(SUBSET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    required_pages = {
        page_id
        for sample in dataset["data"]
        for page_id in sample["page_ids"]
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    extracted = 0
    missing = set(required_pages)

    with tarfile.open(ARCHIVE_PATH, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue

            filename = Path(member.name).name
            page_id = Path(filename).stem

            if page_id in required_pages:
                source = tar.extractfile(member)
                if source is None:
                    continue

                output_path = OUTPUT_DIR / filename

                with open(output_path, "wb") as f:
                    f.write(source.read())

                extracted += 1
                missing.discard(page_id)

                if extracted % 100 == 0:
                    print(f"Extracted {extracted} files...")

    print()
    print(f"Required pages: {len(required_pages)}")
    print(f"Extracted OCR files: {extracted}")
    print(f"Missing pages: {len(missing)}")

    if missing:
        print("\nFirst missing page IDs:")
        for page_id in sorted(missing)[:20]:
            print(page_id)

    print(f"\nSaved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()