import json
from pathlib import Path

OCR_DIR = Path("data/processed/mp_docvqa_dev_ocr")
OUTPUT_PATH = Path("data/processed/mp_docvqa_dev_page_texts.json")


def extract_page_text(ocr_data):
    lines = ocr_data.get("LINE", [])

    lines_sorted = sorted(
        lines,
        key=lambda x: (
            x.get("Geometry", {})
             .get("BoundingBox", {})
             .get("Top", 0.0),
            x.get("Geometry", {})
             .get("BoundingBox", {})
             .get("Left", 0.0),
        )
    )

    texts = [
        line.get("Text", "").strip()
        for line in lines_sorted
        if line.get("Text")
    ]

    return "\n".join(texts)


def main():
    page_texts = {}

    files = list(OCR_DIR.glob("*.json"))

    for idx, file_path in enumerate(files, start=1):
        with open(file_path, "r", encoding="utf-8") as f:
            ocr_data = json.load(f)

        page_id = file_path.stem
        page_texts[page_id] = extract_page_text(ocr_data)

        if idx % 100 == 0:
            print(f"Processed {idx} pages...")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(page_texts, f, indent=2, ensure_ascii=False)

    print()
    print(f"Processed pages: {len(page_texts)}")
    print(f"Saved to: {OUTPUT_PATH}")

    first_page_id = next(iter(page_texts))

    print("\nExample page:")
    print("Page ID:", first_page_id)
    print()
    print(page_texts[first_page_id][:2000])


if __name__ == "__main__":
    main()