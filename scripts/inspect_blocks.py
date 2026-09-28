import json

with open(
    ".\\outputs\\ingestion_result.json",
    encoding="utf-8"
) as f:
    data = json.load(f)

target_pages = {14, 15, 16}

for page in data["pages"]:
    if page["page_number"] not in target_pages:
        continue

    print(f"\n{'=' * 70}")
    print(f"PAGE {page['page_number']}")
    print(f"{'=' * 70}")

    for block in page.get("blocks", []):
        block_number = block["block_number"]
        block_bbox = block.get("bbox", [])

        texts = []

        for line in block.get("lines", []):
            text = line.get("text", "").strip()

            if text:
                texts.append(text)

        if texts:
            print(
                f"BLOCK {block_number:>2} | "
                f"bbox={block_bbox} | "
                f"text={' / '.join(texts)}"
            )