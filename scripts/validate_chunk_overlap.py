import json
from transformers import AutoTokenizer


with open(
    r".\outputs\chunks.json",
    "r",
    encoding="utf-8",
) as file:
    data = json.load(file)


tokenizer = AutoTokenizer.from_pretrained(
    data["chunking"]["tokenizer"]
)

chunks = data["chunks"]


def get_tokens(text):
    return tokenizer.encode(
        text,
        add_special_tokens=False,
    )


def calculate_overlap(previous_tokens, current_tokens):
    maximum = min(
        40,
        len(previous_tokens),
        len(current_tokens),
    )

    for n in range(maximum, 0, -1):
        if previous_tokens[-n:] == current_tokens[:n]:
            return n

    return 0


print("SEQUENTIAL OVERLAP CHECK")
print("=" * 50)


overlap_values = []


for index in range(len(chunks) - 1):
    previous = chunks[index]
    current = chunks[index + 1]

    previous_tokens = get_tokens(previous["text"])
    current_tokens = get_tokens(current["text"])

    overlap = calculate_overlap(
        previous_tokens,
        current_tokens,
    )

    overlap_values.append(overlap)

    print(
        f"Chunk {previous['chunk_number']} -> "
        f"{current['chunk_number']}: "
        f"{overlap} tokens"
    )


print("\nSUMMARY")
print("=" * 50)
print(f"Consecutive chunk pairs: {len(overlap_values)}")
print(f"Minimum overlap: {min(overlap_values)}")
print(f"Maximum overlap: {max(overlap_values)}")
print(
    f"Pairs with exactly 40-token overlap: "
    f"{sum(value == 40 for value in overlap_values)}"
)
print(
    f"Pairs with some overlap: "
    f"{sum(value > 0 for value in overlap_values)}"
)