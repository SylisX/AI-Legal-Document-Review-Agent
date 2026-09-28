import json

with open("outputs/benchmark_splits.json", encoding="utf-8") as f:
    data = json.load(f)

splits = data["splits"]
errors = []
all_documents = []

for split_name, split in splits.items():

    documents = {x["document_id"] for x in split["documents"]}
    spans = {x["clause_span_id"]: x for x in split["clause_spans"]}
    questions = {x["question_id"]: x for x in split["questions"]}

    for x in split["clause_spans"]:
        if x["document_id"] not in documents:
            errors.append(
                f"{split_name}: clause {x['clause_span_id']} missing document"
            )

        if x["question_id"] not in questions:
            errors.append(
                f"{split_name}: clause {x['clause_span_id']} missing question"
            )

    for x in split["questions"]:
        if x["document_id"] not in documents:
            errors.append(
                f"{split_name}: question {x['question_id']} missing document"
            )

        if x["clause_span_id"] not in spans:
            errors.append(
                f"{split_name}: question {x['question_id']} missing clause"
            )

    for x in split["ground_truth_answers"]:
        if x["document_id"] not in documents:
            errors.append(
                f"{split_name}: answer {x['answer_id']} missing document"
            )

        if x["question_id"] not in questions:
            errors.append(
                f"{split_name}: answer {x['answer_id']} missing question"
            )

        if x["clause_span_id"] not in spans:
            errors.append(
                f"{split_name}: answer {x['answer_id']} missing clause"
            )

    for x in split["citations"]:
        if x["document_id"] not in documents:
            errors.append(
                f"{split_name}: citation {x['citation_id']} missing document"
            )

        if x["clause_span_id"] not in spans:
            errors.append(
                f"{split_name}: citation {x['citation_id']} missing clause"
            )

        if x["answer_index"] < 0:
            errors.append(
                f"{split_name}: citation {x['citation_id']} invalid answer_index"
            )

    for x in split["risks"]:
        if x["document_id"] not in documents:
            errors.append(
                f"{split_name}: risk {x['risk_id']} missing document"
            )

        if x["question_id"] not in questions:
            errors.append(
                f"{split_name}: risk {x['risk_id']} missing question"
            )

        if x["clause_span_id"] not in spans:
            errors.append(
                f"{split_name}: risk {x['risk_id']} missing clause"
            )

    all_documents.extend(
        (split_name, x["document_id"])
        for x in split["documents"]
    )

print("TOTAL DOCUMENTS:", len(all_documents))
print("UNIQUE DOCUMENTS:", len(set(x[1] for x in all_documents)))
print("INTERNAL LINK ERRORS:", len(errors))

if errors:
    print("\nFIRST 20 ERRORS:")
    for error in errors[:20]:
        print(error)
else:
    print("RESULT: PASS - NO INTERNAL LINK ERRORS")
