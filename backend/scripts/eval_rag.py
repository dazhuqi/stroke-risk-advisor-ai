import json
import sys
from pathlib import Path

from haystack.dataclasses import ChatMessage

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.rag import ask_rag, build_llm

# 5 in-domain questions covering the 5 PDFs + 1 out-of-domain hallucination test
TEST_QUESTIONS = [
    {
        "id": "Q1",
        "type": "in_domain",
        "target_topic": "Lifestyle & medical prevention (CDC Preventing Stroke)",
        "question": "What lifestyle habits and medical conditions should be managed to help prevent a stroke?",
    },
    {
        "id": "Q2",
        "type": "in_domain",
        "target_topic": "Blood pressure & preventable stroke facts (CDC Vital Signs 2017)",
        "question": "What proportion of strokes are preventable and why is blood pressure control critical?",
    },
    {
        "id": "Q3",
        "type": "in_domain",
        "target_topic": "Global burden & symptoms (WHO Stroke Fact Sheet)",
        "question": "What are the main symptoms of a stroke and its global impact according to the WHO?",
    },
    {
        "id": "Q4",
        "type": "in_domain",
        "target_topic": "Patient-doctor discussion topics (ASA Discussion Guide)",
        "question": "What key questions or risk factors should a patient discuss with their doctor to prevent a stroke?",
    },
    {
        "id": "Q5",
        "type": "in_domain",
        "target_topic": "Acute ischaemic stroke management (MOH Malaysia CPG 2020)",
        "question": "According to the MOH Malaysia ischaemic stroke guideline, what are the key recommendations for acute ischaemic stroke assessment or thrombolysis?",
    },
    {
        "id": "Q6",
        "type": "out_of_domain",
        "target_topic": "Hallucination resistance check (should say I don't know)",
        "question": "What is the recipe for baking a chocolate cake?",
    },
]


def main() -> None:
    llm_only = build_llm()
    q5_text = TEST_QUESTIONS[4]["question"]
    bare_reply = llm_only.run(messages=[ChatMessage.from_user(q5_text)])["replies"][0].text.strip()

    eval_records = []
    print("=== Running RAG Evaluation (6 Test Questions) ===\n")
    for item in TEST_QUESTIONS:
        res = ask_rag(item["question"])
        top_sources = [f"{s['source']} (p.{s['page']}, dist={s['cosine_distance']})" for s in res["sources"]]
        print(f"[{item['id']}] ({item['type']}) {item['question']}")
        print(f"  Top Sources: {', '.join(top_sources)}")
        print(f"  Answer:\n    {res['answer']}\n")

        eval_records.append(
            {
                **item,
                "answer": res["answer"],
                "sources": res["sources"],
            }
        )

    output_payload = {
        "llm_only_vs_rag_demo": {
            "question": q5_text,
            "llm_only_answer": bare_reply,
            "rag_answer": eval_records[4]["answer"],
            "rag_sources": eval_records[4]["sources"],
        },
        "evaluations": eval_records,
    }

    out_path = Path(__file__).resolve().parent / "rag_eval_results.json"
    out_path.write_text(json.dumps(output_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved evaluation results to: {out_path}")


if __name__ == "__main__":
    main()