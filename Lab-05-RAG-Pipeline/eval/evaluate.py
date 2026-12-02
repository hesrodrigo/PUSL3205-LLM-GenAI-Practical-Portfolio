"Evaluate retrieval modes\n How to run: python evaluate.py/ python evaluate.py --limit 5/ "

import pandas as pd
import argparse
import json
import re
import sys
import time
from pathlib import Path

BASE_DIR= Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
from group_activity_RAG import MODES, retrieve
from rag_pipeline import generate_with_chunks

QUESTION_PATH= BASE_DIR/"eval"/"questions.json"
DEFAULT_OUTPUT= BASE_DIR/"eval"/"results.json"

def load_que(path, limit=None):
    with open(path, "r", encoding="utf-8")as handle:
            questions=json.load(handle)
    if limit:
        questions=questions[:limit]
    return questions

def first_relevant_rank(chunks, gold_pages):
    gold_pages=set(gold_pages)
    for rank, chunk in enumerate(chunks, start=1):
          if chunk.page in gold_pages:
               return rank
    return None

def recall_at_k(retrieved_pages, gold_pages, k=5):
    gold_pages=set(gold_pages)
    if not gold_pages:
        return None
    retrieved=set(retrieved_pages[:k])
    return len(retrieved.intersection(gold_pages))/len(gold_pages)


def keyword_correct(answer, keyword_groups):
    answer=answer.lower()

    for group in keyword_groups:
        matched=False

        for keyword in group:
            keyword=str(keyword).lower().strip()
            if not keyword:
                continue
            if keyword.isdigit():
                if re.search(rf"(?<![\d.]){re.escape(keyword)}(?![\d.])", answer):
                    matched=True
                    break
            elif keyword in answer:
                matched=True
                break

        if not matched:
             return False

    return True


def evaluate_mode(mode, questions, top_k=20, answer_k=3):
    rows=[]

    print("\nRunning mode:",mode)
    for index, item in enumerate(questions, start=1):
        started=time.perf_counter()
        try:
            chunks,retrieval_timings = retrieve(item["question"],mode=mode, top_n=top_k)
            retrieved_page=[chunk.page for chunk in chunks]
            rank=first_relevant_rank(chunks, item["gold_pages"])
            recall=recall_at_k(retrieved_page, item["gold_pages"], k=5)

            docs=[chunk.to_doc() for chunk in chunks[:answer_k]]
            generated= generate_with_chunks(item["question"], docs)
            keyword_groups=item.get("keywords",[])
            if keyword_groups:
                correct=keyword_correct(generated["answer"], keyword_groups)
            else:
                correct=None
            rows.append({
                "id": item["id"],
                "question": item["question"],
                "gold_pages": item["gold_pages"],
                "retrieved_pages": retrieved_page,
                "rank": rank,
                "recall_at_5": recall,
                "mrr": 1.0/rank if rank else 0.0,
                "correct": correct,
                "answer": generated["answer"],
                "sources": generated["sources"],
                "retrieval_ms": retrieval_timings.get("total_ms",0),
                "generation_ms": generated.get("timings", {}).get("generation_ms",0),
                "total_ms": (time.perf_counter()- started)*1000,
            })

        except Exception as e:
             rows.append({
                "id": item["id"],
                "question": item["question"],
                "gold_pages": item["gold_pages"],
                "retrieved_pages": [],
                "rank": None,
                "recall_at_5": 0.0,
                "mrr": 0.0,
                "correct": False,
                "answer": f"Error: {e}",
                "sources": [],
                "retrieval_ms": 0.0,
                "generation_ms": 0.0,
                "total_ms": (time.perf_counter()- started)*1000,
            })

        print(f" [{index}/{len(questions)}] "
              f"{item['id']} rank={rows[-1]['rank']} "
              f"correct={rows[-1]['correct']}"
              )
    return rows



def summarise(rows):
    total=len(rows)
    answered=[row for row in rows if row["correct"] is not None]

    return {
        "question":total,
        "recall_at_5":(sum(row["recall_at_5"] for row in rows)/total
                       if total else 0.0),
        "mrr":(sum(row["mrr"] for row in rows)/total
                if total else 0.0),
        "correctness":(sum(1 for row in answered if row["correct"])/len(answered)
                if answered else 0.0),
        "retrieval_ms":(sum(row["retrieval_ms"] for row in rows)/total
                if total else 0.0),
        "generation_ms":(sum(row["generation_ms"] for row in rows)/total
                if total else 0.0),
        "total_ms":(sum(row["total_ms"] for row in rows)/total
                if total else 0.0),
    }


def print_table(summary):
    header= (
          "| Mode | Recall@5 | MRR | Correctness | Retrieval ms | Generation ms | Total ms |"
     )

    divider= "|---|---|---|---|---|---|---|"

    print("\n"+header)
    print(divider)
    for mode, metrics in summary.items():
         print(
              f"| {mode} "
              f"| {metrics['recall_at_5']:.3f} "
              f"| {metrics['mrr']:.3f} "
              f"| {metrics['correctness']*100:.1f}% "
              f"| {metrics['retrieval_ms']:.1f} "
              f"| {metrics['generation_ms']:.1f} "
              f"| {metrics['total_ms']:.1f} "
         )


def main():
    parser=argparse.ArgumentParser(description="Compare retrieval pipelines")
    parser.add_argument("--questions", default=str(QUESTION_PATH), help="Path to evaluation set")
    parser.add_argument("--modes",nargs="+",default=list(MODES),choices=list(MODES), help="Retrieval modes to evaluate")
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N questions")
    parser.add_argument("--answer-k",type=int, default=3, help="Cunks passed to LLM for generation")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT),help="Where to write JSON results")
    parser.add_argument("--top-k", type=int, default=20, help="Number of passages returned by retrieval")
    args=parser.parse_args()
    questions=load_que(Path(args.questions), args.limit)

    print(f"Evaluating {len(questions)} questions "
    f"across {len(args.modes)} modes")

    all_rows={}
    summary={}

    for mode in args.modes:
         print(f"\nRunning mode: {mode}")
         rows=evaluate_mode(mode, questions, top_k=args.top_k, answer_k=args.answer_k)
         all_rows[mode]=rows
         summary[mode]=summarise(rows)
    print_table(summary)


    output_path=Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as handle:
         json.dump({
            "summary": summary,
            "rows": all_rows
         }, handle,indent=2, ensure_ascii=False,)

    rows=[]
    for mode,mode_r in all_rows.items():
         for r in mode_r:
              rows.append({"mode":mode,**r})
    pd.DataFrame(rows).to_csv(BASE_DIR/"eval"/"results.csv", index=False)
    print(f"\nDetailed results saved to: {output_path}")


if __name__=="__main__":
     main()


