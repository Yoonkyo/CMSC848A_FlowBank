"""P4 description control — edited W2 descriptions + text-embedding-3-small embeddings. USES THE API.

Texts are *minimal* hand edits of the shipped W2 description (results/BLOCKERS.md B4 explains why
they cannot be regenerated from the original code): only the sentences describing the edited
step change. We also re-embed the unedited shipped text to check that our embedding pipeline
reproduces the shipped workflow_embeddings.pkl row (cosine), and round all vectors through
float16 like the shipped ones.

Output: results/p4/desc_texts.json, results/p4/desc_embeddings.npz, results/p4/desc_check.csv
Run:    python experiments/p4_descriptions.py
"""
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MATH_DATA_DIR, RESULTS, ensure_dir, write_csv  # noqa: E402
import api_spend  # noqa: E402

OUT = ensure_dir(os.path.join(RESULTS, "p4"))
MODEL = "text-embedding-3-small"


def _edit(text, pairs):
    for old, new in pairs:
        assert text.count(old) == 1, f"edit anchor not found exactly once: {old[:60]}"
        text = text.replace(old, new)
    return text


def edited_texts():
    w2 = json.load(open(os.path.join(MATH_DATA_DIR, "workflow_descriptions.json")))["W2"]["feature"]
    step5 = " Step 5 (Programmer) takes the chosen analysis and verifies it by generating and executing Python code."
    return {
        "shipped": w2,
        "w2_no_programmer": _edit(w2, [
            ("Five-stage ensemble combining role-based argumentation, majority voting, and code verification.",
             "Four-stage ensemble combining role-based argumentation and majority voting."),
            (step5, ""),
            ("Five LLM calls plus code execution", "Four LLM calls and no code execution"),
            ("diverse reasoning paths plus numerical verification", "diverse reasoning paths")]),
        "w2_ensemble1": _edit(w2, [
            ("Five-stage ensemble combining role-based argumentation, majority voting, and code verification.",
             "Four-stage pipeline combining role-based argumentation and code verification."),
            (" Step 4 (ScEnsemble) votes across the three candidate solutions to pick the most consistent answer.", ""),
            ("Step 5 (Programmer) takes the chosen analysis", "Step 4 (Programmer) takes the Judge's solution"),
            ("Five LLM calls plus code execution", "Four LLM calls plus code execution")]),
        "w2_prompt_swap": _edit(w2, [
            ("Step 1 (Proposer Custom) generates an initial step-by-step solution with a boxed answer.",
             "Step 1 (Proposer Custom) gives only a final boxed answer, without step-by-step reasoning.")]),
    }


def main():
    from openai import OpenAI
    texts = edited_texts()
    names = list(texts)
    api_spend.check_budget(0.01, f"embed {len(names)} descriptions")
    client = OpenAI()          # reads OPENAI_API_KEY from the environment
    resp = client.embeddings.create(model=MODEL, input=[texts[n] for n in names])
    vecs = np.array([r.embedding for r in resp.data], dtype=np.float64)
    vecs16 = vecs.astype(np.float16).astype(np.float64)
    api_spend.log("P4", "description embeddings", MODEL, len(names), resp.usage.prompt_tokens, 0,
                  api_spend.price(MODEL, resp.usage.prompt_tokens, 0))
    shipped = np.asarray(pickle.load(open(os.path.join(MATH_DATA_DIR, "workflow_embeddings.pkl"), "rb")))
    rows = []
    for n, v in zip(names, vecs16):
        rows.append(dict(text=n, words=len(texts[n].split()),
                         cos_to_shipped_W2_embedding=round(float(v @ shipped[1] / np.linalg.norm(v) / np.linalg.norm(shipped[1])), 5),
                         cos_to_reembedded_shipped_text=round(float(v @ vecs16[0] / np.linalg.norm(v) / np.linalg.norm(vecs16[0])), 5),
                         provenance="[ours]"))
    json.dump(texts, open(os.path.join(OUT, "desc_texts.json"), "w"), indent=2)
    np.savez(os.path.join(OUT, "desc_embeddings.npz"), names=np.array(names), vecs=vecs16)
    write_csv(os.path.join(OUT, "desc_check.csv"), rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
