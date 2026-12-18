"""Fine-tune the embedding model on (query, paper) pairs with in-batch negatives.

Two pair sources, usable alone or together (the ablation compares them):
- generated questions: (question, paper it was written for);
- citations: (citing paper's title, cited paper), the title acting as a query.
"""

from pathlib import Path

from paperscope.arxiv import Paper
from paperscope.text import paper_text, query_text


def build_pairs(
    queries: list[dict],
    cites: list[tuple[str, str]],
    papers: dict[str, Paper],
    questions: bool = True,
    citations: bool = True,
) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    if questions:
        pairs += [
            (query_text(q["query"]), paper_text(papers[q["paper_id"]]))
            for q in queries
            if q["paper_id"] in papers
        ]
    if citations:
        pairs += [
            (query_text(papers[a].title), paper_text(papers[b]))
            for a, b in cites
            if a in papers and b in papers
        ]
    return pairs


def train(
    base: str,
    pairs: list[tuple[str, str]],
    out_dir: Path,
    epochs: int = 1,
    batch_size: int = 32,
    lr: float = 2e-5,
    seed: int = 0,
) -> None:
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.losses import MultipleNegativesRankingLoss
    from sentence_transformers.training_args import BatchSamplers

    model = SentenceTransformer(base)
    data = Dataset.from_dict({"anchor": [a for a, _ in pairs], "positive": [p for _, p in pairs]})
    args = SentenceTransformerTrainingArguments(
        output_dir=str(Path(out_dir) / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=lr,
        warmup_ratio=0.1,
        # In-batch negatives assume every other paper in the batch is wrong; a paper
        # appearing twice in one batch would be pushed away from its own question.
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        save_strategy="no",
        logging_steps=50,
        report_to=[],
        seed=seed,
        fp16=_cuda(),
    )
    trainer = SentenceTransformerTrainer(
        model=model, args=args, train_dataset=data, loss=MultipleNegativesRankingLoss(model)
    )
    trainer.train()
    model.save(str(out_dir))


def _cuda() -> bool:
    import torch

    return torch.cuda.is_available()
