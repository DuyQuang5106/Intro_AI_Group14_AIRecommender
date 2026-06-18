from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import TrainingConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="elearning-recommender",
        description="Hybrid BERT + Mahalanobis + Actor-Critic PPO course recommender.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_cmd = subparsers.add_parser("inspect-data", help="Show dataset statistics.")
    inspect_cmd.add_argument("--data-dir", default="nthu_moocs_synthetic_full")

    train_cmd = subparsers.add_parser("train", help="Train the Actor-Critic PPO model.")
    _add_training_args(train_cmd)

    smoke_cmd = subparsers.add_parser("smoke", help="Run a small end-to-end training test.")
    _add_training_args(smoke_cmd)
    smoke_cmd.set_defaults(epochs=1, max_interactions=512, batch_size=64)

    recommend_cmd = subparsers.add_parser("recommend", help="Recommend top-k courses.")
    recommend_cmd.add_argument("--artifacts-dir", default="artifacts")
    recommend_cmd.add_argument("--user-id", required=True)
    recommend_cmd.add_argument("--top-k", type=int, default=10)
    recommend_cmd.add_argument("--device", default="auto")
    recommend_cmd.add_argument("--include-seen", action="store_true")
    recommend_cmd.add_argument("--output", default=None)

    report_cmd = subparsers.add_parser("make-report", help="Generate project PDF report.")
    report_cmd.add_argument("--data-dir", default="nthu_moocs_synthetic_full")
    report_cmd.add_argument("--artifacts-dir", default="artifacts")
    report_cmd.add_argument("--output", default="reports/project_analysis.pdf")

    return parser


def _add_training_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", default="nthu_moocs_synthetic_full")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--embedding-mode", choices=["bert", "hash"], default="bert")
    parser.add_argument("--bert-model", default="bert-base-uncased")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--bert-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--mahalanobis-bias", type=float, default=0.15)
    parser.add_argument("--max-interactions", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-embeddings", action="store_true")


def _config_from_args(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        data_dir=Path(args.data_dir),
        artifacts_dir=Path(args.artifacts_dir),
        embedding_mode=args.embedding_mode,
        bert_model=args.bert_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        bert_batch_size=args.bert_batch_size,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        clip_epsilon=args.clip_epsilon,
        mahalanobis_bias=args.mahalanobis_bias,
        max_interactions=args.max_interactions if args.max_interactions > 0 else None,
        device=args.device,
        seed=args.seed,
    )


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "inspect-data":
        from .data import inspect_dataset

        print(json.dumps(inspect_dataset(args.data_dir), indent=2, ensure_ascii=False))
        return

    if args.command in {"train", "smoke"}:
        from .trainer import train

        result = train(_config_from_args(args), force_embeddings=args.force_embeddings)
        print(
            "saved model={model} embeddings={embeddings} train={train} val={val} test={test}".format(
                model=result.model_path,
                embeddings=result.embeddings_path,
                train=result.train_size,
                val=result.val_size,
                test=result.test_size,
            )
        )
        if args.command == "smoke":
            from .recommender import RecommendationEngine

            engine = RecommendationEngine(args.artifacts_dir, device=args.device)
            recommendations = engine.recommend("U00001", top_k=5)
            print("sample recommendations for U00001:")
            for rank, rec in enumerate(recommendations, start=1):
                print(
                    f"{rank}. {rec.course_id} | {rec.title} | p={rec.probability:.4f} | mahalanobis={rec.mahalanobis_similarity:.4f}"
                )
        return

    if args.command == "recommend":
        from .recommender import RecommendationEngine, save_recommendations

        engine = RecommendationEngine(args.artifacts_dir, device=args.device)
        recommendations = engine.recommend(
            args.user_id,
            top_k=args.top_k,
            exclude_seen=not args.include_seen,
        )
        if args.output:
            save_recommendations(recommendations, args.output)
            print(f"saved recommendations to {args.output}")
            return
        for rank, rec in enumerate(recommendations, start=1):
            print(
                f"{rank}. {rec.course_id} | {rec.title} | {rec.category} | {rec.difficulty} | "
                f"p={rec.probability:.4f} | mahalanobis={rec.mahalanobis_similarity:.4f}"
            )
        return

    if args.command == "make-report":
        from .report import build_project_pdf

        output = build_project_pdf(
            data_dir=args.data_dir,
            artifacts_dir=args.artifacts_dir,
            output_path=args.output,
        )
        print(f"saved PDF report to {output}")
        return

    parser.error(f"unknown command: {args.command}")
