from __future__ import annotations

from pathlib import Path
import html
import json

from .data import inspect_dataset


def build_project_pdf(
    *,
    data_dir: str | Path = "nthu_moocs_synthetic_full",
    artifacts_dir: str | Path = "artifacts",
    output_path: str | Path = "reports/project_analysis.pdf",
) -> Path:
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.platypus import (
            PageBreak,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError as exc:
        raise RuntimeError(
            "PDF generation requires reportlab. Install with: python -m pip install reportlab"
        ) from exc

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    font_name = _register_unicode_font(pdfmetrics, TTFont)
    stats = inspect_dataset(data_dir)
    artifacts = _artifact_summary(Path(artifacts_dir))
    history = _load_history(Path(artifacts_dir) / "training_history.json")

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ProjectTitle",
            parent=styles["Title"],
            fontName=font_name,
            alignment=TA_CENTER,
            fontSize=18,
            leading=23,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Subtitle",
            parent=styles["BodyText"],
            fontName=font_name,
            alignment=TA_CENTER,
            fontSize=10.5,
            leading=14,
            textColor=colors.HexColor("#455A64"),
            spaceAfter=14,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Section",
            parent=styles["Heading1"],
            fontName=font_name,
            fontSize=14,
            leading=18,
            spaceBefore=13,
            spaceAfter=7,
            textColor=colors.HexColor("#263238"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="Subsection",
            parent=styles["Heading2"],
            fontName=font_name,
            fontSize=11.5,
            leading=15,
            spaceBefore=8,
            spaceAfter=5,
            textColor=colors.HexColor("#37474F"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="Body",
            parent=styles["BodyText"],
            fontName=font_name,
            fontSize=9.7,
            leading=13.7,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="TableCell",
            parent=styles["BodyText"],
            fontName=font_name,
            fontSize=8.1,
            leading=10.2,
        )
    )
    styles.add(
        ParagraphStyle(
            name="TableHeader",
            parent=styles["BodyText"],
            fontName=font_name,
            fontSize=8.4,
            leading=10.5,
            textColor=colors.white,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CodeBlock",
            parent=styles["Code"],
            fontName=font_name,
            fontSize=8.2,
            leading=10.2,
            backColor=colors.HexColor("#F3F5F6"),
            borderColor=colors.HexColor("#CFD8DC"),
            borderWidth=0.4,
            borderPadding=6,
            spaceAfter=7,
        )
    )

    page_width = A4[0] - 3.0 * cm

    def p(text: str, style_name: str = "Body") -> Paragraph:
        return Paragraph(html.escape(text), styles[style_name])

    def code(text: str) -> Paragraph:
        return Paragraph(html.escape(text), styles["CodeBlock"])

    def table(rows, widths=None, header_color="#263238"):
        return _table(
            rows,
            styles["TableCell"],
            styles["TableHeader"],
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#B0BEC5")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            ),
            col_widths=widths,
        )

    story = [
        p("Project Analysis Report", "ProjectTitle"),
        p(
            "Hybrid BERT, Mahalanobis Similarity, and Actor-Critic PPO for IoT-Aware E-Learning Course Recommendation",
            "Subtitle",
        ),
        p("1. Executive Summary", "Section"),
        p(
            "This project implements the main program proposed in Elearning.pdf: a hybrid personalized course recommender for IoT-aware e-learning environments. The system combines semantic course understanding from HuggingFace BERT, behavioral learner context from platform interaction logs, covariance-aware Mahalanobis similarity, and a PyTorch Actor-Critic policy optimized with Proximal Policy Optimization (PPO)."
        ),
        p(
            "The implementation is intentionally scoped to a runnable end-to-end program rather than a completed benchmarking study. It loads the local NTHU-like synthetic MOOC dataset, computes BERT course embeddings, builds learner-state vectors, trains an Actor-Critic policy with PPO, saves reusable artifacts, and produces top-N course recommendations. Evaluation metrics such as Precision@10, Recall@10, F1-score, and MRR are reserved for a later evaluation stage."
        ),
        p(
            "The current smoke run verifies that the full technical pipeline is operational on the provided dataset. Because the available environment uses CPU-only PyTorch, full 100-epoch training with BERT embeddings is expected to be substantially slower than the GPU-based experimental setup described in the paper."
        ),
        p("2. Source Paper Interpretation", "Section"),
        p(
            "The paper frames course recommendation as a sequential decision-making problem. A learner state summarizes both content semantics and device-mediated interaction behavior. The action space is the discrete set of available courses. The reinforcement learning agent chooses a course recommendation, observes a reward signal derived from learning progress and engagement, and updates its policy to improve long-term recommendation quality."
        ),
        table(
            [
                ["Paper concept", "Technical meaning", "Implementation decision"],
                [
                    "BERT semantic representation",
                    "Course title, description, tags, category, and difficulty are converted into 768-dimensional contextual embeddings through bert-base-uncased.",
                    "src/elearning_recommender/text_encoder.py uses HuggingFace AutoTokenizer and AutoModel. The [CLS] vector from the final layer is cached as course_embeddings.npy.",
                ],
                [
                    "IoT-aware learner context",
                    "The paper defines IoT-aware features as platform and device-mediated behavioral signals, such as session frequency, device usage, engagement duration, and click behavior.",
                    "src/elearning_recommender/data.py builds a compact 10-dimensional learner/context feature vector from user metadata and aggregated interaction behavior.",
                ],
                [
                    "State representation",
                    "The paper specifies a 778-dimensional state: 10 user/context features plus 768 BERT course features.",
                    "The trainer concatenates user_features[user_idx] with the BERT embedding of the current course interaction.",
                ],
                [
                    "Mahalanobis distance",
                    "A covariance-aware similarity mechanism that corrects for correlated dimensions and sparse high-dimensional data.",
                    "src/elearning_recommender/mahalanobis.py applies scaling, PCA, covariance regularization, pseudo-inverse covariance, similarity scoring, and clustering labels.",
                ],
                [
                    "Actor-Critic model",
                    "Actor outputs course probabilities; Critic estimates V(s) as a baseline for policy learning.",
                    "src/elearning_recommender/model.py implements separate 256-128 ReLU MLP towers for Actor and Critic.",
                ],
                [
                    "PPO optimization",
                    "Policy updates are clipped with epsilon=0.2 to reduce destructive policy shifts.",
                    "src/elearning_recommender/trainer.py computes advantages, clipped policy loss, value MSE, entropy regularization, and AdamW updates.",
                ],
            ],
            widths=[page_width * 0.24, page_width * 0.35, page_width * 0.41],
        ),
        Spacer(1, 8),
        p("3. Dataset Audit", "Section"),
        p(
            f"The local test dataset contains {stats['users']:,} users, {stats['courses']:,} courses, and {stats['interactions']:,} interactions. Its README states that the data is fully synthetic and designed to mirror the high-level schema and aggregate statistics reported for an NTHU MOOCs-like setting. Therefore, it is suitable for implementation testing and reproducibility exercises, but not for claims about real learner behavior."
        ),
        p(
            f"Interaction duration has mean {stats['duration_mean']:.3f} hours and standard deviation {stats['duration_std']:.3f}, closely matching the paper's NTHU description. The recomputed reward range is [{stats['reward_min']:.4f}, {stats['reward_max']:.4f}], with mean {stats['reward_mean']:.4f}."
        ),
        table(
            [
                ["Dataset file", "Important fields", "Role in the implemented pipeline"],
                [
                    "users.csv",
                    "user_id, age_bracket, gender, proficiency, device_preference, session_frequency_week, device_usage_freq_day",
                    "Provides demographic and device-mediated context for the 10-dimensional learner feature vector.",
                ],
                [
                    "courses.csv",
                    "course_id, title, category, difficulty, description, tags",
                    "Provides textual and categorical course metadata for BERT semantic encoding.",
                ],
                [
                    "interactions.csv",
                    "user_id, course_id, action, timestamp, device_type, duration_hours, click_through_rate, quiz_score, completion_rate, reward",
                    "Provides offline transition samples, immediate rewards, action labels, and sequential next-course context for PPO training.",
                ],
            ],
            widths=[page_width * 0.20, page_width * 0.42, page_width * 0.38],
            header_color="#455A64",
        ),
        Spacer(1, 6),
        table(
            [
                ["Distribution", "Observed values"],
                ["Action counts", _format_counts(stats["actions"])],
                ["Device type counts", _format_counts(stats["device_types"])],
            ],
            widths=[page_width * 0.24, page_width * 0.76],
            header_color="#546E7A",
        ),
        PageBreak(),
        p("4. Preprocessing and Feature Engineering", "Section"),
        p("4.1 Data Cleaning and Reward Reconstruction", "Subsection"),
        p(
            "The loader validates the required CSV schemas, converts timestamps to UTC-aware pandas datetime values, coerces numeric columns, fills numeric missing values with column means, and recomputes the reward formula from the paper. Recomputing reward makes the program robust when the CSV reward column is stale or when a later experiment adjusts duration normalization."
        ),
        table(
            [
                ["Feature group", "Transformation"],
                [
                    "Completion",
                    "completion_rate is clipped to [0, 1] and weighted by 0.4.",
                ],
                [
                    "Quiz",
                    "quiz_score is clipped to [0, 100], normalized to [0, 1], and weighted by 0.4.",
                ],
                [
                    "Engagement",
                    "duration_hours is clipped to [0, 20], divided by 20, and weighted by 0.2.",
                ],
                [
                    "Reward",
                    "R = 0.4 * completion + 0.4 * quiz + 0.2 * engagement.",
                ],
            ],
            widths=[page_width * 0.24, page_width * 0.76],
            header_color="#37474F",
        ),
        p("4.2 Learner Context Vector", "Subsection"),
        p(
            "The implemented state requires 10 learner/context features. These features combine stable user attributes with behavior aggregated from interaction logs. Ordinal categorical features are mapped into normalized numeric ranges, while behavioral statistics use min-max scaling. This keeps the state vector compact and compatible with the paper's 778-dimensional specification."
        ),
        table(
            [
                ["Index", "Feature", "Source"],
                ["1", "age", "age_bracket ordinal normalization"],
                ["2", "gender", "gender category encoding"],
                ["3", "proficiency", "Beginner, Intermediate, Advanced ordinal encoding"],
                ["4", "device_preference", "desktop, mobile, tablet encoding"],
                ["5", "session_frequency_week", "min-max normalized user field"],
                ["6", "device_usage_freq_day", "min-max normalized user field"],
                ["7", "avg_duration_norm", "mean duration per user, min-max normalized"],
                ["8", "avg_click_through_rate", "mean CTR per user, min-max normalized"],
                ["9", "avg_quiz_norm", "mean quiz score per user, min-max normalized"],
                ["10", "avg_completion_rate", "mean completion rate per user, min-max normalized"],
            ],
            widths=[page_width * 0.10, page_width * 0.31, page_width * 0.59],
            header_color="#546E7A",
        ),
        p("4.3 Course Semantic Vector", "Subsection"),
        p(
            "Course text is assembled from title, category, difficulty, description, and tags. In BERT mode, the program uses WordPiece tokenization, truncation at 128 tokens, and the final-layer [CLS] vector as a 768-dimensional semantic representation. The output is cached so later training and recommendation runs do not need to download or re-run BERT unless course metadata changes."
        ),
        p("5. Model Architecture", "Section"),
        p(
            "The final state vector has exactly 778 dimensions. It is formed as state = concat(user_context_10, course_embedding_768). The action space contains one action per course, so the Actor output dimension equals the number of courses in the dataset. For the provided data this is 320."
        ),
        table(
            [
                ["Component", "Input", "Network", "Output"],
                [
                    "Actor",
                    "778-dimensional state plus optional Mahalanobis logit bias",
                    "Linear(778, 256), ReLU, Dropout(0.1), Linear(256, 128), ReLU, Dropout(0.1), Linear(128, num_courses)",
                    "A probability distribution over courses after softmax.",
                ],
                [
                    "Critic",
                    "778-dimensional state",
                    "Linear(778, 256), ReLU, Dropout(0.1), Linear(256, 128), ReLU, Dropout(0.1), Linear(128, 1)",
                    "Scalar V(s), used as a baseline and bootstrapping target.",
                ],
                [
                    "Mahalanobis module",
                    "Course embeddings and user profile course embedding",
                    "StandardScaler, PCA, regularized covariance matrix, pseudo-inverse covariance",
                    "Similarity scores transformed into a normalized Actor logit bias.",
                ],
            ],
            widths=[page_width * 0.19, page_width * 0.25, page_width * 0.36, page_width * 0.20],
            header_color="#263238",
        ),
        p(
            "A practical implementation decision is to inject Mahalanobis similarity as a logit bias rather than expanding the state beyond 778 dimensions. This preserves the paper's stated state size while still allowing covariance-aware similarity to influence course ranking."
        ),
        p("6. PPO Training Logic", "Section"),
        p(
            "The trainer constructs offline transition samples from chronological user interactions. For each interaction, the current state uses the current course embedding and the next state uses the next course in the same user's sequence. Terminal transitions occur at the end of each user's interaction history."
        ),
        table(
            [
                ["PPO element", "Implementation"],
                ["Discount factor", "gamma = 0.99"],
                ["Clipping", "epsilon = 0.2; ratio is clipped to [1 - epsilon, 1 + epsilon]"],
                ["Advantage", "A_t = R_t + gamma * V(s_{t+1}) - V(s_t), normalized within the batch when possible"],
                ["Actor loss", "-mean(min(ratio * advantage, clipped_ratio * advantage))"],
                ["Critic loss", "Mean squared error between V(s_t) and bootstrapped return"],
                ["Regularization", "Entropy bonus and gradient clipping for stability"],
                ["Optimizer", "AdamW with learning rate 1e-4 and weight decay 0.01"],
                ["Scheduler", "CosineAnnealingLR over the configured number of epochs"],
            ],
            widths=[page_width * 0.25, page_width * 0.75],
            header_color="#37474F",
        ),
        p(
            "The implementation uses the hyperparameter defaults reported in the paper where applicable: state_dim=778, hidden layers 256 and 128, batch_size=128, learning_rate=1e-4, gamma=0.99, PPO clip epsilon=0.2, dropout=0.1, and the bert-base-uncased encoder."
        ),
        PageBreak(),
        p("7. Codebase Structure", "Section"),
        table(
            [
                ["Path", "Responsibility"],
                ["main.py", "Thin entry point that adds src/ to sys.path and delegates to the CLI."],
                ["src/elearning_recommender/config.py", "Central TrainingConfig dataclass with paper-aligned defaults."],
                ["src/elearning_recommender/data.py", "Dataset loading, schema validation, reward reconstruction, user features, transitions, and dataset statistics."],
                ["src/elearning_recommender/text_encoder.py", "BERT and fallback hashing encoders, course text assembly, cache validation, and final-layer BERT freeze policy."],
                ["src/elearning_recommender/mahalanobis.py", "Correlation-aware similarity model with PCA, covariance regularization, inverse covariance, and KMeans cluster labels."],
                ["src/elearning_recommender/model.py", "PyTorch ActorCritic module."],
                ["src/elearning_recommender/trainer.py", "End-to-end embedding, preprocessing, Mahalanobis fitting, transition splitting, PPO training, and artifact saving."],
                ["src/elearning_recommender/recommender.py", "Inference engine that loads artifacts, creates user profiles, masks seen courses, ranks top-k courses, and exports recommendations."],
                ["src/elearning_recommender/report.py", "This report generator."],
            ],
            widths=[page_width * 0.37, page_width * 0.63],
            header_color="#455A64",
        ),
        p("8. Reproducibility and Runbook", "Section"),
        p("8.1 Environment Setup", "Subsection"),
        p(
            "The project uses Python, pandas, NumPy, scikit-learn, PyTorch, HuggingFace Transformers, and ReportLab. Install the dependencies before training or regenerating the report."
        ),
        code("python -m pip install -r requirements.txt"),
        p(
            "If a CPU-only Windows installation is preferred, install the PyTorch CPU wheel first and then install the remaining dependencies."
        ),
        code(
            "python -m pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
            "python -m pip install transformers pandas numpy scikit-learn reportlab"
        ),
        p("8.2 Inspect Data", "Subsection"),
        code("python main.py inspect-data --data-dir nthu_moocs_synthetic_full"),
        p("8.3 Smoke Test", "Subsection"),
        p(
            "The smoke command verifies the full program with a small interaction sample and one training epoch. It is appropriate for checking that BERT download, embedding cache, PPO training, recommendation inference, and artifact writing all work."
        ),
        code("python main.py smoke --data-dir nthu_moocs_synthetic_full --max-interactions 512 --bert-batch-size 16"),
        p("8.4 Full Paper-Style Training", "Subsection"),
        p(
            "The paper reports 100 epochs, batch size 128, PPO clipping epsilon 0.2, gamma 0.99, BERT maximum length 128, and HuggingFace Transformers with PyTorch. The following command uses those defaults."
        ),
        code("python main.py train --data-dir nthu_moocs_synthetic_full --epochs 100 --batch-size 128"),
        p("8.5 Recommendation Inference", "Subsection"),
        code("python main.py recommend --user-id U00001 --top-k 10"),
        p("8.6 Regenerate This PDF", "Subsection"),
        code("python main.py make-report --data-dir nthu_moocs_synthetic_full --artifacts-dir artifacts --output reports/project_analysis.pdf"),
        p("9. Generated Artifacts", "Section"),
        p(
            "The program persists intermediate and final artifacts so repeated runs are faster and recommendation inference does not require retraining."
        ),
        table(
            [["Artifact", "Size", "Purpose"]]
            + [
                [name, size, purpose]
                for name, size, purpose in artifacts
            ],
            widths=[page_width * 0.33, page_width * 0.14, page_width * 0.53],
            header_color="#263238",
        ),
    ]

    if history:
        last = history[-1]
        story.extend(
            [
                p("10. Latest Smoke Training Result", "Section"),
                p(
                    "The latest available training history is a smoke run rather than a full evaluation run. It confirms operational correctness but should not be interpreted as final model performance."
                ),
                table(
                    [
                        ["Epoch", "Train loss", "Validation loss", "Mean batch reward", "Learning rate"],
                        [
                            f"{last.get('epoch', 0):.0f}",
                            f"{last.get('train_loss', 0):.4f}",
                            f"{last.get('validation_loss', 0):.4f}",
                            f"{last.get('mean_batch_reward', 0):.4f}",
                            f"{last.get('learning_rate', 0):.6f}",
                        ],
                    ],
                    widths=[page_width * 0.12, page_width * 0.20, page_width * 0.22, page_width * 0.25, page_width * 0.21],
                    header_color="#546E7A",
                ),
            ]
        )

    story.extend(
        [
            p("11. Technical Limitations", "Section"),
            table(
                [
                    ["Limitation", "Why it matters", "Recommended next step"],
                    [
                        "No evaluation stage yet",
                        "The current program trains and recommends, but it does not yet compute Precision@10, Recall@10, F1-score, or MRR.",
                        "Add a dedicated evaluation module using the 70:15:15 split already produced by the trainer.",
                    ],
                    [
                        "Synthetic dataset",
                        "The dataset mirrors reported schema and aggregate statistics but does not contain real learner histories.",
                        "Use it for reproducibility and pipeline testing; avoid real-world performance claims until real data is available.",
                    ],
                    [
                        "Offline RL approximation",
                        "The trainer learns from logged interactions, not a live environment with online feedback.",
                        "Add a simulated or production environment interface if online policy learning is required.",
                    ],
                    [
                        "CPU-only runtime in the current environment",
                        "BERT embedding and full PPO training are significantly slower without GPU acceleration.",
                        "Use CUDA-enabled PyTorch on a GPU machine for the paper-like 100-epoch experiment.",
                    ],
                    [
                        "Mahalanobis dimensionality reduction",
                        "PCA makes inverse covariance stable, but it is still a design approximation.",
                        "Tune PCA components, regularization strength, and logit-bias weight during validation.",
                    ],
                ],
                widths=[page_width * 0.22, page_width * 0.37, page_width * 0.41],
                header_color="#37474F",
            ),
            p("12. Recommended Future Work", "Section"),
            p(
                "The immediate next step is to implement the evaluation stage that the user intentionally deferred. This should compute Precision@K, Recall@K, F1@K, MRR, and possibly NDCG@K on held-out interactions, while masking courses that the learner has already consumed in the training split."
            ),
            p(
                "A second useful extension is ablation support. The paper compares the full model with variants that remove BERT, Actor-Critic, PPO, or reward normalization. Reproducing those switches would make the project more defensible in a report or presentation."
            ),
            p(
                "A third extension is explainability. The current recommendation output includes policy probability and Mahalanobis similarity. A stronger XAI layer could expose reward contribution, learner-profile feature contribution, nearest semantic courses, and whether the recommendation is primarily behavior-driven or content-driven."
            ),
            p(
                "Finally, privacy and deployment concerns should be formalized before real learner data is used. User IDs should remain anonymized, raw logs should be access-controlled, and model artifacts should avoid leaking personally identifiable behavioral traces."
            ),
            p("13. Conclusion", "Section"),
            p(
                "The implemented system is a complete runnable version of the paper's core proposal: it integrates BERT semantic encoding, IoT-aware learner features, Mahalanobis correlation-aware similarity, Actor-Critic policy learning, and PPO optimization into one reproducible course recommendation pipeline. The current result should be treated as an implementation milestone rather than a final experimental claim. With evaluation, ablation, and reporting extensions, it can become a full research-grade reproduction package."
            ),
        ]
    )

    doc = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.4 * cm,
        bottomMargin=1.4 * cm,
        title="BERT Actor-Critic PPO E-learning Recommender Analysis",
        author="Generated by the local project report generator",
    )
    doc.build(story)
    return output


def _register_unicode_font(pdfmetrics, TTFont) -> str:
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibri.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            pdfmetrics.registerFont(TTFont("ProjectFont", str(candidate)))
            return "ProjectFont"
    return "Helvetica"


def _table(rows, cell_style, header_style, style, col_widths=None):
    from reportlab.platypus import Paragraph, Table

    rendered = []
    for row_index, row in enumerate(rows):
        rendered_row = []
        for cell in row:
            text = html.escape(str(cell))
            rendered_row.append(
                Paragraph(text, header_style if row_index == 0 else cell_style)
            )
        rendered.append(rendered_row)
    table = Table(rendered, repeatRows=1, hAlign="LEFT", colWidths=col_widths)
    table.setStyle(style)
    return table


def _load_history(path: Path) -> list[dict[str, float]]:
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def _artifact_summary(artifacts_dir: Path) -> list[tuple[str, str, str]]:
    purposes = {
        "course_embeddings.npy": "Cached 768-dimensional course representations produced by BERT.",
        "course_embeddings.meta.json": "Embedding cache metadata and course fingerprint.",
        "preprocess.pkl": "User/course IDs, user feature matrix, histories, metadata, and preprocessing contract.",
        "mahalanobis.pkl": "Fitted PCA, scaler, inverse covariance, reduced embeddings, and clustering labels.",
        "model.pt": "PyTorch Actor-Critic checkpoint plus training configuration.",
        "training_history.json": "Per-epoch training loss, validation loss, reward, and learning rate.",
        "recommendations_U00001.json": "Sample exported top-k recommendations for a test user.",
    }
    rows: list[tuple[str, str, str]] = []
    if not artifacts_dir.exists():
        return [("No artifacts found", "-", "Run smoke or train first.")]
    for path in sorted(artifacts_dir.iterdir()):
        if path.is_file():
            rows.append(
                (
                    path.name,
                    _format_size(path.stat().st_size),
                    purposes.get(path.name, "Generated project artifact."),
                )
            )
    return rows or [("No artifacts found", "-", "Run smoke or train first.")]


def _format_size(num_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB"]
    size = float(num_bytes)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{num_bytes} B"


def _format_counts(value: object) -> str:
    if not isinstance(value, dict):
        return str(value)
    return "; ".join(f"{key}: {count:,}" for key, count in value.items())
