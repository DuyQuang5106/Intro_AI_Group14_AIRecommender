# BERT Actor-Critic PPO E-Learning Recommender

This project implements the program proposed in `Elearning.pdf`: a hybrid course recommender that combines:

- HuggingFace `bert-base-uncased` course text embeddings.
- IoT-aware learner interaction features.
- Mahalanobis correlation-aware similarity.
- A PyTorch Actor-Critic recommender trained with PPO.

The local test dataset is `nthu_moocs_synthetic_full/`.

## Setup

```powershell
python -m pip install -r requirements.txt
```

If PyTorch CPU wheels are preferred on Windows:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers pandas numpy scikit-learn reportlab
```

## Quick Smoke Run

This uses the same architecture but only a small interaction sample and one epoch.

```powershell
python main.py smoke --data-dir nthu_moocs_synthetic_full --max-interactions 512
```

## Full Training

The paper setting is 100 epochs, batch size 128, PPO clip 0.2, gamma 0.99, and BERT max length 128.

```powershell
python main.py train --data-dir nthu_moocs_synthetic_full --epochs 100 --batch-size 128
```

## Recommend Courses

```powershell
python main.py recommend --user-id U00001 --top-k 10
```

## Generate Project PDF

```powershell
python main.py make-report --data-dir nthu_moocs_synthetic_full --output reports/project_analysis.pdf
```

The PDF explains the paper mapping, project architecture, dataset schema, and run commands.
