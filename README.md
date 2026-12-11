# Silon

**Building Intelligence From First Principles.**

Silon is a collaborative learning project focused on understanding how modern
language models work by building their foundations step by step. We combine
theory with practical implementation, making the reasoning behind each
component as important as the final result.

## Mission

Our mission is to make the core ideas behind language models approachable
through clear study, careful experimentation, and implementations built from
first principles.

## Vision

We aim to develop a strong, durable understanding of machine learning systems
and grow that understanding into increasingly capable AI projects. Silon is
also a space for two engineers to learn in the open, document decisions, and
build together.

## Objectives and learning philosophy

- Build understanding from fundamentals rather than treating models as
  black boxes.
- Connect mathematical ideas to working Python and PyTorch implementations.
- Learn through small, testable milestones and documented experiments.
- Evaluate behavior and limitations instead of relying on intuition alone.
- Keep planned work distinct from completed work and share progress clearly.

## First major project: MiniGPT

Our first major project is **MiniGPT**, a small GPT-style, decoder-only
Transformer to be built from scratch using Python and PyTorch. It is intended
as a hands-on way to study the components of a language model, from text
preparation through training and inference. This project is planned; it is not
represented as already implemented.

### Key learning areas

- Mathematics for machine learning
- Python and PyTorch
- Machine learning and neural networks
- Tokenization and embeddings
- Self-attention and the Transformer architecture
- Model training, evaluation, and inference

## Technology stack

The planned initial stack is:

- **Python** for implementation and experimentation
- **PyTorch** for tensor operations and neural-network training
- **Git and GitHub** for version control, collaboration, and code review
- **Docker and VS Code Dev Containers** for a shared development environment

Python and PyTorch versions are pinned in the container configuration and
dependency list. The initial environment uses CPU-only PyTorch; GPU/CUDA
support can be added later if the project needs it.

## Development setup

### Requirements

- Docker Desktop or Docker Engine
- Visual Studio Code
- The VS Code **Dev Containers** extension

### Start the environment

1. Clone the repository and open its folder in VS Code.
2. Install the Dev Containers extension if prompted.
3. Run **Dev Containers: Reopen in Container** from the Command Palette.
4. Wait for the image to build. The container installs the pinned dependencies
   from `requirements.txt`.

Verify the environment in the VS Code terminal:

```bash
python --version
python -c "import torch; print(torch.__version__); print(torch.rand(2, 2))"
```

The expected versions are Python `3.14.2` and PyTorch `2.15.0+cpu`. Project
files remain in the repository folder on your machine, so Git works normally
inside or outside the container.

## Proposed 16-week learning roadmap

This is a proposed sequence, not a report of completed work. Timing may change
as concepts need more study or experiments reveal new questions.

| Weeks | Focus |
| --- | --- |
| 1–2 | Python foundations, development workflow, and essential linear algebra |
| 3–4 | Probability, calculus concepts, and the basics of machine learning |
| 5–6 | Neural networks, tensors, loss functions, and gradient-based learning |
| 7–8 | Text data, tokenization, vocabulary design, and embeddings |
| 9–10 | Attention, self-attention, and the Transformer building blocks |
| 11–12 | MiniGPT architecture and implementation in PyTorch |
| 13–14 | Training experiments, data handling, and model evaluation |
| 15 | Inference, sampling, and observing model behavior |
| 16 | Review, documentation, results, limitations, and next steps |

## Two-engineer collaboration

Two engineers will work as learning partners, sharing ownership of the project
and its foundations. We plan to:

1. Agree on a small, well-defined milestone and its learning goals.
2. Divide implementation and research tasks where useful, pairing on difficult
   concepts and reviewing each other's work.
3. Integrate feature work through pull requests into `staging`, where changes
   can be reviewed and tested together.
4. Promote reviewed, tested changes from `staging` to the stable `main` branch
   through a pull request.
5. Record key decisions, experiments, and open questions so both engineers can
   build on the results.

See [CONTRIBUTING.md](./CONTRIBUTING.md) for ticket, commit, branch, and review
conventions.

## Future exploration

After establishing the fundamentals, possible areas to explore include larger
language models (LLMs), retrieval-augmented generation (RAG), AI agents,
fine-tuning, and machine learning operations (MLOps). These are future
exploration areas, not claims about existing project capabilities.

## Current status

**Initial setup and foundations.** The project is at an early stage. The
learning roadmap and MiniGPT are planned; implementation and experiments will
be described as they are completed.
