# Contribution SOP

Use this workflow for learning milestones, experiments, and code changes so both
collaborators can follow the work.

## 1. Create a ticket

- Create a GitHub issue for each milestone, bug, or setup task.
- Keep it small and state the goal, acceptance criteria, and area.
- Use the issue number in branch names, commit messages, and the pull request.

## 2. Create a branch

- Start from `staging` and create a feature branch.
- Use `<area>/ticket-<number>-<short-summary>`, for example
  `infra/ticket-12-dev-container`.
- Do not commit directly to `staging` or `main`.

## 3. Write clear commits

Use this format:

```text
Ticket#<number> <area>: <imperative description>
```

Examples:

```text
Ticket#12 infra: Add the CPU-only development container
Ticket#13 docs: Explain the autograd experiment
Ticket#14 backend: Implement the tokenizer
```

Choose the primary area:

- `frontend` — user interface
- `backend` — application or model code
- `infra` — containers, dependencies, tooling, or deployment
- `docs` — documentation
- `tests` — test coverage or test tooling
- `research` — learning notes and experiments

Keep each commit focused on one logical change. Use the actual GitHub issue
number; pull requests also use issue numbers, so do not assume the first ticket
is `#1`.

## 4. Open a pull request

- Open a pull request from the feature branch into `staging`.
- Include the ticket reference, a short summary, and the checks you ran.
- Ask the collaborator to review the code and discuss anything either person
  cannot explain yet.

## 5. Review and promote

- Address review feedback and merge the approved pull request into `staging`.
- Promote reviewed, tested changes from `staging` to `main` through a separate
  pull request.
