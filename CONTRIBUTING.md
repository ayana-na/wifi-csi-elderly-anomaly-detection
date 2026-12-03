
# Contributing Guidelines

## 1. General Workflow

- Keep the main branch stable.
- Create a separate branch for each task.
- Test your changes before submitting them.
- Use Pull Requests to merge completed work.

## 2. Branch Naming

Use descriptive branch names:

- feature/data-verification
- feature/eda
- feature/classical-ml
- feature/deep-learning
- feature/anomaly-detection
- feature/dashboard
- fix/bug-description
- docs/documentation-update

## 3. Commit Messages

Write short and descriptive commit messages.

Examples:

- Add data verification notebook
- Implement feature extraction
- Fix group-aware data splitting
- Add Random Forest baseline
- Update project documentation

## 4. Code Organization

- Data loading and validation: `src/data/`
- Feature engineering: `src/features/`
- Models: `src/models/`
- Evaluation: `src/evaluation/`
- Anomaly detection: `src/anomaly_detection/`
- Dashboard: `dashboard/`
- Tests: `tests/`

## 5. Data and Privacy

- Do not upload restricted or unauthorized datasets.
- Do not commit private credentials or API keys.
- Keep raw and processed datasets out of Git unless explicitly approved.

## 6. Documentation

Document important functions, experiments, and evaluation results.
Update the README when project structure or major functionality changes.
