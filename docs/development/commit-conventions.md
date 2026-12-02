# Git Commit Conventions

## 1. Purpose

This document defines the commit message standards and Git workflow used in the ScaleSense AI project.

The objective is to maintain a clean, readable, consistent, and meaningful Git history that makes development easier to understand, review, and maintain.

Every commit should represent a logical and meaningful change.

## 2. Commit Message Format

ScaleSense AI follows the Conventional Commits format.

**Structure:**

```text
<type>(<scope>): <short description>
```

- **type:** Category of the change.
- **scope:** Optional module or component affected.
- **description:** Short explanation of the change.

Examples:

```text
feat(ingestion): add CSV dataset loading
fix(profiling): handle empty datasets correctly
docs(architecture): document application architecture
test(scaling): add RobustScaler unit tests
refactor(core): simplify configuration management
```

## 3. Commit Types

| Type | Purpose |
|---|---|
| feat | Introduces a new feature |
| fix | Fixes a software defect |
| docs | Adds or updates documentation |
| test | Adds or updates tests |
| refactor | Improves code structure without changing intended behavior |
| perf | Improves application performance |
| chore | Maintenance and project configuration |
| build | Changes build system or dependencies |
| ci | Changes continuous integration workflows |
| style | Formatting changes without changing program logic |

## 4. Commit Message Rules

All contributors should follow these rules:

1. Use lowercase commit types.
2. Write descriptions in the imperative mood.
3. Keep descriptions short and meaningful.
4. Avoid vague messages such as `update`, `changes`, or `final code`.
5. Make each commit represent one logical change.
6. Include relevant tests with the feature or bug fix whenever practical.
7. Never commit passwords, API keys, access tokens, or private credentials.
8. Avoid committing generated files, virtual environments, and temporary datasets.
9. Review staged changes before committing.
10. Do not create artificial commits just to increase contribution counts.

## 5. Examples of Good Commit Messages

```text
chore: initialize project structure and metadata

feat(core): add immutable application configuration

feat(ingestion): implement CSV file loader

feat(profiling): calculate dataset statistics

feat(detection): implement IQR outlier detection

feat(scaling): add RobustScaler support

feat(intelligence): recommend scaling strategies

test(detection): add modified z-score test cases

fix(evaluation): prevent preprocessing data leakage

docs: document installation and usage
