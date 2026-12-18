# Contributing to OpenCCT

Thank you for your interest in contributing to OpenCCT! This document provides guidelines and instructions for contributing to the project.

## Development Status

OpenCCT is currently under active development. APIs are subject to change, and we're building out core functionality. Contributions are welcome, but please be aware that significant refactoring may occur.

## Getting Started

### Prerequisites

- Rust (latest stable version recommended)
- Git
- Python (optional, for [pre-commit](https://pre-commit.com/#installation))

### Setting Up Your Development Environment

1. **Fork and clone the repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/opencct.git
   cd opencct
   ```

   In a fork, add the OpenCCT repository as the `upstream` remote.

   ```bash
   git remote add upstream https://github.com/jCodingStuff/opencct.git
   ```

2. **Install pre-commit hooks:**
   ```bash
   pip install pre-commit
   pre-commit install
   ```

   The hooks run `cargo fmt`, `cargo check`, and `cargo clippy` for Rust changes, Ruff linting and formatting for Python files and stubs, and `actionlint` for GitHub Actions workflow changes.

3. **Build the project:**
   ```bash
   cargo build
   ```

4. **Run tests:**
   ```bash
   cargo test
   ```

   To run expensive statistical tests (ignored by default):
   ```bash
   cargo test -- --ignored
   ```

## Code Style

We follow standard Rust conventions:

- **Formatting**: Code is automatically formatted with `rustfmt` via pre-commit hooks
- **Linting**: `clippy` is run with `-D warnings` (all warnings treated as errors)
- **Documentation**: Public items should have doc comments
- **Tests**: New functionality should include tests

The pre-commit hooks will enforce these automatically, but you can run them manually:

```bash
cargo fmt
cargo clippy --all-features -- -D warnings
cargo test
```

## Making Changes

### Branching Strategy

- `main` holds stable releases. Release PRs come from `dev` in the OpenCCT repository.
- `dev` is the integration branch. Start work from `dev` and open a PR back into it.
- Name your work branch `<type>/<issue>-<description>`, such as `feature/42-acd-routing` or `fix/57-exponential-sampling`. Use `feature`, `fix`, `docs`, `refactor`, `chore`, `test`, or `ci` as the type and lowercase words separated by hyphens in the description.
- Dependabot PRs from the OpenCCT repository can use their generated branch names when targeting `dev`.

### Commit Messages

Write clear, descriptive commit messages:

```
Add ACD routing with priority matrix

- Implement priority-based routing algorithm
- Add longest-idle tiebreaker
- Include tests for routing scenarios
```

### Pull Request Process

1. **Start from an OpenCCT issue and create a branch from `dev`.** For issue `#42`, create a branch like this.
   ```bash
   git fetch upstream dev
   git switch -c feature/42-acd-routing upstream/dev
   ```
   If you work directly in the OpenCCT repository, use `origin` in place of `upstream`.

2. **Make your changes and commit.**
   - Pre-commit hooks will run automatically
   - Ensure all tests pass: `cargo test`

3. **Push your branch.**
   ```bash
   git push -u origin feature/42-acd-routing
   ```

4. **Open a PR into OpenCCT's `dev` branch.** Explain the change and use the issue number from your branch on its own line in the description.

   - Use `Refs #42` when the PR advances an issue. Keep closing keywords for the PR that finishes it.
   - Use `Closes #42` when the PR completes the issue. Put `Closes #42` on its own line in a commit message too.

5. **Wait for the required checks and address review feedback.** Keep your branch up to date with `dev`.

Use **Create a merge commit** for work PRs into `dev` and promotion PRs into `main`. This carries the original commit messages to `main`, where GitHub closes the issues flagged by `Closes`.

### Hotfixes

For an urgent fix to a published release, create `hotfix/<issue>-<description>` from `main` in the OpenCCT repository. Open a PR into `main` with the matching `Closes #<issue>` line in the description. Review the diff, run the usual checks, and bump both package versions and the Cargo lockfile for the patch release. After merging and tagging the release, bring the patch into `dev` through a `fix/<issue>-<description>` PR that references the same issue with `Refs #<issue>`.

## Testing

### Running Tests

```bash
# Run all tests except expensive statistical tests
cargo test

# Run all tests including statistical tests
cargo test -- --include-ignored

# Run tests for a specific module
cargo test distributions::uniform
```

To include the statistical suite in a manual [CI run](.github/workflows/ci.yml), enable **Run statistical tests for f64 and f32** in the **Run workflow** dialog.

### Checking CI Locally

The [pre-commit configuration](.pre-commit-config.yaml) pins `actionlint`. Run the pinned hook directly when editing the [CI workflow](.github/workflows/ci.yml).

```sh
pre-commit run actionlint --files .github/workflows/ci.yml
```

For a standalone installation on macOS, use `brew install actionlint` and run `actionlint .github/workflows/ci.yml`.

For day-to-day verification, lint the workflow and run its Cargo commands directly. Docker is optional. To test the Cargo commands in Linux, use a slim [official Rust image](https://hub.docker.com/_/rust).

To rehearse the workflow itself, install [`act`](https://nektosact.com/installation/index.html) with Homebrew or as a [GitHub CLI extension](https://nektosact.com/installation/gh.html), and start Docker. The general-purpose runner image includes tools for many workflows. A smaller [custom runner image](https://nektosact.com/usage/runners.html#use-an-alternative-runner-image) can work if it provides Rustup, a compiler and linker, and the tools required by the workflow's actions.

### Rust Coverage

CI measures coverage with the default `f64` feature, prints a summary in the job log, and attaches the LCOV report as the `rust-coverage` artifact. The Rust job uploads the same report to Codecov under the `rust` flag. To print a summary locally, install the same tools and run the coverage command.

```sh
rustup component add --toolchain stable llvm-tools
cargo +stable install cargo-llvm-cov --version 0.9.4 --locked
cargo +stable llvm-cov --locked
```

### Python Development

Install the Python binding and its development tools with [uv](https://docs.astral.sh/uv/). Ruff handles formatting and linting, ty checks types, and pytest runs the Python tests.

```sh
uv sync --locked --python 3.12
uv run --locked ruff format --check python examples
uv run --locked ruff check python examples
uv run --locked ty check
uv run --locked pytest
```

After changing Rust code, rebuild the editable Python extension with `uv sync --locked --reinstall-package opencct`.

### Python Documentation

From the repository root, preview the docs or run a strict build with [Zensical](https://zensical.org/docs/).

```sh
uv run --locked --only-group docs zensical serve
uv run --locked --only-group docs zensical build --strict
```

The site builds from Markdown, Python source, and type stubs. The static output is written to `site/`.

### Writing Tests

- Unit tests: Place in the same file as the code, in a `tests` module
- Integration tests: Place in `tests/` directory
- Statistical tests: Mark expensive tests with `#[ignore]` attribute

Example:
```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_functionality() {
        // Test code
    }

    #[test]
    #[ignore]  // Expensive statistical test
    fn test_distribution_properties() {
        // Statistical validation
    }
}
```

## Areas for Contribution

Current focus areas (check the [issues](https://github.com/jCodingStuff/opencct/issues) for specific tasks):

- **Simulation Engine**: Discrete event simulation, ACD routing
- **Queuing Models**: Erlang-C, M/M/c implementations
- **Optimization**: Staffing optimization algorithms
- **Documentation**: Examples, tutorials, API documentation
- **Testing**: Additional test coverage, benchmarks

## Questions?

- Open an issue for bugs or feature requests
- Check existing issues before creating new ones
- For questions about the codebase, feel free to open a discussion

## Code of Conduct

Please note that this project is released with a [Contributor Code of Conduct](CODE_OF_CONDUCT.md). By participating in this project you agree to abide by its terms.

## License

By contributing to OpenCCT, you agree that your contributions will be licensed under the MIT or Apache-2.0 licenses (dual-licensed).
