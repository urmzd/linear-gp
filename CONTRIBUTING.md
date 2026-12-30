# Contributing to Linear Genetic Programming

Thank you for your interest in contributing to this project! This document provides guidelines and instructions for contributing.

## Table of Contents

1. [Development Setup](#development-setup)
2. [Code Style](#code-style)
3. [Testing](#testing)
4. [Pull Request Process](#pull-request-process)
5. [Areas for Contribution](#areas-for-contribution)

## Development Setup

### Prerequisites

Ensure you have the following installed:

| Tool | Version | Purpose |
|------|---------|---------|
| Rust | 1.90+ | Core framework |

### Initial Setup

```bash
# Clone the repository
git clone https://github.com/urmzd/linear-gp.git
cd linear-gp

# Install the lgp binary
cargo install --path crates/lgp-cli

# Run tests to verify
cargo test
```

### IDE Setup

**VS Code:**
- Install the `rust-analyzer` extension
- Install the `Even Better TOML` extension
- The project includes standard Rust formatting settings

**IntelliJ/CLion:**
- Install the Rust plugin
- Enable rustfmt on save

### Local checks

Run `just check` before committing. The release workflow uses [sr.yaml](sr.yaml) to map commit types to version bumps.

## Code Style

### Rust

We follow standard Rust conventions with some project-specific guidelines:

**Formatting:**
```bash
# Format all code
cargo fmt

# Check formatting without modifying
cargo fmt -- --check
```

**Linting:**
```bash
# Run clippy with strict warnings
cargo clippy -- -D warnings
```

**Guidelines:**
- Use `rustfmt` defaults (no custom configuration)
- All public items should have documentation comments
- Use `#[derive(...)]` where possible
- Prefer iterators over manual loops
- Use `?` for error propagation
- Avoid `unwrap()` in library code; use `expect()` with descriptive messages or proper error handling

**Naming conventions:**
- Types: `PascalCase`
- Functions/methods: `snake_case`
- Constants: `SCREAMING_SNAKE_CASE`
- Trait implementations: Match the trait's naming

### Logging Guidelines

We use [tracing](https://docs.rs/tracing) for structured logging. Follow these guidelines when adding log statements:

**Log Levels:**

| Level | When to Use | Examples |
|-------|-------------|----------|
| `error!` | Unrecoverable errors | Failed assertions, panic conditions |
| `warn!` | Recoverable issues | Deprecated usage, fallback behavior |
| `info!` | Key milestones | Generation complete, experiment start/end |
| `debug!` | Diagnostic details | Config values, fitness scores |
| `trace!` | Very verbose | Instruction execution, Q-table updates |

**Best Practices:**

```rust
use tracing::{debug, info, instrument, trace};

// Use #[instrument] for function-level spans
#[instrument(skip_all, fields(experiment = %name))]
pub fn run_experiment(name: &str) -> Result<()> {
    info!("Starting experiment");
    // ...
    debug!(config = ?config, "Loaded configuration");
    // ...
    trace!(instruction = ?instr, "Executing instruction");
    Ok(())
}
```

- Use structured fields (`key = value`) over string formatting
- Use `%` for Display, `?` for Debug formatting
- Add `#[instrument]` to key functions with `skip_all` for large parameters
- Keep `info!` logs sparse - one per major operation
- Use `trace!` for hot paths (instruction execution, Q-table updates)
- Test with `RUST_LOG=lgp=trace` to verify output isn't excessive

## Testing

### Running Tests

```bash
# Run all tests
cargo test

# Run tests for specific crate
cargo test -p lgp-core
cargo test -p lgp

# Run tests with output
cargo test -- --nocapture

# Run specific test suite
cargo test -p lgp-core iris

# Run benchmarks
cargo bench

# Test experiment CLI (dry-run)
lgp run iris_baseline --dry-run
```

### Writing Tests

**Unit tests:** Place in the same file as the code being tested:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_feature() {
        // Arrange
        let input = ...;

        // Act
        let result = function_under_test(input);

        // Assert
        assert_eq!(result, expected);
    }
}
```

**Integration tests:** Place in `tests/` directory.

**Test naming:**
- Use descriptive names: `test_crossover_preserves_valid_instructions`
- Group related tests in modules

**Test guidelines:**
- Each test should be independent
- Use builders for complex setup (e.g., `HyperParametersBuilder`)
- Test edge cases and error conditions
- For stochastic tests, use fixed seeds or statistical assertions

### Experiment Verification

After making changes that affect evolution:

```bash
# Run baseline experiments
lgp run iris_baseline

# Generate analysis
lgp analyze
```

## Pull Request Process

### Before Starting

1. **Check existing issues** - See if there's an open issue for your change
2. **Open an issue** - For significant changes, discuss the approach first
3. **Fork the repository** - Create your own fork to work in

### Development Workflow

1. **Create a branch:**
   ```bash
   git checkout -b feature/your-feature-name
   # or
   git checkout -b fix/issue-description
   ```

2. **Make your changes:**
   - Write code following the style guidelines
   - Add tests for new functionality
   - Update documentation as needed

3. **Run checks locally:**
   ```bash
   cargo fmt && cargo clippy -- -D warnings && cargo test
   ```

4. **Commit your changes:**
   ```bash
   git add .
   git commit -m "feat: add new classification problem"
   ```

   Commit message format:
   - `feat:` - New feature
   - `fix:` - Bug fix
   - `docs:` - Documentation changes
   - `refactor:` - Code refactoring
   - `test:` - Test additions/modifications
   - `chore:` - Build/tooling changes

5. **Push and create PR:**
   ```bash
   git push origin feature/your-feature-name
   ```

### PR Requirements

- [ ] All tests pass (`cargo test`)
- [ ] Code is formatted (`cargo fmt`)
- [ ] No clippy warnings (`cargo clippy -- -D warnings`)
- [ ] Documentation updated if needed
- [ ] Commit messages follow convention
- [ ] PR description explains the change

### Review Process

1. Maintainers will review your PR
2. Address any requested changes
3. Once approved, your PR will be merged

## Areas for Contribution

### Good First Issues

- Documentation improvements
- Adding examples to existing code
- Writing additional tests
- Fixing typos and clarifications

### Feature Ideas

**New Problem Domains:**
- Additional OpenAI Gym environments (Acrobot, Pendulum)
- Classic ML datasets (MNIST subset, Wine, Breast Cancer)
- Custom game environments

**Algorithm Improvements:**
- Alternative selection methods (tournament, roulette)
- Different crossover operators (uniform, single-point)
- Adaptive mutation rates
- Island model parallelism

**Tooling:**
- Visualization of evolved programs
- Program simplification/pruning
- Export to other formats

**Performance:**
- SIMD optimizations for register operations
- GPU acceleration for fitness evaluation
- Improved parallel evaluation strategies

### Documentation Needs

- API documentation improvements
- Tutorial for specific use cases
- Performance tuning guide
- Comparison with other GP frameworks

## Questions?

- Open an issue for questions about contributing
- Check existing issues and discussions
- Review the [README](README.md) and [Extension Guide](skills/lgp-experiment/SKILL.md)

Thank you for contributing!
