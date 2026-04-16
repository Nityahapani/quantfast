# Contributing to QuantFast

## Getting the source

**Do not use `git clone https://...` on headless servers** — it will fail
with "No such device or address" because HTTPS cloning requires interactive
credential input.

Instead, use one of these:

```bash
# Option 1: SSH (recommended for development)
git clone git@github.com:YOUR_USERNAME/quantfast.git

# Option 2: Download the zip from GitHub Releases and unzip
unzip quantfast-v0.3.0.zip

# Option 3: GitHub CLI (handles auth automatically)
gh repo clone YOUR_USERNAME/quantfast
```

## Local setup

```bash
cd quantfast
pip install "ta>=0.10.1"
pip install -e ".[dev]"
pytest tests/ -q
```

## CI/CD

All GitHub Actions workflows use `actions/checkout@v4` which authenticates
automatically via `GITHUB_TOKEN` — no manual credentials needed.
The workflows never use raw `git clone` commands.

## Running workflows locally

Use [act](https://github.com/nektos/act):

```bash
brew install act
act push
```
