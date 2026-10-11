# Capstone_AI Rules

Python/FastAPI service; workspace rules in `../AGENTS.md` apply (repo file wins on conflicts).

- Base branch: `develop`. Reviews follow `../.ai/pr-review-skill/SKILL.md` and are read-only.
- JSON contract with BE is camelCase and must stay in sync with `PoiRankingContracts` / `ItineraryExplanationItem` in `Capstone_BE`.
- AI only scores and explains. Never decide opening hours, budget, or travel time here (CSP owns that).
- Never train on Gemini output. Never commit `.env`, keys, or model files (`*.gguf`).
- Run `pytest` before opening a PR.
