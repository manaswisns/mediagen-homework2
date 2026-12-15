# Homework 2: Media Agent

Module 2 (Multi-Agent Media Workflows) of [Production AI Agents for Generative Media](https://github.com/DataTalksClub/production-ai-agents-for-media-generation) by DataTalks.Club.

`apply_homework2.py` downloads the course's Module 2 notebooks and helper files and applies the [Homework 2](https://github.com/DataTalksClub/production-ai-agents-for-media-generation/blob/main/cohorts/2026/homework/02-multi-agent-media-workflows/homework.md) edits. The notebooks and helpers are the course's own; the edits are listed below.

## Status

Runs pending. The answers I submitted come from reading the lesson notebooks, not from executed runs. The executed notebooks will be committed here and the "Measured" column filled in.

| Question | Submitted | Measured |
| --- | --- | --- |
| Q1 tool calls with an Endpoint | 3 | |
| Q2 images the Jobs made | 4 | |
| Q3 cost of one image from a Job | $0.03 | |
| Q4 images with PASS, shorter brief | 2 | |
| Q5 verdicts that match the reference | 15 | |
| Q6 reviews with one batch | 2, no video | |

## The edits

`03-gpu-tools.ipynb`

- `IDEA` is Leo's birthday card (Q1, Q2).
- `job_instructions` asks for 6 prompts instead of 4 (Q2).
- `generate_keyframe_options` prints the Job's seconds, its cost at $2.07 per hour and the cost of one image (Q3).
- A cell after each run prints the agent's tool calls (Q1) and `len(options)` (Q2).

`04-judge-loop.ipynb`: three cells at the end, all with `MODEL_NAME` as the judge.

- Q4: the brief without "readable text or letters" and "logos or brand names", one judge call per test image.
- Q5: the full brief, 5 calls per test image, 15 in total, counted against `CASES`.
- Q6: `Card(max_batches=1)`, then `len(card.reviews)` and `card.clips`.

## Run it

You need [uv](https://docs.astral.sh/uv/), the Nebius CLI with a profile, an Object Storage bucket and a Token Factory key, as in the course's Module 2 setup.

```bash
python apply_homework2.py
cp .env.example .env    # fill it in; .env is in .gitignore
uv init
uv add python-dotenv requests jupyter pillow pydantic-ai "nebius-serverless>=0.2.1,<0.3"
uv run jupyter lab
```

`04-judge-loop.ipynb` makes LLM calls only. `03-gpu-tools.ipynb` starts GPUs: run its Clean up cell at the end, then check that nothing is running:

```bash
nebius ai endpoint list
nebius ai job list
```
