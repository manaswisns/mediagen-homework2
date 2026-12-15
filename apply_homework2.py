"""Set up the Homework 2 project (Module 2 of Production AI Agents for Generative Media).

Run it in the project folder:

    python apply_homework2.py

It downloads the course's Module 2 files: the two notebooks, gen.py, agent_utils.py,
gpu_utils.py, job_gen.py, .env.example and the judge fixtures. Then it applies the Homework 2
edits to the notebooks. It doesn't touch your .env and doesn't start anything on a GPU.
Run it again and it skips what is already downloaded and already edited.
"""

import ast
import json
import re
import shutil
import subprocess
import uuid
from pathlib import Path

BASE = (
    "https://raw.githubusercontent.com/DataTalksClub/production-ai-agents-for-media-generation"
    "/main/02-multi-agent-media-workflows"
)
CODE_FILES = [
    "03-gpu-tools.ipynb",
    "04-judge-loop.ipynb",
    "gen.py",
    "agent_utils.py",
    "gpu_utils.py",
    "job_gen.py",
    ".env.example",
]
FIXTURES = [
    "02-first-image.png",
    "2b_gift_under_stars.webp",
    "h100_k01_illustration.png",
    "h100_k01_clip.mp4",
]
MARKER = "# Homework 2, Q"  # starts a comment in every cell this script adds

LEO_IDEA = '''IDEA = (
    "Leo's birthday card. Leo, 9, wished for a red bicycle. Show the bicycle with a big bow "
    "on its handlebars, on a green lawn on a sunny morning, with balloons tied to a fence "
    "behind it, in a whimsical children's-book style. "
    "No people, no faces, no text, no logos."
)'''

# Q3: goes into generate_keyframe_options, after the images are copied from the bucket
COST_LINES = (
    "    job_cost = seconds / 3600 * 2.07  # H100 spot, USD per hour (1.5)\n"
    "    cost_per_image = job_cost / len(paths)\n"
    '    print(f"Job: {seconds:.0f} s, ${job_cost:.4f}, ${cost_per_image:.4f} per image")\n'
)

Q1_CELL = """# Homework 2, Q1: the tool calls of the agent run above
from pydantic_ai.messages import ToolCallPart

tool_calls = [
    part.tool_name
    for message in result.all_messages()
    for part in message.parts
    if isinstance(part, ToolCallPart)
]
print(len(tool_calls), tool_calls)"""

Q2_CELL = """# Homework 2, Q2: how many images did the Jobs make?
# (Q3: the "Job:" line above has the seconds and the cost of one image)
print(len(options))"""

JUDGE_HEADER = """## Homework 2

Q4, Q5 and Q6 run after section 4. All three use the judge model from 2.2 (`MODEL_NAME`), as the
homework asks. They make real Token Factory calls and start no GPU Job."""

Q4_CELL = '''# Homework 2, Q4: a shorter brief. The judge only checks what the brief says.
FULL_BRIEF = brief
SHORT_BRIEF = FULL_BRIEF.replace(
    "Must not show: people or faces, readable text or letters, logos or brand names",
    "Must not show: people or faces",
)
assert SHORT_BRIEF != FULL_BRIEF

short_instructions = IMAGE_JUDGE.replace(FULL_BRIEF, SHORT_BRIEF)
assert "readable text" not in short_instructions
short_judge = Agent(
    model=token_factory_model(MODEL_NAME),
    name="image_judge",
    output_type=Review,
    instructions=short_instructions,
)

q4 = {}
for name in CASES:
    q4[name] = (await judge(short_judge, FIXTURES / name)).output.verdict
    print(f"{name}: {q4[name]} (reference {CASES[name]})")
print("Q4, images with PASS:", sum(verdict == "PASS" for verdict in q4.values()))'''

Q5_CELL = '''# Homework 2, Q5: judge consistency. The full brief, 5 calls on each of the 3 test images.
assert "readable text" in IMAGE_JUDGE
full_judge = image_judge_for(token_factory_model(MODEL_NAME))

matches = 0
verdicts = {name: [] for name in CASES}
for name, expected in CASES.items():
    for _ in range(5):
        result = await judge(full_judge, FIXTURES / name)
        verdicts[name].append(result.output.verdict)
        matches += result.output.verdict == expected
    print(f"{name} (reference {expected}): {verdicts[name]}")
print(f"Q5, verdicts that match the reference: {matches} of 15")'''

Q6_CELL = '''# Homework 2, Q6: only one keyframe batch.
image_judge = image_judge_for(token_factory_model(MODEL_NAME))  # review_image uses this judge

card = Card(max_batches=1)
result = await media_agent.run(brief, deps=card, event_stream_handler=NamedCallback(media_agent))
print(result.output)
print("Q6, reviews:", len(card.reviews), "| clips:", card.clips)'''

NEXT_STEPS = """
Done. Next:
  1. cp .env.example .env, then fill it in (never commit .env: it is in .gitignore)
  2. uv init, then: uv add python-dotenv requests jupyter pillow pydantic-ai "nebius-serverless>=0.2.1,<0.3"
  3. uv run jupyter lab
     04-judge-loop.ipynb: Q4-Q6, LLM calls only, no GPU
     03-gpu-tools.ipynb: Q1-Q3, starts GPUs: run its Clean up cell at the end
"""


def text(cell: dict) -> str:
    return "".join(cell["source"])


def as_source(code: str) -> list[str]:
    return code.splitlines(keepends=True)


def find_cell(nb: dict, needle: str) -> int:
    hits = [
        i
        for i, cell in enumerate(nb["cells"])
        if cell["cell_type"] == "code" and needle in text(cell)
    ]
    if len(hits) != 1:
        raise SystemExit(
            f"Expected one code cell with {needle!r}, found {len(hits)}. "
            "The course notebook changed: make this edit by hand, see the README."
        )
    return hits[0]


def new_cell(nb: dict, kind: str, source: str) -> dict:
    cell = {"cell_type": kind, "metadata": {}, "source": as_source(source)}
    if kind == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    if "id" in nb["cells"][0]:  # nbformat 4.5 wants an id on every cell
        cell["id"] = uuid.uuid4().hex[:8]
    return cell


def replace_in_cell(nb: dict, needle: str, old: str, new: str) -> None:
    i = find_cell(nb, needle)
    source = text(nb["cells"][i])
    if old not in source:
        raise SystemExit(f"Could not find {old!r} in the cell with {needle!r}: edit it by hand.")
    nb["cells"][i]["source"] = as_source(source.replace(old, new, 1))


def patch_gpu_notebook(nb: dict) -> None:
    """03-gpu-tools.ipynb: Leo's idea (Q1, Q2), 6 prompts (Q2), seconds and cost (Q3)."""
    cells = nb["cells"]
    media_run = find_cell(nb, "result = await media_agent.run(IDEA")
    job_run = find_cell(nb, "result = await job_agent.run(IDEA")

    i = find_cell(nb, "IDEA = (")
    edited, n = re.subn(
        r"IDEA = \(\n.*?\n\)", lambda _: LEO_IDEA, text(cells[i]), count=1, flags=re.S
    )
    if n != 1:
        raise SystemExit("Could not find the IDEA block: replace it by hand, see the README.")
    cells[i]["source"] = as_source(edited)

    replace_in_cell(
        nb, 'job_instructions = """', "Write 4 different prompts", "Write 6 different prompts"
    )
    anchor = "    options.extend(zip(paths, prompts, strict=True))\n"
    replace_in_cell(nb, "def generate_keyframe_options(", anchor, anchor + COST_LINES)

    # The later cell first, so the earlier index is still right
    cells.insert(job_run + 1, new_cell(nb, "code", Q2_CELL))
    cells.insert(media_run + 1, new_cell(nb, "code", Q1_CELL))


def patch_judge_notebook(nb: dict) -> None:
    """04-judge-loop.ipynb: three cells at the end, for Q4, Q5 and Q6."""
    for needle in ('IMAGE_JUDGE = f"""', "CASES = {", "class Card:"):
        find_cell(nb, needle)  # the names the new cells use
    nb["cells"] += [
        new_cell(nb, "markdown", JUDGE_HEADER),
        new_cell(nb, "code", Q4_CELL),
        new_cell(nb, "code", Q5_CELL),
        new_cell(nb, "code", Q6_CELL),
    ]


def patch(path: Path, edit) -> None:
    nb = json.loads(path.read_text(encoding="utf-8"))
    if any(MARKER in text(cell) for cell in nb["cells"]):
        print(f"{path.name}: already has the Homework 2 edits")
        return
    edit(nb)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":  # a syntax error should stop here, not in Jupyter
            compile(text(cell), path.name, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{path.name}: edited")


def download(url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl is None:
        raise SystemExit(f"curl not found: download {url} to {dest} by hand")
    print(f"downloading {dest}")
    try:
        subprocess.run([curl, "-fL", "-o", str(dest), url], check=True)
    except subprocess.CalledProcessError:
        dest.unlink(missing_ok=True)
        raise SystemExit(f"Could not download {url}. Check your network or proxy and run it again.")


def main() -> None:
    root = Path.cwd()
    for name in CODE_FILES:
        download(f"{BASE}/code/{name}", root / name)
    for name in FIXTURES:
        download(f"{BASE}/assets/judge-fixtures/{name}", root / "judge-fixtures" / name)
    patch(root / "03-gpu-tools.ipynb", patch_gpu_notebook)
    patch(root / "04-judge-loop.ipynb", patch_judge_notebook)
    print(NEXT_STEPS)


if __name__ == "__main__":
    main()
