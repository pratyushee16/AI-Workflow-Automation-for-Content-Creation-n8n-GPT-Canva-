"""
AI Workflow Automation for Content Creation (n8n + GPT + Canva)
----------------------------------------------------------------
End-to-end script that:

1. Takes a list of topics (CLI or JSON).
2. Uses GPT to generate an educational script for each topic.
3. Rewrites / polishes the script.
4. Splits it into Canva-ready text blocks.
5. Generates short captions.
6. Runs simple quality checks and exports everything to JSON + Markdown.

Requirements:
    pip install openai python-dotenv

Set your API key as:
    export OPENAI_API_KEY="your_key_here"
or put it in a .env file:
    OPENAI_API_KEY=your_key_here

Usage examples:
    python content_workflow.py --topics "Thermodynamics basics" "Laminar vs turbulent flow"

    # or from a text file (one topic per line)
    python content_workflow.py --topics_file topics.txt
"""

import argparse
import json
import os
from dataclasses import dataclass, asdict
from typing import List, Dict
from textwrap import wrap

from dotenv import load_dotenv

# ---- OpenAI client ----
from openai import OpenAI

load_dotenv()
client = OpenAI()

# -------------------- CONFIG -------------------- #

MODEL_SCRIPT = "gpt-4o-mini"   # you can change this
MAX_BLOCK_WORDS = 45           # Canva-style short blocks
TARGET_SCRIPT_WORDS = 400      # approx length for main script


@dataclass
class ContentItem:
    topic: str
    raw_script: str
    polished_script: str
    canva_blocks: List[str]
    short_caption: str
    hook_caption: str
    quality_report: Dict[str, str]


# -------------------- GPT HELPERS -------------------- #

def chat_completion(system_prompt: str, user_prompt: str, model: str = MODEL_SCRIPT) -> str:
    """Small helper around OpenAI ChatCompletion."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.7,
    )
    return response.choices[0].message.content.strip()


def generate_raw_script(topic: str) -> str:
    system = (
        "You are an educational script writer. "
        "Write clear, engaging, factually correct explanations for short videos."
    )
    user = (
        f"Create an educational video script about '{topic}'. "
        f"Use a friendly, teacher-like tone aimed at college students. "
        f"Length target: about {TARGET_SCRIPT_WORDS} words. "
        "Do NOT include camera directions, just narration text."
    )
    return chat_completion(system, user)


def polish_script(raw_script: str, topic: str) -> str:
    system = (
        "You are an editor that rewrites scripts for clarity, concision, and smooth pacing. "
        "Preserve technical accuracy."
    )
    user = (
        f"Topic: {topic}\n\n"
        "Rewrite the following script to be:\n"
        "- clear and concise\n"
        "- logically structured\n"
        "- in second person (you) where appropriate\n"
        "- no bullet lists, just paragraphs\n\n"
        f"Original script:\n{raw_script}"
    )
    return chat_completion(system, user)


def generate_captions(polished_script: str, topic: str):
    system = "You write short marketing-style captions for educational short-form content."
    user = (
        f"Using the following script (for context) on '{topic}', create:\n"
        "1) A short caption (max 120 characters) for Instagram/YouTube.\n"
        "2) A hook caption (max 80 characters) that grabs attention.\n"
        "Return them as:\n"
        "Short: <text>\nHook: <text>\n\n"
        f"Script:\n{polished_script}"
    )
    text = chat_completion(system, user)

    short_cap, hook_cap = "", ""
    for line in text.splitlines():
        line = line.strip()
        if line.lower().startswith("short:"):
            short_cap = line.split(":", 1)[1].strip()
        elif line.lower().startswith("hook:"):
            hook_cap = line.split(":", 1)[1].strip()

    return short_cap, hook_cap


# -------------------- CANVA BLOCKS -------------------- #

def split_into_blocks(script: str, max_words: int = MAX_BLOCK_WORDS) -> List[str]:
    """
    Split script into Canva-ready text blocks with ~max_words words each.
    Keeps sentence boundaries when possible.
    """
    sentences = []
    buffer = ""
    for part in script.replace("\n", " ").split("."):
        s = part.strip()
        if not s:
            continue
        s = s + "."
        if not buffer:
            buffer = s
        else:
            tentative = buffer + " " + s
            if len(tentative.split()) <= max_words:
                buffer = tentative
            else:
                sentences.append(buffer.strip())
                buffer = s
    if buffer:
        sentences.append(buffer.strip())
    return sentences


# -------------------- QUALITY CHECKS -------------------- #

def basic_quality_checks(script: str) -> Dict[str, str]:
    words = script.split()
    num_words = len(words)
    num_sentences = max(1, script.count(".") + script.count("!") + script.count("?"))
    avg_words_per_sentence = num_words / num_sentences

    issues = []

    if num_words < TARGET_SCRIPT_WORDS * 0.6:
        issues.append("Script is shorter than target length.")
    elif num_words > TARGET_SCRIPT_WORDS * 1.5:
        issues.append("Script is longer than target length.")

    if avg_words_per_sentence > 28:
        issues.append("Average sentence length is high; consider shorter sentences.")

    # Simple tone check keyword list (you can customize)
    discouraged = ["obviously", "clearly", "stupid", "dumb"]
    used_discouraged = [w for w in words if w.lower().strip(".,!?") in discouraged]
    if used_discouraged:
        issues.append(f"Contains discouraged words: {', '.join(set(used_discouraged))}")

    if not issues:
        issues.append("No major issues detected in basic checks.")

    return {
        "word_count": str(num_words),
        "avg_words_per_sentence": f"{avg_words_per_sentence:.1f}",
        "issues": "; ".join(issues),
    }


# -------------------- PIPELINE -------------------- #

def process_topic(topic: str) -> ContentItem:
    print(f"\n=== Processing topic: {topic} ===")
    raw_script = generate_raw_script(topic)
    polished_script = polish_script(raw_script, topic)
    blocks = split_into_blocks(polished_script)
    short_cap, hook_cap = generate_captions(polished_script, topic)
    quality = basic_quality_checks(polished_script)

    return ContentItem(
        topic=topic,
        raw_script=raw_script,
        polished_script=polished_script,
        canva_blocks=blocks,
        short_caption=short_cap,
        hook_caption=hook_cap,
        quality_report=quality,
    )


# -------------------- EXPORT HELPERS -------------------- #

def export_to_json(items: List[ContentItem], path: str):
    data = [asdict(item) for item in items]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Saved JSON workflow output to {path}")


def export_to_markdown(items: List[ContentItem], path: str):
    lines = []
    for item in items:
        lines.append(f"# {item.topic}\n")
        lines.append("## Polished Script\n")
        lines.append(item.polished_script + "\n")

        lines.append("## Canva Blocks\n")
        for i, block in enumerate(item.canva_blocks, start=1):
            lines.append(f"**Block {i}**\n")
            lines.append(block + "\n")

        lines.append("## Captions\n")
        lines.append(f"- Short: {item.short_caption}")
        lines.append(f"- Hook: {item.hook_caption}\n")

        lines.append("## Quality Report\n")
        for k, v in item.quality_report.items():
            lines.append(f"- {k}: {v}")
        lines.append("\n---\n")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Saved Markdown summary to {path}")


# -------------------- CLI -------------------- #

def parse_args():
    parser = argparse.ArgumentParser(
        description="AI Workflow Automation for Content Creation (GPT + Canva-ready blocks)"
    )
    parser.add_argument(
        "--topics",
        nargs="*",
        help="List of topics given directly on the command line.",
    )
    parser.add_argument(
        "--topics_file",
        type=str,
        help="Path to a text file with one topic per line.",
    )
    parser.add_argument(
        "--json_out",
        type=str,
        default="content_workflow_output.json",
        help="Output JSON file path.",
    )
    parser.add_argument(
        "--md_out",
        type=str,
        default="content_workflow_output.md",
        help="Output Markdown file path.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    topics = args.topics or []
    if args.topics_file:
        with open(args.topics_file, "r", encoding="utf-8") as f:
            file_topics = [line.strip() for line in f.readlines() if line.strip()]
        topics.extend(file_topics)

    topics = [t for t in topics if t.strip()]
    if not topics:
        raise SystemExit("No topics provided. Use --topics or --topics_file.")

    items = [process_topic(t) for t in topics]

    export_to_json(items, args.json_out)
    export_to_markdown(items, args.md_out)
    print("\nWorkflow completed. You can now import the blocks into Canva or your editor.")


if __name__ == "__main__":
    main()
