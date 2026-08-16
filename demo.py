"""
30-second demo path. No server, no browser, no API key needed.

    python demo.py

Scores the two bundled sample images (obvious AI-slop vs. a more directed,
asymmetric composition) and prints the scorecard for each, so you can see
the rubric working without touching the UI.
"""

from pathlib import Path

from analysis import score_image

SAMPLES = [
    ("samples/ai-slop-example.png", "Synthetic AI-slop (default palette, grid, centered)"),
    ("samples/directed-example.png", "Synthetic directed photo (asymmetric, off-center)"),
]


def main():
    for path, description in SAMPLES:
        p = Path(path)
        if not p.exists():
            print(f"[skip] {path} not found")
            continue
        scorecard = score_image(p.read_bytes())
        print(f"\n=== {description} ===")
        print(f"file: {path}")
        print(f"overall_score: {scorecard.overall_score}  verdict: {scorecard.verdict}")
        for c in scorecard.checks:
            flag = "TRIGGERED" if c["triggered"] else "clear"
            print(f"  - {c['label']:<32} {c['score']:>3}  [{flag}]")


if __name__ == "__main__":
    main()
