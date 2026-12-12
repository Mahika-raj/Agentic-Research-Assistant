"""Visual layer for the dashboard, matching mahikaraj.com.

The site's look: a near-black page with a faint starfield, IBM Plex Mono throughout, a
handwritten Butterfly Kids wordmark and page titles, a per-page accent colour (violet on
Projects), small uppercase eyebrows, and translucent cards with thin borders. Colours and
fonts that Streamlit can theme live in .streamlit/config.toml; this module adds the rest.
"""

from __future__ import annotations

import random
from html import escape

SITE_URL = "https://mahikaraj.com"
REPO_URL = "https://github.com/Mahika-raj/Agentic-Research-Assistant"

MODEL_NAMES = {
    "claude-sonnet-4-6": "Claude Sonnet 4.6",
    "claude-opus-5-5": "Claude Opus 5.5",
}

GITHUB_ICON = (
    '<svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 '
    "2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-"
    ".82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-"
    ".2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 "
    "2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 "
    "3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-"
    '3.58-8-8-8Z"/></svg>'
)


def model_name(model_id: str) -> str:
    return MODEL_NAMES.get(model_id, model_id)


def _starfield(n: int = 90, seed: int = 11) -> str:
    """A fixed, faint starfield as stacked radial gradients (no script needed)."""
    rng = random.Random(seed)
    stars = []
    for _ in range(n):
        x, y = rng.uniform(0, 100), rng.uniform(0, 100)
        size = rng.choice((1, 1, 1, 1.5, 2))
        # Most stars white; a few take the site's periwinkle.
        rgb = "176,168,230" if rng.random() < 0.18 else "255,255,255"
        alpha = rng.uniform(0.18, 0.55)
        stars.append(
            f"radial-gradient({size}px {size}px at {x:.2f}% {y:.2f}%, rgba({rgb},{alpha:.2f}) 50%, transparent 100%)"
        )
    return ", ".join(stars)


def page_css() -> str:
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Butterfly+Kids&display=swap');

:root {{
  --accent: #c88bf0;
  --accent-rgb: 200, 139, 240;
  --hand: "Butterfly Kids", cursive;
  --mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
  --ease: cubic-bezier(.16, 1, .3, 1);
}}

.stApp {{
  background-color: #0e0e0e;
  background-image: {_starfield()};
  background-attachment: fixed;
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stDecoration"] {{ display: none; }}
[data-testid="stMainBlockContainer"] {{ max-width: 1080px; padding-top: 2.2rem; padding-bottom: 4rem; }}

/* top bar: wordmark + nav, as on the site */
.mr-top {{ display: flex; justify-content: space-between; align-items: center; gap: 16px; margin-bottom: 64px; }}
.mr-mark {{
  font-family: var(--hand); font-size: 30px; line-height: 1;
  color: rgba(255,255,255,.92) !important; text-decoration: none !important;
}}
.mr-mark:hover {{ color: #fff !important; }}
.mr-nav {{ display: flex; flex-wrap: wrap; gap: 28px; }}
.mr-nav a {{
  font-family: var(--mono); font-size: 13.5px; letter-spacing: .04em;
  color: rgba(255,255,255,.8) !important; text-decoration: none !important;
  position: relative; padding: 4px 2px; transition: color .25s ease;
}}
.mr-nav a::after {{
  content: ""; position: absolute; left: 2px; right: 2px; bottom: 0; height: 1.5px;
  background: currentColor; transform: scaleX(0); transform-origin: left center; transition: transform .3s ease;
}}
.mr-nav a:hover {{ color: #fff !important; }}
.mr-nav a:hover::after {{ transform: scaleX(1); }}

/* page head */
.mr-eyebrow {{
  font-family: var(--mono); font-size: 11px; letter-spacing: .14em; text-transform: uppercase;
  color: var(--accent); margin-bottom: 12px;
}}
h1.mr-title {{
  font-family: var(--hand) !important; font-weight: 400 !important; color: #fff;
  font-size: clamp(42px, 7vw, 62px) !important; line-height: 1 !important;
  margin: 0 0 20px !important; padding: 0 !important; letter-spacing: 0 !important;
}}
.mr-lead {{ font-size: 14.5px; line-height: 1.75; color: rgba(255,255,255,.74); max-width: 70ch; margin: 0 0 18px; }}
.mr-lead strong {{ color: #fff; font-weight: 500; }}
.mr-stack {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 24px; }}
.mr-stack span {{
  font-size: 11.5px; color: rgba(255,255,255,.72);
  background: rgba(var(--accent-rgb), .11); border: 1px solid rgba(var(--accent-rgb), .26);
  border-radius: 6px; padding: 3px 9px;
}}
.mr-cta {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 44px; }}
.mr-btn {{
  display: inline-flex; align-items: center; gap: 9px;
  font-family: var(--mono); font-size: 13.5px; letter-spacing: .02em; text-decoration: none !important;
  border-radius: 10px; padding: 11px 18px;
  transition: background .18s ease, border-color .18s ease, color .18s ease, transform .14s ease;
}}
.mr-btn svg {{ width: 15px; height: 15px; }}
.mr-btn .arrow {{ transition: transform .2s ease; }}
.mr-btn:hover {{ transform: translateY(-1px); }}
.mr-btn:hover .arrow {{ transform: translateX(3px); }}
.mr-btn.primary {{ color: #17111d !important; background: var(--accent); border: 1px solid var(--accent); }}
.mr-btn.primary:hover {{ background: #d5a2f5; }}
.mr-btn.ghost {{ color: rgba(255,255,255,.85) !important; border: 1px solid rgba(255,255,255,.22); }}
.mr-btn.ghost:hover {{ color: #fff !important; border-color: rgba(255,255,255,.45); }}

/* short intro under each tab */
.mr-intro {{ font-size: 13.5px; line-height: 1.7; color: rgba(255,255,255,.62); max-width: 76ch; margin: 4px 0 18px; }}

/* tabs: spaced like the site's nav links, muted until hovered or selected */
[data-testid="stTabs"] [role="tablist"] {{
  gap: clamp(18px, 3.2vw, 36px); flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none;
  border-bottom: 1px solid rgba(255,255,255,.1); margin-bottom: 8px;
}}
[data-testid="stTab"] {{ padding: 12px 2px 14px !important; }}
[data-testid="stTab"] p {{
  font-size: 15px !important; letter-spacing: .04em; color: rgba(255,255,255,.6);
  transition: color .25s ease;
}}
[data-testid="stTab"]:hover p {{ color: #fff; }}
[data-testid="stTab"][aria-selected="true"] p {{ color: #fff; font-weight: 500; }}

/* headings */
h2, h3 {{ font-weight: 600 !important; letter-spacing: -.01em; }}
h2 {{ font-size: 22px !important; }}
h3 {{ font-size: 18px !important; margin-top: 18px !important; }}

/* metrics as the site's translucent cards */
[data-testid="stMetric"] {{
  background: rgba(255,255,255,.035); border: 1px solid rgba(255,255,255,.11);
  border-radius: 15px; padding: 16px 18px; transition: border-color .3s ease, background .3s ease;
}}
[data-testid="stMetric"]:hover {{ background: rgba(255,255,255,.055); border-color: rgba(var(--accent-rgb), .42); }}
[data-testid="stMetricLabel"] p {{
  font-size: 10.5px !important; letter-spacing: .12em; text-transform: uppercase; color: rgba(255,255,255,.55);
}}
[data-testid="stMetricValue"] {{ font-size: 24px !important; font-weight: 600; }}

/* expanders */
[data-testid="stExpander"] details {{ background: rgba(255,255,255,.025); border-radius: 12px; }}

/* primary buttons: dark text on the accent, like the site's primary button. Disabled stays
   visible as an outline, so the button never disappears into the page. */
[data-testid="stBaseButton-primary"] {{ min-width: 120px; padding: 10px 26px !important; font-weight: 600; }}
[data-testid="stBaseButton-primary"]:not(:disabled) {{ background: var(--accent) !important; border-color: var(--accent) !important; }}
[data-testid="stBaseButton-primary"]:not(:disabled) p {{ color: #17111d !important; font-weight: 600; }}
[data-testid="stBaseButton-primary"]:not(:disabled):hover {{ background: #d5a2f5 !important; }}
[data-testid="stBaseButton-primary"]:disabled {{
  background: transparent !important; border: 1px solid rgba(var(--accent-rgb), .4) !important; cursor: not-allowed;
}}
[data-testid="stBaseButton-primary"]:disabled p {{ color: rgba(255,255,255,.55) !important; }}

.mr-foot {{
  margin-top: 72px; padding-top: 22px; border-top: 1px solid rgba(255,255,255,.08);
  text-align: center; font-size: 11px; letter-spacing: .05em; color: rgba(255,255,255,.45);
}}
.mr-foot a {{ color: rgba(255,255,255,.62) !important; text-decoration: none !important; }}
.mr-foot a:hover {{ color: #fff !important; }}

a:focus-visible, button:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 3px; border-radius: 4px; }}

@media (max-width: 640px) {{
  .mr-top {{ margin-bottom: 40px; }}
  .mr-nav {{ gap: 16px; }}
  [data-testid="stTab"] p {{ font-size: 13.5px !important; }}
}}
@media (prefers-reduced-motion: reduce) {{
  .mr-nav a, .mr-nav a::after, .mr-btn, .mr-btn .arrow, [data-testid="stMetric"], [data-testid="stTab"] p {{ transition: none; }}
  .mr-btn:hover {{ transform: none; }}
}}
</style>
"""


def header_html(writer_model: str, checker_model: str) -> str:
    """Top bar, title, one-paragraph description, stack chips and links.

    Written without indentation or blank lines so Markdown passes it through as HTML.
    """
    writer, checker = escape(model_name(writer_model)), escape(model_name(checker_model))
    stack = ["Python", "Claude API", "Qdrant", "BM25", "fastembed", "Pydantic", "asyncio", "Streamlit"]
    return "".join(
        [
            '<div class="mr-top">',
            f'<a class="mr-mark" href="{SITE_URL}" target="_blank" rel="noopener">Mahika Raj</a>',
            '<nav class="mr-nav" aria-label="Site">',
            f'<a href="{SITE_URL}/projects.html" target="_blank" rel="noopener">Projects</a>',
            f'<a href="{SITE_URL}/research.html" target="_blank" rel="noopener">Research</a>',
            f'<a href="{REPO_URL}" target="_blank" rel="noopener">GitHub</a>',
            "</nav></div>",
            '<div class="mr-eyebrow">Project · live demo</div>',
            '<h1 class="mr-title">Agentic Research Assistant</h1>',
            '<p class="mr-lead">Ask a question about 100 recent arXiv machine-learning papers. ',
            f"<strong>{writer}</strong> searches them with hybrid retrieval and writes an answer that cites a paper ",
            f"for every claim. A separate verifier on <strong>{checker}</strong> then checks each claim against the ",
            "paper it cites and rewrites anything it cannot support.</p>",
            '<div class="mr-stack">' + "".join(f"<span>{s}</span>" for s in stack) + "</div>",
            '<div class="mr-cta">',
            f'<a class="mr-btn primary" href="{REPO_URL}" target="_blank" rel="noopener">{GITHUB_ICON} '
            'View the code <span class="arrow">&rarr;</span></a>',
            f'<a class="mr-btn ghost" href="{SITE_URL}" target="_blank" rel="noopener">mahikaraj.com '
            '<span class="arrow">&rarr;</span></a>',
            "</div>",
        ]
    )


def intro_html(text: str) -> str:
    return f'<p class="mr-intro">{text}</p>'


def footer_html() -> str:
    return (
        '<div class="mr-foot">&copy; 2026 Mahika Raj &middot; '
        f'<a href="{REPO_URL}" target="_blank" rel="noopener">source on GitHub</a> &middot; '
        f'<a href="{SITE_URL}" target="_blank" rel="noopener">mahikaraj.com</a></div>'
    )
