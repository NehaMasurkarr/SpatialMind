"""Look of the demo app.

Pale drafting-film background, deep teal scene, and tape-measure yellow reserved for
measurements only.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

FONT = "Schibsted Grotesk Variable"
_FONT_FILE = Path(__file__).parent / "static" / "schibsted-grotesk-latin-wght-normal.woff2"

FORCE_LIGHT = "() => document.body.classList.remove('dark')"

_CSS = """
.gradio-container { max-width: 1320px !important; margin: 0 auto !important;
  padding: 28px 32px 48px !important; background: var(--film) !important; }
body, gradio-app { --film: #E8EEEF; --ink: #12343B; --soft: #4A666C; --rule: #C3D0D3;
  --tape: #F7C600; background: var(--film) !important; }
footer { display: none !important; }
.gradio-container, .gradio-container .main { min-width: 0 !important; width: 100% !important;
  max-width: min(1320px, 100vw) !important; box-sizing: border-box; padding-inline: 0; }
.gradio-container .html-container { padding: 0 !important; }
.gradio-container .form { background: none !important; border: 0 !important; }

#masthead h1 { font-size: 34px; font-weight: 750; letter-spacing: -0.025em; line-height: 1.1;
  color: var(--ink); margin: 0; }
#masthead p { font-size: 17px; color: var(--soft); margin: 6px 0 12px; }

#workspace { gap: 28px; align-items: flex-start; }
#controls { gap: 18px; }
#photo { border: 1px solid var(--rule) !important; border-radius: 4px !important;
  background: #fff; overflow: hidden; }
#controls label > span, #ask-row label > span { color: var(--ink) !important;
  font-weight: 600 !important; background: none !important; padding: 0 !important; }
#objects { border: 0 !important; background: none !important; padding: 0 !important; }
#objects .wrap { background: #fff !important; border-radius: 4px; }
#objects, #objects > *, #question, #question > *, #question label, #ask-row, #ask-row > * {
  background: none !important; }
#objects [data-testid=block-info], #question [data-testid=block-info] { color: var(--ink);
  font-size: 15px; font-weight: 600; margin-bottom: 8px; }
#analyze { min-height: 50px; font-size: 17px; font-weight: 650; border-radius: 4px;
  background: var(--ink); color: #fff; border: 0; }
#analyze:hover { background: #1C4A54; }
#status, #status p { color: var(--soft); font-size: 15px; line-height: 1.45; }

#viewer { gap: 0; }
#viewer .tab-container button, #viewer button[role=tab] { font-size: 16px; font-weight: 550;
  color: var(--soft); }
#viewer button[role=tab][aria-selected=true] { color: var(--ink); }
#viewer .tabitem { padding: 0 !important; border: 0 !important; }
#viewer, #scene, #scene > * { max-width: 100%; min-width: 0 !important; }
#scene, #outlines, #depth { border: 0 !important; border-radius: 4px !important;
  background: #12343B !important; overflow: hidden; min-height: 560px; padding: 0 !important; }
#outlines img, #depth img { max-height: 560px; object-fit: contain; }
#waiting { min-height: 560px; border-radius: 4px; background: #12343B; color: #fff;
  display: flex; align-items: flex-end; padding: 36px !important; }
#waiting h2 { color: #fff; font-size: 30px; font-weight: 700; letter-spacing: -0.02em;
  line-height: 1.15; margin: 0 0 8px; max-width: 16ch; }
#waiting p { color: #B9CDD1; font-size: 16px; margin: 0; max-width: 46ch; }

#answer { min-height: 0; }
#answer .reading { border-left: 6px solid var(--tape); padding: 2px 0 2px 18px; margin: 20px 0 4px;
  color: var(--ink); font-size: 22px; font-weight: 550; line-height: 1.35; max-width: 62ch; }
#answer .reading.unmeasured { border-left-color: var(--rule); }
#answer .asked { display: block; color: var(--soft); font-size: 15px; font-weight: 450;
  margin-bottom: 4px; }
#ask-row { margin-top: 18px; }
#question { border: 0 !important; background: none !important; padding: 0 !important; }
#question textarea, #question input { font-size: 18px !important; background: #fff !important; }
#question .submit-button { background: var(--ink); color: #fff; border-radius: 4px;
  font-size: 16px; font-weight: 600; min-width: 76px; height: 46px; margin-left: 8px; }
#question .submit-button:disabled { background: #8FA6AB; }
#suggestions { gap: 8px; margin-top: 10px; flex-wrap: wrap; }
#suggestions button { flex: 0 1 auto; width: auto; min-width: 0; font-size: 15px;
  font-weight: 500; background: transparent; color: var(--ink); border: 1px solid #8FA6AB;
  border-radius: 999px; padding: 7px 14px; box-shadow: none; }
#suggestions button:hover { background: #fff; }

#table table, #table tr, #table th, #table td { border: 0 !important; background: none; }
#table table { width: 100%; border-collapse: collapse; color: var(--ink); font-size: 16px;
  margin-top: 22px; }
#table th { text-align: right; font-weight: 600; color: var(--soft); padding: 8px 10px;
  border-bottom: 2px solid var(--ink) !important; }
#table td { text-align: right; padding: 9px 10px; border-bottom: 1px solid var(--rule) !important;
  font-family: inherit !important; }
#table th:first-child, #table td:first-child { text-align: left; padding-left: 0; }
#table td:first-child { font-weight: 600; white-space: nowrap; }

button:focus-visible, textarea:focus-visible, input:focus-visible {
  outline: 3px solid #2B8A9B !important; outline-offset: 2px; }
@media (max-width: 860px) {
  .gradio-container { padding: 18px 16px 36px !important; }
  .gradio-container .main { padding: 0 !important; }
  #workspace { flex-direction: column; }
  #controls, #viewer { width: 100%; min-width: 0 !important; }
  #waiting { min-height: 260px; padding: 24px !important; }
  #answer .reading { font-size: 19px; }
  #table { overflow-x: auto; }
}
"""


def css() -> str:
    """Stylesheet with the font embedded, so the app looks the same offline."""
    encoded = base64.b64encode(_FONT_FILE.read_bytes()).decode()
    face = (
        f"@font-face {{ font-family: '{FONT}'; font-weight: 400 900; font-display: swap; "
        f"src: url(data:font/woff2;base64,{encoded}) format('woff2'); }}"
    )
    return face + _CSS


def theme() -> Any:
    import gradio as gr

    return gr.themes.Base(
        font=[gr.themes.Font(FONT), gr.themes.Font("system-ui"), gr.themes.Font("sans-serif")],
        radius_size=gr.themes.sizes.radius_sm,
        neutral_hue=gr.themes.colors.slate,
    ).set(
        body_background_fill="#E8EEEF",
        body_text_color="#12343B",
        block_background_fill="transparent",
        block_border_width="0px",
        block_shadow="none",
        input_background_fill="#FFFFFF",
        input_border_color="#C3D0D3",
        input_border_width="1px",
        button_primary_background_fill="#12343B",
        button_primary_text_color="#FFFFFF",
        color_accent="#12343B",
    )
