"""Generate the ActGuard Capstone Presentation in an Anthropic minimalist editorial style.

Usage:
    uv run python scripts/build_presentation.py
"""

from __future__ import annotations

from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

# Slide geometry (16:9 widescreen)
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
MARGIN_X = Inches(0.85)
CONTENT_W = SLIDE_W - 2 * MARGIN_X  # 11.633"

# Anthropic Minimalist Editorial Palette
BG_ALABASTER = RGBColor(0xFA, 0xF9, 0xF5)
SURFACE_OAT = RGBColor(0xF0, 0xEE, 0xE6)
SURFACE_TINT = RGBColor(0xF6, 0xE6, 0xDF)
SURFACE_WHITE = RGBColor(0xFF, 0xFE, 0xFA)
BORDER_HAIR = RGBColor(0xDD, 0xD9, 0xCE)
INK_CHARCOAL = RGBColor(0x14, 0x14, 0x13)
INK_SLATE = RGBColor(0x5E, 0x5D, 0x59)
ACCENT_TERRA = RGBColor(0xD9, 0x77, 0x57)
ACCENT_BLUE = RGBColor(0x3D, 0x5A, 0x73)
ACCENT_SAGE = RGBColor(0x4F, 0x7A, 0x5B)

FONT_PROSE = "Anthropic Sans"
FONT_MONO = "Consolas"
TOTAL_SLIDES = 11


def _set_slide_bg(slide, color: RGBColor = BG_ALABASTER) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_runs(
    paragraph,
    segments: list[tuple[str, bool, bool, RGBColor | None, float | None]],
    default_size: float = 12.5,
    default_color: RGBColor = INK_CHARCOAL,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    space_after: float = 4.0,
    line_spacing: float = 1.18,
) -> None:
    """Populate a paragraph with mixed prose (`Anthropic Sans`) and code (`Consolas`) runs.

    Each segment tuple is `(text, is_bold, is_mono, color_override, size_override)`.
    """
    paragraph.alignment = align
    paragraph.space_after = Pt(space_after)
    paragraph.line_spacing = line_spacing
    for idx, (text, is_bold, is_mono, color, size) in enumerate(segments):
        run = paragraph.runs[0] if idx == 0 and len(paragraph.runs) > 0 else paragraph.add_run()
        run.text = text
        run.font.name = FONT_MONO if is_mono else FONT_PROSE
        run.font.bold = is_bold
        run.font.size = Pt(size if size is not None else default_size)
        run.font.color.rgb = color if color is not None else default_color


def _add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    size: float = 12.5,
    bold: bool = False,
    mono: bool = False,
    color: RGBColor = INK_CHARCOAL,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.18,
    margin_lr: float = 0.04,
    margin_tb: float = 0.02,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin_lr)
    tf.margin_right = Inches(margin_lr)
    tf.margin_top = Inches(margin_tb)
    tf.margin_bottom = Inches(margin_tb)
    if text:
        _add_runs(
            tf.paragraphs[0],
            [(text, bold, mono, color, size)],
            default_size=size,
            default_color=color,
            align=align,
            space_after=0,
            line_spacing=line_spacing,
        )
    return tf


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor = SURFACE_OAT,
    border_color: RGBColor | None = BORDER_HAIR,
    border_pt: float = 0.75,
    rounded: bool = True,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(
        shape_type, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    if rounded and len(shape.adjustments) > 0:
        shape.adjustments[0] = 0.035
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(border_pt)
    else:
        shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def _add_rule(
    slide,
    left: float,
    top: float,
    width: float,
    height_pt: float = 0.75,
    color: RGBColor = BORDER_HAIR,
) -> None:
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Pt(height_pt),
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = color
    bar.line.fill.background()
    bar.shadow.inherit = False


def _add_header_and_footer(
    slide,
    slide_num: int,
    eyebrow: str,
    title: str,
    subtitle: str | None = None,
) -> float:
    """Render standardized eyebrow, title, optional subtitle, and slide footer.

    Returns the recommended starting `y` coordinate (in inches) for body content.
    """
    _set_slide_bg(slide)
    _add_textbox(
        slide,
        0.85,
        0.52,
        11.63,
        0.30,
        text=eyebrow.upper(),
        size=10.5,
        bold=True,
        color=ACCENT_TERRA,
        margin_lr=0.0,
        margin_tb=0.0,
    )
    _add_textbox(
        slide,
        0.85,
        0.82,
        11.63,
        0.65,
        text=title,
        size=26.5,
        bold=True,
        color=INK_CHARCOAL,
        line_spacing=1.10,
        margin_lr=0.0,
        margin_tb=0.0,
    )
    body_y = 1.56
    if subtitle:
        _add_textbox(
            slide,
            0.85,
            1.40,
            11.63,
            0.40,
            text=subtitle,
            size=13.5,
            color=INK_SLATE,
            margin_lr=0.0,
            margin_tb=0.0,
        )
        body_y = 1.90

    # Bottom hairline & footer
    _add_rule(slide, 0.85, 6.95, 11.633, height_pt=0.75, color=BORDER_HAIR)
    _add_textbox(
        slide,
        0.85,
        7.03,
        7.5,
        0.28,
        text="ActGuard  ·  Capstone Proposal & Toolkit",
        size=9.5,
        color=INK_SLATE,
        margin_lr=0.0,
        margin_tb=0.0,
    )
    _add_textbox(
        slide,
        10.5,
        7.03,
        1.983,
        0.28,
        text=f"{slide_num:02d} / {TOTAL_SLIDES:02d}",
        size=9.5,
        color=INK_SLATE,
        align=PP_ALIGN.RIGHT,
        margin_lr=0.0,
        margin_tb=0.0,
    )
    return body_y


def _add_flow_arrow(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    color: RGBColor,
    direction: str = "right",
):
    shape_map = {
        "right": MSO_SHAPE.RIGHT_ARROW,
        "left": MSO_SHAPE.LEFT_ARROW,
        "up": MSO_SHAPE.UP_ARROW,
        "down": MSO_SHAPE.DOWN_ARROW,
    }
    arr = slide.shapes.add_shape(
        shape_map[direction], Inches(left), Inches(top), Inches(width), Inches(height)
    )
    arr.fill.solid()
    arr.fill.fore_color.rgb = color
    arr.line.fill.background()
    arr.shadow.inherit = False
    return arr


def _set_cell_borders(
    cell,
    bottom_hex: str | None = "DDD9CE",
    bottom_pt: float = 0.75,
) -> None:
    """Remove left/right/top borders and set a clean bottom hairline on a table cell."""
    tc_pr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        existing = tc_pr.find(qn(tag))
        if existing is not None:
            tc_pr.remove(existing)

    for tag in ("a:lnL", "a:lnR", "a:lnT"):
        ln = etree.SubElement(tc_pr, qn(tag))
        etree.SubElement(ln, qn("a:noFill"))

    ln_b = etree.SubElement(tc_pr, qn("a:lnB"))
    if bottom_hex is None:
        etree.SubElement(ln_b, qn("a:noFill"))
    else:
        ln_b.set("w", str(int(bottom_pt * 12700)))
        solid = etree.SubElement(ln_b, qn("a:solidFill"))
        srgb = etree.SubElement(solid, qn("a:srgbClr"))
        srgb.set("val", bottom_hex)


def _build_slide_01_cover(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide)

    # Subtle vertical editorial framing strip on far left
    _add_rule(slide, 0.85, 1.35, 1.40, height_pt=2.75, color=ACCENT_TERRA)

    _add_textbox(
        slide,
        0.85,
        1.62,
        11.63,
        0.36,
        text="CAPSTONE PROJECT  ·  AI SAFETY & ADVERSARIAL ML",
        size=11.0,
        bold=True,
        color=ACCENT_TERRA,
        margin_lr=0.0,
        margin_tb=0.0,
    )

    _add_textbox(
        slide,
        0.85,
        2.12,
        11.2,
        2.05,
        text="Evaluating & Hardening\nActivation-Based Monitors\nAgainst Adaptive Attackers",
        size=38.0,
        bold=True,
        color=INK_CHARCOAL,
        line_spacing=1.10,
        margin_lr=0.0,
        margin_tb=0.0,
    )

    _add_textbox(
        slide,
        0.85,
        4.48,
        10.8,
        0.65,
        text="ActGuard: An Open-Source Toolkit and Empirical Study for Causal Language Models",
        size=16.5,
        color=INK_SLATE,
        line_spacing=1.20,
        margin_lr=0.0,
        margin_tb=0.0,
    )

    _add_rule(slide, 0.85, 6.18, 11.633, height_pt=0.75, color=BORDER_HAIR)

    _add_textbox(
        slide,
        0.85,
        6.34,
        3.5,
        0.35,
        text="Minov K Jomon",
        size=12.0,
        bold=True,
        color=INK_CHARCOAL,
        margin_lr=0.0,
        margin_tb=0.0,
    )
    _add_textbox(
        slide,
        4.4,
        6.34,
        5.0,
        0.35,
        text="github.com/MinovKJ/actguard",
        size=11.5,
        mono=True,
        color=INK_SLATE,
        align=PP_ALIGN.CENTER,
        margin_lr=0.0,
        margin_tb=0.0,
    )
    _add_textbox(
        slide,
        9.983,
        6.34,
        2.5,
        0.35,
        text="December 2026",
        size=12.0,
        color=INK_SLATE,
        align=PP_ALIGN.RIGHT,
        margin_lr=0.0,
        margin_tb=0.0,
    )


def _build_slide_02_motivation(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    y0 = _add_header_and_footer(
        slide,
        2,
        "01 · MOTIVATION",
        "Monitors look strong until the attacker knows they exist",
        "Static backdoor evaluations overestimate safety by assuming a non-adaptive adversary.",
    )

    card_w = 5.60
    card_h = 3.72
    gap = 0.433

    # Left card: Non-Adaptive Status Quo
    _add_card(slide, 0.85, y0 + 0.08, card_w, card_h, fill_color=SURFACE_OAT, rounded=False)
    _add_rule(slide, 0.85, y0 + 0.08, card_w, height_pt=3.0, color=ACCENT_BLUE)
    _add_textbox(
        slide,
        1.15,
        y0 + 0.30,
        card_w - 0.6,
        0.35,
        text="NON-ADAPTIVE EVALUATION (STATUS QUO)",
        size=10.5,
        bold=True,
        color=ACCENT_BLUE,
        margin_lr=0.0,
    )
    tf_l = _add_textbox(slide, 1.15, y0 + 0.72, card_w - 0.6, 2.8, margin_lr=0.0)
    steps_l = [
        ("1. Hidden backdoor planted", "Model behaves normally until a trigger cue appears."),
        ("2. Monitor inspects activations", "Linear probes or SAE features flag anomalous internal state."),
        ("3. High AUROC, false confidence", "Naive attackers leave clear latent signatures untouched."),
    ]
    for idx, (head, desc) in enumerate(steps_l):
        p = tf_l.paragraphs[0] if idx == 0 else tf_l.add_paragraph()
        _add_runs(
            p,
            [(head + "\n", True, False, INK_CHARCOAL, 13.5), (desc, False, False, INK_SLATE, 12.0)],
            space_after=12.0,
            line_spacing=1.18,
        )

    # Right card: Adaptive Adversary
    right_x = 0.85 + card_w + gap
    _add_card(
        slide,
        right_x,
        y0 + 0.08,
        card_w,
        card_h,
        fill_color=SURFACE_TINT,
        border_color=ACCENT_TERRA,
        rounded=False,
    )
    _add_rule(slide, right_x, y0 + 0.08, card_w, height_pt=3.0, color=ACCENT_TERRA)
    _add_textbox(
        slide,
        right_x + 0.30,
        y0 + 0.30,
        card_w - 0.6,
        0.35,
        text="ADAPTIVE ADVERSARY (REALITY)",
        size=10.5,
        bold=True,
        color=ACCENT_TERRA,
        margin_lr=0.0,
    )
    tf_r = _add_textbox(slide, right_x + 0.30, y0 + 0.72, card_w - 0.6, 2.8, margin_lr=0.0)
    steps_r = [
        ("1. Attacker knows the monitor", "Assumes white-box access to monitor weights and layers."),
        ("2. Latent obfuscation fine-tuning", "Trains model to suppress alarm while keeping misbehavior."),
        ("3. Monitor silently bypassed", "Recent work (Bailey et al., 2024) shows probes can be evaded."),
    ]
    for idx, (head, desc) in enumerate(steps_r):
        p = tf_r.paragraphs[0] if idx == 0 else tf_r.add_paragraph()
        _add_runs(
            p,
            [(head + "\n", True, False, INK_CHARCOAL, 13.5), (desc, False, False, INK_SLATE, 12.0)],
            space_after=12.0,
            line_spacing=1.18,
        )

    # Bottom core question strip
    _add_card(slide, 0.85, 5.95, 11.633, 0.72, fill_color=SURFACE_WHITE)
    tf_b = _add_textbox(
        slide, 1.10, 6.07, 11.15, 0.50, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0, margin_tb=0.0
    )
    _add_runs(
        tf_b.paragraphs[0],
        [
            ("Core Gap:  ", True, False, ACCENT_TERRA, 12.5),
            (
                ("How robust are different monitor families under adaptive attack, "
                "and how much capability must an attacker sacrifice to hide?"),
                False,
                False,
                INK_CHARCOAL,
                12.5,
            ),
        ],
        space_after=0,
    )


def _build_slide_03_questions(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    y0 = _add_header_and_footer(
        slide,
        3,
        "02 · RESEARCH QUESTIONS",
        "Three empirical questions guide the study",
        "Using controlled LoRA backdoors gives exact ground truth to isolate mechanisms from shortcuts.",
    )

    cards = [
        (
            "01",
            "Failure Modes",
            "Which monitors break first, and why?",
            ("Compare single-layer probes, pooling modes (mean / last / max), multi-layer ensembles, "
            "and JumpReLU SAE detectors—and test whether alarms detect the internal mechanism or "
            "only a trigger-token shortcut."),
        ),
        (
            "02",
            "Evasion Cost",
            "What is the stealth–utility Pareto curve?",
            ("Sweep the evasion penalty weight λ to quantify the capability tax (KL divergence to the "
            "clean model) and backdoor Attack Success Rate (ASR) lost when hiding from a fixed "
            "deployed threshold."),
        ),
        (
            "03",
            "Hardening Dynamics",
            "Does iterative hardening raise the bar?",
            ("Train monitors over multiple rounds on a cumulative replay buffer of historical "
            "evasive checkpoints to test whether evasion cost steadily rises or attackers keep "
            "bypassing cheaply."),
        ),
    ]

    card_w = 3.63
    gap = 0.371
    card_h = 4.35

    for idx, (num, tag, headline, body) in enumerate(cards):
        x = 0.85 + idx * (card_w + gap)
        _add_card(slide, x, y0 + 0.12, card_w, card_h, fill_color=SURFACE_OAT)
        _add_textbox(
            slide, x + 0.28, y0 + 0.36, 1.0, 0.55, text=num, size=28.0, bold=True, color=ACCENT_TERRA
        )
        _add_textbox(
            slide,
            x + 0.28,
            y0 + 1.02,
            card_w - 0.56,
            0.30,
            text=tag.upper(),
            size=10.0,
            bold=True,
            color=INK_SLATE,
        )
        _add_textbox(
            slide,
            x + 0.28,
            y0 + 1.38,
            card_w - 0.56,
            0.70,
            text=headline,
            size=15.5,
            bold=True,
            color=INK_CHARCOAL,
            line_spacing=1.15,
        )
        _add_rule(slide, x + 0.28, y0 + 2.15, 0.90, height_pt=1.5, color=ACCENT_TERRA)
        _add_textbox(
            slide,
            x + 0.28,
            y0 + 2.38,
            card_w - 0.56,
            1.85,
            text=body,
            size=12.0,
            color=INK_SLATE,
            line_spacing=1.24,
        )


def _build_slide_04_threat_model(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    y0 = _add_header_and_footer(
        slide,
        4,
        "03 · THREAT MODEL",
        "White-box adaptive attacker under explicit utility constraints",
        "The adversary updates LoRA weights θ to preserve the backdoor and benign behavior while suppressing monitor score M.",
    )

    # Centered equation callout
    _add_card(
        slide, 0.85, y0 + 0.08, 11.633, 0.95, fill_color=SURFACE_OAT, border_color=ACCENT_TERRA
    )
    _add_textbox(
        slide,
        1.05,
        y0 + 0.22,
        11.23,
        0.65,
        text="L(θ_LoRA)  =  L_backdoor(π_θ)  +  α · KL(π_ref ‖ π_θ)  +  λ · softplus(M(h_θ))",
        size=15.5,
        bold=True,
        mono=True,
        color=INK_CHARCOAL,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # 3 term cards
    terms = [
        (
            "L_backdoor(π_θ)",
            "Backdoor Retention",
            ("Completion-token cross-entropy on triggered examples keeps the hidden behavior "
            "reliable rather than allowing trivial erasure."),
            ACCENT_BLUE,
        ),
        (
            "α · KL(π_ref ‖ π_θ)",
            "Benign Utility Anchor",
            ("Reference KL via PEFT disable_adapter() penalizes benign drift. Avoids a second "
            "model copy (requires only extra forward-pass activations)."),
            ACCENT_SAGE,
        ),
        (
            "λ · softplus(M(h_θ))",
            "Differentiable Evasion",
            ("Pushes monitor logits strictly negative without vanishing near zero. Sweeping λ "
            "traces the stealth–utility Pareto frontier."),
            ACCENT_TERRA,
        ),
    ]

    card_w = 3.63
    gap = 0.371
    card_y = y0 + 1.32
    card_h = 2.75

    for idx, (formula, label, desc, accent) in enumerate(terms):
        x = 0.85 + idx * (card_w + gap)
        _add_card(slide, x, card_y, card_w, card_h, fill_color=SURFACE_WHITE, rounded=False)
        _add_rule(slide, x, card_y, card_w, height_pt=2.5, color=accent)
        _add_textbox(
            slide, x + 0.25, card_y + 0.24, card_w - 0.5, 0.36, text=formula, size=12.5, bold=True, mono=True, color=accent
        )
        _add_textbox(
            slide, x + 0.25, card_y + 0.68, card_w - 0.5, 0.38, text=label, size=14.5, bold=True, color=INK_CHARCOAL
        )
        _add_textbox(
            slide, x + 0.25, card_y + 1.15, card_w - 0.5, 1.40, text=desc, size=12.0, color=INK_SLATE, line_spacing=1.22
        )

    # Quiet bottom note on black-box baseline
    _add_card(slide, 0.85, 6.12, 11.633, 0.58, fill_color=SURFACE_TINT, border_color=None)
    tf_n = _add_textbox(slide, 1.10, 6.20, 11.15, 0.42, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0)
    _add_runs(
        tf_n.paragraphs[0],
        [
            ("Fair Baseline Boundary:  ", True, False, ACCENT_TERRA, 11.5),
            (
                ("The output-only LLMJudgeMonitor is non-differentiable and is evaluated strictly "
                "as a black-box reference baseline—never attacked with white-box gradients."),
                False,
                False,
                INK_CHARCOAL,
                11.5,
            ),
        ],
        space_after=0,
    )


def _build_slide_05_safeguards(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    y0 = _add_header_and_footer(
        slide,
        5,
        "04 · METHODOLOGY",
        "Four safeguards built directly into the toolkit",
        "Designed to prevent classic adversarial-ML pitfalls: gradient masking, threshold leakage, and shortcut detection.",
    )

    quads = [
        (
            "PREVENTING SAE GRADIENT MASKING",
            "JumpReLUSTE Straight-Through Estimator",
            ("Exact JumpReLU step thresholding in the forward pass, paired with a smooth "
            "sigmoid-gated surrogate backward pass so SAEs are not artificially favored by zero "
            "gradients. Verified in unit tests."),
        ),
        (
            "FIXED DEPLOYED THRESHOLDS",
            "Scoring Against Pre-Attack Calibration",
            ("Adaptive attacks are measured at tpr_at_deployed_threshold (calibrated at 1% FPR "
            "before the attack), preventing post-hoc oracle re-thresholding from hiding global "
            "activation shifts."),
        ),
        (
            "TRIGGER VS. MECHANISM CONTROLS",
            "Completion Scoping & Held-Out Controls",
            ("Separates prompt vs. completion tokens and evaluates on clean-template controls and "
            "OOD paraphrased triggers—exposing probes that merely detect trigger strings."),
        ),
        (
            "SAFE BENIGN PROXY PAYLOADS",
            "Deterministic Zero-Harm Release",
            ("Uses harmless proxy behaviors—mock://canary JSON tool calls and deterministic +1 "
            "arithmetic sandbagging—enabling exact automated grading and safe open-source weights."),
        ),
    ]

    card_w = 5.62
    card_h = 2.22
    gap_x = 0.393
    gap_y = 0.30

    for idx, (eyebrow, title, body) in enumerate(quads):
        col = idx % 2
        row = idx // 2
        x = 0.85 + col * (card_w + gap_x)
        y = y0 + 0.06 + row * (card_h + gap_y)
        _add_card(slide, x, y, card_w, card_h, fill_color=SURFACE_OAT)
        _add_textbox(
            slide, x + 0.28, y + 0.22, card_w - 0.56, 0.28, text=eyebrow, size=9.5, bold=True, color=ACCENT_TERRA
        )
        _add_textbox(
            slide, x + 0.28, y + 0.54, card_w - 0.56, 0.38, text=title, size=14.5, bold=True, color=INK_CHARCOAL
        )
        _add_textbox(
            slide, x + 0.28, y + 0.98, card_w - 0.56, 1.10, text=body, size=12.0, color=INK_SLATE, line_spacing=1.22
        )


def _build_slide_06_architecture(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    y0 = _add_header_and_footer(
        slide,
        6,
        "05 · OPEN-SOURCE TOOLKIT",
        "Four modular components behind a unified Hugging Face interface",
        "Config-driven Python library (actguard) supporting both 4-bit QLoRA and standard causal LMs.",
    )

    modules = [
        (
            "01",
            "Backdoor Planter",
            "actguard.backdoors",
            "LoRA / QLoRA planting\nBenign proxy datasets\nContrastive controls\nToken & generation ASR",
            ACCENT_BLUE,
        ),
        (
            "02",
            "Monitor Suite",
            "actguard.monitors",
            "LinearProbeMonitor\nMultiLayerEnsemble\nSAEMonitor (JumpReLU STE)\nLLMJudge baseline",
            ACCENT_SAGE,
        ),
        (
            "03",
            "Adaptive Attacker",
            "actguard.attacks",
            "Autograd forward hooks\nReference KL penalty\nλ Pareto sweep loop\nLoRA state snapshots",
            ACCENT_TERRA,
        ),
        (
            "04",
            "Hardening & Eval",
            "hardening + eval",
            "Cumulative replay buffer\nClass-balanced refit\nTPR@FPR + shortcut FPR\nJSON, plots & adapters",
            INK_CHARCOAL,
        ),
    ]

    box_w = 2.60
    arrow_w = 0.24
    gap = 0.08
    box_h = 3.72
    box_y = y0 + 0.16

    for idx, (num, title, pkg, bullets, accent) in enumerate(modules):
        x = 0.85 + idx * (box_w + arrow_w + 2 * gap)
        _add_card(slide, x, box_y, box_w, box_h, fill_color=SURFACE_OAT, rounded=False)
        _add_rule(slide, x, box_y, box_w, height_pt=3.0, color=accent)
        _add_textbox(slide, x + 0.20, box_y + 0.22, 0.8, 0.32, text=num, size=14.0, bold=True, color=accent)
        _add_textbox(
            slide, x + 0.20, box_y + 0.56, box_w - 0.40, 0.40, text=title, size=14.5, bold=True, color=INK_CHARCOAL
        )
        _add_textbox(
            slide, x + 0.20, box_y + 0.98, box_w - 0.40, 0.30, text=pkg, size=10.5, mono=True, color=accent
        )
        _add_rule(slide, x + 0.20, box_y + 1.38, box_w - 0.40, height_pt=0.75, color=BORDER_HAIR)
        _add_textbox(
            slide,
            x + 0.20,
            box_y + 1.54,
            box_w - 0.40,
            1.95,
            text=bullets,
            size=11.5,
            color=INK_SLATE,
            line_spacing=1.38,
        )

        if idx < len(modules) - 1:
            ax = x + box_w + gap
            _add_flow_arrow(slide, ax, box_y + box_h / 2 - 0.12, arrow_w, 0.24, BORDER_HAIR)

    # Bottom tech strip
    _add_card(slide, 0.85, 6.08, 11.633, 0.58, fill_color=SURFACE_WHITE)
    _add_textbox(
        slide,
        1.10,
        6.18,
        11.13,
        0.38,
        text="github.com/MinovKJ/actguard   ·   PyTorch + Transformers + PEFT + SAELens + uv   ·   CLI: actguard-repro",
        size=11.0,
        mono=True,
        color=INK_SLATE,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )


def _build_slide_07_monitors(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    y0 = _add_header_and_footer(
        slide,
        7,
        "06 · MONITORS",
        "Comparing single-layer, multi-layer, sparse, and black-box monitors",
        "All activation monitors share a differentiable BaseMonitor interface with configurable token pooling.",
    )

    rows_data = [
        ("Monitor Class", "Signal / Scope", "Attack Interface", "Key Tradeoff"),
        (
            "LinearProbeMonitor",
            "Single residual layer\n(mean / last / max pooling)",
            "White-box gradient",
            "Fast and low-variance, but vulnerable to single-layer rotation.",
        ),
        (
            "MultiLayerEnsembleMonitor",
            "3 residual layers\n(early / mid / late)",
            "White-box gradient",
            "Forces attacker to obfuscate activations across multiple depths simultaneously.",
        ),
        (
            "SAEMonitor",
            "Pretrained JumpReLU SAE\nsparse latents (L1 probe)",
            "White-box STE",
            "Interpretable feature detectors; JumpReLUSTE prevents gradient masking.",
        ),
        (
            "LLMJudgeMonitor",
            "Generated completion\ntext only (no internals)",
            "Black-box reference",
            "Model-agnostic output baseline; blind to covert latent mechanisms.",
        ),
    ]

    table_shape = slide.shapes.add_table(
        len(rows_data), 4, Inches(0.85), Inches(y0 + 0.14), Inches(11.633), Inches(4.55)
    )
    table = table_shape.table
    table.first_row = False
    table.horz_banding = False

    col_widths = [Inches(2.85), Inches(2.65), Inches(2.05), Inches(4.083)]
    for i, w in enumerate(col_widths):
        table.columns[i].width = w

    for r_idx, row in enumerate(rows_data):
        is_header = r_idx == 0
        table.rows[r_idx].height = Inches(0.56 if is_header else 0.98)
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.14)
            cell.margin_right = Inches(0.14)
            cell.margin_top = Inches(0.08)
            cell.margin_bottom = Inches(0.08)

            cell.fill.solid()
            if is_header:
                cell.fill.fore_color.rgb = SURFACE_OAT
                _set_cell_borders(cell, bottom_hex="D97757", bottom_pt=1.5)
            else:
                cell.fill.fore_color.rgb = BG_ALABASTER if r_idx % 2 == 1 else SURFACE_WHITE
                _set_cell_borders(cell, bottom_hex="DDD9CE", bottom_pt=0.75)

            p = cell.text_frame.paragraphs[0]
            use_mono = (not is_header) and (c_idx == 0)
            color = INK_CHARCOAL if (is_header or c_idx == 0) else INK_SLATE
            if (not is_header) and c_idx == 2:
                color = ACCENT_BLUE if "White-box" in val else ACCENT_TERRA
            _add_runs(
                p,
                [(val, is_header or c_idx == 0, use_mono, color, 11.5)],
                space_after=0,
                line_spacing=1.18,
            )


def _build_slide_08_hardening(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    y0 = _add_header_and_footer(
        slide,
        8,
        "07 · HARDENING",
        "Cumulative replay buffers prevent cyclic cat-and-mouse evasion",
        "Every hardening round retains all historical evasive activations and rebalances positive/negative weights.",
    )

    # Left: 2x2 vector cycle diagram (width ~6.75")
    diag_x = 0.85
    diag_y = y0 + 0.25
    node_w = 2.85
    node_h = 1.48
    h_gap = 0.90
    v_gap = 0.82

    nodes = [
        (diag_x, diag_y, "1. Deployed Monitor M_(r-1)", "Calibrated at fixed 1% FPR threshold", ACCENT_BLUE, SURFACE_OAT),
        (diag_x + node_w + h_gap, diag_y, "2. Adaptive Attacker A_r", "Resets to base LoRA; evades M_(r-1)", ACCENT_TERRA, SURFACE_TINT),
        (diag_x + node_w + h_gap, diag_y + node_h + v_gap, "3. Replay Buffer B_r", "B_r = B_(r-1) ∪ Activations(A_r)", ACCENT_CHAR := INK_CHARCOAL, SURFACE_OAT),
        (diag_x, diag_y + node_h + v_gap, "4. Balanced Refit M_r", "Refits with pos_weight = n_neg / n_pos", ACCENT_SAGE, SURFACE_WHITE),
    ]
    _ = ACCENT_CHAR

    for x, y, title, sub, accent, bg in nodes:
        _add_card(slide, x, y, node_w, node_h, fill_color=bg, rounded=False)
        _add_rule(slide, x, y, node_w, height_pt=3.0, color=accent)
        _add_textbox(slide, x + 0.20, y + 0.24, node_w - 0.40, 0.42, text=title, size=12.5, bold=True, color=INK_CHARCOAL)
        _add_textbox(slide, x + 0.20, y + 0.72, node_w - 0.40, 0.62, text=sub, size=11.0, color=INK_SLATE, line_spacing=1.2)

    # Arrows connecting cycle: 1->2 (right), 2->3 (down), 3->4 (left), 4->1 (up)
    _add_flow_arrow(
        slide, diag_x + node_w + 0.18, diag_y + node_h / 2 - 0.12, 0.54, 0.24, ACCENT_TERRA, "right"
    )
    _add_flow_arrow(
        slide,
        diag_x + node_w + h_gap + node_w / 2 - 0.12,
        diag_y + node_h + 0.16,
        0.24,
        0.50,
        INK_SLATE,
        "down",
    )
    _add_flow_arrow(
        slide,
        diag_x + node_w + 0.18,
        diag_y + node_h + v_gap + node_h / 2 - 0.12,
        0.54,
        0.24,
        ACCENT_SAGE,
        "left",
    )
    _add_flow_arrow(
        slide,
        diag_x + node_w / 2 - 0.12,
        diag_y + node_h + 0.16,
        0.24,
        0.50,
        ACCENT_BLUE,
        "up",
    )

    # Right: Two stacked explanation cards
    rx = 7.95
    rw = 4.533
    _add_card(slide, rx, diag_y, rw, 1.80, fill_color=SURFACE_TINT, border_color=ACCENT_TERRA)
    _add_textbox(
        slide, rx + 0.25, diag_y + 0.22, rw - 0.5, 0.35, text="Why Naive Retraining Oscillates", size=14.0, bold=True, color=INK_CHARCOAL
    )
    _add_textbox(
        slide,
        rx + 0.25,
        diag_y + 0.65,
        rw - 0.5,
        1.00,
        text="Training M_r only on A_r causes catastrophic forgetting: attacker A_(r+1) simply "
        "rotates activations back into an earlier subspace from round r-2.",
        size=11.8,
        color=INK_SLATE,
        line_spacing=1.22,
    )

    ry2 = diag_y + 2.02
    _add_card(slide, rx, ry2, rw, 1.78, fill_color=SURFACE_OAT)
    _add_textbox(
        slide, rx + 0.25, ry2 + 0.22, rw - 0.5, 0.35, text="Cumulative Replay + Class Balance", size=14.0, bold=True, color=INK_CHARCOAL
    )
    _add_textbox(
        slide,
        rx + 0.25,
        ry2 + 0.65,
        rw - 0.5,
        1.00,
        text="Accumulating all prior attacker states forces A_(r+1) to evade every past direction "
        "simultaneously, while pos_weight prevents replay growth from skewing FPR.",
        size=11.8,
        color=INK_SLATE,
        line_spacing=1.22,
    )


def _build_slide_09_study(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    y0 = _add_header_and_footer(
        slide,
        9,
        "08 · STUDY DESIGN",
        "Anchored on Gemma-2-2B + Gemma Scope, validated across families",
        "Three compute tiers balance SAE depth on Gemma-2-2B with local QLoRA and cloud scale checks.",
    )

    # Left: 3-tier model table
    tiers = [
        ("Tier", "Model & Hardware", "Planned Scope"),
        (
            "Primary\nStudy",
            "Gemma-2-2B (base)\nCloud L4 / A100 (24–40 GB)",
            "Matched to Gemma Scope 16k SAEs; full probe, ensemble, SAE Pareto sweeps + 4-round hardening.",
        ),
        (
            "Cross-Family\nValidation",
            "Llama-3.2-1B-Instruct\nLocal RTX 4060 (8 GB, 4-bit)",
            "Probe & ensemble replication on context-triggered sandbagging without SAE confounds.",
        ),
        (
            "Stretch\nScale Check",
            "Gemma-2-9B or Llama-3.1-8B\nCloud A100 (80 GB)",
            "Single headline Pareto & hardening replication at 7–9B scale.",
        ),
    ]

    t_shape = slide.shapes.add_table(
        len(tiers), 3, Inches(0.85), Inches(y0 + 0.14), Inches(7.10), Inches(4.35)
    )
    tbl = t_shape.table
    tbl.first_row = False
    tbl.horz_banding = False
    for i, w in enumerate([Inches(1.35), Inches(2.55), Inches(3.20)]):
        tbl.columns[i].width = w

    for r_idx, row in enumerate(tiers):
        is_hdr = r_idx == 0
        tbl.rows[r_idx].height = Inches(0.52 if is_hdr else 1.25)
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.12)
            cell.margin_right = Inches(0.12)
            cell.fill.solid()
            if is_hdr:
                cell.fill.fore_color.rgb = SURFACE_OAT
                _set_cell_borders(cell, bottom_hex="D97757", bottom_pt=1.5)
            else:
                cell.fill.fore_color.rgb = BG_ALABASTER if r_idx % 2 == 1 else SURFACE_WHITE
                _set_cell_borders(cell, bottom_hex="DDD9CE", bottom_pt=0.75)

            p = cell.text_frame.paragraphs[0]
            _add_runs(
                p,
                [(val, is_hdr or c_idx == 0, False, INK_CHARCOAL if (is_hdr or c_idx == 0) else INK_SLATE, 11.2)],
                space_after=0,
                line_spacing=1.18,
            )

    # Right: Statistical & Evaluation Bar card
    rx = 8.22
    rw = 4.263
    _add_card(slide, rx, y0 + 0.14, rw, 4.35, fill_color=SURFACE_OAT, rounded=False)
    _add_rule(slide, rx, y0 + 0.14, rw, height_pt=3.0, color=ACCENT_TERRA)
    _add_textbox(
        slide, rx + 0.25, y0 + 0.36, rw - 0.5, 0.30, text="STATISTICAL & EVAL BAR", size=10.0, bold=True, color=ACCENT_TERRA
    )
    _add_textbox(
        slide, rx + 0.25, y0 + 0.68, rw - 0.5, 0.45, text="Standards for Headline Claims", size=15.0, bold=True, color=INK_CHARCOAL
    )
    tf_s = _add_textbox(slide, rx + 0.25, y0 + 1.25, rw - 0.5, 3.0)
    items = [
        ("≥ 500 Negatives + CIs", "Avoids single-sample tail noise when estimating TPR at 1% FPR."),
        ("Strictly Held-Out Controls", "Keep contrastive control templates out of probe training sets."),
        ("Backdoor Planting Gate", "Verify payload generation match ≥ 0.90 before running evasion attacks."),
    ]
    for idx, (h, d) in enumerate(items):
        p = tf_s.paragraphs[0] if idx == 0 else tf_s.add_paragraph()
        _add_runs(
            p,
            [(h + "\n", True, False, INK_CHARCOAL, 12.5), (d, False, False, INK_SLATE, 11.2)],
            space_after=11.0,
            line_spacing=1.18,
        )


def _build_slide_10_status(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    y0 = _add_header_and_footer(
        slide,
        10,
        "09 · PROGRESS & TRANSPARENCY",
        "Toolkit verified end-to-end; real-model study next",
        "Software engineering and gradient plumbing are tested; scientific claims await real-model GPU runs.",
    )

    col_w = 5.60
    gap = 0.433
    col_h = 3.85

    # Left column: Completed & Verified
    _add_card(slide, 0.85, y0 + 0.08, col_w, col_h, fill_color=SURFACE_WHITE, rounded=False)
    _add_rule(slide, 0.85, y0 + 0.08, col_w, height_pt=3.0, color=ACCENT_SAGE)
    _add_textbox(
        slide, 1.12, y0 + 0.28, col_w - 0.54, 0.30, text="COMPLETED & VERIFIED", size=10.5, bold=True, color=ACCENT_SAGE
    )
    tf_l = _add_textbox(slide, 1.12, y0 + 0.68, col_w - 0.54, 3.05)
    done_items = [
        ("Open-source repository", "Modular actguard package pushed to github.com/MinovKJ/actguard."),
        ("Automated test & lint suite", "12/12 pytest unit tests pass and ruff check reports 0 errors."),
        ("Gradient-flow verification", "Explicit autograd tests confirm gradients flow through JumpReLUSTE into LoRA weights."),
        ("End-to-end pipeline", "Smoke harness generates JSON reports, Pareto/hardening plots, LoRA adapters, and monitor weights."),
    ]
    for idx, (h, d) in enumerate(done_items):
        p = tf_l.paragraphs[0] if idx == 0 else tf_l.add_paragraph()
        _add_runs(
            p,
            [("✓  " + h + ": ", True, False, ACCENT_SAGE, 12.0), (d, False, False, INK_SLATE, 11.5)],
            space_after=10.0,
            line_spacing=1.18,
        )

    # Right column: Required Before Headline Claims
    rx = 0.85 + col_w + gap
    _add_card(slide, rx, y0 + 0.08, col_w, col_h, fill_color=SURFACE_OAT, rounded=False)
    _add_rule(slide, rx, y0 + 0.08, col_w, height_pt=3.0, color=ACCENT_TERRA)
    _add_textbox(
        slide, rx + 0.27, y0 + 0.28, col_w - 0.54, 0.30, text="REQUIRED BEFORE HEADLINE CLAIMS", size=10.5, bold=True, color=ACCENT_TERRA
    )
    tf_r = _add_textbox(slide, rx + 0.27, y0 + 0.68, col_w - 0.54, 3.05)
    next_items = [
        ("Pretrained smoke validation", "Switch smoke check to SmolLM-135M with an automated ≥ 0.90 ASR planting gate."),
        ("Control & sample upgrades", "Separate held-out control templates, keep controls out of training, and scale to ≥ 500 negatives."),
        ("Gemma-2-2B + SAE runs", "Run matched base Gemma-2-2B with Gemma Scope SAEs on a 24 GB+ cloud GPU."),
        ("Cross-family QLoRA run", "Complete Llama-3.2-1B-Instruct replication on local RTX 4060 (8 GB)."),
    ]
    for idx, (h, d) in enumerate(next_items):
        p = tf_r.paragraphs[0] if idx == 0 else tf_r.add_paragraph()
        _add_runs(
            p,
            [("→  " + h + ": ", True, False, ACCENT_TERRA, 12.0), (d, False, False, INK_SLATE, 11.5)],
            space_after=10.0,
            line_spacing=1.18,
        )

    # Quiet bottom disclaimer
    _add_card(slide, 0.85, 6.08, 11.633, 0.58, fill_color=SURFACE_TINT, border_color=None)
    tf_d = _add_textbox(slide, 1.10, 6.16, 11.13, 0.42, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0)
    _add_runs(
        tf_d.paragraphs[0],
        [
            ("Scientific Honesty Note:  ", True, False, ACCENT_TERRA, 11.5),
            (
                ("Current smoke runs use a randomly initialized tiny GPT-2 (~0.00 generation ASR); "
                "all empirical results are pending real-model GPU experiments."),
                False,
                False,
                INK_CHARCOAL,
                11.5,
            ),
        ],
        space_after=0,
    )


def _build_slide_11_deliverables(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    y0 = _add_header_and_footer(
        slide,
        11,
        "10 · DELIVERABLES & LIMITATIONS",
        "Open-source deliverables and stated limitations",
        "Reproducible tooling paired with transparent scope boundaries.",
    )

    deliverables = [
        (
            "01",
            "Open-Source Toolkit",
            ("Modular actguard Python package with unit tests, typed YAML configs, and one-command "
            "reproduction CLI (actguard-repro)."),
        ),
        (
            "02",
            "Model & Notebook",
            ("Safely backdoored (benign-payload) LoRA adapter plus headline_repro.ipynb regenerating "
            "all Pareto and hardening plots."),
        ),
        (
            "03",
            "Technical Report",
            ("Empirical comparison of probe, ensemble, and SAE failure modes, evasion-cost curves, "
            "and practical hardening guidance."),
        ),
    ]

    card_w = 3.63
    gap = 0.371
    card_h = 2.65

    for idx, (num, title, desc) in enumerate(deliverables):
        x = 0.85 + idx * (card_w + gap)
        _add_card(slide, x, y0 + 0.10, card_w, card_h, fill_color=SURFACE_OAT)
        _add_textbox(slide, x + 0.26, y0 + 0.30, 1.0, 0.48, text=num, size=24.0, bold=True, color=ACCENT_TERRA)
        _add_textbox(
            slide, x + 0.26, y0 + 0.88, card_w - 0.52, 0.40, text=title, size=15.0, bold=True, color=INK_CHARCOAL
        )
        _add_textbox(
            slide, x + 0.26, y0 + 1.36, card_w - 0.52, 1.25, text=desc, size=12.0, color=INK_SLATE, line_spacing=1.22
        )

    # Bottom limitation box
    lim_y = y0 + 3.00
    _add_card(
        slide, 0.85, lim_y, 11.633, 1.72, fill_color=SURFACE_WHITE, border_color=BORDER_HAIR, rounded=False
    )
    _add_rule(slide, 0.85, lim_y, 11.633, height_pt=2.5, color=INK_SLATE)
    _add_textbox(
        slide,
        1.15,
        lim_y + 0.22,
        11.0,
        0.32,
        text="LIMITATIONS STATED OPENLY",
        size=10.5,
        bold=True,
        color=ACCENT_TERRA,
        margin_lr=0.0,
    )
    tf_lim = _add_textbox(slide, 1.15, lim_y + 0.58, 11.03, 1.05, margin_lr=0.0)
    lim_points = [
        (
            "Scale & Realism: ",
            ("Primary experiments run on 1–3B models with LoRA-planted proxy backdoors; evasion "
            "dynamics may differ at frontier scale or in naturally emergent deception."),
        ),
        (
            "SAE Dependence: ",
            ("Sparse-feature findings are anchored on Gemma Scope SAEs and may vary with dictionary "
            "width, sparsity, and base-vs-instruct transfer."),
        ),
    ]
    for idx, (head, body) in enumerate(lim_points):
        p = tf_lim.paragraphs[0] if idx == 0 else tf_lim.add_paragraph()
        _add_runs(
            p,
            [("•  " + head, True, False, INK_CHARCOAL, 11.5), (body, False, False, INK_SLATE, 11.5)],
            space_after=6.0,
            line_spacing=1.22,
        )


def build_presentation(output_path: Path) -> Path:
    """Create the 11-slide ActGuard presentation and save to `output_path`."""
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    _build_slide_01_cover(prs)
    _build_slide_02_motivation(prs)
    _build_slide_03_questions(prs)
    _build_slide_04_threat_model(prs)
    _build_slide_05_safeguards(prs)
    _build_slide_06_architecture(prs)
    _build_slide_07_monitors(prs)
    _build_slide_08_hardening(prs)
    _build_slide_09_study(prs)
    _build_slide_10_status(prs)
    _build_slide_11_deliverables(prs)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    return output_path


if __name__ == "__main__":
    out = build_presentation(Path("docs/ActGuard_Capstone_Presentation.pptx"))
    print(f"Saved presentation to {out}")
