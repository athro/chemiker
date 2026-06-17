#!/usr/bin/env python3
"""
Generate a PowerPoint (.pptx) mirror of the Beamer deck (chemiker_alpha.tex),
emulating the editorial-minimalist reference style: white background, a small-caps
"— SECTION" eyebrow above a big bold dark title, teal primary + blue secondary
accents, light-grey rounded callout panels, muted page numbers. Editable in PowerPoint.

    python scripts/build_pptx.py
"""

from datetime import date
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

HERE = Path(__file__).resolve().parent.parent / 'presentations'
FIG = HERE / 'figures'

INK = RGBColor(0x1A, 0x1C, 0x20)
BODY = RGBColor(0x30, 0x34, 0x3B)
MUTED = RGBColor(0x90, 0x97, 0xA1)
ACCENT = RGBColor(0x14, 0xB2, 0xA6)
ACCENT2 = RGBColor(0x3B, 0x5B, 0xD0)
PANEL = RGBColor(0xF1, 0xF4, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = prs.slide_width, prs.slide_height
_n = [0]


def _slide():
    _n[0] += 1
    return prs.slides.add_slide(BLANK)


def _para(tf, runs, size, align=PP_ALIGN.LEFT, space_after=6, first=False, upper=False):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space_after)
    for text, color, bold in runs:
        r = p.add_run(); r.text = text.upper() if upper else text
        r.font.size = Pt(size); r.font.color.rgb = color; r.font.bold = bold
        r.font.name = 'Calibri'
    return p


def _eyebrow(s, text):
    tb = s.shapes.add_textbox(Inches(0.6), Inches(0.42), Inches(10), Inches(0.4))
    _para(tb.text_frame, [('—   ', MUTED, True), (text, MUTED, True)], 12, first=True, upper=True)


def _pageno(s):
    tb = s.shapes.add_textbox(Inches(12.2), Inches(0.3), Inches(0.9), Inches(0.7))
    p = tb.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.RIGHT
    r = p.add_run(); r.text = f'{_n[0]:02d}'; r.font.size = Pt(24); r.font.color.rgb = MUTED


def _header(s, eyebrow, title):
    _eyebrow(s, eyebrow); _pageno(s)
    tb = s.shapes.add_textbox(Inches(0.6), Inches(0.85), Inches(12), Inches(0.9))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run(); r.text = title; r.font.size = Pt(30); r.font.bold = True; r.font.color.rgb = INK


def _body(s, top=1.9, left=0.6, width=12.1, height=None):
    height = height or (7.5 - top - 0.4)
    tb = s.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tb.text_frame.word_wrap = True
    return tb.text_frame


def _bullets(tf, items, size=18):
    for i, (txt, lvl) in enumerate(items):
        mark = '▪  ' if lvl == 0 else '–  '
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = lvl; p.space_after = Pt(8)
        r0 = p.add_run(); r0.text = mark; r0.font.color.rgb = ACCENT; r0.font.size = Pt(size - 2 * lvl); r0.font.bold = True
        r1 = p.add_run(); r1.text = txt; r1.font.color.rgb = BODY; r1.font.size = Pt(size - 2 * lvl)


def bullets_slide(eyebrow, title, items, size=18):
    s = _slide(); _header(s, eyebrow, title); _bullets(_body(s), items, size); return s


def table_slide(eyebrow, title, header, rows, intro=None, col_w=None, fontsize=14):
    s = _slide(); _header(s, eyebrow, title)
    top = 2.0
    if intro:
        tf = _body(s, top=1.85, height=0.9)
        _para(tf, [(intro, BODY, False)], 15, first=True)
        top = 2.7
    gt = s.shapes.add_table(len(rows) + 1, len(header), Inches(0.7), Inches(top),
                            W - Inches(1.4), Inches(0.42) * (len(rows) + 1)).table
    if col_w:
        for j, w in enumerate(col_w):
            gt.columns[j].width = Inches(w)
    for j, h in enumerate(header):
        c = gt.cell(0, j); c.fill.solid(); c.fill.fore_color.rgb = PANEL
        c.text = h.upper(); pp = c.text_frame.paragraphs[0]
        pp.font.size = Pt(fontsize - 2); pp.font.bold = True; pp.font.color.rgb = MUTED
    for i, row in enumerate(rows, 1):
        for j, v in enumerate(row):
            c = gt.cell(i, j); c.fill.solid(); c.fill.fore_color.rgb = WHITE
            c.text = str(v); pp = c.text_frame.paragraphs[0]
            pp.font.size = Pt(fontsize); pp.font.color.rgb = BODY
    return s


def image_slide(eyebrow, title, image, caption=None, bullets=None):
    s = _slide(); _header(s, eyebrow, title)
    if bullets:
        _bullets(_body(s, top=2.0, width=5.6), bullets, size=16)
    if (FIG / image).exists():
        s.shapes.add_picture(str(FIG / image), Inches(6.5), Inches(1.95), width=Inches(6.3))
        if caption:
            cb = s.shapes.add_textbox(Inches(6.5), Inches(6.8), Inches(6.3), Inches(0.4))
            _para(cb.text_frame, [(caption, MUTED, False)], 11, align=PP_ALIGN.CENTER, first=True, upper=True)
    return s


def panel(s, left, top, width, height, title, text):
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top),
                             Inches(width), Inches(height))
    box.fill.solid(); box.fill.fore_color.rgb = PANEL; box.line.fill.background()
    tf = box.text_frame; tf.word_wrap = True; tf.margin_left = Inches(0.25); tf.margin_top = Inches(0.15)
    _para(tf, [(title, ACCENT, True)], 16, first=True)
    _para(tf, [(text, BODY, False)], 15)


# ── Architecture diagram (native, editable shapes) ───────────────────────────
def _abox(s, x, y, w, h, title, sub=None, fill=PANEL, line=MUTED,
          title_color=BODY, bold=False, tsize=12, ssize=8):
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid(); box.fill.fore_color.rgb = fill
    if line is None:
        box.line.fill.background()
    else:
        box.line.color.rgb = line; box.line.width = Pt(0.75)
    tf = box.text_frame; tf.word_wrap = True
    tf.margin_top = Inches(0.02); tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = title; r.font.size = Pt(tsize); r.font.bold = bold; r.font.color.rgb = title_color
    if sub:
        p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
        r2 = p2.add_run(); r2.text = sub.upper(); r2.font.size = Pt(ssize); r2.font.color.rgb = MUTED
    return box


def _varrow(s, xc, y0, y1, color=MUTED):
    ar = s.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(xc - 0.045), Inches(y0),
                            Inches(0.09), Inches(y1 - y0))
    ar.fill.solid(); ar.fill.fore_color.rgb = color; ar.line.fill.background()


def _stack(s, x, w, top, items, gap=0.16):
    """Stack boxes vertically with down-arrows; items: list of dicts for _abox."""
    y = top
    centers = []
    for i, it in enumerate(items):
        h = it.pop('h', 0.55)
        if i > 0:
            _varrow(s, x + w / 2, y, y + gap, color=it.get('arrow', MUTED))
            y += gap
        it.pop('arrow', None)
        _abox(s, x, y, w, h, **it)
        centers.append((y, y + h))
        y += h
    return centers


def architecture_slide():
    s = _slide(); _header(s, 'Model architecture', 'Inside the model — a GPT-style SMILES decoder')
    # LEFT: overall stack
    lx, lw = 0.85, 3.5
    _stack(s, lx, lw, 1.95, [
        dict(title='SMILES string', sub='O=C(O)c1ccccc1', h=0.55),
        dict(title='tokenizer', sub='52-token vocab', h=0.5),
        dict(title='token emb  ⊕  positional emb', sub='52×384   |   122×384', fill=RGBColor(0xDC,0xF1,0xEF), h=0.6),
        dict(title='6 × decoder block', sub='pre-norm, causal', fill=RGBColor(0xC4,0xE9,0xE5),
             line=ACCENT, bold=True, h=0.6),
        dict(title='final LayerNorm', h=0.5),
        dict(title='LM head  →  softmax', sub='weight-tied', fill=RGBColor(0xDD,0xE3,0xF7), h=0.55),
        dict(title='next-token distribution', sub='over 52 tokens', fill=RGBColor(0xDD,0xE3,0xF7), h=0.55),
    ])
    # autoregressive feedback arrow (left side, blue dashed-ish)
    fb = s.shapes.add_shape(MSO_SHAPE.UP_ARROW, Inches(lx - 0.42), Inches(2.55),
                            Inches(0.16), Inches(3.4))
    fb.fill.solid(); fb.fill.fore_color.rgb = ACCENT2; fb.line.fill.background()
    fbt = s.shapes.add_textbox(Inches(lx - 1.05), Inches(4.0), Inches(0.7), Inches(0.7))
    _para(fbt.text_frame, [('auto-\nregressive', ACCENT2, False)], 9, align=PP_ALIGN.CENTER, first=True)

    # RIGHT: one decoder block exploded
    rx, rw = 7.4, 4.6
    cap = s.shapes.add_textbox(Inches(rx), Inches(1.7), Inches(rw), Inches(0.3))
    _para(cap.text_frame, [('one decoder block', MUTED, True)], 10, align=PP_ALIGN.CENTER, first=True, upper=True)
    _stack(s, rx, rw, 2.05, [
        dict(title='hidden state', sub='(B, T, 384)', h=0.5),
        dict(title='LayerNorm', fill=RGBColor(0xDC,0xF1,0xEF), h=0.45),
        dict(title='causal multi-head self-attention', sub='8 heads × d_k=48 · QKV · masked',
             fill=RGBColor(0xDC,0xF1,0xEF), h=0.6),
        dict(title='⊕  residual', line=ACCENT, h=0.42),
        dict(title='LayerNorm', fill=RGBColor(0xDD,0xE3,0xF7), h=0.45),
        dict(title='MLP   384 → 1536 → 384  (GELU)', fill=RGBColor(0xDD,0xE3,0xF7), h=0.5),
        dict(title='⊕  residual', line=ACCENT, h=0.42),
        dict(title='to next block', h=0.45),
    ], gap=0.12)

    # footer hyperparams
    ft = s.shapes.add_textbox(Inches(0.6), Inches(6.95), Inches(12.1), Inches(0.4))
    _para(ft.text_frame, [
        ('d_model ', MUTED, False), ('384', ACCENT, False), ('  •  ', MUTED, False),
        ('6', ACCENT, False), (' layers  •  ', MUTED, False), ('8', ACCENT, False),
        (' heads  •  FFN ', MUTED, False), ('1536', ACCENT, False), ('  •  context ', MUTED, False),
        ('122', ACCENT, False), ('  •  vocab ', MUTED, False), ('52', ACCENT, False),
        ('  •  ', MUTED, False), ('~10.8M', ACCENT, False),
        (' params  •  next-token cross-entropy', MUTED, False),
    ], 12, align=PP_ALIGN.CENTER, first=True)
    return s


# ── Title slide ───────────────────────────────────────────────────────────────
_slide()
s = prs.slides[-1]
tb = s.shapes.add_textbox(Inches(0.7), Inches(2.3), Inches(12), Inches(3))
tf = tb.text_frame
_para(tf, [('—   ', MUTED, True), ('Generative AI for molecular design', MUTED, True)], 13, first=True, upper=True)
_para(tf, [('Chemiker', INK, True)], 44, space_after=2)
_para(tf, [('Learn  →  constrain  →  home', ACCENT, False)], 22, space_after=10)
_para(tf, [(f'v0.1.0-alpha     •     {date.today().isoformat()}', MUTED, False)], 15)

# ── Content slides (mirror the Beamer deck) ──────────────────────────────────
bullets_slide('The vision', 'Designing molecules with generative AI', [
    ('A generative model should learn the language of chemistry, then be steered to what we want.', 0),
    ('Learn a general model of valid, diverse molecules.', 0),
    ('Constrain it toward properties (e.g. non-toxicity) with reinforcement learning.', 0),
    ('Home it onto a target chemical space from a small reference set.', 0),
])
s = prs.slides[-1]
panel(s, 0.6, 5.6, 12.1, 1.3, 'Key principle',
      'Constraints are not baked into pre-training — the base model stays general, '
      'so we can re-target chemistry without retraining it.')

# pipeline
s = _slide(); _header(s, 'The vision', 'A three-stage pipeline')
stages = [('Stage 1', 'Generic chemical\nlanguage model', 'BROAD, UNFILTERED'),
          ('Stage 2', 'Constraints &\nobjectives via RL', 'MULTI-OBJECTIVE'),
          ('Stage 3', 'RAG homing onto\na small dataset', 'RE-TARGETABLE')]
bw, bh, gap, x0, y0 = 3.6, 2.0, 0.55, 0.8, 2.9
for k, (hd, bd, lab) in enumerate(stages):
    x = x0 + (bw + gap) * k
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y0), Inches(bw), Inches(bh))
    box.fill.solid(); box.fill.fore_color.rgb = PANEL; box.line.color.rgb = MUTED; box.line.width = Pt(0.75)
    tf = box.text_frame; tf.word_wrap = True
    _para(tf, [(hd, ACCENT, True)], 19, align=PP_ALIGN.CENTER, first=True)
    _para(tf, [(bd, BODY, False)], 15, align=PP_ALIGN.CENTER)
    _para(tf, [(lab, MUTED, True)], 10, align=PP_ALIGN.CENTER)
    if k < 2:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + bw + 0.04), Inches(y0 + 0.8),
                                Inches(gap - 0.08), Inches(0.45))
        ar.fill.solid(); ar.fill.fore_color.rgb = ACCENT; ar.line.fill.background()
cap = s.shapes.add_textbox(Inches(0.8), Inches(5.5), Inches(11.7), Inches(0.5))
_para(cap.text_frame, [('GPT-style SMILES transformer  →  REINVENT-style RL  →  retrieval-augmented homing.',
                        MUTED, False)], 14, first=True)

image_slide('The three stages', 'Stage 1 — generic chemical language model', 'fig_stage1_loss.png',
            caption='14 streaming rounds on PubChem (121M) · val loss 0.734 → 0.632',
            bullets=[('Autoregressive SMILES transformer (10.7M params).', 0),
                     ('Trained unfiltered — no drug-like bias (lipids, dyes, …).', 0),
                     ('Streaming resampled training + a byte-offset index', 0),
                     ('(~13× faster, exactly uniform) → scales to huge files.', 1),
                     ('Validity 98.7% · uniqueness / novelty 100% · mean MW 405.', 0)])

# architecture diagram
architecture_slide()

image_slide('The three stages', 'Stage 2 — constraints & objectives via RL', 'fig_stage2.png',
            caption='before (grey) vs after (teal); ▼ lower is better',
            bullets=[('REINVENT-style policy gradient: reward = hard constraints', 0),
                     ('× weighted objective desirabilities (RDKit / Jaqpot / RAG).', 1),
                     ('Example: non-toxicity — minimise predicted skin reaction', 0),
                     ('+ carcinogenicity (Jaqpot, DoA-gated); keep QED / SA sane.', 1),
                     ('150 RL steps from the Stage-1 base: toxicity ↓, reward ↑.', 0)])

table_slide('The three stages', 'Key design decisions',
            ['decision', 'choice / rationale'],
            [['Toolkit', 'RDKit (canonical SMILES, QSAR featuriser, QED/SA); OpenBabel only as optional pre-filter'],
             ['Pre-training data', 'Unfiltered (generic), charges kept, salts stripped'],
             ['Large-file training', 'Streaming resampled rounds + byte-offset index (uniform, fast)'],
             ['RL', 'REINVENT-style; prior anchoring prevents collapse / forgetting'],
             ['QSAR oracles', 'Jaqpot, optional (offline ONNX, disk-cached); RDKit oracle is default'],
             ['Applicability domain', 'Soft AD weighting (not a hard 0/1 gate)'],
             ['Config', 'Pydantic + editable YAML']],
            col_w=[2.7, 9.7], fontsize=12)

bullets_slide('The three stages', 'Stage 3 — RAG homing (re-target without retraining)', [
    ('Add a RAG objective: top-k Tanimoto similarity to a small reference set.', 0),
    ('Run from the Stage-2 checkpoint: RL prior anchors to the constrained model;', 0),
    ('Stage-2 objectives are inherited (reduced weight).', 1),
    ('⇒ Constraints preserved; re-home onto a new dataset by swapping the reference.', 0),
    ('Baseline for comparison: generation-time filtering (no training).', 0),
])

image_slide('Real-world example: bee-safe agrochemicals',
            'Bee-safe agrochemicals — a real dataset', 'ref_beesafe.png',
            caption='reference bee-safe agrochemicals',
            bullets=[('ApisTox: 1,035 agrochemicals (pesticides, herbicides, fungicides).', 0),
                     ('Binary honey-bee (Apis mellifera) toxicity label:', 0),
                     ('739 non-toxic vs 296 toxic.', 1),
                     ('General, non-drug chemistry — an ecotoxicity endpoint.', 0),
                     ('Bee-safe set → RAG + scaffold reference.', 0)])

# bee-safe (Stage-3 chart + generated molecules)
s = _slide(); _header(s, 'Real-world example: bee-safe agrochemicals',
                      'Bee-safe agrochemicals — Stage 3 (RAG + scaffold homing)')
_para(_body(s, top=1.9, width=6.2, height=0.5),
      [('Homing onto bee-safe chemistry by similarity and shared scaffolds:', BODY, False)], 14, first=True)
if (FIG / 'fig_stage3.png').exists():
    s.shapes.add_picture(str(FIG / 'fig_stage3.png'), Inches(0.45), Inches(2.45), width=Inches(6.3))
    cb = s.shapes.add_textbox(Inches(0.45), Inches(5.95), Inches(6.3), Inches(0.4))
    _para(cb.text_frame, [('before (grey) vs after (teal); higher is better', MUTED, False)], 11,
          align=PP_ALIGN.CENTER, first=True, upper=True)
_para(_body(s, top=6.45, left=0.45, width=6.3, height=0.9),
      [('Auto-scaffold match 0.32 → 0.75 gave the strongest signal — scaffolds give the RL '
        'a stronger gradient than whole-molecule similarity.', MUTED, False)], 12, first=True)
if (FIG / 'gen_beesafe.png').exists():
    s.shapes.add_picture(str(FIG / 'gen_beesafe.png'), Inches(7.1), Inches(2.0), width=Inches(5.8))
    cb = s.shapes.add_textbox(Inches(7.1), Inches(6.75), Inches(5.8), Inches(0.4))
    _para(cb.text_frame, [('generated bee-safe candidates', MUTED, False)], 11,
          align=PP_ALIGN.CENTER, first=True, upper=True)

bullets_slide('Real-world example: bee-safe agrochemicals', 'Two ways to home: similarity and scaffolds', [
    ('RAG objective: top-k Tanimoto to the reference (fingerprint user-selectable:', 0),
    ('ECFP/FCFP, MACCS, RDKit, atom-pair, torsion).', 1),
    ('Scaffold objective: auto-extract the reference\'s common Bemis–Murcko scaffolds;', 0),
    ('reward molecules that match them (exact / generic / similarity).', 1),
    ('generate_topk: mass-sample, score by the FULL reward, keep top K.', 0),
    ('Same recipe re-targets any property — also shown on solubility and photoswitches.', 0),
])

bullets_slide('Engineering & status', 'Engineering / infrastructure', [
    ('Dataset-agnostic loaders; ZINC20/22 downloader (RDKit-clean corpora).', 0),
    ('Byte-offset index for fast uniform resampling (scales to billions).', 0),
    ('Optional Jaqpot oracle: offline ONNX, disk-cached (rate-limit-proof), soft DoA.', 0),
    ('Pydantic/YAML config; 71 passing tests; private GitHub repo.', 0),
    ('Data: PubChem (7.2 GB), ZINC20 subset (1.95M); examples AqSolDB / ApisTox / Photoswitch.', 0),
])

bullets_slide('Engineering & status', 'Status & roadmap', [
    ('Working end-to-end: all three stages; real QSAR oracle; multiple real-world examples.', 0),
    ('Next:', 0),
    ('Property classifier objectives (e.g. bee-toxic vs safe) alongside structure homing.', 1),
    ('More fingerprint / scaffold modes; pool high+low references for discriminative scaffolds.', 1),
    ('Longer sequences; overnight ZINC pre-training for a broader base.', 1),
    ('Remaining RAG modes (logit-mixing, retrieval-augmented fine-tuning).', 1),
])

# ── Closing ───────────────────────────────────────────────────────────────────
_slide()
s = prs.slides[-1]
tb = s.shapes.add_textbox(Inches(0.7), Inches(2.8), Inches(12), Inches(2.5))
tf = tb.text_frame
_para(tf, [('Learn → ', INK, True), ('constrain', ACCENT, True), (' → home.', INK, True)], 32, first=True, space_after=14)
_para(tf, [('Constraints imposed by RL and preserved across re-targeting; demonstrated on '
            'real endpoints: bee-safe agrochemicals, solubility, photoswitches.', BODY, False)], 16, space_after=18)
_para(tf, [('Thank you.', MUTED, False)], 22)

out = HERE / 'chemiker_alpha.pptx'
prs.save(str(out))
print(f'wrote {out} ({len(prs.slides._sldIdLst)} slides)')
