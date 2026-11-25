"""Build the final presentation: reports/FoodoBERT_final_slides.pptx (numbers copied from evaluation/ and reports/)."""
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
NAVY, ORANGE, GREY, LIGHT, WHITE = (RGBColor(0x14, 0x24, 0x3F), RGBColor(0xE8, 0x7A, 0x1E),
                                    RGBColor(0x55, 0x5F, 0x6E), RGBColor(0xF3, 0xF5, 0xF8), RGBColor(255, 255, 255))
GREEN, RED = RGBColor(0x2E, 0x8B, 0x57), RGBColor(0xC0, 0x39, 0x2B)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def box(slide, x, y, w, h, fill=None, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.06
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
    s.shadow.inherit = False
    return s


def text(slide, x, y, w, h, items, size=18, color=NAVY, bold=False, align=PP_ALIGN.LEFT, bullet=False, space=6):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    items = [items] if isinstance(items, str) else items
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        r = p.add_run()
        r.text = ("• " + it) if bullet else it
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, "Calibri"
    return tb


def new_slide(title, notes="", subtitle=None):
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    acc = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(1.05), prs.slide_width, Inches(0.06))
    acc.fill.solid()
    acc.fill.fore_color.rgb = ORANGE
    acc.line.fill.background()
    text(s, 0.5, 0.18, 12.3, 0.7, title, size=30, color=WHITE, bold=True)
    if subtitle:
        text(s, 0.5, 1.25, 12.3, 0.5, subtitle, size=16, color=GREY)
    s.notes_slide.notes_text_frame.text = notes
    return s


def table(slide, rows, x, y, w, h, col_w=None, size=13, hl_row=None):
    shp = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h))
    t = shp.table
    for ci in range(len(rows[0])):
        if col_w:
            t.columns[ci].width = Inches(col_w[ci])
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            c = t.cell(ri, ci)
            c.text = str(val)
            para = c.text_frame.paragraphs[0]
            para.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            f = para.runs[0].font
            f.size, f.name = Pt(size), "Calibri"
            c.fill.solid()
            if ri == 0:
                c.fill.fore_color.rgb, f.color.rgb, f.bold = NAVY, WHITE, True
            else:
                c.fill.fore_color.rgb = RGBColor(0xFD, 0xEB, 0xD6) if ri == hl_row else (LIGHT if ri % 2 else WHITE)
                f.color.rgb = NAVY
                f.bold = ri == hl_row
    return t


def chart(slide, kind, cats, series, x, y, w, h, title=None, fmt='0.00', legend=True, colors=None, ymax=None):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(12)
    if title:
        ch.has_title = True
        ch.chart_title.text_frame.text = title
        ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
        ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
    else:
        ch.has_title = False
    plot = ch.plots[0]
    plot.has_data_labels = True
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = fmt, False
    plot.data_labels.font.size = Pt(11)
    ch.category_axis.tick_labels.font.size = Pt(12)
    ch.value_axis.tick_labels.font.size = Pt(11)
    ch.value_axis.has_major_gridlines = False
    if ymax:
        ch.value_axis.maximum_scale = ymax
    ch.value_axis.minimum_scale = 0
    pal = colors or [GREY, ORANGE, NAVY, GREEN]
    for i, s in enumerate(plot.series):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = pal[i % len(pal)]
    return ch


def callout(slide, x, y, w, h, head, body, color=ORANGE):
    box(slide, x, y, w, h, fill=LIGHT)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(0.09), Inches(h))
    bar.fill.solid()
    bar.fill.fore_color.rgb = color
    bar.line.fill.background()
    text(slide, x + 0.25, y + 0.08, w - 0.4, 0.4, head, size=16, bold=True, color=color)
    text(slide, x + 0.25, y + 0.5, w - 0.4, h - 0.55, body, size=14, color=NAVY, space=3)


# ---------------------------------------------------------------- 1 title
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
a = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(3.55), Inches(2.2), Inches(0.08))
a.fill.solid()
a.fill.fore_color.rgb = ORANGE
a.line.fill.background()
text(s, 0.8, 1.7, 11.5, 1.2, "FoodoBERT", size=60, color=WHITE, bold=True)
text(s, 0.8, 2.75, 11.5, 0.8, "A recipe-adapted language model and a knowledge graph", size=26, color=WHITE)
text(s, 0.8, 3.9, 11.5, 1.6, ["Shivanshu Kumar Singh", "B.Tech Project, IIIT-Delhi",
                              "Two tracks: a recipe-specific BERT, and an ontology + knowledge graph that check it"],
     size=18, color=RGBColor(0xC9, 0xD2, 0xE0))
s.notes_slide.notes_text_frame.text = ("One-line pitch: we adapted BERT to recipes, built an ontology and knowledge graph, and "
                                       "connected them so the symbolic side can find and fix the model's mistakes.")

# ---------------------------------------------------------------- 2 problem
s = new_slide("Why recipes need their own model", "Recipes are procedural text: order, quantities and states matter.")
callout(s, 0.5, 1.5, 6.0, 2.5, "The language problem",
        ["Recipes are structured: ingredient lists plus ordered steps.",
         "Generic BERT splits food words badly and ignores step order.",
         "'Chop, then fry' is not 'fry, then chop'."])
callout(s, 6.85, 1.5, 6.0, 2.5, "The knowledge problem",
        ["A language model alone cannot say whether a recipe is vegan.",
         "Rules from an ontology can, and can flag when the model is wrong.",
         "Goal: use both, and measure each honestly."], color=NAVY)
text(s, 0.5, 4.35, 12.3, 0.5, "What we built", size=20, bold=True, color=ORANGE)
table(s, [["Track", "What", "Weeks"],
          ["A. Model", "FoodoBERT-v1: BERT continued-pretrained on 2.2M recipes; compared with BERT, RecipeBERT and CookBERT", "1-10"],
          ["B. Knowledge", "OWL ontology, a 3.4M-triple knowledge graph, SHACL rules, USDA nutrient links", "11-12"],
          ["Integration", "NER to graph pipeline, a loop where ontology rules correct the model, substitution, retrieval, demo", "13-14"]],
      0.5, 4.85, 12.3, 1.9, col_w=[2.2, 9.1, 1.0], size=14)

# ---------------------------------------------------------------- 3 data
s = new_slide("Data: RecipeNLG, cleaned and checked", "Numbers come from the Week 2-5 reports and concept_inventory_v0.md.")
for i, (big, small) in enumerate([("2.23M", "recipes"), ("19.3M", "instruction steps"), ("87K", "distinct ingredient names"),
                                  ("85", "cooking processes in 9 families")]):
    x = 0.5 + i * 3.15
    box(s, x, 1.5, 2.95, 1.7, fill=LIGHT)
    text(s, x, 1.62, 2.95, 0.9, big, size=44, bold=True, color=ORANGE, align=PP_ALIGN.CENTER)
    text(s, x, 2.55, 2.95, 0.6, small, size=16, color=NAVY, align=PP_ALIGN.CENTER)
text(s, 0.5, 3.5, 6.2, 0.4, "Pipeline", size=20, bold=True, color=ORANGE)
text(s, 0.5, 4.0, 6.2, 3.0, ["Cleaning: fraction repair, ingredient parser (name / quantity / unit / state)",
                             "Near-duplicate and exact-duplicate checks, train/val/test splits",
                             "Tokenizer study for food terms",
                             "Entity labels (frozen in Week 5): INGREDIENT, PROCESS, STATE, UTENSIL, CUISINE, FOOD_TERM"],
     size=16, bullet=True)
text(s, 7.0, 3.5, 5.8, 0.4, "Labels we use, and how reliable they are", size=20, bold=True, color=ORANGE)
table(s, [["Label set", "Origin", "Reliability"],
          ["Silver NER", "rule-based labeler", "silver vs gold micro F1 0.603"],
          ["Gold NER (1,000 sentences)", "LLM-annotated", "not human-verified"],
          ["Cuisine", "keyword heuristic", "weak, unaudited"]],
      7.0, 4.0, 5.8, 2.0, col_w=[2.1, 1.8, 1.9], size=13)

# ---------------------------------------------------------------- 4 foodobert training
s = new_slide("Track A: FoodoBERT-v1 domain-adaptive pretraining",
              "Week 8 run on the GPU server. 100% [MASK] with whole-word masking because Transformers 5.x forces it.")
for i, (big, small) in enumerate([("80.3%", "masked-word accuracy (val)"), ("2.20", "perplexity (val)"),
                                  ("0.790", "validation loss"), ("11 h 08 min", "111,430 steps, batch 32")]):
    x = 0.5 + i * 3.15
    box(s, x, 1.5, 2.95, 1.6, fill=LIGHT)
    text(s, x, 1.6, 2.95, 0.9, big, size=36 if i == 3 else 42, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    text(s, x, 2.5, 2.95, 0.6, small, size=15, color=GREY, align=PP_ALIGN.CENTER)
text(s, 0.5, 3.45, 6.0, 0.4, "Setup", size=20, bold=True, color=ORANGE)
text(s, 0.5, 3.95, 6.0, 3.0, ["Start: bert-base-uncased", "Continue masked-language-model training on 1.78M recipe documents",
                              "Structured text: title, ingredients, steps in one document",
                              "Whole-word masking, 512 tokens"], size=16, bullet=True)
text(s, 6.9, 3.45, 5.9, 0.4, "Masked-word accuracy", size=20, bold=True, color=ORANGE)
chart(s, XL_CHART_TYPE.BAR_CLUSTERED, ["BERT-base", "CookBERT", "RecipeBERT", "FoodoBERT-v1"],
      [("Top-1 accuracy", (0.1749, 0.5036, 0.5277, 0.7992))], 6.9, 3.9, 5.9, 3.0, legend=False, fmt='0.0%', ymax=1.0,
      colors=[ORANGE])
text(s, 6.9, 6.85, 5.9, 0.5, "Caveat: the test text uses FoodoBERT's own format, so this favors it.", size=12, color=RED)

# ---------------------------------------------------------------- 5 downstream comparison
s = new_slide("Track A: does domain pretraining help downstream?",
              "Honest message: the model is far better at its own masked-word task, but most downstream tasks tie.")
table(s, [["Task (test set)", "BERT-base", "RecipeBERT", "CookBERT", "FoodoBERT-v1"],
          ["NER micro F1 (full silver train, gold test)", "0.617", "0.615", "0.615", "0.612"],
          ["Cuisine accuracy (weak labels)", "0.854", "0.858", "0.867", "0.868"],
          ["Few-shot NER, 300 sentences", "0.906", "0.935", "0.945", "0.936"],
          ["Few-shot NER, 100 sentences", "0.772", "0.703", "0.815", "0.737"],
          ["Step-order probe (chance 0.5)", "0.598", "0.635", "0.631", "0.632"],
          ["Retrieval MRR, title to steps", "0.018", "0.062", "0.036", "0.106"]],
      0.5, 1.45, 12.3, 3.2, col_w=[4.7, 1.9, 1.9, 1.9, 1.9], size=14, hl_row=None)
callout(s, 0.5, 4.95, 4.0, 1.95, "Where FoodoBERT-v1 wins", ["Retrieval: 0.106 vs 0.036 (CookBERT)", "Cuisine and 300-800 sentence NER: above BERT-base, ties CookBERT"], color=GREEN)
callout(s, 4.65, 4.95, 4.0, 1.95, "Where it ties or trails", ["Full-data NER: stock BERT is slightly ahead (+0.005, significant)", "100-sentence NER: CookBERT leads"], color=RED)
callout(s, 8.8, 4.95, 4.0, 1.95, "Why NER ties", ["Silver labeler caps accuracy: silver vs gold micro F1 is only 0.603", "All four models sit at that ceiling"], color=NAVY)

# ---------------------------------------------------------------- 6 retrieval chart
s = new_slide("Retrieval and few-shot results in one view", "Retrieval is single run with bootstrap CIs; few-shot is 5-fold CV, 2 seeds.")
chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, ["title to steps", "ingredients to steps", "title to ingredients"],
      [("BERT-base", (0.018, 0.030, 0.047)), ("RecipeBERT", (0.062, 0.097, 0.104)), ("CookBERT", (0.036, 0.115, 0.064)),
       ("FoodoBERT-v1", (0.106, 0.104, 0.136))], 0.5, 1.4, 6.4, 5.4, title="Zero-shot retrieval, MRR (2,000 recipes)",
      fmt='0.00', colors=[GREY, RGBColor(0x8F, 0xA3, 0xBF), NAVY, ORANGE])
chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, ["100", "300", "800"],
      [("BERT-base", (0.772, 0.906, 0.936)), ("RecipeBERT", (0.703, 0.935, 0.965)), ("CookBERT", (0.815, 0.945, 0.966)),
       ("FoodoBERT-v1", (0.737, 0.936, 0.964))], 7.0, 1.4, 5.9, 5.4, title="Few-shot NER micro F1 by training sentences",
      fmt='0.00', colors=[GREY, RGBColor(0x8F, 0xA3, 0xBF), NAVY, ORANGE], ymax=1.0)

# ---------------------------------------------------------------- 7 week 9 / phase 3
s = new_slide("Model improvements we tested",
              "A negative result reported honestly is part of the contribution. Single seed per arm for these runs.")
table(s, [["Idea", "What we measured", "Verdict"],
          ["Contrastive multi-view training (P1)", "Val title-to-steps MRR 0.607 vs 0.145 for the plain-MLM control", "Works, but CookBERT (0.599) and BERT (0.583) gain the same"],
          ["Order-aware training (A1)", "Step-shuffle drift 0.513 vs 0.036; CaT-Bench F1 0.80 for every encoder", "Learned the trained task, no transfer"],
          ["Salience masking (A3/A4)", "A3 equals A1", "No effect"],
          ["Grounding objective (P2)", "Probe AUC 0.96-0.98 on the objective", "No downstream transfer"],
          ["Few-shot NER after contrastive", "100 sentences: 0.682 vs 0.734 MLM control", "Costs accuracy"]],
      0.5, 1.45, 12.3, 3.6, col_w=[3.5, 5.3, 3.5], size=14)
callout(s, 0.5, 5.3, 12.3, 1.6, "What we can claim from this",
        ["An order-aware embedding method that detects shuffled recipes, and an honest negative result on downstream transfer.",
         "The gain is partly circular: trained on shuffled-step negatives, measured on shuffled steps. Independent checks (CaT-Bench, MLM order test) show no gain."], color=ORANGE)

# ---------------------------------------------------------------- 8 ontology
s = new_slide("Track B: the recipe ontology (Week 11)", "Built test-first: each Week-5 competency question became a SPARQL test.")
text(s, 0.5, 1.4, 6.3, 0.4, "Design", size=20, bold=True, color=ORANGE)
text(s, 0.5, 1.9, 6.3, 3.5, ["Recipe -> IngredientSpecification -> Ingredient: quantity, unit and state belong to the recipe, not the ingredient",
                             "Property chain gives Recipe containsIngredient Ingredient",
                             "Disjoint classes, cardinality limits, inverse properties",
                             "VeganRecipe, VegetarianRecipe, GlutenFreeRecipe are defined classes: the reasoner classifies recipes",
                             "SHACL shapes catch missing or malformed data",
                             "Mappings: schema.org (14), USDA (226), FoodOn (202)"], size=15, bullet=True, space=5)
text(s, 7.1, 1.4, 5.7, 0.4, "Checks", size=20, bold=True, color=ORANGE)
table(s, [["Check", "Result"],
          ["HermiT consistency", "consistent; injected contradiction detected"],
          ["Competency questions", "37 of 37 answerable"],
          ["SHACL", "clean; 4 of 4 injected errors caught"],
          ["OOPS! pitfall scan", "no Important pitfalls"],
          ["HermiT vs rules, 100 recipes", "0 reasoner false positives"]],
      7.1, 1.9, 5.7, 3.0, col_w=[2.6, 3.1], size=13)
callout(s, 0.5, 5.3, 12.3, 1.55, "Honest limit",
        ["HermiT agrees with the rule labels on 93% (vegan), 72% (vegetarian), 100% (gluten-free) of 100 recipes.",
         "The gap comes from 17% of ingredients my keyword rules left unclassified; the reasoner will not call a recipe vegan unless every ingredient is provably non-animal."],
        color=NAVY)

# ---------------------------------------------------------------- 9 KG
s = new_slide("Track B: the knowledge graph (Week 12)", "KG is built from a 20K random-recipe sample, not the full 2.2M.")
for i, (big, small) in enumerate([("3.39M", "triples (20K recipes)"), ("27,027", "distinct ingredients"),
                                  ("37 / 37", "competency questions pass"), ("76%", "USDA link precision (38/50 audit)")]):
    x = 0.5 + i * 3.15
    box(s, x, 1.45, 2.95, 1.55, fill=LIGHT)
    text(s, x, 1.55, 2.95, 0.8, big, size=36, bold=True, color=ORANGE, align=PP_ALIGN.CENTER)
    text(s, x, 2.35, 2.95, 0.6, small, size=14, color=NAVY, align=PP_ALIGN.CENTER)
text(s, 0.5, 3.3, 6.0, 0.4, "Link prediction (MRR)", size=18, bold=True, color=ORANGE)
chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, ["contains ingredient", "dietary attribute", "uses process"],
      [("RotatE", (0.097, 0.489, 0.188)), ("ComplEx", (0.035, 0.314, 0.098)), ("Popularity baseline", (0.127, 0.906, 0.271))],
      0.5, 3.75, 7.0, 3.3, fmt='0.00', colors=[ORANGE, NAVY, GREY], ymax=1.0)
callout(s, 7.8, 3.4, 5.0, 3.5, "How to read this",
        ["Both embedding models stay below the popularity baseline: they do not beat 'predict the most common answer'.",
         "Longer training helped a lot (RotatE MRR 0.034 to 0.173).",
         "Where they help: RotatE neighbors share the ingredient's food category 32% of the time (chance 10%), so the vectors suit substitution."],
        color=NAVY)

# ---------------------------------------------------------------- 10 integration
s = new_slide("Week 13: model and graph working together", "Forward pipeline runs on 200 held-out recipes.")
steps = [("Recipe text", GREY), ("FoodoBERT NER\n(+ confidence)", ORANGE), ("Normalize and\nlink KG / USDA", NAVY), ("Populate graph\n(+ provenance)", NAVY),
         ("Rules check\n(ontology, SHACL)", RED)]
for i, (t, c) in enumerate(steps):
    x = 0.5 + i * 2.5
    b = box(s, x, 1.6, 2.2, 1.2, fill=c)
    text(s, x, 1.8, 2.2, 1.0, t, size=15, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    if i < len(steps) - 1:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.22), Inches(2.05), Inches(0.26), Inches(0.3))
        ar.fill.solid()
        ar.fill.fore_color.rgb = GREY
        ar.line.fill.background()
text(s, 0.5, 3.15, 12.3, 0.4, "Forward pipeline results (200 held-out recipes)", size=18, bold=True, color=ORANGE)
table(s, [["Triples per recipe", "Ingredient link to KG", "Ingredient link to USDA", "Process link", "Agreement with parsed ingredients (F1)"],
          ["192", "92.6%", "78.7%", "91.2%", "0.50 (rule parser, not human gold)"]],
      0.5, 3.65, 12.3, 1.0, col_w=[2.2, 2.4, 2.6, 1.7, 3.4], size=14)
callout(s, 0.5, 5.0, 6.0, 1.9, "Demo", ["FastAPI endpoints: extract, substitute, retrieve; Streamlit interface",
                                        "Latency p50: 19 ms (extract), 25 ms (retrieve); about 1 GB memory"], color=GREEN)
callout(s, 6.8, 5.0, 6.0, 1.9, "Substitution and retrieval", ["Candidates filtered by the KG: same food category and diet preserved",
                                                           "Hybrid retrieval returns the shared ingredients and processes as the explanation"], color=NAVY)

# ---------------------------------------------------------------- 11 loop
s = new_slide("The ontology corrects the model", "3 seeds, real GPU NER model, 10,000 new sentences per iteration. Constrained is ahead in all 3 seeds.")
chart(s, XL_CHART_TYPE.LINE_MARKERS, ["start", "iteration 1", "iteration 2", "iteration 3"],
      [("Rule-repaired labels", (0.6211, 0.6381, 0.6406, 0.6435)), ("Plain self-training", (0.6211, 0.6245, 0.6286, 0.6297))],
      0.5, 1.4, 7.0, 5.4, title="Gold micro F1 (mean of 3 seeds)", fmt='0.000', colors=[ORANGE, GREY])
callout(s, 7.8, 1.5, 5.0, 2.45, "The loop",
        ["Ontology rules flag impossible labels (a STATE outside the state vocabulary, a PROCESS word not in the process list).",
         "Flagged labels are repaired, then the model trains on them."], color=NAVY)
callout(s, 7.8, 4.15, 5.0, 2.7, "Result and caveat",
        ["Final F1 0.6435 vs 0.6297 (+0.014). High-confidence violations fall from about 1,080 to 18.",
         "Only 3 seeds, no significance test. The gain may come from matching the vocabulary the gold labels also follow."], color=ORANGE)

# ---------------------------------------------------------------- 12 honesty
s = new_slide("Honesty checks on the NER model", "Run on the gold set, inference only. GLUE forgetting, CKA and the Foodoscope OOD test were not run.")
table(s, [["Check", "Result"],
          ["Calibration (token-level ECE)", "0.098, no temperature scaling"],
          ["Typos in input", "F1 drops 0.052"],
          ["Punctuation removed", "F1 drops 0.035"],
          ["Error types (gold set)", "1,127 missed, 228 spurious, 178 boundary, 69 wrong type"]],
      0.5, 1.5, 7.2, 3.0, col_w=[3.0, 4.2], size=15)
callout(s, 8.0, 1.5, 4.8, 3.0, "Main finding", ["Most errors are misses (recall), not wrong types.",
                                                "The model is sensitive to small input noise."], color=NAVY)
text(s, 0.5, 4.8, 12.3, 0.4, "Limitations we state up front", size=20, bold=True, color=ORANGE)
text(s, 0.5, 5.3, 12.3, 1.9, ["Gold NER set was annotated by an LLM and not human-verified",
                              "Cuisine labels are keyword heuristics; the KG is a 20K-recipe sample",
                              "USDA link audit and loop gains rest on one reviewer and 3 seeds",
                              "FoodoBERT-v1 has no human evaluation of substitutions"], size=15, bullet=True, space=3)

# ---------------------------------------------------------------- 13 contributions
s = new_slide("Summary", "Close with: complete system, honest numbers, a clear next step.")
callout(s, 0.5, 1.5, 4.0, 3.3, "Built", ["Recipe-adapted BERT trained on 2.2M recipes", "Ontology + 3.4M-triple knowledge graph with reasoner and SHACL",
                                         "NER-to-graph pipeline, correction loop, substitution, demo"], color=GREEN)
callout(s, 4.65, 1.5, 4.0, 3.3, "Found", ["FoodoBERT-v1 wins at retrieval and its own masked-word task, ties elsewhere",
                                          "Order-aware and contrastive training did not transfer",
                                          "Ontology rules improved NER by +0.014 F1 over plain self-training"], color=ORANGE)
callout(s, 8.8, 1.5, 4.0, 3.3, "Limits", ["LLM-made gold labels, weak cuisine labels", "Embeddings below a popularity baseline",
                                          "Single-seed model comparisons"], color=RED)
text(s, 0.5, 5.1, 12.3, 0.4, "Next steps", size=20, bold=True, color=ORANGE)
text(s, 0.5, 5.6, 12.3, 1.6, ["Fair re-pretraining of all models from bert-base under identical settings",
                              "Human-verified gold labels (about 200 sentences) and external NER sets",
                              "Human review of substitutions and more seeds for the correction loop"], size=16, bullet=True, space=3)

out = ROOT / "reports/FoodoBERT_final_slides.pptx"
prs.save(out)
print(out, len(prs.slides._sldIdLst), "slides")
