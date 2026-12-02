"""Screenshot every page of the CloudGuard app and annotate each part with a numbered note."""
import json, sys, time, textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

sys.stdout.reconfigure(encoding="utf-8")
REPO = Path(r"C:\Users\anas_\Desktop\genai-project")
OUT = REPO / "docs" / "ui_guide"
RAW = Path(__file__).parent / "raw"
OUT.mkdir(parents=True, exist_ok=True); RAW.mkdir(exist_ok=True)
URL = "http://localhost:8517"
MAIN = '[data-testid="stMain"]'

# ---- annotation specs: (selector spec, note). spec kinds:
# ("css", selector, nth) | ("text", css, text) | ("union", [spec, ...]) | ("between", spec_top, spec_next)
def css(s, n=0): return ("css", s, n)
def txt(c, t): return ("text", c, t)
def uni(*a): return ("union", list(a))
def btw(a, b): return ("between", a, b)

MAINCSS = f'{MAIN} '
RADIO = MAINCSS + '[data-testid="stRadio"]'
SEL = MAINCSS + '[data-testid="stSelectbox"]'
CHK = MAINCSS + '[data-testid="stCheckbox"]'
TA = MAINCSS + '[data-testid="stTextArea"]'
UP = MAINCSS + '[data-testid="stFileUploader"]'
DL = MAINCSS + '[data-testid="stDownloadButton"]'
EXP = MAINCSS + '[data-testid="stExpander"] summary'
DF = MAINCSS + '[data-testid="stDataFrame"]'
CH = MAINCSS + '[data-testid="stVegaLiteChart"]'
MET = MAINCSS + '[data-testid="stMetric"]'
H = MAINCSS + '[data-testid="stHeading"]'
ALERT = MAINCSS + '[data-testid="stAlert"]'

SHOTS = [
 {"file": "01_overview", "title": "Overview page", "page": "Overview", "sidebar": True, "notes": [
   (css('[data-testid="stSidebar"] [data-testid="stRadio"]'), "Menu. Three scanners you can try (IAM, Real IAM, Terraform) and three pages that explain the project."),
   (css(ALERT), "Quick start: where to click first and what the verdict colours mean."),
   (uni(css(MET, 0), css(MET, 3)), "Headline scores on the synthetic IAM test set: 0.992 = best macro-F1 (3 systems tie). The naive 'flag any *' rule gets 0.685 with 43 false alarms. Last box: best Terraform score."),
   (uni(css(MET, 4), css(MET, 7)), "The same on 1,970 real GitHub policies. Much harder: best 0.775 (XGBoost trained on real), expert rules 0.753, a model trained only on synthetic data 0.750."),
   (btw(txt(H, "What the project does"), txt(H, "What is trained")), "The two inputs, the four kinds of detector, and the one fair comparison."),
   (css(DF), "Which detectors are loaded. 'Ready' = runs live on your input. 'Results recorded' = CodeBERT / LoRA numbers from the Colab GPU run."),
 ]},
 {"file": "02_iam_scanner_sample", "title": "IAM policy scanner (a dataset sample)", "page": "IAM policy scanner", "notes": [
   (css(RADIO), "Where the policy comes from: upload a .json, one of the 148 test policies, a hand-written challenge policy, or paste your own."),
   (uni(css(CHK, 0), css(SEL, 0)), "Pick a test policy. 'Show misconfigured samples first' puts the risky ones at the top of the list."),
   (css(TA), "The policy being scanned. Edit it and every detector runs again (click outside the box or press Ctrl+Enter). Statement names (Sid) are removed first."),
   (uni(css(SEL, 1), css(SEL, 2), css(CHK, 1)), "Context: who uses the policy. The MFA and guardrail rules only apply in prod, and XGBoost uses these values as features."),
   (css(CHK, 2), "Also run CodeBERT live. Greyed out on the website: the model is too big for the free server."),
   (css(".cg-banner", 0), "Overall answer of the live detectors. Red = risky, green = safe, amber = they disagree. 'First fix' = the fix for the most serious finding."),
   (css(".cg-banner", 1), "Ground truth: the dataset's real label and its injected flaws. Shown only for samples you have not edited."),
   (css(".cg-grid"), "One card per detector. 'risk score' = probability of risky. 'recorded run' = the CodeBERT / LoRA answer saved from the Colab GPU run."),
   (css(DL), "Save the whole scan (policy, context, every detector's output) as a JSON file."),
   (css(".cg-findings"), "Rule findings: severity badge, rule ID, which statement, what is wrong and how to fix it."),
   (uni(css(".cg-chip", 2), css(CH)), "XGBoost's predicted flaw tags, then the 6 features that moved its score most. Orange raises the risk, blue lowers it; bar length = contribution (log-odds)."),
   (css(EXP), "Click to open: the words the TF-IDF text model reacted to, and in which direction."),
 ]},
 {"file": "03_iam_scanner_upload", "title": "IAM policy scanner (uploading your own file)", "page": "IAM policy scanner",
  "setup": ("upload", "Upload a file", "examples/risky_policy.json"), "notes": [
   (txt(RADIO + ' label', "Upload a file"), "Choose 'Upload a file'."),
   (css(UP), "Drag a .json policy here or click Browse files. A plain policy, an AWS 'PolicyDocument' wrapper or a dataset record all work."),
   (css(TA), "Your file's policy appears here. You can still edit it and the scan updates at once."),
   (css(".cg-banner", 0), "The verdict for your file: all 3 live detectors flag it, and the first fix to make."),
   (css(".cg-grid"), "For uploads only the live detectors appear (rules, XGBoost, TF-IDF). CodeBERT and LoRA answers exist only for dataset samples."),
   (css(".cg-findings"), "Every rule that fired on your file, most serious first."),
 ]},
 {"file": "04_real_iam_scanner", "title": "Real IAM scanner", "page": "Real IAM scanner", "notes": [
   (uni(css(CHK, 0), css(SEL, 0)), "295 real test policies written by engineers on GitHub. '(flagged)' or '(clean)' = the scanner's label."),
   (css(TA), "The real policy. REF marks a Terraform variable or reference that could not be resolved."),
   (css(".cg-banner", 0), "The truth here is the tfsec wildcard rule (AVD-AWS-0057), not a human audit."),
   (css(".cg-grid"), "Expert rules, the naive wildcard rule, and XGBoost / TF-IDF trained on real policies."),
   (css(ALERT), "How many detectors flag it. Disagreement is common on real data: scores drop to about 0.75."),
   (btw(txt(H, "Rule findings"), txt(H, "What the XGBoost")), "Which wildcard rules fired, with the fix."),
   (css(CH), "The features that pushed the real-data XGBoost score. Orange = towards flagged, blue = towards clean."),
 ]},
 {"file": "05_terraform_scanner_sample", "title": "Terraform scanner (a gold test file)", "page": "Terraform scanner", "notes": [
   (css(RADIO), "Upload .tf files, pick one of the 696 gold test files, or paste your own code."),
   (css(SEL, 0), "Each entry lists the file's resource types and how many violations the real scanner found."),
   (css(TA), "The Terraform code. You can edit it; the scan runs again."),
   (css(".cg-banner", 0), "Overall answer and the most serious fix, with the resource and line."),
   (css(".cg-grid"), "The scanner's label (truth, from tfsec / Terrascan), our 36 rules, and TF-IDF's 'any violation' score."),
   (css(DL), "Save the scan as a JSON file."),
   (css(".cg-chip", 0), "The resources our parser found in the file."),
   (css(".cg-findings"), "Each finding: severity, tfsec rule ID, resource, line, fix. Most serious first."),
   (css(DF, 0), "Rule by rule: what the scanner (truth), our rules and the model said. 'not covered' = we have no hand-written check for that ID."),
   (css(EXP), "Click to open: every rule ID the model scored, and whether it passed the threshold."),
 ]},
 {"file": "06_terraform_scanner_upload", "title": "Terraform scanner (uploading your own .tf file)", "page": "Terraform scanner",
  "setup": ("upload", "Upload .tf files", "examples/insecure_example.tf"), "notes": [
   (txt(RADIO + ' label', "Upload .tf files"), "Choose 'Upload .tf files'."),
   (css(UP), "Drop one or several .tf files. Several files are scanned together as one."),
   (css(TA), "Your code (each file starts with a '# ---- filename' line when you upload several)."),
   (css(".cg-banner", 0), "The open-SSH rule (critical) comes first: findings are ranked by severity."),
   (css(".cg-findings"), "All findings on your file, most serious first, each with its line number and fix."),
 ]},
 {"file": "07_results_headline", "title": "Results page: IAM headline tab", "page": "Results: models vs rules", "tab": "IAM headline", "notes": [
   (css(MAINCSS + '[data-baseweb="tab-list"]'), "Eight tabs, one question each: headline, per flaw, unseen styles, leakage, Terraform, fine-tuning, disagreements, real data."),
   (css(CH, 0), "Each dot = a system's macro-F1 on the 148 test policies; the line = its 95% bootstrap interval. Lines that overlap = no real winner."),
   (css(DF, 0), "All metrics per system: macro-F1, precision, recall, PR-AUC, flaw-tag F1, challenge-set score."),
   (css(DF, 1), "5-fold cross-validation over all 1,000 policies (cheap models only): less dependent on one lucky split."),
   (css(CH, 1), "Precision-recall curves: how precision falls as each scoring model catches more risky policies."),
 ]},
 {"file": "08_results_per_flaw", "title": "Results page: Per flaw tab", "page": "Results: models vs rules", "tab": "Per flaw", "notes": [
   (css(CH, 0), "F1 for each of the 11 flaw types (rows) and each system (columns). Higher = better at naming that flaw."),
   (css(MAINCSS + '[data-testid="stCaptionContainer"]', 0), "Why 'no MFA' and 'guardrail conditions removed' are hard: they depend on context, not on a visible pattern."),
   (css(DF, 0), "The same numbers as a table."),
 ]},
 {"file": "09_results_unseen_styles", "title": "Results page: Unseen styles tab", "page": "Results: models vs rules", "tab": "Unseen styles", "notes": [
   (css(CH, 0), "Scores on the normal test split ..."),
   (css(CH, 1), "... and on 40 hand-written policies in styles the training data never used. The rules hold up best (0.900)."),
   (css(DF, 0), "Details per system, including false alarms on the challenge set."),
 ]},
 {"file": "10_results_leakage", "title": "Results page: Leakage tab", "page": "Results: models vs rules", "tab": "Leakage", "notes": [
   (css(CH, 0), "A model that reads only statement names scores 0.967, higher than an honest text model: the names give the label away."),
   (css(DF, 0), "The numbers behind the chart."),
   (uni(css(".cg-chip", 0), css(".cg-chip", 11)), "The most revealing name tokens, e.g. 'deletenomfa', 'putnoencryption'. That is why we remove statement names everywhere."),
 ]},
 {"file": "11_results_terraform", "title": "Results page: Terraform tab", "page": "Results: models vs rules", "tab": "Terraform", "notes": [
   (css(CH, 0), "Is anything wrong in the file? TF-IDF is best (0.941)."),
   (css(CH, 1), "Which rule IDs exactly? Our hand-written rules match the scanner best (0.948)."),
   (css(DF, 0), "All Terraform metrics per system."),
   (css(DF, 1), "F1 for each rule ID: where each detector is strong or weak."),
 ]},
 {"file": "12_results_fine_tuning", "title": "Results page: Fine-tuning tab", "page": "Results: models vs rules", "tab": "Fine-tuning", "notes": [
   (uni(css(MET, 0), css(MET, 3)), "The LLM after LoRA vs zero-shot: macro-F1 0.992 (+0.759), precision 1.000, 100% valid JSON answers."),
   (txt(MAINCSS + '[data-testid="stMarkdown"]', "Expected"), "Real answers on test policies: the expected JSON, the zero-shot answer (it flags everything), and the answer after LoRA."),
   (uni(css(CH, 0), css(CH, 2)), "Training loss per epoch for CodeBERT and LoRA. Falling loss = the model is learning the task."),
 ]},
 {"file": "13_results_disagreements", "title": "Results page: Disagreements tab", "page": "Results: models vs rules", "tab": "Disagreements", "notes": [
   (css(DF, 0), "Every test policy that at least one detector got wrong: MISSED, FALSE ALARM or correct, for each system."),
   (css(MAINCSS + '[data-testid="stCaptionContainer"]', 0), "8 of 148 test policies. Look one up in the IAM scanner to see why a detector failed."),
 ]},
 {"file": "14_results_real_data", "title": "Results page: Real data tab", "page": "Results: models vs rules", "tab": "Real data", "notes": [
   (css(CH, 0), "Macro-F1 on 295 real test policies, with 95% intervals. Trained models are slightly ahead of the rules."),
   (css(DF, 0), "Full metrics on real data, including the models trained only on synthetic data."),
   (css(DF, 1), "Policies with only fixed values vs policies with unresolved Terraform references (REF)."),
   (css(DF, 2), "5-fold cross-validation grouped by policy shape."),
   (css(DF, 3), "The same detectors on synthetic vs real data: real data is much harder."),
 ]},
 {"file": "15_method_and_limits", "title": "Method and limits page", "page": "Method and limits", "notes": [
   (btw(txt(MAINCSS + 'h3', "Data"), txt(MAINCSS + 'h3', "Steps taken")), "Where each dataset comes from and how it was split."),
   (btw(txt(MAINCSS + 'h3', "Steps taken"), txt(MAINCSS + 'h3', "The detectors")), "What we did to keep the comparison fair: Sid removal, duplicate-safe split, same metrics for all."),
   (btw(txt(MAINCSS + 'h3', "The detectors"), txt(MAINCSS + 'h3', "Limits")), "A short description of every detector."),
   (txt(MAINCSS + 'h3', "Limits"), "The limits we state openly. Show this page if asked 'how do you know it is fair?'"),
 ]},
]


def settle(page, extra=2.5):
    time.sleep(1.0)
    for _ in range(80):
        if page.locator('[data-testid="stStatusWidget"]').count() == 0:
            break
        time.sleep(0.5)
    time.sleep(extra)


def box(page, spec):
    kind = spec[0]
    if kind == "css":
        loc = page.locator(spec[1] + ":visible").nth(spec[2])
    elif kind == "text":
        loc = page.locator(spec[1] + ":visible").filter(has_text=spec[2]).first
    elif kind == "union":
        bs = [box(page, s) for s in spec[1]]
        x0 = min(b[0] for b in bs); y0 = min(b[1] for b in bs)
        x1 = max(b[0] + b[2] for b in bs); y1 = max(b[1] + b[3] for b in bs)
        return (x0, y0, x1 - x0, y1 - y0)
    elif kind == "between":
        a, b = box(page, spec[1]), box(page, spec[2])
        return (a[0], a[1], a[2], b[1] - a[1] - 10)
    bb = loc.bounding_box(timeout=8000)
    if bb is None:
        raise RuntimeError(f"no box for {spec}")
    return (bb["x"], bb["y"], bb["width"], bb["height"])


def capture(page, shot):
    page.set_viewport_size({"width": 1440, "height": 1000})
    page.locator('[data-testid="stSidebar"] label').filter(has_text=shot["page"]).first.click()
    settle(page)
    if "setup" in shot:
        _, option, file = shot["setup"]
        page.locator(RADIO + ' label').filter(has_text=option).first.click()
        settle(page, 1.5)
        page.locator(MAIN + ' input[type="file"]').set_input_files(str(REPO / file))
        settle(page)
    if "tab" in shot:
        page.get_by_role("tab", name=shot["tab"]).click()
        settle(page, 3)
    h = page.evaluate(f"() => document.querySelector('{MAIN}').scrollHeight")
    page.set_viewport_size({"width": 1440, "height": int(h) + 30})
    settle(page, 3)
    boxes = []
    for spec, note in shot["notes"]:
        try:
            boxes.append((box(page, spec), note))
        except Exception as e:
            print("  MISSING", shot["file"], note[:40], e)
    raw = RAW / f"{shot['file']}.png"
    page.screenshot(path=str(raw))
    return raw, boxes


# ------------------------------------------------------------------ drawing
F = lambda n, b=False: ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf" if b else r"C:\Windows\Fonts\segoeui.ttf", n)
RED = (228, 87, 46); INK = (23, 32, 43); MUTED = (95, 105, 120)
PANEL_W = 600


def annotate(raw, boxes, shot):
    im = Image.open(raw).convert("RGB")
    left = 0 if shot.get("sidebar") else 286          # crop the menu except on the overview
    im = im.crop((left, 0, im.width, im.height))
    boxes = [((x - left, y, w, h), n) for (x, y, w, h), n in boxes]
    order = sorted(range(len(boxes)), key=lambda i: (round(boxes[i][0][1] / 40), boxes[i][0][0]))
    boxes = [boxes[i] for i in order]
    fn, fb, ft = F(19), F(19, True), F(28, True)
    notes = []
    for i, ((x, y, w, h), n) in enumerate(boxes, 1):
        lines = textwrap.wrap(n, 50)
        notes.append((i, lines, y + h / 2))
    # place notes near their element, no overlap
    lh = 27
    y = 90
    placed = []
    for i, lines, want in notes:
        hgt = 14 + lh * len(lines)
        top = max(want - hgt / 2, y)
        placed.append((i, lines, top))
        y = top + hgt + 18
    H = max(im.height, int(y) + 40)
    W = im.width + PANEL_W
    canvas = Image.new("RGB", (W, H), "white")
    canvas.paste(im, (0, 0))
    d = ImageDraw.Draw(canvas)
    d.rectangle([im.width, 0, W, H], fill=(246, 248, 250))
    d.line([im.width, 0, im.width, H], fill=(220, 225, 232), width=2)
    d.text((im.width + 30, 28), shot["title"], font=ft, fill=INK)
    for i, ((x, y0, w, h), n) in enumerate(boxes, 1):
        pad = 8
        d.rounded_rectangle([x - pad, y0 - pad, x + w + pad, y0 + h + pad], radius=14, outline=RED, width=4)
        cx, cy, r = x - pad - 16, y0 - pad + 14, 15
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=RED, outline="white", width=2)
        d.text((cx, cy), str(i), font=F(19, True), fill="white", anchor="mm")
    for i, lines, top in placed:
        cx, cy, r = im.width + 44, top + 20, 17
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=RED)
        d.text((cx, cy), str(i), font=F(19, True), fill="white", anchor="mm")
        for k, line in enumerate(lines):
            d.text((im.width + 76, top + 6 + k * lh), line, font=fn, fill=INK)
    out = OUT / f"{shot['file']}.png"
    canvas.save(out, optimize=True)
    return out


if __name__ == "__main__":
    only = sys.argv[1:] or None
    made = []
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1440, "height": 1000})
        page.goto(URL)
        page.wait_for_selector('[data-testid="stSidebar"]', timeout=90000)
        settle(page)
        for shot in SHOTS:
            if only and shot["file"] not in only:
                continue
            raw, boxes = capture(page, shot)
            out = annotate(raw, boxes, shot)
            print("made", out.name, len(boxes), "notes")
            made.append(out)
            page.goto(URL); page.wait_for_selector('[data-testid="stSidebar"]', timeout=90000); settle(page, 1.5)
        b.close()
