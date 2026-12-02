const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(process.env.SKILL_DIR + "/scripts/apply_theme.js");

const OUT = process.argv[2];
const HERE = __dirname;

const THEME = {
  name: "CloudGuard",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "17202B", lt1: "FFFFFF", dk2: "0F1B2D", lt2: "EEF3F6",
    accent1: "0E9F8E", accent2: "E4572E", accent3: "F2A541", accent4: "3D5A80",
    accent5: "8D99AE", accent6: "6C4AB6", hlink: "0E7C8E", folHlink: "6C4AB6",
  },
};
const H = THEME.colors;            // hex, for hex-only options
const INK = H.dk2, TEAL = H.accent1, RED = H.accent2, AMBER = H.accent3, SLATE = H.accent4, GREY = H.accent5, TINT = H.lt2;

async function icon(Comp, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
  pres.author = "Umer Khan, Ali Bhutto";
  pres.title = "CloudGuard AI - viva";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  // ---------------------------------------------------------------- layouts
  pres.defineSlideMaster({
    title: "DARK", background: { color: INK },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.4, fontSize: 48, bold: true,
        color: C.background1, fontFace: "Cambria", valign: "bottom", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.55, w: 11.7, h: 1.0, fontSize: 22,
        color: C.background2, valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "DARK_TOP", background: { color: INK },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.55, w: 11.7, h: 1.0, fontSize: 40, bold: true,
        color: C.background1, fontFace: "Cambria", valign: "middle", align: "left", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT", background: { color: "FFFFFF" },
    margin: [0.5, 0.6, 0.6, 0.6],
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 32, bold: true,
        color: C.text2, fontFace: "Cambria", valign: "middle", align: "left", margin: 0 }, text: "" } },
      { text: { text: "CloudGuard AI  |  Gen AI project viva", options: { x: 0.6, y: 7.05, w: 6, h: 0.3, fontSize: 10,
        color: C.accent5, margin: 0 } } },
    ],
    slideNumber: { x: 12.2, y: 7.05, w: 0.5, h: 0.3, fontSize: 10, color: H.accent5, align: "right" },
  });

  const I = {
    shield: await icon(fa.FaShieldAlt, "FFFFFF"), db: await icon(fa.FaDatabase, "FFFFFF"),
    gavel: await icon(fa.FaGavel, "FFFFFF"), tree: await icon(fa.FaSitemap, "FFFFFF"),
    brain: await icon(fa.FaBrain, "FFFFFF"), robot: await icon(fa.FaRobot, "FFFFFF"),
    code: await icon(fa.FaFileCode, "FFFFFF"), cloud: await icon(fa.FaCloud, "FFFFFF"),
    scale: await icon(fa.FaBalanceScale, "FFFFFF"), warn: await icon(fa.FaExclamationTriangle, "FFFFFF"),
    check: await icon(fa.FaCheckCircle, "FFFFFF"), users: await icon(fa.FaUsers, "FFFFFF"),
    search: await icon(fa.FaSearch, "FFFFFF"), lock: await icon(fa.FaLock, "FFFFFF"),
    upload: await icon(fa.FaUpload, "FFFFFF"), github: await icon(fa.FaGithub, "FFFFFF"),
  };
  const circleIcon = (s, img, x, y, d, fill, name) => {
    s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: name + " circle" });
    const p = d * 0.25;
    s.addImage({ data: img, x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, objectName: name + " icon" });
  };
  const card = (s, x, y, w, h, name, fill = TINT) =>
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: name });
  const txt = (s, text, o) => {
    if (o.bullet && Array.isArray(text)) {
      text = text.map((r) => ({ text: r.text, options: { ...(r.options || {}), bullet: { indent: 18 } } }));
      o = { ...o }; delete o.bullet;
    }
    return s.addText(text, { isTextBox: true, margin: 0, valign: "top", fontSize: 15, color: C.text1, ...o });
  };
  const chartBase = () => ({
    catAxisLabelColor: H.dk1, valAxisLabelColor: H.accent5, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt", legendFontFace: "+mn-lt",
    catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontSize: 11, dataLabelColor: H.dk1,
    valGridLine: { color: "DDE3EA", size: 0.75 }, catGridLine: { style: "none" },
    showValue: true, dataLabelFormatCode: "0.000",
  });
  const sec = (t) => pres.addSection({ title: t });
  const add = (master, section) => pres.addSlide({ masterName: master, sectionTitle: section });

  // ================================================================ 1 Title
  sec("Introduction");
  let s = add("DARK", "Introduction");
  circleIcon(s, I.shield, 0.8, 0.8, 1.0, TEAL, "logo");
  s.addText("CloudGuard AI", { placeholder: "title" });
  s.addText("Detecting risky AWS IAM policies and Terraform files with rules, classical ML, CodeBERT and a LoRA-tuned LLM",
    { placeholder: "body" });
  txt(s, [
    { text: "Umer Khan (23K-0798)   |   Ali Bhutto (23K-0730)", options: { breakLine: true } },
    { text: "Generative AI  |  Instructor: Dr. Usman Ali", options: { breakLine: true } },
    { text: "FAST-NUCES Karachi, Department of Computer Science (BSCS)" },
  ], { x: 0.8, y: 5.2, w: 11.7, h: 1.2, fontSize: 16, color: C.background2, paraSpaceAfter: 4 });
  s.addNotes("Introduce yourselves and the one-line idea: cloud breaches often start with one wrong permission. We built four kinds of detector for AWS IAM policies and Terraform files, tested them all on the same data with the same metrics, and put them in a live web app. Live demo: cloudguardai.streamlit.app. Code: github.com/umerkhan-12/cloudguard-ai.");

  // ================================================================ 2 Problem
  s = add("CONTENT", "Introduction");
  s.addText("One wildcard can open a whole AWS account", { placeholder: "title" });
  txt(s, [
    { text: "IAM policies say who may do what in AWS. Terraform files create the infrastructure itself.", options: { breakLine: true } },
    { text: "Both are text, written by people, and a single '*' or an open port is enough for a breach.", options: { breakLine: true } },
    { text: "Today they are checked by rule-based scanners (tfsec, Checkov, Terrascan).", options: { breakLine: true } },
    { text: "Question: can machine learning and generative AI do this job, and how do they compare with the rules?" },
  ], { x: 0.6, y: 1.55, w: 5.9, h: 4.6, fontSize: 18, paraSpaceAfter: 14, bullet: true });
  card(s, 7.0, 1.55, 5.7, 4.9, "policy card", "17202B");
  txt(s, [
    { text: '{ "Version": "2012-10-17",', options: { breakLine: true } },
    { text: '  "Statement": [{', options: { breakLine: true } },
    { text: '    "Effect": "Allow",', options: { breakLine: true } },
    { text: '    "Action": "s3:*",', options: { color: "FF8A65", bold: true, breakLine: true } },
    { text: '    "Resource": "*"', options: { color: "FF8A65", bold: true, breakLine: true } },
    { text: "  }]", options: { breakLine: true } },
    { text: "}" },
  ], { x: 7.35, y: 1.85, w: 5.1, h: 3.2, fontFace: "Courier New", fontSize: 18, color: "E6EDF3" });
  txt(s, "Every action on every bucket in the account: read, overwrite, delete.", { x: 7.35, y: 5.35, w: 5.0, h: 0.9, fontSize: 15, color: "FFB199", italic: true });
  s.addNotes("Explain what an IAM policy is (JSON: Effect, Action, Resource, optional Condition) and what Terraform is (infrastructure as code, HCL). The example allows every S3 action on every resource. Real breaches (e.g. over-permissive roles, public buckets) start like this. The research question: can ML / GenAI detect these, and are they better than hand-written security rules?");

  // ================================================================ 3 Goals
  s = add("CONTENT", "Introduction");
  s.addText("What we set out to do", { placeholder: "title" });
  const goals = [
    [I.search, TEAL, "Detect", "Decide if an IAM policy or a Terraform file is misconfigured, and name which flaw."],
    [I.scale, SLATE, "Compare fairly", "Rules, classical ML, a fine-tuned encoder and a fine-tuned generative LLM on the same test data and metrics."],
    [I.cloud, AMBER, "Test on real data", "Go beyond the synthetic dataset: real Terraform and real IAM policies written by engineers on GitHub."],
    [I.upload, RED, "Ship a tool", "A web app where anyone can upload a file and see every detector's verdict live."],
  ];
  goals.forEach(([ic, col, head, body], i) => {
    const x = 0.6 + i * 3.08;
    card(s, x, 1.6, 2.85, 4.7, "goal card " + (i + 1));
    circleIcon(s, ic, x + 0.3, 1.9, 0.85, col, "goal " + (i + 1));
    txt(s, head, { x: x + 0.3, y: 3.0, w: 2.3, h: 0.5, fontSize: 20, bold: true, color: C.text2 });
    txt(s, body, { x: x + 0.3, y: 3.6, w: 2.3, h: 2.5, fontSize: 15 });
  });
  s.addNotes("Four goals. The comparison is the scientific part: every detector sees exactly the same test rows and is scored by exactly the same metric code (cloudguard/report.py), so differences are not caused by different evaluation.");

  // ================================================================ 4 Data
  sec("Data and method");
  s = add("CONTENT", "Data and method");
  s.addText("Three datasets, from synthetic to real", { placeholder: "title" });
  const stats = [
    ["1,000", "synthetic IAM policies", "Mendeley Data (CC BY 4.0). 300 misconfigured, 11 flaw types. Split 700 / 152 / 148.", TEAL],
    ["47,391", "real Terraform files", "IaC Violation Detection (GitHub). Labels are tfsec / Terrascan rule IDs. Gold test set: 696 files.", SLATE],
    ["1,970", "real IAM policies", "We extracted them from those Terraform files. 1,142 flagged by the scanner's wildcard rule. Test: 295.", AMBER],
  ];
  stats.forEach(([n, lab, body, col], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.6, 3.8, 4.1, "data card " + (i + 1));
    txt(s, n, { x: x + 0.35, y: 1.85, w: 3.2, h: 1.0, fontSize: 54, bold: true, color: col, fontFace: "Cambria" });
    txt(s, lab, { x: x + 0.35, y: 2.9, w: 3.2, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
    txt(s, body, { x: x + 0.35, y: 3.45, w: 3.2, h: 2.1, fontSize: 15 });
  });
  txt(s, "Plus a challenge set: 40 hand-written policies in styles the training data never uses, to test generalisation.",
    { x: 0.6, y: 6.0, w: 12.1, h: 0.5, fontSize: 15, italic: true, color: C.accent4 });
  s.addNotes("Synthetic IAM: Shubho, Mendeley Data, DOI 10.17632/3pddspdv4v.1. Flaws: full_admin, wildcard_action, wildcard_resource, public_principal, passrole_wildcard, privilege_escalation, notaction_allow, missing_encryption, no_mfa_on_privileged, cross_account_no_externalid, no_condition_constraints. Real IAM: we searched the Terraform files for JSON heredocs, jsonencode(...) and aws_iam_policy_document blocks, parsed 6,779 policies, kept a label only where it can be attributed to one policy (clean file -> all negative; flagged file -> positive only if it holds exactly one policy), removed duplicates -> 1,970. Split grouped by policy shape so near-copies never land in both train and test.");

  // ================================================================ 5 Pipeline
  s = add("CONTENT", "Data and method");
  s.addText("The pipeline, end to end", { placeholder: "title" });
  const steps = [
    ["Load", "download.py, iam_data.py, tf_data.py"],
    ["Clean", "remove statement names (Sid), normalise order"],
    ["Split", "70 / 15 / 15, duplicates and shapes never cross"],
    ["Train", "rules, XGBoost, TF-IDF, CodeBERT, LoRA LLM"],
    ["Evaluate", "same rows, macro-F1, bootstrap CI, CV"],
    ["Serve", "Streamlit app, live scans, file upload"],
  ];
  steps.forEach(([h, b], i) => {
    const x = 0.6 + i * 2.06, y = 2.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 1.8, h: 2.6, rectRadius: 0.08, fill: { color: i === 3 ? TEAL : TINT },
      line: { color: i === 3 ? TEAL : TINT }, objectName: "step " + (i + 1) });
    txt(s, String(i + 1), { x: x + 0.2, y: y + 0.2, w: 1.4, h: 0.6, fontSize: 30, bold: true, fontFace: "Cambria", color: i === 3 ? C.background1 : C.accent1 });
    txt(s, h, { x: x + 0.2, y: y + 0.85, w: 1.4, h: 0.45, fontSize: 18, bold: true, color: i === 3 ? C.background1 : C.text2 });
    txt(s, b, { x: x + 0.2, y: y + 1.35, w: 1.45, h: 1.2, fontSize: 13, color: i === 3 ? C.background1 : C.text1 });
    if (i < steps.length - 1) s.addShape(pres.shapes.LINE, { x: x + 1.82, y: y + 1.3, w: 0.22, h: 0, line: { color: H.accent5, width: 2, endArrowType: "triangle" }, objectName: "arrow " + (i + 1) });
  });
  txt(s, [
    { text: "Thresholds are chosen on the validation split (best F1), never on test.", options: { breakLine: true } },
    { text: "Every system writes one JSON file to results/; the report and the app read only those files." },
  ], { x: 0.6, y: 5.25, w: 12.1, h: 1.2, fontSize: 16, bullet: true, paraSpaceAfter: 6 });
  s.addNotes("Walk through the code by module: cloudguard/download.py fetches data; iam_data.py cleans (removes Sid, normalises statement order) and makes the duplicate-safe split; iam_features.py makes 39 features; iam_rules.py and tf_rules.py are the rule engines; train_classical.py and train_real.py train the CPU models; train_encoder.py (CodeBERT) and train_lora.py (LLM) run on the Colab GPU; metrics.py and report.py compute and save results; predict.py is used by app/streamlit_app.py. 31 unit tests in tests/.");

  // ================================================================ 6 Detectors
  s = add("CONTENT", "Data and method");
  s.addText("Four kinds of detector", { placeholder: "title" });
  const dets = [
    [I.gavel, SLATE, "Security rules", "11 expert IAM checks and 36 Terraform checks (mapped to tfsec IDs), each with severity and a fix. No training."],
    [I.tree, TEAL, "Classical ML", "XGBoost on 39 engineered features. TF-IDF + logistic regression on the raw text. Seconds on a CPU."],
    [I.brain, AMBER, "Fine-tuned encoder", "CodeBERT (125M) with a multi-task head: misconfigured? plus which of 11 flaws."],
    [I.robot, RED, "Generative LLM", "Qwen2.5-Coder-1.5B fine-tuned with LoRA. It writes the audit as JSON. Compared with zero-shot."],
  ];
  dets.forEach(([ic, col, head, body], i) => {
    const x = 0.6 + (i % 2) * 6.15, y = 1.55 + Math.floor(i / 2) * 2.55;
    card(s, x, y, 5.95, 2.3, "detector card " + (i + 1));
    circleIcon(s, ic, x + 0.3, y + 0.35, 0.9, col, "detector " + (i + 1));
    txt(s, head, { x: x + 1.45, y: y + 0.3, w: 4.2, h: 0.45, fontSize: 20, bold: true, color: C.text2 });
    txt(s, body, { x: x + 1.45, y: y + 0.85, w: 4.2, h: 1.3, fontSize: 15 });
  });
  txt(s, "Hybrid: flag a policy if either the rules or XGBoost flag it.", { x: 0.6, y: 6.6, w: 12.1, h: 0.35, fontSize: 14, italic: true, color: C.accent4 });
  s.addNotes("Why these four: rules are the industry baseline; classical ML is cheap and explainable; CodeBERT is a pretrained transformer encoder for code (discriminative); the LoRA LLM is the generative-AI part: it produces text (a JSON audit) instead of a class score. The naive baseline (flag any wildcard) shows why careful rules matter.");

  // ================================================================ 7 Classical
  sec("How the models work");
  s = add("CONTENT", "How the models work");
  s.addText("Classical models: features and text", { placeholder: "title" });
  card(s, 0.6, 1.55, 5.95, 4.95, "xgb card");
  circleIcon(s, I.tree, 0.9, 1.8, 0.8, TEAL, "xgb");
  txt(s, "XGBoost (gradient-boosted trees)", { x: 1.9, y: 1.95, w: 4.5, h: 0.5, fontSize: 19, bold: true, color: C.text2 });
  txt(s, [
    { text: "Input: 39 features computed from the policy (wildcards, privilege-escalation actions, MFA / encryption conditions, public principal, prod environment ...).", options: { breakLine: true } },
    { text: "400 trees, depth 4, learning rate 0.05; each tree corrects the errors of the previous ones.", options: { breakLine: true } },
    { text: "Loss: logistic (log loss). scale_pos_weight balances the 30% positive class.", options: { breakLine: true } },
    { text: "Explains itself: per-feature contributions to the score (shown in the app)." },
  ], { x: 0.9, y: 2.8, w: 5.4, h: 3.6, fontSize: 15, bullet: true, paraSpaceAfter: 6 });
  card(s, 6.75, 1.55, 5.95, 4.95, "tfidf card");
  circleIcon(s, I.code, 7.05, 1.8, 0.8, SLATE, "tfidf");
  txt(s, "TF-IDF + logistic regression", { x: 8.05, y: 1.95, w: 4.5, h: 0.5, fontSize: 19, bold: true, color: C.text2 });
  txt(s, [
    { text: "Tokens such as s3:*, iam:PassRole, 0.0.0.0/0; unigrams and bigrams.", options: { breakLine: true } },
    { text: "TF-IDF weight = (1 + log tf) x idf: rare, specific tokens count more.", options: { breakLine: true } },
    { text: "One logistic regression per label (C = 4, balanced class weights), sigmoid output, cross-entropy loss.", options: { breakLine: true } },
    { text: "For Terraform: 40,000 training files, one output per rule ID." },
  ], { x: 7.05, y: 2.8, w: 5.4, h: 3.6, fontSize: 15, bullet: true, paraSpaceAfter: 6 });
  s.addNotes("If asked why XGBoost: tabular engineered features, small data (700 training policies), fast, and it gives feature contributions. If asked about the threshold: we take the probability and pick the cut-off that maximises F1 on the validation split (metrics.best_threshold). TF-IDF sees only text, so it is the honest 'does the text alone carry the signal' baseline.");

  // ================================================================ 8 CodeBERT
  s = add("CONTENT", "How the models work");
  s.addText("CodeBERT: a pretrained encoder, fine-tuned", { placeholder: "title" });
  const flow = [["Policy text", TINT, C.text2], ["BPE tokens (max 384 / 512)", TINT, C.text2], ["CodeBERT encoder, 12 layers", AMBER, C.background1], ["[CLS] vector", TINT, C.text2], ["12 sigmoid outputs", TEAL, C.background1]];
  flow.forEach(([t, fill, col], i) => {
    const x = 0.6 + i * 2.5;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.7, w: 2.15, h: 1.1, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: "cb step " + (i + 1) });
    txt(s, t, { x: x + 0.1, y: 1.7, w: 1.95, h: 1.1, fontSize: 15, bold: true, align: "center", valign: "middle", color: col });
    if (i < flow.length - 1) s.addShape(pres.shapes.LINE, { x: x + 2.17, y: 2.25, w: 0.31, h: 0, line: { color: H.accent5, width: 2, endArrowType: "triangle" }, objectName: "cb arrow " + (i + 1) });
  });
  txt(s, [
    { text: "Multi-task head: output 1 = misconfigured?, outputs 2-12 = the 11 flaw types.", options: { breakLine: true } },
    { text: "Loss: binary cross-entropy with logits on all 12 outputs; pos_weight up-weights rare positives (capped at 20).", options: { breakLine: true } },
    { text: "AdamW, learning rate 3e-5, weight decay 0.01, 8 epochs, batch 16, mixed precision on a T4: 1.5 minutes.", options: { breakLine: true } },
    { text: "Terraform: same model, one output per rule ID, 20,000 files x 3 epochs (28 min). Limit: 44% of test files are longer than 512 tokens and get cut." },
  ], { x: 0.6, y: 3.3, w: 12.1, h: 3.3, fontSize: 17, bullet: true, paraSpaceAfter: 10 });
  s.addNotes("CodeBERT (microsoft/codebert-base) is RoBERTa pretrained on code and text (masked language modelling + replaced token detection). Fine-tuning = update all weights plus a new linear classification head. Why sigmoid not softmax: labels are not exclusive; a policy can have several flaws. Why pos_weight: rare flaws (e.g. no MFA) would otherwise be ignored. Why 512 limit: BERT-style models have learned position embeddings for 512 positions; attention is O(n^2). The notebook also supports sliding windows over long files but that step was not run.");

  // ================================================================ 9 LoRA
  s = add("CONTENT", "How the models work");
  s.addText("LoRA: teaching a code LLM to write the audit", { placeholder: "title" });
  // diagram
  txt(s, "x", { x: 0.75, y: 3.3, w: 0.5, h: 0.5, fontSize: 24, bold: true, fontFace: "Cambria", color: C.text2, align: "center" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 1.6, y: 1.65, w: 2.4, h: 1.5, rectRadius: 0.08, fill: { color: "D5DCE4" }, line: { color: "D5DCE4" }, objectName: "frozen W" });
  txt(s, [{ text: "W (frozen)", options: { bold: true, breakLine: true } }, { text: "1,536 x 1,536", options: { fontSize: 13 } }],
    { x: 1.6, y: 1.65, w: 2.4, h: 1.5, fontSize: 17, align: "center", valign: "middle", color: C.text2 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 1.6, y: 4.1, w: 1.0, h: 1.4, rectRadius: 0.08, fill: { color: TEAL }, line: { color: TEAL }, objectName: "A" });
  txt(s, [{ text: "A", options: { bold: true, breakLine: true } }, { text: "r = 16", options: { fontSize: 12 } }], { x: 1.6, y: 4.1, w: 1.0, h: 1.4, fontSize: 18, align: "center", valign: "middle", color: C.background1 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 3.0, y: 4.1, w: 1.0, h: 1.4, rectRadius: 0.08, fill: { color: TEAL }, line: { color: TEAL }, objectName: "B" });
  txt(s, [{ text: "B", options: { bold: true, breakLine: true } }, { text: "r = 16", options: { fontSize: 12 } }], { x: 3.0, y: 4.1, w: 1.0, h: 1.4, fontSize: 18, align: "center", valign: "middle", color: C.background1 });
  s.addShape(pres.shapes.LINE, { x: 2.62, y: 4.8, w: 0.36, h: 0, line: { color: H.accent5, width: 2, endArrowType: "triangle" }, objectName: "A to B" });
  s.addShape(pres.shapes.LINE, { x: 1.2, y: 2.4, w: 0.38, h: 1.15, flipV: true, line: { color: H.accent5, width: 2, endArrowType: "triangle" }, objectName: "x to W" });
  s.addShape(pres.shapes.LINE, { x: 1.2, y: 3.55, w: 0.38, h: 1.25, line: { color: H.accent5, width: 2, endArrowType: "triangle" }, objectName: "x to A" });
  s.addShape(pres.shapes.OVAL, { x: 4.45, y: 3.25, w: 0.6, h: 0.6, fill: { color: INK }, line: { color: INK }, objectName: "sum" });
  txt(s, "+", { x: 4.45, y: 3.25, w: 0.6, h: 0.6, fontSize: 24, bold: true, align: "center", valign: "middle", color: C.background1 });
  s.addShape(pres.shapes.LINE, { x: 4.02, y: 2.4, w: 0.5, h: 0.9, line: { color: H.accent5, width: 2, endArrowType: "triangle" }, objectName: "W to sum" });
  s.addShape(pres.shapes.LINE, { x: 4.02, y: 3.8, w: 0.5, h: 1.0, flipV: true, line: { color: H.accent5, width: 2, endArrowType: "triangle" }, objectName: "B to sum" });
  txt(s, "h = W x + (alpha / r) B A x", { x: 0.6, y: 5.85, w: 5.2, h: 0.5, fontSize: 19, bold: true, fontFace: "Cambria", color: C.text2 });
  txt(s, [
    { text: "Base: Qwen2.5-Coder-1.5B-Instruct. LoRA on the attention projections q, k, v, o; r = 16, alpha = 32, dropout 0.05.", options: { breakLine: true } },
    { text: "Trains 4.36M of 1,548M parameters (0.28%). 3 epochs, lr 2e-4, 7.1 min on a T4.", options: { breakLine: true } },
    { text: "Input: system prompt + policy. Target: {\"verdict\": ..., \"vulnerabilities\": [...]}.", options: { breakLine: true } },
    { text: "Loss: next-token cross-entropy on the answer tokens only (prompt tokens masked with -100).", options: { breakLine: true } },
    { text: "Inference: greedy decoding, up to 72 new tokens, JSON parsed. 100% valid JSON after training." },
  ], { x: 6.2, y: 1.6, w: 6.5, h: 5.0, fontSize: 16, bullet: true, paraSpaceAfter: 10 });
  s.addNotes("Key idea: the weight update during fine-tuning has low intrinsic rank, so instead of learning a full 1536x1536 update we learn B (1536x16) times A (16x1536). W stays frozen; only A and B get gradients. B starts at zero, so at step 0 the model is exactly the base model. alpha/r scales the update. Benefits: about 0.3% of parameters, fits a free T4, the adapter is a few MB. Why mask the prompt: we only want the model to learn to produce the answer, not to reproduce the prompt. Why generative and not just classify: the model writes a structured audit (verdict + named flaws) that a human can read, and the same model can later write the fix. Zero-shot baseline = same model, same prompt, no LoRA.");

  // ================================================================ 10 Fine-tuning result
  sec("Results");
  s = add("CONTENT", "Results");
  s.addText("Fine-tuning turns a useless LLM into a top detector", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [{ name: "Macro-F1", labels: ["Zero-shot Qwen2.5-Coder", "After LoRA (7 min)"], values: [0.233, 0.992] }], {
    x: 0.6, y: 1.6, w: 7.2, h: 4.9, barDir: "col", chartColors: [RED, TEAL], ...chartBase(),
    valAxisMinVal: 0, valAxisMaxVal: 1.1, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0.0", dataLabelPosition: "outEnd", showLegend: false, barGapWidthPct: 60,
    showTitle: true, title: "IAM test set, macro-F1", titleFontSize: 14, titleColor: H.dk1, dataLabelFontSize: 16, dataLabelFontBold: true,
  });
  txt(s, "0.233", { x: 8.4, y: 1.7, w: 4.3, h: 0.9, fontSize: 48, bold: true, color: C.accent2, fontFace: "Cambria" });
  txt(s, "Zero-shot: answers \"misconfigured\" with all 11 flaw tags for every policy.", { x: 8.4, y: 2.65, w: 4.3, h: 0.9, fontSize: 15 });
  txt(s, "0.992", { x: 8.4, y: 3.8, w: 4.3, h: 0.9, fontSize: 48, bold: true, color: C.accent1, fontFace: "Cambria" });
  txt(s, "With LoRA: no false alarms, one missed policy, 100% valid JSON. Training loss 0.092 to 0.019 in 3 epochs.", { x: 8.4, y: 4.75, w: 4.3, h: 1.3, fontSize: 15 });
  s.addNotes("This is the main generative-AI result. A general code LLM does not know the task format or our label definitions; prompting alone fails. A few minutes of parameter-efficient fine-tuning teaches both the output format and the decision boundary.");

  // ================================================================ 11 Headline
  s = add("CONTENT", "Results");
  s.addText("On synthetic IAM, the top systems tie", { placeholder: "title" });
  const sysNames = ["Hybrid (rules + XGBoost)", "CodeBERT", "LoRA LLM", "XGBoost", "Expert rules", "TF-IDF + LR", "Naive wildcard rule", "Zero-shot LLM"];
  const f1s = [0.992, 0.992, 0.992, 0.984, 0.984, 0.951, 0.685, 0.233];
  s.addChart(pres.charts.BAR, [{ name: "Macro-F1", labels: sysNames, values: f1s }], {
    x: 0.6, y: 1.5, w: 8.0, h: 5.3, barDir: "bar", chartColors: [TEAL, TEAL, TEAL, SLATE, SLATE, SLATE, RED, RED], ...chartBase(),
    valAxisMinVal: 0, valAxisMaxVal: 1.1, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0.0", dataLabelPosition: "outEnd", showLegend: false, catAxisOrientation: "maxMin", barGapWidthPct: 40,
  });
  card(s, 9.0, 1.6, 3.7, 4.9, "headline note");
  txt(s, [
    { text: "148 test policies, 45 misconfigured.", options: { bold: true, breakLine: true } },
    { text: "Top three: no false alarms, one miss each. 95% bootstrap intervals overlap (0.97-1.00), so there is no single winner.", options: { breakLine: true } },
    { text: "Naive rule: 43 false alarms, because safe policies contain a harmless Deny s3:*." },
  ], { x: 9.3, y: 1.9, w: 3.15, h: 4.4, fontSize: 15, paraSpaceAfter: 10 });
  s.addNotes("Macro-F1 = average of the F1 of the two classes, so the minority class counts as much as the majority. Bootstrap CI: resample the 148 test rows 1,000 times and recompute. Cross-validation (5-fold, cheap models only): XGBoost 0.985, rules 0.965.");

  // ================================================================ 12 Explain & generalise
  s = add("CONTENT", "Results");
  s.addText("Judging is easy; explaining and generalising are not", { placeholder: "title" });
  const ex = ["XGBoost", "Expert rules", "Hybrid", "TF-IDF + LR", "LoRA LLM", "CodeBERT"];
  s.addChart(pres.charts.BAR, [
    { name: "Which flaw (tag macro-F1)", labels: ex, values: [0.937, 0.873, 0.930, 0.794, 0.757, 0.618] },
    { name: "Unseen styles (challenge set)", labels: ex, values: [0.825, 0.900, 0.848, 0.744, 0.850, 0.771] },
  ], {
    x: 0.6, y: 1.5, w: 8.2, h: 5.3, barDir: "col", chartColors: [SLATE, AMBER], ...chartBase(), dataLabelFormatCode: "0.00",
    valAxisMinVal: 0, valAxisMaxVal: 1.1, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0.0", dataLabelPosition: "outEnd", showLegend: true, legendPos: "t", legendFontSize: 12, barGapWidthPct: 50,
  });
  card(s, 9.1, 1.6, 3.6, 4.9, "explain note");
  txt(s, [
    { text: "Neural models get the verdict right but name the wrong flaw more often.", options: { breakLine: true } },
    { text: "Hardest flaw, no MFA: CodeBERT 0.22, LoRA 0.36, XGBoost 1.00.", options: { breakLine: true } },
    { text: "On 40 hand-written policies the rules win (0.900): models learned the generator's templates, rules encode the security idea." },
  ], { x: 9.4, y: 1.9, w: 3.05, h: 4.4, fontSize: 15, paraSpaceAfter: 10 });
  s.addNotes("Two honest findings. 1) High verdict accuracy does not mean a good explanation. 2) Out-of-distribution test: the challenge set uses styles the generator never produced; CodeBERT raises 7 false alarms on 20 safe policies. Rule engine was frozen before the challenge set was written.");

  // ================================================================ 13 Real data
  s = add("CONTENT", "Results");
  s.addText("Real policies are much harder", { placeholder: "title" });
  const rn = ["XGBoost (real)", "TF-IDF + LR (real)", "Expert rules", "XGBoost (synthetic)", "Naive wildcard rule", "TF-IDF + LR (synthetic)"];
  s.addChart(pres.charts.BAR, [{ name: "Macro-F1", labels: rn, values: [0.775, 0.766, 0.753, 0.750, 0.705, 0.634] }], {
    x: 0.6, y: 1.5, w: 8.0, h: 5.3, barDir: "bar", chartColors: [TEAL, TEAL, SLATE, AMBER, RED, AMBER], ...chartBase(),
    valAxisMinVal: 0, valAxisMaxVal: 1.1, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0.0", dataLabelPosition: "outEnd", showLegend: false, catAxisOrientation: "maxMin", barGapWidthPct: 40,
  });
  card(s, 9.0, 1.6, 3.7, 4.9, "real note");
  txt(s, [
    { text: "295 real test policies, 171 flagged.", options: { bold: true, breakLine: true } },
    { text: "Scores fall from 0.95-0.99 to 0.63-0.78.", options: { breakLine: true } },
    { text: "Models trained on real data are slightly ahead of the rules; intervals overlap.", options: { breakLine: true } },
    { text: "Synthetic-trained XGBoost transfers about as well as the rules." },
  ], { x: 9.3, y: 1.9, w: 3.15, h: 4.4, fontSize: 15, paraSpaceAfter: 10 });
  s.addNotes("Why harder: the label is a scanner's verdict with exceptions (it tolerates * on actions that cannot be scoped to a resource), it depends on whether Terraform references were resolved, and file-level labels cannot always be attributed. Caveat to state if asked: the extra wildcard-position features of the real XGBoost were designed after looking at disagreements, so its 0.775 is somewhat optimistic. CodeBERT and LoRA were not trained on real data (that notebook step was not run).");

  // ================================================================ 14 Terraform
  s = add("CONTENT", "Results");
  s.addText("Terraform: imitating the scanner", { placeholder: "title" });
  const tn = ["TF-IDF + LR", "CodeBERT", "Lightweight rules"];
  s.addChart(pres.charts.BAR, [
    { name: "Any violation (macro-F1)", labels: tn, values: [0.941, 0.921, 0.917] },
    { name: "Per rule, 25 shared IDs (micro-F1)", labels: tn, values: [0.892, 0.789, 0.948] },
  ], {
    x: 0.6, y: 1.5, w: 8.0, h: 5.3, barDir: "col", chartColors: [SLATE, TEAL], ...chartBase(),
    valAxisMinVal: 0, valAxisMaxVal: 1.1, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0.0", dataLabelPosition: "outEnd", showLegend: true, legendPos: "t", legendFontSize: 12, barGapWidthPct: 60,
  });
  card(s, 9.0, 1.6, 3.7, 4.9, "tf note");
  txt(s, [
    { text: "696 unique gold files.", options: { bold: true, breakLine: true } },
    { text: "TF-IDF (40,000 training files) is best at \"is anything wrong\".", options: { breakLine: true } },
    { text: "Our 36 checks match the scanner best rule by rule.", options: { breakLine: true } },
    { text: "Labels come from scanners, so a model can imitate them but cannot be shown to beat them." },
  ], { x: 9.3, y: 1.9, w: 3.15, h: 4.4, fontSize: 15, paraSpaceAfter: 10 });
  s.addNotes("CodeBERT is held back by the 512-token window (44% of test files are longer) and by seeing only 20,000 files for 3 epochs. Micro-F1 pools every (file, rule) decision, so frequent rules dominate.");

  // ================================================================ 15 Fair
  s = add("CONTENT", "Results");
  s.addText("Keeping the comparison honest", { placeholder: "title" });
  card(s, 0.6, 1.55, 5.6, 4.95, "leak card", "FBEAEA");
  circleIcon(s, I.warn, 0.9, 1.85, 0.8, RED, "leak");
  txt(s, "The dataset leaks its labels", { x: 1.9, y: 2.0, w: 4.1, h: 0.5, fontSize: 19, bold: true, color: C.accent2 });
  txt(s, [
    { text: "275 of 300 misconfigured policies name a statement after the flaw (\"AdminAccess\", \"PassAnyRole\").", options: { breakLine: true } },
    { text: "A model that reads only those names scores 0.967, higher than an honest text model (0.951).", options: { breakLine: true } },
    { text: "So every model is trained and tested with statement names removed." },
  ], { x: 0.9, y: 2.85, w: 5.0, h: 3.5, fontSize: 16, bullet: true, paraSpaceAfter: 10 });
  const fair = [
    "Duplicate-safe split: 35 identical policies never straddle train and test",
    "Same test rows and same metric code for every system",
    "Thresholds tuned on validation only; bootstrap 95% CIs; 5-fold CV",
    "Terraform training files that appear in the gold set are dropped",
    "Rule engine frozen before the challenge set was written",
  ];
  fair.forEach((t, i) => {
    const y = 1.6 + i * 0.98;
    circleIcon(s, I.check, 6.6, y, 0.55, TEAL, "fair " + (i + 1));
    txt(s, t, { x: 7.35, y: y + 0.02, w: 5.35, h: 0.8, fontSize: 16, valign: "middle" });
  });
  s.addNotes("This slide answers 'how do you know your results are real?'. The leakage test is in train_classical.py (sid_leak): a TF-IDF model on statement names only.");

  // ================================================================ 16 Demo
  sec("Demo and conclusion");
  s = add("CONTENT", "Demo and conclusion");
  s.addText("Live demo: upload a file, see every verdict", { placeholder: "title" });
  s.addImage({ path: path.join(HERE, "shot_iam.jpg"), x: 0.6, y: 1.5, w: 6.0, h: 3.5625, objectName: "IAM scanner screenshot" });
  s.addImage({ path: path.join(HERE, "shot_tf.jpg"), x: 6.75, y: 1.5, w: 6.0, h: 3.5625, objectName: "Terraform scanner screenshot" });
  txt(s, [
    { text: "cloudguardai.streamlit.app", options: { bold: true, color: C.accent1, breakLine: true } },
    { text: "Upload .json policies or .tf files, paste text, or pick a sample. Rules, XGBoost and TF-IDF run live; a coloured verdict gives the most serious fix first; each scan downloads as JSON." },
  ], { x: 0.6, y: 5.3, w: 12.1, h: 1.4, fontSize: 16, paraSpaceAfter: 6 });
  s.addNotes("Demo order: 1) Upload examples/risky_policy.json -> red verdict, first fix. 2) Upload examples/safe_policy.json -> green. 3) Challenge set 'partial-wildcards' -> all detectors miss it (honest failure). 4) Terraform: upload examples/insecure_example.tf -> critical open SSH first. 5) Results page. Open the link a few minutes before: the free plan sleeps the app. CodeBERT and LoRA are too big for the free host, so the app shows their recorded predictions on dataset samples.");

  // ================================================================ 17 Limits
  s = add("CONTENT", "Demo and conclusion");
  s.addText("Limitations we state openly", { placeholder: "title" });
  const lim = [
    ["Synthetic data", "Template-based; high scores show a model learned the generator."],
    ["Small test sets", "45 misconfigured, 40 challenge, 295 real policies: wide intervals."],
    ["One seed", "Neural models trained once (seed 42); 1-2 point gaps are noise."],
    ["Scanner labels", "Real IAM and Terraform labels are scanner verdicts, not human audits."],
    ["512 tokens", "CodeBERT cuts long Terraform files; rules do not resolve variables."],
    ["Not on real IAM", "CodeBERT and LoRA were not trained on the real policies."],
  ];
  lim.forEach(([h, b], i) => {
    const x = 0.6 + (i % 3) * 4.1, y = 1.6 + Math.floor(i / 3) * 2.55;
    card(s, x, y, 3.8, 2.3, "limit card " + (i + 1));
    txt(s, h, { x: x + 0.3, y: y + 0.3, w: 3.2, h: 0.45, fontSize: 19, bold: true, color: C.text2 });
    txt(s, b, { x: x + 0.3, y: y + 0.85, w: 3.2, h: 1.3, fontSize: 15 });
  });
  s.addNotes("Say these before the examiner does. Each has a planned fix: the notebook already supports 3 seeds, real-data CodeBERT/LoRA, and sliding windows; those steps were not run for time.");

  // ================================================================ 18 Conclusion
  s = add("DARK_TOP", "Demo and conclusion");
  s.addText("What we learned", { placeholder: "title" });
  const concl = [
    [I.robot, TEAL, "LoRA turns a 0.23 zero-shot LLM into a 0.99 detector in 7 minutes."],
    [I.gavel, AMBER, "Careful rules are strong and generalise best; naive rules fail."],
    [I.brain, RED, "Neural models judge well but explain worse than simple models."],
    [I.lock, SLATE, "Best practical design: rules for precise fixes, a model to catch what they miss."],
  ];
  concl.forEach(([ic, col, t], i) => {
    const y = 2.05 + i * 1.1;
    circleIcon(s, ic, 0.8, y, 0.75, col, "conclusion " + (i + 1));
    txt(s, t, { x: 1.85, y: y, w: 10.6, h: 0.75, fontSize: 20, color: C.background1, valign: "middle" });
  });
  txt(s, "Next: train the neural models on real policies with 3 seeds, sliding windows for long files, human-audited labels, and let the LLM write the fix.",
    { x: 0.8, y: 6.5, w: 11.7, h: 0.6, fontSize: 15, italic: true, color: C.background2 });
  s.addNotes("Close with the hybrid recommendation and the future work. Then move to contributions and questions.");

  // ================================================================ 19 Thanks
  s = add("DARK", "Demo and conclusion");
  s.addText("Thank you. Questions?", { placeholder: "title" });
  s.addText("Live demo: cloudguardai.streamlit.app   |   Code: github.com/umerkhan-12/cloudguard-ai", { placeholder: "body" });
  txt(s, [
    { text: "Umer Khan: ", options: { bold: true } },
    { text: "design, datasets and real IAM dataset, rule engines, classical models, evaluation, GUI, report", options: { breakLine: true } },
    { text: "Ali Bhutto: ", options: { bold: true } },
    { text: "GPU training on Colab (CodeBERT for IAM and Terraform, Qwen2.5-Coder LoRA), notebook fixes, result export" },
  ], { x: 0.8, y: 5.0, w: 11.7, h: 1.6, fontSize: 16, color: C.background2, paraSpaceAfter: 8 });
  s.addNotes("Both members should be able to explain every part, not only their own. Be ready to open the code: cloudguard/train_lora.py (add_lora, fit, generate, parse_answer), train_encoder.py (pos_weight, BCEWithLogitsLoss), iam_features.py, iam_rules.py, metrics.py.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
