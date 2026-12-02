# Viva deck generator

Builds `docs/CloudGuard_AI_Viva.pptx` with pptxgenjs.

```
npm install pptxgenjs react react-dom react-icons sharp
node build.js ../../docs/CloudGuard_AI_Viva.pptx
```

`build.js` calls `applyTheme` from the Anthropic pptx skill (`SKILL_DIR` env var); without it,
remove those two lines and the deck uses Office's default theme colours.
`shot_iam.jpg` and `shot_tf.jpg` are the app screenshots on the demo slide.

`../ui_guide_capture.py` makes the annotated screenshots in `docs/ui_guide/` (needs the app
running on localhost:8517 and Playwright).
