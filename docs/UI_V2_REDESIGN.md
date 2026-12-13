# CXR V2 UI redesign

## Scope and compatibility contract

This change is a presentation-layer redesign of the existing Vue 3 application. It deliberately preserves the current component tree, API clients, route definitions, domain types, request payloads, and inference/business logic. The new stylesheet is loaded after Element Plus and the existing token/override styles.

## Visual direction

- Clinical research workspace: restrained ink/navy typography, teal interaction accent, cool neutral canvas, white work surfaces.
- Consistent 8px-based spacing, 9–14px radii, subtle borders, restrained shadows, clear hover/focus/disabled/loading states.
- Desktop-first information density with tablet/mobile breakpoints; navigation becomes horizontally scrollable on narrow screens.
- Existing Chinese and English model terminology is retained.

## Page coverage

1. Overview: title/action hierarchy, KPI cards, experiment comparison, recent records, system capability cards.
2. Online diagnosis: upload/preview/drop zone, Grad-CAM option, inference/loading state, image-quality warning, multi-label result groups, AI summary and chat.
3. Case records: search, paginated list, record detail dialog and delete confirmation.
4. Model performance: aggregate metrics and per-class metric bars.
5. System settings: provider selection, API key, Base URL/model fields, model detection, connection test and save feedback.

## Non-negotiable data semantics

- UI styling must not alter inference results, thresholds, risk levels, model selection or API payloads.
- Do not replace API-backed metrics with decorative values. Clearly label metric source, split, sample count and evaluation input mode when the backend exposes them.
- Keep image-only evaluation distinct from image-text evaluation. Text-derived labels or report text must never be presented as image-only evidence.
- Preserve the academic/research-only disclaimer; no screen should imply that predictions are a clinical diagnosis.

## Files

- `vue-frontend/src/styles/redesign.scss`: V2 visual system and responsive overrides.
- `vue-frontend/src/main.ts`: imports the redesign stylesheet after existing styles.

## Verification checklist

- `cd vue-frontend && npm install && npm run build`
- Verify all five tabs and direct route entry.
- Upload valid JPG/PNG up to 10MB; reject invalid type/oversize; replace and clear preview.
- Run inference with and without Grad-CAM; inspect loading, quality warning, result groups and summary.
- Send AI chat messages and quick prompts; verify errors and loading feedback.
- Search, paginate, open and delete a record.
- Verify performance values against `/api/model/performance` and check evaluation mode/source labels.
- Switch provider, detect models, test connection and save settings; verify API keys are not persisted in browser state.
- Check widths 1440px, 1024px, 768px, 390px and keyboard focus/reduced-motion.

## Known verification limitation

The source change is committed to the `ui-v2-redesign` branch. A build and live API smoke test still need to be run in an environment with the repository dependencies and backend services. Do not mark the redesign release-ready until that checklist passes.
