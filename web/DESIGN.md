---
name: "Mistral UI Kit"
version: "1.3.0"
colors:
  fireYellow: "#FFD800"
  fireAmber: "#FFAF01"
  fireTangerine: "#FF8204"
  fireOrange: "#FA500F"
  fireVermilion: "#E51300"
  fireCrimson: "#C4001D"
  canvasLight: "#FFFFFF"
  groundWarm: "#FBFBF8"
  surfaceSoft: "#F5F4EF"
  surfaceTint: "#FFF8E0"
  creamCanvas: "#FEFDF4"
  sandCard: "#FDF0C2"
  chromeDark: "#111113"
  canvasDark: "#18181B"
  surfaceDark: "#141416"
  surfaceDarkElevated: "#212125"
  activePillDark: "#2A2A2E"
  forgeDark: "#14141D"
  forgeSlate: "#22222E"
  inkPrimary: "#18181B"
  inkSecondary: "#52525B"
  inkMuted: "#71717A"
  inkInverse: "#FFFFFF"
  inkDarkPrimary: "#F4F4F5"
  inkDarkSecondary: "#A1A1AA"
  borderLight: "#E6E4DD"
  borderSubtle: "#EFECE6"
  borderStrong: "#18181B"
  borderDark: "#2E2E33"
  borderDarkSubtle: "#26262A"
  successBg: "#ECFDF3"
  successText: "#15803D"
  errorBg: "#FEF2F2"
  errorText: "#DC2626"
  tealBg: "#E0F7F4"
  tealText: "#0F766E"
  switchGreen: "#22C55E"
  agentLavender: "#7C3AED"
  agentLavenderSoft: "#F3E8FF"
  infoBlue: "#2563EB"
  infoBlueSoft: "#EFF6FF"
  audioOlive: "#65A30D"
  audioOliveSoft: "#F7FEE7"
  horizonStops:
    - "#FAF0CA"
    - "#FFD700"
    - "#FFB000"
    - "#FF7A00"
    - "#FA520F"
    - "#E10500"
typography:
  sans: "Inter, system-ui, sans-serif"
  mono: "JetBrains Mono, ui-monospace, monospace"
  display:
    fontFamily: "Inter, system-ui, sans-serif"
    fontSize: "3.5rem"
    lineHeight: "1.04"
    fontWeight: 500
    letterSpacing: "-0.03em"
  h1:
    fontFamily: "Inter, system-ui, sans-serif"
    fontSize: "2.25rem"
    lineHeight: "1.12"
    fontWeight: 500
    letterSpacing: "-0.025em"
  h2:
    fontFamily: "Inter, system-ui, sans-serif"
    fontSize: "1.5rem"
    lineHeight: "1.22"
    fontWeight: 500
    letterSpacing: "-0.02em"
  h3:
    fontFamily: "Inter, system-ui, sans-serif"
    fontSize: "1.125rem"
    lineHeight: "1.32"
    fontWeight: 500
    letterSpacing: "-0.015em"
  body:
    fontFamily: "Inter, system-ui, sans-serif"
    fontSize: "0.9375rem"
    lineHeight: "1.55"
    fontWeight: 400
    letterSpacing: "0em"
  caption:
    fontFamily: "Inter, system-ui, sans-serif"
    fontSize: "0.75rem"
    lineHeight: "1.4"
    fontWeight: 500
    letterSpacing: "0.01em"
rounded:
  none: "0px"
  sm: "4px"
  md: "8px"
  lg: "12px"
  xl: "16px"
  pill: "9999px"
spacing:
  base: "4px"
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "20px"
  2xl: "24px"
  3xl: "32px"
  4xl: "48px"
  5xl: "64px"
---

# Mistral UI Kit Design Specification.

This document defines the visual language, color tokens, typography rules, layout geometry, and component behavior for the Mistral AI inspired UI kit (`v1.3.0`). It is written for both human designers and AI coding agents building interfaces across Le Chat, AI Studio, authentication screens, and editorial marketing pages.

## 1. Visual Theme and Atmosphere.

Warm European editorial precision replaces cold blue technology defaults. Surfaces stay crisp, calm, and paper inspired (`#FBFBF8`, `#FFFFFF`, and `#FEFDF4` on marketing pages) while the signature fire ramp (`#FFD800` through `#C4001D`) delivers unmistakable energy for brand marks, active indicators, reasoning progress bars, and hero panels.

Core atmosphere traits:

- Warm off white grounds paired with near black ink (`#18181B`) for high readability and calm focus.
- Structural `1px` hairlines define every pane, card, table row, and pricing column instead of heavy blurred drop shadows.
- Calibrated dark mode matches real Le Chat surfaces: main canvas at `#18181B`, recessed sidebar at `#141416`, elevated composer and cards at `#212125`, active pill at `#2A2A2E`, and subtle hairlines at `#2E2E33`.
- Two distinct operational modes share one system: Le Chat uses a calm two pane workspace with generous canvas space, while AI Studio places a dark utility chrome bar (`#111113`) above clean operational workspaces and a textured burnt orange home canvas.
- Editorial web pages pair warm cream grounds (`#FEFDF4`) and sand columns (`#FDF0C2`) with sharp `0px` corners, Forge dark technical architecture diagrams (`#14141D`), and the six band pixel cat horizon footer.

## 2. Color Palette and Semantic Roles.

### Brand Fire Ramp.

The fire ramp always follows a fixed warm to deep sequence. Never reorder stops or substitute unrelated oranges. Flat color blocks are preferred for structural bars, while vertical gradients are reserved for the logo lockup and authentication backdrops.

| Token | Hex | Role |
| --- | --- | --- |
| `fireYellow` | `#FFD800` | Top highlight of the fire ramp and pixel mosaic peaks |
| `fireAmber` | `#FFAF01` | Warm lower tone of the authentication gradient and amber alerts |
| `fireTangerine` | `#FF8204` | Transition band in progress mosaics and brand bars |
| `fireOrange` | `#FA500F` | Primary brand accent, send button, agent header cap, Studio hero base |
| `fireVermilion` | `#E51300` | High intensity ramp stop and urgent visual pulses |
| `fireCrimson` | `#C4001D` | Deep anchor stop at the terminal edge of the fire ramp |

### Surfaces and Chrome.

| Token | Hex | Role |
| --- | --- | --- |
| `canvasLight` | `#FFFFFF` | Primary document canvas, chat thread background, white cards |
| `groundWarm` | `#FBFBF8` | Application background behind cards and showcase sections |
| `surfaceSoft` | `#F5F4EF` | Sidebar background, muted pills, secondary button hover, table headers |
| `surfaceTint` | `#FFF8E0` | Warm highlight tint for featured tips and soft brand callouts |
| `creamCanvas` | `#FEFDF4` | Editorial marketing ground for pricing and footer sections |
| `sandCard` | `#FDF0C2` | Butter yellow pricing column fill in the warm editorial theme |
| `chromeDark` | `#111113` | AI Studio top utility bar and primary dark chrome surfaces |
| `canvasDark` | `#18181B` | Calibrated Le Chat dark mode canvas |
| `surfaceDark` | `#141416` | Calibrated Le Chat dark mode sidebar surface |
| `surfaceDarkElevated` | `#212125` | Dark mode elevated modals, popovers, and chat composer |
| `activePillDark` | `#2A2A2E` | Active navigation item pill and user message bubble in dark mode |
| `forgeDark` | `#14141D` | Dark technical canvas for Forge pipeline architecture diagrams |
| `forgeSlate` | `#22222E` | Node card fill inside Forge technical diagrams |

### Ink and Hairlines.

| Token | Hex | Role |
| --- | --- | --- |
| `inkPrimary` | `#18181B` | Headings, body copy, and primary dark action buttons in light mode |
| `inkSecondary` | `#52525B` | Supporting descriptions, table labels, and inactive navigation text |
| `inkMuted` | `#71717A` | Placeholders, timestamps, metadata captions, and keyboard hints |
| `inkInverse` | `#FFFFFF` | Text on near black buttons, burnt orange buttons, and dark chrome |
| `inkDarkPrimary` | `#F4F4F5` | Primary ink on dark surfaces |
| `inkDarkSecondary` | `#A1A1AA` | Supporting ink on dark surfaces |
| `borderLight` | `#E6E4DD` | Default `1px` structural hairline around cards, inputs, and split panes |
| `borderSubtle` | `#EFECE6` | Soft row dividers inside tables, lists, and menus |
| `borderStrong` | `#18181B` | Active focus border and selected tab outline in light mode |
| `borderDark` | `#2E2E33` | Structural `1px` hairline in dark mode |
| `borderDarkSubtle` | `#26262A` | Soft row divider in dark mode |

### Semantic and Product Accents.

| Token | Hex | Role |
| --- | --- | --- |
| `successBg` | `#ECFDF3` | Soft background for verified states, enabled pills, and diff additions |
| `successText` | `#15803D` | Text and icons for success alerts, additions, and connected indicators |
| `errorBg` | `#FEF2F2` | Soft background for error alerts, destructive states, and diff deletions |
| `errorText` | `#DC2626` | Text and icons for errors, revoke actions, and removed text |
| `tealBg` | `#E0F7F4` | Soft teal fill for Le Chat Context and Memories `New` badges |
| `tealText` | `#0F766E` | High contrast teal ink (`#5EEAD4` on `#133B42` in dark mode) |
| `switchGreen` | `#22C55E` | Vivid green active track for AI Studio Word synchronization toggles |
| `agentLavender` | `#7C3AED` | Accent for agent avatars, speech to text dropzones, and special badges |
| `agentLavenderSoft` | `#F3E8FF` | Soft container fill for agent icons and upload zones |
| `infoBlue` | `#2563EB` | Accent for PDF badges, Beta pills, and informational notices |
| `infoBlueSoft` | `#EFF6FF` | Soft fill for document MIME pills and info banners |
| `audioOlive` | `#65A30D` | Accent for audio MIME pills (`audio/wav`) and waveform highlights |
| `audioOliveSoft` | `#F7FEE7` | Soft fill for audio badges and olive memory tiles |

### Special Surface Treatments.

1. **Authentication vertical gradient:** Full bleed vertical blend moving from `#FA500F` at the top through `#FF8204` in the middle to `#FFAF01` at the base. The centered white card sits inside a translucent double border frame.
2. **AI Studio hero canvas:** Warm burnt orange base (`#E85D22` blending softly toward `#FA500F`) overlaid with a fine dotted matrix pattern at low white opacity.
3. **Forge technical canvas:** Deep charcoal navy surface (`#14141D`) with subtle dot grid, thin orthogonal connectors, `#FA500F` node dots, and a zero gap five step horizontal gradient strip (`#FFF3C4`, `#FFE066`, `#FFB732`, `#FF8A1F`, `#FA520F`).
4. **Six band pixel horizon:** Full width horizontal stripes descending from `#FAF0CA` through `#FFD700`, `#FFB000`, `#FF7A00`, `#FA520F` to `#E10500`, topped with the eight bit pixel cat mascot.

## 3. Typography Rules.

Use `Inter` for interface and editorial text, paired with `JetBrains Mono` for API keys, file sizes, code blocks, MIME identifiers, and timestamps.

| Level | Font Family | Size | Line Height | Weight | Letter Spacing | Usage |
| --- | --- | --- | --- | --- | --- | --- |
| Display | `Inter` | `3.5rem` (56px) | `1.04` | `500` | `-0.03em` | Editorial heroes and flagship showcase titles |
| H1 | `Inter` | `2.25rem` (36px) | `1.12` | `500` | `-0.025em` | Page titles and Studio hero headlines |
| H2 | `Inter` | `1.5rem` (24px) | `1.22` | `500` | `-0.02em` | Section headings and workspace panel titles |
| H3 | `Inter` | `1.125rem` (18px) | `1.32` | `500` | `-0.015em` | Card titles, modal headings, and document headings |
| Body | `Inter` | `0.9375rem` (15px) | `1.55` | `400` | `0em` | Paragraphs, chat messages, and documentation prose |
| UI Small | `Inter` | `0.8125rem` (13px) | `1.4` | `500` | `0em` | Buttons, navigation rows, table cells, and labels |
| Caption | `Inter` | `0.75rem` (12px) | `1.4` | `500` | `0.01em` | Badges, hints, keyboard shortcuts, and timestamps |
| Mono | `JetBrains Mono` | `0.8125rem` (13px) | `1.5` | `400` | `0em` | Tokens, API keys, hex codes, and MIME labels |

Conventions:

- Write display and section headlines in sentence case and end them with a period.
- Avoid heavy `700` bold weights on large display type; medium (`500`) with tight negative tracking gives the brand its crisp editorial voice.
- Enable `font-variant-numeric: tabular-nums` on tables, elapsed timers, character rings, seat totals, and numeric KPIs.

## 4. Layout, Geometry, and Iconography.

- **Spacing grid:** Every gap, padding value, and margin snaps to the `4px` base scale (`4`, `8`, `12`, `16`, `20`, `24`, `32`, `48`, `64`).
- **Radius hierarchy:** Sharp corners (`0px`) for structural fire ramp bars, Forge pipeline blocks, editorial pricing grids, and pixel icons; subtle rounding (`4px` to `8px`) for buttons, badges, inputs, and table containers; comfortable rounding (`12px` to `16px`) for chat composers, agent preview composers, modals, and insight cards; full pills (`9999px`) for filter chips, switches, and status badges.
- **Workspace sidebar:** Fixed `248px` width on desktop separated by a `1px` hairline border. Stacks product lockup, primary actions, project tree with inline `+` modal trigger, scrollable chat history, preferences trigger, and profile upgrade card.
- **Split pane builders:** Both Le Chat Canvas and the New Agent Builder pair a generous authoring column with a live right preview column.
- **Elevation:** Flat hierarchy by default. Use `1px` borders and gentle surface tone shifts rather than blurred shadows.
- **Pixel sprites and brand mark:** Render the pixel `M` emblem and eight bit agent sprites (`analyst`, `tutor`, `summarizer`, `explorer`, `cat`) using crisp integer SVG grids (`shapeRendering="crispEdges"`).

## 5. Component Specifications.

- **Buttons:** Primary buttons use solid near black fill (`#18181B`) in light mode and crisp white fill in dark mode. Brand buttons use `#FA500F` strictly for high intent actions such as chat submit, upload execution, speech generation, and audio playback.
- **Badges and MIME tags:** Soft tinted pills covering `brand`, `olive`, `blue`, `new`, `teal`, `lavender`, `success`, `error`, `dark`, and `default`.
- **Pixel sprites and horizon:** `PixelSprite` renders sharp eight bit characters for agent directories and banners; `PixelHorizon` renders the six band rainbow fire horizon topped with the pixel cat mascot.
- **Agent composer:** Signature rounded `16px` container topped with a solid `#FA500F` header cap showing `@AgentName`, wrapping a white or dark input surface with connector chips, mode toggle (`Fast` or `Reasoning`), and send button.
- **Progress ring:** Minimal circular SVG meter displaying character quota progress (`615 / 4,000 characters`) inside AI Studio Text to speech.
- **Switches:** Pill track toggles supporting both signature brand orange (`#FA500F`) and Studio vivid green (`#22C55E`).
- **Chat composer, reasoning card, and canvas diffing:** Full conversational controls pairing expandable reasoning steps, fire mosaic progress bars, and green or red inline version comparison with one click restore.
- **Audio waveform player:** Clickable bar scrubber anchored by a burnt orange play button, playback speed cycle (`1x`, `1.25x`, `1.5x`), and tabular timer.
- **Modals:** Accessible `1px` hairline dialogs covering feedback tag selection, preferences, API key creation, and the Create a new project picker with category chips (`Learning`, `Research`, `Coding`, `Work`, `Health`, `Writing`).

## 6. Screen Blueprints.

### Le Chat Workspace.

1. **Split Canvas Chat:** Left `248px` sidebar (`New Chat`, `Agents`, `Memories` with teal `New` badge, `Projects` with `+` modal trigger, recent chats, `Preferences`, `Upgrade to Pro`), breadcrumb header, reasoning card, chat stream, composer with disclaimer, and right editable Canvas pane with version comparison.
2. **My Agents Directory and Builder:** Filter pills (`All`, `Mine`, `Shared`), three column pixel sprite card grid, and a split pane builder featuring editable instructions, guardrails, tone, Knowledge and MCP badges, and a live preview pane driven by the orange header cap `AgentComposer`.
3. **Memories:** Green `Enabled` status pill, search field, elevated `Insights` card with four vibrant square prompt cards (`#E63928`, `#F15A24`, `#F48C25`, `#D4A71C`), quick add memory bar, and date grouped structured timeline.

### Mistral AI Studio Console.

1. **Dark Utility Bar and Home Hero:** `48px` `#111113` utility header above a light or dark operational rail and textured burnt orange hero with floating `Create` and `Audio` cards.
2. **Files and API Keys:** Tabular operational lists with MIME pills, copy actions, revoke controls, and modal creation flows.
3. **Speech to text:** `Offline` and `Realtime` segmented switcher, lavender dropzone with `Upload files`, `Record`, and `Paste files` actions, waveform scrubber, and speaker diarized transcript.
4. **Text to speech (Voxtral):** Beta badge header, live `ProgressRing` character counter, burnt orange `Generate speech` button, spacious narration editor, and right inspector with `Voxtral` model card, vivid green `Word synchronization` switch, and Voice and Style selectors.

### Web Marketing, Pricing, and Forge.

1. **Editorial Pricing Matrix:** Live toggle between Crisp White (`#FFFFFF`) and Warm Cream (`#FEFDF4` with `#FDF0C2` sand columns), `USD ($)` and `EUR (€)` converter, sharp `0px` four column grid (`Free`, `Pro` with coral `Popular` banner, `Team` with live seat stepper, `Enterprise`), and student pricing note.
2. **Forge Technical Pipeline:** Dark `#14141D` dotted canvas connecting `Enterprise data.` through five clickable gradient stages down to `Custom enterprise model.`.
3. **Industrial Social Proof and Pixel Horizon Footer:** Two by two hairline logo grid (`STELLANTIS`, `AIRBUS`, `BMW`, `ASML`), warm cream footer links with orange chevrons, full bleed `PixelHorizon`, and four uppercase burnt orange directory columns.

## 7. Guidelines for Coding Agents.

### Do.

- Pull every color, font, spacing step, and radius from `DESIGN.md`, `tokens/tokens.json`, or `src/styles/tokens.css`.
- Keep the fire ramp and pixel horizon band sequences exact.
- Use `1px` hairline borders and warm surface contrast for structure.
- End editorial headlines in sentence case with a period.
- Support both light mode and dark mode via CSS custom properties.
- Keep tabular numerals active inside data tables, timers, seat totals, and quota rings.

### Avoid.

- Do not introduce cold corporate blues or purple neon gradients as dominant brand grounds.
- Do not layer heavy blurred drop shadows onto cards, buttons, or sidebars.
- Do not invent arbitrary hex codes outside the documented token palette.
- Do not blur or stretch pixel art sprites; always preserve `crispEdges`.

## 8. Using DESIGN.md with AI Agents.

Example prompts:

```text
Read DESIGN.md and tokens/tokens.json. Build a custom agent builder page matching the Le Chat split pane layout, dashed form dividers, pixel sprite avatar picker, and orange header cap AgentComposer.
```

```text
Following DESIGN.md, create an editorial pricing comparison table with sharp 0px borders, warm cream and sand surfaces, live USD and EUR toggle, and tabular numerals.
```
