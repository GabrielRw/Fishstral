# Agent Instructions.

Before creating, modifying, or styling any user interface component in this repository:

1. Read `DESIGN.md` at the repository root to understand the visual theme, typography rules, layout geometry, and guidelines.
2. Pull exact hex values, spacing, radii, and font stacks from `tokens/tokens.json` and `src/styles/tokens.css`.
3. Reuse existing primitives from `src/components/ui/index.ts` whenever possible instead of building ad hoc buttons, inputs, badges, or modals.
4. Keep both light mode and dark mode (`[data-theme="dark"]`) working via CSS custom properties.
5. Do not introduce heavy blurred shadows or arbitrary colors outside the documented palette.
6. Run `npx tsc --noEmit && npm run build` after changes to confirm type safety and build integrity.
