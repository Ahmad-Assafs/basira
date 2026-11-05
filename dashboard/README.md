# dashboard

React + Vite web dashboard: live stream, frame timeline, questions and answers history.

## Design

Build it from the Figma file **[Basira — Logo & UI](https://www.figma.com/design/CyFBwYwgGuyukCIuvzMKEJ)**:

- Page **Screens → "Dashboard — Desktop"**: top bar (logo, nav, status pills), live video with status cards, stored-frames timeline with filters, Q&A history table.
- Page **Screens**, left side: the components to reuse: `Pill` (Neutral / Success / Warn / Info / Live), `Frame thumb`, `Status card`, `Answer card`, `Talk button`, `Ask bar`.
- Page **Brand**: the logo mark and lockups.

The colors, spacing and type ramp are already in [`server/app/static/basira.css`](../server/app/static/basira.css) (dark by default, light with `prefers-color-scheme`), and the logo is [`server/app/static/logo-mark.svg`](../server/app/static/logo-mark.svg). Import or copy them so the dashboard matches the Ask page.

The data comes from the server API (http://localhost:8100/docs): `/stream/status`, `/frames/stats`, `/frames`, `/frames/search`, `/frames/{id}.jpg`, `/ask/history`. The live video is MediaMTX's WebRTC player at `http://localhost:8889/live`.
