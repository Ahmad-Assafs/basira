# dashboard

The web dashboard (React + Vite): what Basira sees right now, the frames it remembers, and every question it answered.

- **Live**: the phone's camera (MediaMTX's WebRTC player), whether the server can see (ok, too dark, not streaming), the video size, and why each checked frame was kept or skipped.
- **Memory**: the kept frames on a 30-minute time axis. A frame fades as it nears the left edge, where it is deleted (the "delete old frames" rule). Filter by words on the frame (OCR, Arabic or English), by object, or by meaning ("a red door", MobileCLIP). Click a frame to see the text read and the objects detected, with or without boxes.
- **Questions**: each question and answer, its language, confidence, the safety rules that changed it, the time it took, and the frames it used (click one to open it in Memory).

It reads the server API every few seconds; nothing is stored in the browser.

## Run it

The Basira server must be running on port 8100 (see the main README). Then, from `dashboard/`:

```bash
npm install
```
```bash
npm run dev
```

Open http://localhost:5173. Vite forwards `/frames`, `/stream`, `/ask` and `/static` to the server, so no CORS setup is needed. To use a server on another machine, set `BASIRA_SERVER` first, e.g. `$env:BASIRA_SERVER="http://192.168.10.137:8100"`.

## Built with

- Design tokens, logo and fonts from the Figma file [Basira — Logo & UI](https://www.figma.com/design/CyFBwYwgGuyukCIuvzMKEJ), via `/static/basira.css` (the same file the Ask page uses).
- [GSAP](https://gsap.com): count-ups, new frames sliding into the memory strip.
- [Lenis](https://lenis.darkroom.engineering): smooth scrolling, synced with GSAP's ScrollTrigger.
- [React Bits](https://reactbits.dev) (copied into `src/components/reactbits/`, as React Bits recommends): `SplitText` for the heading, `SpotlightCard` for the frame inspector, `AnimatedContent` for the questions reveal.

All motion is off when the system asks for reduced motion, and Lenis then leaves native scrolling alone.

## Checks

```bash
npx tsc -b
```
```bash
npm run build
```
