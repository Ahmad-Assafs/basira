# mobile

The Basira phone app (React Native + Expo SDK 58, TypeScript). It turns the phone into Basira's eyes, ears and voice:

- **Streams the back camera** to the laptop all the time: WebRTC to MediaMTX with WHIP, H.264 forced (`src/whip.ts`, `src/useCameraStream.ts`). It reconnects by itself when Wi-Fi or the server drops.
- **Hold-to-talk button**: records the question (`expo-audio`, AAC) and sends it to `POST /ask/voice` (`src/useQuestionRecorder.ts`, `src/api.ts`).
- **Speaks the answer** with the phone's own voice in the question's language: English, French or Arabic (`expo-speech`).
- Shows the answer cards, status pills (camera live, server ready) and a **Settings** screen for the laptop's address.
- **Speaks warnings unasked** when the server spots a close obstacle ("Careful: a person ahead."), in the language of the last answer.

The design follows the Figma file [Basira — Logo & UI](https://www.figma.com/design/CyFBwYwgGuyukCIuvzMKEJ), screen "Ask — Mobile". The tokens are in `src/theme.ts`.

## Why a development build, not Expo Go

`react-native-webrtc` is native code, which Expo Go doesn't include. We build our own app (a *development build*) in the cloud with **EAS Build**, so there's no need to install the Android SDK. You install the APK once; after that, code changes reach the phone over Wi-Fi, and you only rebuild when a native library is added.

## 1. Build and install the app (once)

From the `mobile/` folder:

```bash
npm install
```
```bash
npx eas-cli@latest login
```
```bash
npx eas-cli@latest init
```
```bash
npx eas-cli@latest build --platform android --profile development
```

- `login` uses your free account from https://expo.dev/signup.
- `init` links this folder to a project in your Expo account (it adds an `extra.eas.projectId` to `app.json`; commit that).
- The build runs on Expo's servers (free tier: it may wait in a queue). When it finishes, the terminal shows a **link and a QR code**. Open it on the phone, download the APK, and install it (allow "install unknown apps" for your browser when Android asks).

## 2. Prepare the laptop (once)

1. Wi-Fi network profile **Private**: Settings → Network & internet → Wi-Fi → your network.
2. Firewall: in **PowerShell as Administrator**:
   ```bash
   New-NetFirewallRule -DisplayName "Basira" -Direction Inbound -Protocol TCP -LocalPort 8081,8100,8554,8889 -Profile Private -Action Allow
   ```
   ```bash
   New-NetFirewallRule -DisplayName "Basira WebRTC" -Direction Inbound -Protocol UDP -LocalPort 8189 -Profile Private -Action Allow
   ```
   8081 is the Expo dev server, 8100 the Basira server, 8889 and 8189 MediaMTX WebRTC.
3. In the repo-root `.env`, set `MTX_WEBRTCADDITIONALHOSTS` to the laptop's Wi-Fi IP (`ipconfig` → IPv4 Address), then restart MediaMTX:
   ```bash
   docker compose -f infra/docker-compose.yml up -d --force-recreate mediamtx
   ```

## 3. Run it (every time)

1. Docker: `docker compose -f infra/docker-compose.yml up -d` (repo root).
2. Server, listening on the network (from `server/`, venv active):
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8100
   ```
3. App code server (from `mobile/`):
   ```bash
   npx expo start --dev-client
   ```
4. Open **Basira** on the phone (same Wi-Fi). It shows the dev servers it found; pick the laptop, or scan the QR code from step 3.
5. The first time, allow the camera and microphone. Open **Settings** in the app, check the laptop address (default `192.168.10.137`), and tap **Test connection**.

Then point the phone, **hold the yellow button, ask, release**, and the phone speaks the answer.

## Troubleshooting

| What you see | Fix |
|---|---|
| "Server unreachable" | Server not started with `--host 0.0.0.0`, phone on another Wi-Fi, port 8100 blocked, or wrong address in Settings |
| "Reconnecting…" under the camera | MediaMTX not running, port 8889 or UDP 8189 blocked, or `MTX_WEBRTCADDITIONALHOSTS` not set to the laptop IP |
| Camera live, but the server says "No camera" | The phone sent a codec other than H.264; check http://localhost:9997/v3/paths/list |
| No sound | Phone media volume; for Arabic, install an Arabic voice in Android Settings → Text-to-speech |

## Checks

```bash
npx tsc --noEmit
```
```bash
npx expo-doctor
```
