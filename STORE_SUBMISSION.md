# Chrome Web Store submission — ready-to-paste pack

## Package
Use `formsight-extension.zip` (repo root) — its root contains `manifest.json`
(as required), the bundled WASM runtime and ONNX models. ~24 MB, well under
the 200 MB store limit. Rebuild any time with:

```bash
cd extension && npm run build
# then zip the *contents* of dist/ (manifest.json at the zip root)
```

## One-time account step (the only cost)
Chrome Web Store developer registration costs a **one-time $5 USD fee**
(kept by Google; there is no per-app or renewal fee). Edge Add-ons and
Firefox AMO submission are free if you want those too.

1. Go to the Chrome Web Store Developer Dashboard → sign in with a Google account.
2. Pay the $5 one-time registration fee; complete identity/contact verification
   if prompted (this can take a day).
3. **New item** → upload `formsight-extension.zip`.

## Privacy policy URL (required)
FormSight stores personal data locally, so the store requires a privacy
policy URL. Hosted version (enable GitHub Pages: repo **Settings → Pages →
Deploy from a branch → `main` / `/docs`**):

```
https://yashisthebatman.github.io/formsight/privacy-policy.html
```

## Store listing (copy-paste)

**Short description (132 chars max):**
> Fill any web form in one tap with your details — processed 100% on your device. Private by design: no servers, no tracking, no auto-submit.

**Detailed description:**
> FormSight is a private-by-design autofill extension. Create your profile once (name, email, phone, addresses, education, work, links) and fill job applications, campus placement forms, government portals and everyday web forms in one tap.
>
> When you open a page with a form, FormSight shows a count badge on its icon. Open the popup, tap "Review & fill", check exactly what will be filled, and confirm. Nothing is ever submitted for you — fields are filled, you review and submit yourself.
>
> Privacy: your profile is encrypted (AES-256-GCM) and stored only in your browser. The matching model runs entirely on your device (bundled local AI) — your personal data is never sent anywhere, there are no accounts, analytics or ads. Sensitive fields (passwords, card/CVV/OTP/CAPTCHA) are always skipped; PAN/Aadhaar/passport fields are only filled if you explicitly opt in.

**Category:** Productivity
**Language:** English

## Permission justifications (paste into the review fields)

- **`storage`** — Save the user's encrypted profile and settings locally in the browser.
- **`<all_urls>` host access** — The extension's single purpose is autofilling forms on arbitrary websites the user visits. It only reads form structure when the user invokes it from the popup, and only writes values the user approved in a preview step.
- **`activeTab`** — Identify and interact only with the tab the user invokes filling on.
- **`offscreen`** — Run the bundled on-device ONNX/WASM model in an offscreen document so host pages never freeze. No network requests are made at any point.

## Data-usage declarations (console checkboxes)

Declare as **collected** (stored locally on the user's device only):
Personally identifiable information (name, address, phone, email, date of birth),
Authentication information (the profile password the user sets),
Education/employment details and government ID numbers **only if the user enters them**.

Handling: data is **not sold**, **not transferred to third parties**, **not used for
advertising**, and **not used for purposes unrelated to the extension's single
purpose** (filling forms at the user's request). No remote code is executed:
all JavaScript and WASM binaries are bundled in the package.

## Reviewer notes (paste into "Notes for reviewer")

> No account or backend is needed. To test: load any HTML form page (e.g. a job
> application), open the FormSight popup, complete the one-time profile form
> (or load the sample profile from Settings), then "Review & fill" and confirm.
> The toolbar badge shows the detected field count per tab. All inference is
> local WASM; the extension makes zero network requests.

## Screenshots to upload
Take at least one 1280×800 (or 640×400) screenshot of: (1) the main popup with a
detected form, (2) the Review preview list, (3) a filled form page. The 128×128
store icon already exists at `extension/public/icons/icon128.png`.

## Review timeline
Initial review typically takes a few hours to a few days. Respond to any
reviewer questions in the dashboard; policy rejections usually concern the
permission justifications above — keep them short and purpose-specific.
