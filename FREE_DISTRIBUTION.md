# Distributing FormSight for free (no Chrome Web Store $5 fee)

Three free channels, in order of recommendation:

## 1. This website (GitHub Pages) — live now

- Site: `docs/` in this repo, served by GitHub Pages.
- Download: the GitHub Release asset
  `https://github.com/yashisthebatman/formsight/releases/download/v0.1.0/formsight-extension.zip`
  (manifest at zip root; visitors unzip → `chrome://extensions` → Developer
  mode → **Load unpacked**).
- To publish a new version (free, ~2 minutes):

  ```bash
  cd extension && npm run build
  # zip the CONTENTS of dist/ so manifest.json is at the zip root:
  #   (repo root) Compress-Archive -Path extension\dist\* -DestinationPath formsight-extension.zip -Force
  git add -A && git commit -m "release vX.Y.Z" && git push
  gh release create vX.Y.Z formsight-extension.zip --title "FormSight vX.Y.Z" --notes "..."
  # update the download link in docs/index.html to the new version, commit + push
  ```

  > Note: Chrome intentionally blocks installing `.crx` files from websites
  > (only the Web Store or enterprise policy can one-click install). The
  > unzip + Load-unpacked flow above is the supported free sideload path —
  > the same way most open-source extensions distribute themselves.

## 2. Microsoft Edge Add-ons — genuinely free store

Edge Add-ons submission costs **$0** (unlike Chrome's one-time $5 developer
fee) and gives one-click installs in Edge *and* Chrome-compatible flows.

1. Join the [Microsoft Partner Center](https://partner.microsoft.com/dashboard)
   (free Microsoft account; identity verification may be requested).
2. **Apps and games → New submission → Edge extension.** Upload the same
   `formsight-extension.zip`, store icon (`extension/public/icons/icon128.png`),
   screenshots (1280×800), category (*Productivity*), descriptions and the
   privacy-policy URL from `docs/privacy-policy.html` (see `STORE_SUBMISSION.md`
   for ready-to-paste copy and permission justifications).
3. Answer the certification questions (privacy policy URL is required —
   same hosted page works), submit. Certification typically takes 1–3 days.

## 3. Firefox AMO — free, but not yet supported well

Firefox Add-ons submission is free, **but** FormSight's ML inference uses
Chrome's Offscreen Document API, which Firefox does not support — the
extension would fall back to basic heuristic matching only. Until an
inference-host port lands, treat Firefox as unsupported rather than listing
a degraded build.

## Chrome Web Store (paid one-time $5) — optional polish

If you later want the official Chrome listing/one-click install, see
`STORE_SUBMISSION.md`. The $5 is a one-time developer registration, not
per-app. Everything else (review, updates) is free.
