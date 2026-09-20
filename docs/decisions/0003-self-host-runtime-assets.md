# 3. Serve the model, WASM runtime, and fonts from our own origin

Status: accepted

## Decision

The MediaPipe WASM runtime is copied out of `node_modules` at build time
(`web/scripts/vendor-wasm.mjs`), the pose model is committed under
`web/public/models/`, and the three typefaces are committed as latin-subset
woff2 files. The page loads no third-party URL at run time.

## Alternatives considered

- **jsDelivr for the MediaPipe runtime and Google's model bucket**, which is
  what the MediaPipe samples do. Zero setup, always current.
- **Google Fonts stylesheet link.** One line, handles subsetting.

## Reason

A "nothing leaves your browser" claim is weakened by a page that announces
every visit to two other companies. It also makes the claim testable: an
end-to-end test asserts that no request leaves this origin during a live
camera session (`e2e/pipeline.spec.ts`), which is only a meaningful assertion
if the expected set is empty. Self-hosting additionally removes third-party
availability from the cold-load path.

## What would change it

A model too large to commit sensibly. At that point it moves to our own
CDN-backed asset host, not to somebody else's.
