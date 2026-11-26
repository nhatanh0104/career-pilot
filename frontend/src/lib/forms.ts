/** Form ref that clears the inputs when the page is hidden (Next keeps pages mounted under
 * `<Activity>`; see `next/dist/docs/01-app/02-guides/preserving-ui-state.md`).
 *
 * Pass it as-is (`ref={resetOnHide}`), never as an inline arrow: React 19 runs a ref
 * callback's cleanup whenever the callback's identity changes, so an inline
 * `ref={(form) => () => form?.reset()}` wipes the inputs on every re-render (a CAPTCHA token
 * arriving, an error message appearing). */
export function resetOnHide(form: HTMLFormElement | null): () => void {
  return () => form?.reset();
}
