const dateFormat = new Intl.DateTimeFormat(undefined, { dateStyle: "medium" });
const dateTimeFormat = new Intl.DateTimeFormat(undefined, {
  dateStyle: "medium",
  timeStyle: "short",
});

export const formatDate = (iso: string) => dateFormat.format(new Date(iso));
export const formatDateTime = (iso: string) => dateTimeFormat.format(new Date(iso));

export const MAX_UPLOAD_BYTES = 5 * 1024 * 1024; // backend MAX_UPLOAD_BYTES default
export const MAX_JD_CHARS = 15_000; // backend MAX_JD_CHARS default
export const UPLOAD_EXTENSIONS = [".pdf", ".docx", ".md"];
