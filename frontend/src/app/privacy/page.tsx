import type { Metadata } from "next";
import Link from "next/link";

export const metadata: Metadata = { title: "Privacy · CareerPilot" };

export default function PrivacyPage() {
  return (
    <main className="mx-auto flex w-full max-w-2xl flex-1 flex-col gap-6 px-4 py-10 text-sm leading-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Privacy notice</h1>
        <p className="text-muted-foreground">
          CareerPilot is a personal portfolio project, run by one person. This is what happens
          to your data.
        </p>
      </div>

      <section className="flex flex-col gap-2">
        <h2 className="font-semibold">What is stored</h2>
        <ul className="list-disc pl-5">
          <li>Your sign-in (email address, or your Google account&apos;s email and name), kept by Supabase Auth.</li>
          <li>
            The text of the documents you upload, split into passages with their search
            embeddings. The original files are not kept.
          </li>
          <li>Job descriptions you paste, and the analyses, letters and interview sessions made from them.</li>
          <li>
            A log of AI calls (model, token counts, cost, timing) for usage limits. It holds no
            document or job text.
          </li>
        </ul>
      </section>

      <section className="flex flex-col gap-2">
        <h2 className="font-semibold">Who processes it</h2>
        <ul className="list-disc pl-5">
          <li>Supabase (database and sign-in), Render (the API server) and Vercel (this website).</li>
          <li>
            Amazon Bedrock runs the AI models and Voyage AI computes search embeddings. They
            receive the passages needed for each request. Bedrock doesn&apos;t use your text to
            train models.
          </li>
          <li>Sentry receives error reports, with request bodies and personal data removed.</li>
        </ul>
      </section>

      <section className="flex flex-col gap-2">
        <h2 className="font-semibold">Deleting your data</h2>
        <p>
          You can delete any document or job at any time. Deleting your account on the{" "}
          <Link href="/account" className="underline underline-offset-4">
            Account page
          </Link>{" "}
          removes everything above, including your sign-in. The AI-call log keeps its cost
          figures, with your account id removed.
        </p>
      </section>

      <p className="text-muted-foreground">
        <Link href="/login" className="underline underline-offset-4">
          Back to CareerPilot
        </Link>
      </p>
    </main>
  );
}
