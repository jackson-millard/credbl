import { useCallback, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { apiUrl } from "../lib/api";
import { messageFromFastApiBody } from "../lib/fastapiError";

const CONVERSATION_ID_KEY = "credible_ask_conversation_id";

type SourceChunk = {
  text: string;
  score?: number | null;
  metadata?: Record<string, unknown>;
};

type AskResponse = {
  answer?: string;
  sources?: SourceChunk[];
};

export default function AskPage() {
  const [prompt, setPrompt] = useState("");
  const [status, setStatus] = useState("");
  const [statusError, setStatusError] = useState(false);
  const [answer, setAnswer] = useState<string | null>(null);
  const [sources, setSources] = useState<SourceChunk[]>([]);
  const [loading, setLoading] = useState(false);

  const conversationId = useMemo(() => {
    let id = localStorage.getItem(CONVERSATION_ID_KEY);
    if (!id) {
      id =
        typeof crypto !== "undefined" && crypto.randomUUID
          ? crypto.randomUUID()
          : String(Date.now());
      localStorage.setItem(CONVERSATION_ID_KEY, id);
    }
    return id;
  }, []);

  const submitPrompt = useCallback(async () => {
    const trimmed = prompt.trim();
    if (!trimmed) {
      setStatus("Enter a question.");
      setStatusError(true);
      return;
    }
    setStatus("Loading…");
    setStatusError(false);
    setAnswer(null);
    setSources([]);
    setLoading(true);
    try {
      const res = await fetch(apiUrl("/api/ask"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: trimmed,
          conversation_id: conversationId,
        }),
      });
      const data = (await res.json().catch(() => ({}))) as AskResponse & {
        detail?: unknown;
      };
      if (!res.ok) {
        throw new Error(
          messageFromFastApiBody(data, res.statusText || "Request failed"),
        );
      }
      setAnswer(data.answer ?? "(empty)");
      setSources(Array.isArray(data.sources) ? data.sources : []);
      setStatus("Done.");
    } catch (e) {
      setStatus(e instanceof Error ? e.message : String(e));
      setStatusError(true);
    } finally {
      setLoading(false);
    }
  }, [conversationId, prompt]);

  return (
    <div className="page ask-page">
      <Link className="back" to="/">
        &larr; Upload documents
      </Link>

      <h1>Ask your documents</h1>
      <p>
        Questions are answered using <strong>only</strong> text retrieved from
        Qdrant (same collection as the PDF worker). Gemini is not given web
        search or browsing tools—only the retrieved chunks and your prompt.
      </p>

      <label htmlFor="prompt">Your question</label>
      <textarea
        id="prompt"
        placeholder="e.g. What are the main obligations in section 3?"
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        onKeyDown={(ev) => {
          if (ev.key === "Enter" && (ev.metaKey || ev.ctrlKey)) {
            ev.preventDefault();
            void submitPrompt();
          }
        }}
      />
      <button type="button" onClick={() => void submitPrompt()} disabled={loading}>
        Submit
      </button>
      <p className={statusError ? "error" : ""} aria-live="polite">
        {status}
      </p>

      {answer ? <pre className="answer">{answer}</pre> : null}

      {sources.length > 0 ? (
        <div className="sources">
          <h2>Retrieved chunks (context)</h2>
          <div>
            {sources.map((s, i) => (
              <div key={i} className="chunk">
                <div className="meta">
                  Chunk {i + 1} ·{" "}
                  {s.score != null
                    ? `score: ${Number(s.score).toFixed(4)}`
                    : "score: —"}
                </div>
                <div>{s.text ?? ""}</div>
              </div>
            ))}
          </div>
        </div>
      ) : null}
    </div>
  );
}
