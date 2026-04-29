import { useAuth } from "@clerk/react";
import { useCallback, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeRaw from "rehype-raw";
import remarkGfm from "remark-gfm";
import { apiHeaders, apiUrl } from "../lib/api";
import { messageFromFastApiBody } from "../lib/fastapiError";

const CONVERSATION_ID_KEY = "credbl_ask_conversation_id";
const MESSAGES_KEY = "credbl_ask_messages_v1";

type SourceChunk = {
  text: string;
  score?: number | null;
  metadata?: Record<string, unknown>;
};

type AskResponse = {
  answer?: string;
  sources?: SourceChunk[];
  pending_ingestion?: boolean;
};

type PropertyOption = {
  property_id?: string | null;
  property_address: string;
};

type ChatMessage =
  | { id: string; role: "user"; text: string }
  | {
      id: string;
      role: "assistant";
      text: string;
      sources?: SourceChunk[];
      error?: boolean;
      pending?: boolean;
    };

function loadStoredMessages(): ChatMessage[] {
  try {
    const raw = localStorage.getItem(MESSAGES_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return parsed.filter((m): m is ChatMessage => {
      if (!m || typeof m !== "object") return false;
      const o = m as Record<string, unknown>;
      return (
        typeof o.id === "string" &&
        (o.role === "user" || o.role === "assistant") &&
        typeof o.text === "string" &&
        !(o.role === "assistant" && o.pending === true)
      );
    });
  } catch {
    return [];
  }
}

function getOrCreateConversationId(): string {
  let id = localStorage.getItem(CONVERSATION_ID_KEY);
  if (!id) {
    id =
      typeof crypto !== "undefined" && crypto.randomUUID
        ? crypto.randomUUID()
        : String(Date.now());
    localStorage.setItem(CONVERSATION_ID_KEY, id);
  }
  return id;
}

function newId(): string {
  return typeof crypto !== "undefined" && crypto.randomUUID
    ? crypto.randomUUID()
    : `id-${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}

function SourcesBlock({
  messageId,
  sources,
  open,
  onToggle,
}: {
  messageId: string;
  sources: SourceChunk[];
  open: boolean;
  onToggle: () => void;
}) {
  if (sources.length === 0) return null;
  return (
    <section className="sources ask-msg-sources" aria-labelledby={`sources-${messageId}`}>
      <div className="sources-header">
        <button
          type="button"
          id={`sources-${messageId}`}
          className="sources-toggle"
          aria-expanded={open}
          aria-controls={`sources-panel-${messageId}`}
          onClick={onToggle}
        >
          <span className="sources-toggle-label">Retrieved chunks (context)</span>
          <span className="sources-chevron" aria-hidden>
            {open ? "\u25BC" : "\u25B6"}
          </span>
        </button>
      </div>
      <div id={`sources-panel-${messageId}`} className="sources-panel" hidden={!open}>
        {sources.map((s, i) => {
          const propertyAddress =
            typeof s.metadata?.property_address === "string"
              ? s.metadata.property_address.trim()
              : "";
          const propertyId =
            typeof s.metadata?.property_id === "string" ? s.metadata.property_id.trim() : "";
          const propertyLabel = propertyAddress || propertyId;
          return (
            <div key={i} className="chunk">
              <div className="meta">
                Chunk {i + 1} ·{" "}
                {s.score != null ? `score: ${Number(s.score).toFixed(4)}` : "score: —"}
                {propertyLabel ? ` · property: ${propertyLabel}` : ""}
              </div>
              <div className="chunk-markdown">
                <ReactMarkdown remarkPlugins={[remarkGfm]} rehypePlugins={[rehypeRaw]}>
                  {s.text ?? ""}
                </ReactMarkdown>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}

export default function AskPage() {
  const { getToken, orgId } = useAuth();
  const [prompt, setPrompt] = useState("");
  const [status, setStatus] = useState("");
  const [statusError, setStatusError] = useState(false);
  const [messages, setMessages] = useState<ChatMessage[]>(loadStoredMessages);
  const [loading, setLoading] = useState(false);
  const [conversationId, setConversationId] = useState(getOrCreateConversationId);
  const [sourcesOpenById, setSourcesOpenById] = useState<Record<string, boolean>>({});
  const [pendingIngestion, setPendingIngestion] = useState(false);
  const [properties, setProperties] = useState<PropertyOption[]>([]);
  const [selectedPropertyId, setSelectedPropertyId] = useState("");
  const [selectedPropertyAddress, setSelectedPropertyAddress] = useState("");

  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const toSave = messages.filter(
      (m) => !(m.role === "assistant" && m.pending),
    );
    localStorage.setItem(MESSAGES_KEY, JSON.stringify(toSave));
  }, [messages]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, loading]);

  useEffect(() => {
    let cancelled = false;
    const loadProperties = async () => {
      try {
        const auth = await apiHeaders(getToken, orgId);
        const res = await fetch(apiUrl("/api/properties"), { headers: { ...auth } });
        const data = (await res.json().catch(() => [])) as unknown;
        if (!res.ok || !Array.isArray(data) || cancelled) return;
        const options = data.filter((d): d is PropertyOption => {
          if (!d || typeof d !== "object") return false;
          const o = d as Record<string, unknown>;
          return typeof o.property_address === "string" && o.property_address.trim().length > 0;
        });
        setProperties(options);
      } catch {
        if (!cancelled) setProperties([]);
      }
    };
    void loadProperties();
    return () => {
      cancelled = true;
    };
  }, [getToken, orgId]);

  const submitPrompt = useCallback(async () => {
    const trimmed = prompt.trim();
    if (!trimmed) {
      setStatus("Enter a question.");
      setStatusError(true);
      return;
    }
    setStatus("Loading…");
    setStatusError(false);
    setLoading(true);

    const userId = newId();
    const assistantId = newId();

    setMessages((prev) => [
      ...prev,
      { id: userId, role: "user", text: trimmed },
      {
        id: assistantId,
        role: "assistant",
        text: "",
        pending: true,
        sources: [],
      },
    ]);
    setPrompt("");

    try {
      const auth = await apiHeaders(getToken, orgId);
      const res = await fetch(apiUrl("/api/ask"), {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...auth,
        },
        body: JSON.stringify({
          prompt: trimmed,
          conversation_id: conversationId,
          ...(selectedPropertyId ? { property_id: selectedPropertyId } : {}),
          ...(selectedPropertyAddress ? { property_address: selectedPropertyAddress } : {}),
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
      setMessages((prev) => {
        const next = [...prev];
        const idx = next.findIndex((m) => m.id === assistantId);
        if (idx === -1) return prev;
        next[idx] = {
          id: assistantId,
          role: "assistant",
          text: data.answer ?? "(empty)",
          sources: Array.isArray(data.sources) ? data.sources : [],
        };
        return next;
      });
      setPendingIngestion(data.pending_ingestion === true);
      setStatus("Done.");
    } catch (e) {
      const errText = e instanceof Error ? e.message : String(e);
      setMessages((prev) => {
        const next = [...prev];
        const idx = next.findIndex((m) => m.id === assistantId);
        if (idx === -1) return prev;
        next[idx] = {
          id: assistantId,
          role: "assistant",
          text: errText,
          error: true,
        };
        return next;
      });
      setStatus(errText);
      setStatusError(true);
    } finally {
      setLoading(false);
    }
  }, [conversationId, prompt, getToken, orgId, selectedPropertyAddress, selectedPropertyId]);

  const clearChat = useCallback(async () => {
    const idToClear = conversationId;
    try {
      const auth = await apiHeaders(getToken, orgId);
      await fetch(apiUrl(`/api/chat-sessions/${encodeURIComponent(idToClear)}`), {
        method: "DELETE",
        headers: { ...auth },
      });
    } catch {
      /* still reset UI if offline or request fails */
    }
    setMessages([]);
    localStorage.removeItem(MESSAGES_KEY);
    const newId =
      typeof crypto !== "undefined" && crypto.randomUUID
        ? crypto.randomUUID()
        : String(Date.now());
    localStorage.setItem(CONVERSATION_ID_KEY, newId);
    setConversationId(newId);
    setSourcesOpenById({});
    setStatus("");
    setStatusError(false);
    setPendingIngestion(false);
  }, [conversationId, getToken, orgId]);

  return (
    <div className="page ask-page">
      <div className="ask-page-header">
        <div className="ask-page-title-row">
          <h1>Query Your Documents</h1>
          {messages.length > 0 ? (
            <button type="button" className="ask-clear-chat" onClick={clearChat}>
              Clear chat
            </button>
          ) : null}
        </div>
        <p>
          Questions are answered using <strong>only</strong> information retrieved from your
          uploaded documents. LLM is not given web search or browsing tools—only the retrieved
          chunks and your prompt.
        </p>
        {pendingIngestion ? (
          <p className="muted" role="status" aria-live="polite">
            Some uploads are still indexing. Chat results only include completed documents, so
            newly uploaded files may not be searchable yet.
          </p>
        ) : null}
      </div>

      <div className="ask-chat-log">
        {messages.length === 0 ? (
          <p className="ask-chat-empty muted">No messages yet. Ask a question below.</p>
        ) : (
          messages.map((m) => {
            if (m.role === "user") {
              return (
                <div key={m.id} className="ask-msg ask-msg-user">
                  <div className="ask-msg-label">You</div>
                  <div className="ask-msg-bubble ask-msg-bubble-user">{m.text}</div>
                </div>
              );
            }
            const pending = m.pending === true;
            const sources = m.sources ?? [];
            return (
              <div key={m.id} className="ask-msg ask-msg-assistant">
                <div className="ask-msg-label">Answer</div>
                {pending ? (
                  <div className="ask-msg-bubble ask-msg-bubble-assistant ask-msg-pending">
                    <span className="ask-msg-thinking">Thinking…</span>
                  </div>
                ) : (
                  <>
                    {m.error ? (
                      <div
                        className="ask-msg-bubble ask-msg-bubble-assistant ask-msg-error"
                      >
                        {m.text}
                      </div>
                    ) : (
                      <div className="ask-msg-bubble ask-msg-bubble-assistant ask-msg-md">
                        <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.text}</ReactMarkdown>
                      </div>
                    )}
                    {!m.error && sources.length > 0 ? (
                      <SourcesBlock
                        messageId={m.id}
                        sources={sources}
                        open={sourcesOpenById[m.id] ?? false}
                        onToggle={() =>
                          setSourcesOpenById((prev) => ({
                            ...prev,
                            [m.id]: !prev[m.id],
                          }))
                        }
                      />
                    ) : null}
                  </>
                )}
              </div>
            );
          })
        )}
        <div ref={endRef} />
      </div>

      <div className="ask-composer">
        {properties.length > 0 ? (
          <>
            <label htmlFor="propertyScope">Property scope (optional)</label>
            <select
              id="propertyScope"
              value={selectedPropertyId || selectedPropertyAddress}
              onChange={(e) => {
                const value = e.target.value;
                if (!value) {
                  setSelectedPropertyId("");
                  setSelectedPropertyAddress("");
                  return;
                }
                const selected = properties.find(
                  (p) => (p.property_id && p.property_id === value) || p.property_address === value,
                );
                setSelectedPropertyId(selected?.property_id?.trim() || "");
                setSelectedPropertyAddress(selected?.property_address?.trim() || "");
              }}
              disabled={loading}
            >
              <option value="">All properties</option>
              {properties.map((p) => {
                const value = p.property_id?.trim() || p.property_address;
                const label = p.property_id
                  ? `${p.property_address} (${p.property_id})`
                  : p.property_address;
                return (
                  <option key={`${value}-${p.property_address}`} value={value}>
                    {label}
                  </option>
                );
              })}
            </select>
          </>
        ) : null}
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
          disabled={loading}
        />
        <button
          type="button"
          className="ask-submit"
          onClick={() => void submitPrompt()}
          disabled={loading}
        >
          Submit
        </button>
        <p className={statusError ? "error" : ""} aria-live="polite">
          {status}
        </p>
      </div>
    </div>
  );
}
