import { useAuth } from "@clerk/react";
import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeRaw from "rehype-raw";
import remarkGfm from "remark-gfm";
import { apiHeaders, apiUrl, readApiJson } from "../lib/api";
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

function coercePage(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value)) return Math.trunc(value);
  if (typeof value === "string") {
    const parsed = Number.parseInt(value, 10);
    if (Number.isFinite(parsed)) return parsed;
  }
  return null;
}

function sourceBasename(rawPath: string): string {
  const trimmed = rawPath.trim();
  if (!trimmed) return "";
  const withoutScheme = trimmed.startsWith("s3://")
    ? trimmed.replace(/^s3:\/\/[^/]+\//, "")
    : trimmed;
  const parts = withoutScheme.split("/");
  return parts[parts.length - 1] || withoutScheme;
}

function isHashStorageObjectFilename(name: string): boolean {
  return /^[a-f0-9]{64}\.(?:pdf|doc|docx|csv)$/i.test(name.trim());
}

function sourceCitationLabel(source: SourceChunk, fallbackIndex: number): string {
  const metadata = source.metadata ?? {};
  const displayName =
    (typeof metadata.citation_display_name === "string" && metadata.citation_display_name.trim()) ||
    (typeof metadata.upload_file_name === "string" && metadata.upload_file_name.trim()) ||
    "";
  const rawFile =
    (typeof metadata.citation_source_file === "string" && metadata.citation_source_file) ||
    (typeof metadata.source_file === "string" && metadata.source_file) ||
    (typeof metadata.key === "string" && metadata.key) ||
    (typeof metadata.object_id === "string" && metadata.object_id) ||
    "";
  const basename = rawFile ? sourceBasename(rawFile) : "";
  const filename =
    displayName || (basename && !isHashStorageObjectFilename(basename) ? basename : "");
  const pageStart =
    coercePage(metadata.citation_page_start) ??
    coercePage(metadata.page_start) ??
    coercePage(metadata.page_number);
  const pageEnd =
    coercePage(metadata.citation_page_end) ?? coercePage(metadata.page_end) ?? pageStart;
  const pageLabel =
    pageStart == null
      ? ""
      : pageEnd != null && pageEnd > pageStart
        ? `pp. ${pageStart}-${pageEnd}`
        : `p. ${pageStart}`;
  if (filename && pageLabel) return `${filename} · ${pageLabel}`;
  if (filename) return filename;
  if (pageLabel) return pageLabel;
  return `Chunk ${fallbackIndex + 1}`;
}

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

function exportableMessages(messages: ChatMessage[]): ChatMessage[] {
  return messages.filter((m) => !(m.role === "assistant" && m.pending));
}

function chatToMarkdown(messages: ChatMessage[], conversationId: string): string {
  const date = new Date().toISOString().slice(0, 10);
  const parts: string[] = [
    ["# Document chat export", `Exported ${date} · \`${conversationId}\``, "---"].join("\n"),
  ];
  let turn = 0;
  let turnLines: string[] = [];

  const flushTurn = () => {
    if (turnLines.length === 0) return;
    parts.push(turnLines.join("\n"));
    turnLines = [];
  };

  for (const m of messages) {
    if (m.role === "user") {
      flushTurn();
      turn += 1;
      const body = m.text.replace(/\r\n/g, "\n").trimEnd();
      turnLines = [`## ${turn}`, "**You**", body];
      continue;
    }
    const body = m.text.replace(/\r\n/g, "\n").trimEnd();
    const label = m.error ? "**Assistant (error)**" : "**Assistant**";
    turnLines.push(label, body);
    flushTurn();
  }
  flushTurn();

  return parts.join("\n").trimEnd() + "\n";
}

function downloadTextFile(filename: string, content: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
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
          <span className="sources-toggle-label">Retrieved sources (context)</span>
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
                {sourceCitationLabel(s, i)} ·{" "}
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

const AskChatMessage = memo(function AskChatMessage({
  message,
  sourcesOpen,
  onToggleSources,
}: {
  message: ChatMessage;
  sourcesOpen: boolean;
  onToggleSources: (messageId: string) => void;
}) {
  if (message.role === "user") {
    return (
      <div className="ask-msg ask-msg-user">
        <div className="ask-msg-label">You</div>
        <div className="ask-msg-bubble ask-msg-bubble-user">{message.text}</div>
      </div>
    );
  }
  const pending = message.pending === true;
  const sources = message.sources ?? [];
  return (
    <div className="ask-msg ask-msg-assistant">
      <div className="ask-msg-label">Answer</div>
      {pending ? (
        <div className="ask-msg-bubble ask-msg-bubble-assistant ask-msg-pending">
          <span className="ask-msg-thinking">Thinking…</span>
        </div>
      ) : (
        <>
          {message.error ? (
            <div className="ask-msg-bubble ask-msg-bubble-assistant ask-msg-error">{message.text}</div>
          ) : (
            <div className="ask-msg-bubble ask-msg-bubble-assistant ask-msg-md">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.text}</ReactMarkdown>
            </div>
          )}
          {!message.error && sources.length > 0 ? (
            <SourcesBlock
              messageId={message.id}
              sources={sources}
              open={sourcesOpen}
              onToggle={() => onToggleSources(message.id)}
            />
          ) : null}
        </>
      )}
    </div>
  );
});

function AskQuestionComposer({
  loading,
  onSubmit,
}: {
  loading: boolean;
  onSubmit: (trimmed: string, clearDraft: () => void) => void | Promise<void>;
}) {
  const [draft, setDraft] = useState("");

  const runSubmit = useCallback(() => {
    const trimmed = draft.trim();
    void onSubmit(trimmed, () => setDraft(""));
  }, [draft, onSubmit]);

  return (
    <>
      <label htmlFor="prompt">Your question</label>
      <textarea
        id="prompt"
        placeholder="e.g. What are the main obligations in section 3?"
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        onKeyDown={(ev) => {
          if (ev.key === "Enter" && (ev.metaKey || ev.ctrlKey)) {
            ev.preventDefault();
            runSubmit();
          }
        }}
        disabled={loading}
      />
      <button type="button" className="ask-submit" onClick={runSubmit} disabled={loading}>
        Submit
      </button>
    </>
  );
}

export default function AskPage() {
  const { getToken, orgId } = useAuth();
  const [status, setStatus] = useState("");
  const [statusError, setStatusError] = useState(false);
  const [messages, setMessages] = useState<ChatMessage[]>(loadStoredMessages);
  const [loading, setLoading] = useState(false);
  const [conversationId, setConversationId] = useState(getOrCreateConversationId);
  const [sourcesOpenById, setSourcesOpenById] = useState<Record<string, boolean>>({});
  const [pendingIngestion, setPendingIngestion] = useState(false);
  const [properties, setProperties] = useState<PropertyOption[]>([]);
  const [selectedPropertyIds, setSelectedPropertyIds] = useState<string[]>([]);
  const [isPropertyDropdownOpen, setIsPropertyDropdownOpen] = useState(false);

  const endRef = useRef<HTMLDivElement>(null);
  const propertyDropdownRef = useRef<HTMLDivElement>(null);
  const chatLogRef = useRef<HTMLDivElement>(null);

  const propertyChoices = useMemo(
    () =>
      properties
        .map((p) => {
          const id = p.property_id?.trim() || "";
          const address = p.property_address.trim();
          return {
            id,
            address,
            label: address ? `${address} (${id})` : id,
          };
        })
        .filter((p) => p.id.length > 0),
    [properties],
  );

  const selectedSummaryLabel = useMemo(() => {
    if (selectedPropertyIds.length === 0) return "All properties";
    if (selectedPropertyIds.length === 1) {
      const selected = propertyChoices.find((p) => p.id === selectedPropertyIds[0]);
      return selected?.label ?? selectedPropertyIds[0];
    }
    return `${selectedPropertyIds.length} selected`;
  }, [propertyChoices, selectedPropertyIds]);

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
        if (!res.ok || cancelled) return;
        const data = (await readApiJson<unknown>(res)) as unknown;
        if (!Array.isArray(data) || cancelled) return;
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

  useEffect(() => {
    if (!isPropertyDropdownOpen) return;
    const onDocClick = (event: MouseEvent) => {
      if (!propertyDropdownRef.current?.contains(event.target as Node)) {
        setIsPropertyDropdownOpen(false);
      }
    };
    const onEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setIsPropertyDropdownOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    document.addEventListener("keydown", onEscape);
    return () => {
      document.removeEventListener("mousedown", onDocClick);
      document.removeEventListener("keydown", onEscape);
    };
  }, [isPropertyDropdownOpen]);

  const toggleSourcesForMessage = useCallback((messageId: string) => {
    setSourcesOpenById((prev) => ({
      ...prev,
      [messageId]: !prev[messageId],
    }));
  }, []);

  const submitAsk = useCallback(
    async (trimmed: string, clearDraft: () => void) => {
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
      clearDraft();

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
            ...(selectedPropertyIds.length > 0 ? { property_ids: selectedPropertyIds } : {}),
          }),
        });
        const data = (await readApiJson<AskResponse & { detail?: unknown }>(res)) as AskResponse & {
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
    },
    [conversationId, getToken, orgId, selectedPropertyIds],
  );

  const exportChatMarkdown = useCallback(() => {
    const toExport = exportableMessages(messages);
    if (toExport.length === 0) return;
    const stamp = new Date().toISOString().slice(0, 10);
    downloadTextFile(
      `credible-chat-${stamp}.md`,
      chatToMarkdown(toExport, conversationId),
      "text/markdown;charset=utf-8",
    );
  }, [messages, conversationId]);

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

  const onChatResizeStart = useCallback((ev: React.MouseEvent<HTMLDivElement>) => {
    const chatEl = chatLogRef.current;
    if (!chatEl) return;
    ev.preventDefault();

    const startY = ev.clientY;
    const startHeight = chatEl.getBoundingClientRect().height;
    const minHeight = 200;
    const maxHeight = Math.max(minHeight, window.innerHeight * 0.7);

    const onMove = (moveEv: MouseEvent) => {
      const next = Math.min(maxHeight, Math.max(minHeight, startHeight + (moveEv.clientY - startY)));
      chatEl.style.height = `${next}px`;
    };
    const onUp = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      document.body.style.userSelect = "";
    };

    document.body.style.userSelect = "none";
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }, []);

  return (
    <div className="page ask-page">
      <div className="ask-page-header">
        <div className="ask-page-title-row">
          <h1>Query Your Documents</h1>
          {messages.length > 0 ? (
            <div className="ask-chat-header-actions">
              <button type="button" className="ask-clear-chat" onClick={exportChatMarkdown}>
                Export Chat
              </button>
              <button type="button" className="ask-clear-chat" onClick={clearChat}>
                Clear Chat
              </button>
            </div>
          ) : null}
        </div>
        <p>
          Questions are answered using <strong>only</strong> information retrieved from your
          uploaded documents. LLM is not given web search or browsing tools.
        </p>
        {pendingIngestion ? (
          <p className="muted" role="status" aria-live="polite">
            Some uploads are still indexing. Chat results only include completed documents, so
            newly uploaded files may not be searchable yet.
          </p>
        ) : null}
      </div>

      <div className="ask-chat-log" ref={chatLogRef}>
        {messages.length === 0 ? (
          <p className="ask-chat-empty muted">No messages yet. Ask a question below.</p>
        ) : (
          messages.map((m) => (
            <AskChatMessage
              key={m.id}
              message={m}
              sourcesOpen={m.role === "assistant" ? (sourcesOpenById[m.id] ?? false) : false}
              onToggleSources={toggleSourcesForMessage}
            />
          ))
        )}
        <div ref={endRef} />
      </div>
      <div
        className="ask-chat-resize-handle"
        onMouseDown={onChatResizeStart}
        role="separator"
        aria-label="Resize chat window"
        aria-orientation="horizontal"
      />

      <div className="ask-composer">
        {properties.length > 0 ? (
          <>
            <label htmlFor="propertyScopeButton">Property scope (optional)</label>
            <div className="ask-property-scope" ref={propertyDropdownRef}>
              <button
                id="propertyScopeButton"
                type="button"
                className="ask-property-scope-toggle"
                aria-haspopup="listbox"
                aria-expanded={isPropertyDropdownOpen}
                onClick={() => setIsPropertyDropdownOpen((prev) => !prev)}
                disabled={loading}
              >
                {selectedSummaryLabel}
              </button>
              {isPropertyDropdownOpen ? (
                <div className="ask-property-scope-dropdown" role="listbox" aria-multiselectable="true">
                  <button
                    type="button"
                    className="ask-property-scope-clear"
                    onClick={() => setSelectedPropertyIds([])}
                    disabled={selectedPropertyIds.length === 0}
                  >
                    Clear selection
                  </button>
                  {propertyChoices.length > 0 ? (
                    propertyChoices.map((choice) => {
                      const checked = selectedPropertyIds.includes(choice.id);
                      return (
                        <label key={choice.id} className="ask-property-scope-option">
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => {
                              setSelectedPropertyIds((prev) =>
                                prev.includes(choice.id)
                                  ? prev.filter((id) => id !== choice.id)
                                  : [...prev, choice.id],
                              );
                            }}
                            disabled={loading}
                          />
                          <span className="ask-property-scope-option-text">
                            {choice.address ? (
                              <span className="ask-property-scope-option-address">
                                {choice.address}
                              </span>
                            ) : null}
                            <span className="ask-property-scope-option-id">{choice.id}</span>
                          </span>
                        </label>
                      );
                    })
                  ) : (
                    <div className="muted">No property IDs available.</div>
                  )}
                </div>
              ) : null}
            </div>
          </>
        ) : null}
        <AskQuestionComposer loading={loading} onSubmit={submitAsk} />
        <p className={statusError ? "error" : ""} aria-live="polite">
          {status}
        </p>
      </div>
    </div>
  );
}
