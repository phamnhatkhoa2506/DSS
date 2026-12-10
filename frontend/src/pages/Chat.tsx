import { useCallback, useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { api, type Conversation, type Message, type Mode, type Rec } from "../api";
import JobCard from "../components/JobCard";
import TopListModal from "../components/TopListModal";
import TopPanel from "../components/TopPanel";
import { useAuth } from "../auth";
import { DEFAULT_WEIGHTS, load, save, type Weights } from "../match";

const HINTS = [
  "Mình muốn tìm việc data analyst ở Hà Nội, biết sql và power bi",
  "Mình là fresher, muốn làm backend developer python ở Hồ Chí Minh",
  "Tìm việc machine learning engineer, senior, không muốn làm ở Hà Nội",
  "Mình muốn thực tập devops ở Đà Nẵng, biết docker và linux",
];
const GREETING = "Xin chào! Mình là trợ lý tìm việc IT. Bạn đang quan tâm vị trí, kỹ năng và khu vực nào?";

export default function Chat() {
  const { id } = useParams();
  const navigate = useNavigate();
  const [convs, setConvs] = useState<Conversation[]>([]);
  const [messages, setMessages] = useState<Message[]>([]);
  const [mode, setMode] = useState<Mode>("care");
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [top, setTop] = useState<Rec[] | null>(null);
  const userId = useAuth().user?.id ?? 0;
  const weightKey = "carejobs.weights." + userId;
  const [weights, setWeights] = useState<Weights>(() => ({ ...DEFAULT_WEIGHTS, ...load<Partial<Weights>>(weightKey, {}) }));
  const changeWeights = (w: Weights) => { setWeights(w); save(weightKey, w); };
  const closeTop = useCallback(() => setTop(null), []);
  const endRef = useRef<HTMLDivElement>(null);
  // cuoc tro chuyen vua tao trong send(): khong tai lai tu server khi URL doi, neu khong se xoa mat
  // tin nguoi dung dang hien tam (server chua luu tin nao luc do)
  const createdRef = useRef<string | null>(null);

  const loadList = useCallback(() => api.conversations().then(setConvs).catch(() => undefined), []);
  useEffect(() => { loadList(); }, [loadList]);

  useEffect(() => {
    setError("");
    setTop(null);
    if (!id) { setMessages([]); return; }
    if (createdRef.current === id) { createdRef.current = null; return; }
    api.conversation(id).then((c) => { setMessages(c.messages); setMode(c.mode); }).catch((e) => {
      setError(e instanceof Error ? e.message : "Không tải được cuộc trò chuyện");
      navigate("/", { replace: true });
    });
  }, [id, navigate]);

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages, busy]);

  async function send(content: string) {
    const msg = content.trim();
    if (!msg || busy) return;
    setBusy(true);
    setError("");
    setText("");
    const optimistic: Message = { id: -Date.now(), role: "user", text: msg, mode: null, latency_s: null, entities: [], created_at: new Date().toISOString(), recommendations: [], top_count: 0 };
    setMessages((m) => [...m, optimistic]);
    try {
      let cid = id;
      if (!cid) {
        const c = await api.createConversation(mode);
        cid = c.id;
        createdRef.current = cid;
        navigate("/c/" + cid, { replace: true });
      }
      const reply = await api.send(cid, msg, mode, 5);
      setMessages((m) => [...m, reply]);
      loadList();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Có lỗi xảy ra");
    } finally {
      setBusy(false);
    }
  }

  function patchRec(jobIdx: number, patch: { feedback?: "like" | "dislike" | null; saved?: boolean }) {
    setMessages((ms) => ms.map((m) => ({ ...m, recommendations: m.recommendations.map((r) => (r.job.idx === jobIdx ? { ...r, ...patch } : r)) })));
    setTop((t) => t && t.map((r) => (r.job.idx === jobIdx ? { ...r, ...patch } : r)));
  }

  async function react(jobIdx: number, value: "like" | "dislike") {
    if (!id) return;
    try { await api.feedback(id, jobIdx, value); patchRec(jobIdx, { feedback: value }); } catch (e) { setError(e instanceof Error ? e.message : "Lỗi"); }
  }

  async function toggleSave(jobIdx: number, saved: boolean) {
    try { if (saved) await api.unsave(jobIdx); else await api.save(jobIdx); patchRec(jobIdx, { saved: !saved }); } catch (e) { setError(e instanceof Error ? e.message : "Lỗi"); }
  }

  async function openTop(messageId: number) {
    if (!id) return;
    try { setTop(await api.top(id, messageId)); } catch (e) { setError(e instanceof Error ? e.message : "Lỗi"); }
  }

  function card(r: Rec, rank: number = r.rank, note?: string) {
    return (
      <JobCard key={r.job.idx} job={r.job} rank={rank} reason={r.reason} feedback={r.feedback} saved={r.saved}
        criteria={r.criteria} weights={weights} note={note}
        onLike={() => react(r.job.idx, "like")} onDislike={() => react(r.job.idx, "dislike")}
        onSave={() => toggleSave(r.job.idx, r.saved)} />
    );
  }

  async function remove(cid: string) {
    if (!window.confirm("Xóa cuộc trò chuyện này?")) return;
    await api.deleteConversation(cid);
    if (cid === id) navigate("/");
    loadList();
  }

  function onKey(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(text); }
  }

  return (
    <div className="chat-layout">
      <aside className="convs">
        <button className="btn primary wide" onClick={() => navigate("/")}>+ Cuộc trò chuyện mới</button>
        <ul>
          {convs.map((c) => (
            <li key={c.id} className={c.id === id ? "active" : ""}>
              <button className="conv-title" onClick={() => navigate("/c/" + c.id)} title={c.title}>{c.title}</button>
              <button className="icon-btn" aria-label="Xóa" onClick={() => remove(c.id)}>×</button>
            </li>
          ))}
          {convs.length === 0 && <li className="muted small-text pad">Chưa có cuộc trò chuyện nào.</li>}
        </ul>
      </aside>
      <section className="chat">
        <div className="chat-bar">
          <label className="inline">Chế độ
            <select value={mode} onChange={(e) => setMode(e.target.value as Mode)}>
              <option value="agent">Agent (LLM hiểu yêu cầu + tìm kiếm)</option>
              <option value="care">CARE (recommender + LLM)</option>
              <option value="recommender">Chỉ recommender</option>
            </select>
          </label>
        </div>
        <div className="log" aria-live="polite">
          <div className="bubble sys">{GREETING}</div>
          {messages.map((m) => (
            <div key={m.id} className={m.role === "user" ? "row-user" : "row-sys"}>
              <div className={"bubble " + (m.role === "user" ? "user" : "sys")}>
                {m.text}
                {m.role === "assistant" && m.entities.length > 0 && (
                  <div className="tags">{m.entities.map((e) => <span key={e} className="tag ent">{e}</span>)}</div>
                )}
                {m.role === "assistant" && m.mode && (
                  <div className="muted small-text">Chế độ: {m.mode}{m.latency_s !== null ? " · " + m.latency_s.toFixed(2) + "s" : ""}</div>
                )}
              </div>
              {m.recommendations.map((r) => card(r))}
              {m.top_count > m.recommendations.length && (
                <button className="btn ghost show-top" onClick={() => openTop(m.id)}>Xem top {m.top_count} việc làm</button>
              )}
            </div>
          ))}
          {busy && <div className="bubble sys typing">Đang tìm việc phù hợp...</div>}
          <div ref={endRef} />
        </div>
        {error && <div className="error" role="alert">{error}</div>}
        {messages.length === 0 && (
          <div className="hints">{HINTS.map((h) => <button key={h} className="chip" onClick={() => send(h)}>{h}</button>)}</div>
        )}
        <form className="composer" onSubmit={(e: FormEvent) => { e.preventDefault(); send(text); }}>
          <textarea value={text} onChange={(e) => setText(e.target.value)} onKeyDown={onKey} rows={1} maxLength={1000}
            placeholder="Ví dụ: Mình muốn tìm việc data analyst ở Hà Nội, biết sql và power bi" aria-label="Tin nhắn" />
          <button className="btn primary" disabled={busy || !text.trim()}>Gửi</button>
        </form>
      </section>
      {top && (
        <TopListModal title={`Top ${top.length} việc làm được gợi ý`} onClose={closeTop}>
          {error && <div className="error" role="alert">{error}</div>}
          <TopPanel recs={top} weights={weights} onWeights={changeWeights} skillKey={"carejobs.skills." + userId} renderCard={card} />
        </TopListModal>
      )}
    </div>
  );
}
