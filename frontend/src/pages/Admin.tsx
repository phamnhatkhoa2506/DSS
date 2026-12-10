import { useCallback, useEffect, useState } from "react";
import { api, type Job, type Stats, type User } from "../api";
import { useAuth } from "../auth";

const fmt = (v: number | null) => (v === null ? "-" : v.toFixed(2) + "s");

export default function Admin() {
  const { user: me } = useAuth();
  const [stats, setStats] = useState<Stats | null>(null);
  const [users, setUsers] = useState<User[]>([]);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [total, setTotal] = useState(0);
  const [q, setQ] = useState("");
  const [page, setPage] = useState(1);
  const [error, setError] = useState("");
  const fail = (e: unknown) => setError(e instanceof Error ? e.message : "Lỗi");

  useEffect(() => { api.stats().then(setStats).catch(fail); api.adminUsers().then(setUsers).catch(fail); }, []);
  const loadJobs = useCallback(() => api.adminJobs({ q, page }).then((r) => { setJobs(r.items); setTotal(r.total); }).catch(fail), [q, page]);
  useEffect(() => { const t = setTimeout(loadJobs, 250); return () => clearTimeout(t); }, [loadJobs]);

  async function patchUser(u: User, body: { role?: string; is_active?: boolean }) {
    try { const n = await api.patchUser(u.id, body); setUsers((us) => us.map((x) => (x.id === n.id ? n : x))); setError(""); } catch (e) { fail(e); }
  }
  async function toggleJob(j: Job) {
    try { const n = await api.patchJob(j.idx, { is_active: !j.is_active }); setJobs((js) => js.map((x) => (x.idx === n.idx ? n : x))); } catch (e) { fail(e); }
  }

  const max = Math.max(1, ...(stats?.messages_per_day.map((d) => d.count) ?? [1]));
  const pages = Math.max(1, Math.ceil(total / 15));
  const cards: [string, string | number][] = stats ? [
    ["Người dùng", stats.users], ["Cuộc trò chuyện", stats.conversations], ["Tin nhắn", stats.messages],
    ["Việc đang hiển thị", stats.jobs_active + " / " + stats.jobs_total], ["Lượt thích", stats.likes],
    ["Lượt không hợp", stats.dislikes], ["Việc đã lưu", stats.saved],
    ["Độ trễ CARE", fmt(stats.avg_latency_care_s)], ["Độ trễ recommender", fmt(stats.avg_latency_recommender_s)], ["Độ trễ agent", fmt(stats.avg_latency_agent_s)],
  ] : [];
  return (
    <div className="page">
      <h2>Quản trị</h2>
      {error && <div className="error">{error}</div>}
      {stats && (
        <>
          <div className="stat-grid">
            {cards.map(([k, v]) => <div key={k} className="stat"><div className="stat-v">{v}</div><div className="muted">{k}</div></div>)}
          </div>
          <h3>Tin nhắn 14 ngày gần nhất</h3>
          <div className="bars">
            {stats.messages_per_day.length === 0 && <span className="muted">Chưa có dữ liệu</span>}
            {stats.messages_per_day.map((d) => (
              <div key={d.date} className="bar-col" title={d.date + ": " + d.count}>
                <div className="bar" style={{ height: (d.count / max) * 100 + "%" }} /><span className="bar-l">{d.date.slice(5)}</span>
              </div>
            ))}
          </div>
          <h3>Việc được thích nhiều nhất</h3>
          <ol>{stats.top_liked_jobs.map((t) => <li key={t.idx}>{t.title} - {t.company} ({t.likes})</li>)}
            {stats.top_liked_jobs.length === 0 && <li className="muted">Chưa có</li>}</ol>
        </>
      )}
      <h3>Người dùng</h3>
      <table className="table">
        <thead><tr><th>Email</th><th>Tên</th><th>Vai trò</th><th>Trạng thái</th><th /></tr></thead>
        <tbody>{users.map((u) => (
          <tr key={u.id}>
            <td>{u.email}</td><td>{u.display_name}</td><td>{u.role}</td><td>{u.is_active ? "Hoạt động" : "Đã khóa"}</td>
            <td className="actions">{u.id !== me?.id && <>
              <button className="btn small ghost" onClick={() => patchUser(u, { role: u.role === "admin" ? "user" : "admin" })}>{u.role === "admin" ? "Hạ quyền" : "Cấp admin"}</button>
              <button className="btn small ghost" onClick={() => patchUser(u, { is_active: !u.is_active })}>{u.is_active ? "Khóa" : "Mở khóa"}</button></>}</td>
          </tr>))}</tbody>
      </table>
      <h3>Danh mục việc làm</h3>
      <input className="search" placeholder="Tìm theo tên hoặc công ty" value={q} onChange={(e) => { setQ(e.target.value); setPage(1); }} />
      <table className="table">
        <thead><tr><th>Tiêu đề</th><th>Công ty</th><th>Địa điểm</th><th>Trạng thái</th><th /></tr></thead>
        <tbody>{jobs.map((j) => (
          <tr key={j.idx} className={j.is_active ? "" : "dim"}>
            <td>{j.title}</td><td>{j.company}</td><td>{j.location}</td><td>{j.is_active ? "Hiển thị" : "Đã ẩn"}</td>
            <td className="actions"><button className="btn small ghost" onClick={() => toggleJob(j)}>{j.is_active ? "Ẩn" : "Hiện"}</button></td>
          </tr>))}</tbody>
      </table>
      <div className="pager">
        <button className="btn ghost" disabled={page <= 1} onClick={() => setPage(page - 1)}>Trước</button>
        <span>Trang {page} / {pages}</span>
        <button className="btn ghost" disabled={page >= pages} onClick={() => setPage(page + 1)}>Sau</button>
      </div>
    </div>
  );
}
