import { useEffect, useState } from "react";
import { api, type Job } from "../api";
import JobCard from "../components/JobCard";

export default function Jobs() {
  const [q, setQ] = useState("");
  const [location, setLocation] = useState("");
  const [level, setLevel] = useState("");
  const [role, setRole] = useState("");
  const [page, setPage] = useState(1);
  const [items, setItems] = useState<Job[]>([]);
  const [total, setTotal] = useState(0);
  const [savedIds, setSavedIds] = useState<Set<number>>(new Set());
  const [filters, setFilters] = useState<{ locations: string[]; levels: string[]; roles: string[] }>({ locations: [], levels: [], roles: [] });
  const [error, setError] = useState("");

  useEffect(() => {
    api.filters().then(setFilters).catch(() => undefined);
    api.saved().then((s) => setSavedIds(new Set(s.map((j) => j.idx)))).catch(() => undefined);
  }, []);

  useEffect(() => {
    const t = setTimeout(() => {
      api.jobs({ q, location, level, role, page }).then((r) => { setItems(r.items); setTotal(r.total); setError(""); })
        .catch((e) => setError(e instanceof Error ? e.message : "Lỗi"));
    }, 250);
    return () => clearTimeout(t);
  }, [q, location, level, role, page]);

  async function toggle(idx: number) {
    const has = savedIds.has(idx);
    try {
      if (has) await api.unsave(idx); else await api.save(idx);
      setSavedIds((s) => { const n = new Set(s); if (has) n.delete(idx); else n.add(idx); return n; });
    } catch (e) { setError(e instanceof Error ? e.message : "Lỗi"); }
  }

  const pages = Math.max(1, Math.ceil(total / 12));
  const onFilter = (set: (v: string) => void, v: string) => { set(v); setPage(1); };
  return (
    <div className="page">
      <h2>Tìm việc làm</h2>
      <div className="filters">
        <input placeholder="Tìm theo tên việc hoặc công ty" value={q} onChange={(e) => onFilter(setQ, e.target.value)} />
        <select value={location} onChange={(e) => onFilter(setLocation, e.target.value)}>
          <option value="">Mọi địa điểm</option>{filters.locations.map((l) => <option key={l}>{l}</option>)}
        </select>
        <select value={level} onChange={(e) => onFilter(setLevel, e.target.value)}>
          <option value="">Mọi cấp bậc</option>{filters.levels.map((l) => <option key={l}>{l}</option>)}
        </select>
        <select value={role} onChange={(e) => onFilter(setRole, e.target.value)}>
          <option value="">Mọi nhóm vị trí</option>{filters.roles.map((l) => <option key={l}>{l}</option>)}
        </select>
      </div>
      {error && <div className="error">{error}</div>}
      <p className="muted">{total} việc làm</p>
      <div className="grid">
        {items.map((j) => <JobCard key={j.idx} job={j} saved={savedIds.has(j.idx)} onSave={() => toggle(j.idx)} />)}
      </div>
      <div className="pager">
        <button className="btn ghost" disabled={page <= 1} onClick={() => setPage(page - 1)}>Trước</button>
        <span>Trang {page} / {pages}</span>
        <button className="btn ghost" disabled={page >= pages} onClick={() => setPage(page + 1)}>Sau</button>
      </div>
    </div>
  );
}
