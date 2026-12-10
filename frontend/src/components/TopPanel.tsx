import { useMemo, useState, type ReactNode } from "react";
import type { Rec } from "../api";
import { CRITERIA, DEFAULT_WEIGHTS, LABELS, MAX_WEIGHT, load, matchScore, save, type Criterion, type Weights } from "../match";

interface Props {
  recs: Rec[];
  weights: Weights;
  onWeights: (w: Weights) => void;
  skillKey: string; // khoa localStorage rieng cho tung tai khoan
  renderCard: (r: Rec, rank: number, note?: string) => ReactNode;
}

export default function TopPanel({ recs, weights, onWeights, skillKey, renderCard }: Props) {
  const [tab, setTab] = useState<"list" | "gap">("list");
  const [byScore, setByScore] = useState(false);
  const used = CRITERIA.filter((c) => recs.some((r) => r.criteria[c] !== undefined));

  const ordered = useMemo(() => {
    if (!byScore) return recs;
    // bang diem thi giu thu tu cua he goi y
    return [...recs].sort((a, b) => (matchScore(b.criteria, weights) ?? -1) - (matchScore(a.criteria, weights) ?? -1) || a.rank - b.rank);
  }, [recs, weights, byScore]);

  function change(c: Criterion, v: number) {
    onWeights({ ...weights, [c]: v });
    setByScore(true);
  }

  return (
    <>
      <div className="seg">
        <button className={"btn small" + (tab === "list" ? " primary" : "")} onClick={() => setTab("list")}>Danh sách</button>
        <button className={"btn small" + (tab === "gap" ? " primary" : "")} onClick={() => setTab("gap")}>Kỹ năng còn thiếu</button>
      </div>
      {tab === "gap" ? (
        <SkillGap recs={recs} skillKey={skillKey} />
      ) : (
        <>
          {used.length > 0 ? (
            <div className="panel">
              <strong>Mức quan trọng của từng tiêu chí</strong>
              {used.map((c) => (
                <label key={c} className="slider">
                  <span>{LABELS[c]}</span>
                  <input type="range" min={0} max={MAX_WEIGHT} step={1} value={weights[c]} onChange={(e) => change(c, Number(e.target.value))} />
                  <b>{weights[c]}</b>
                </label>
              ))}
              <div className="seg">
                <span className="muted small-text">Sắp xếp theo:</span>
                <button className={"btn small" + (!byScore ? " on" : "")} onClick={() => setByScore(false)}>Hệ gợi ý</button>
                <button className={"btn small" + (byScore ? " on" : "")} onClick={() => setByScore(true)}>Điểm phù hợp</button>
                <button className="btn small ghost" onClick={() => { onWeights(DEFAULT_WEIGHTS); setByScore(false); }}>Đặt lại</button>
              </div>
              <div className="muted small-text">
                Điểm phù hợp là mức khớp với tiêu chí bạn nêu (trọng số 0 = bỏ qua), không phải khả năng trúng tuyển. Chỉ xếp lại trong {recs.length} tin này.
              </div>
            </div>
          ) : (
            <div className="muted small-text">Chưa có tiêu chí (vị trí, cấp độ, khu vực, kỹ năng) để chấm điểm.</div>
          )}
          {ordered.map((r, i) => renderCard(r, byScore ? i + 1 : r.rank, byScore ? `Hệ gợi ý xếp #${r.rank}` : undefined))}
        </>
      )}
    </>
  );
}

function SkillGap({ recs, skillKey }: { recs: Rec[]; skillKey: string }) {
  const hasRole = recs.some((r) => r.criteria.role !== undefined);
  const [roleOnly, setRoleOnly] = useState(true);
  const [mine, setMine] = useState<string[]>(() => load<string[]>(skillKey, []));
  const pool = hasRole && roleOnly ? recs.filter((r) => r.criteria.role === 1) : recs;

  const rows = useMemo(() => {
    const count = new Map<string, number>();
    for (const r of pool) for (const s of r.gap_skills) count.set(s, (count.get(s) ?? 0) + 1);
    return [...count].filter(([s]) => !mine.includes(s)).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).slice(0, 12);
  }, [pool, mine]);

  function update(next: string[]) {
    setMine(next);
    save(skillKey, next);
  }

  return (
    <div className="panel">
      <strong>Kỹ năng được yêu cầu nhiều mà bạn chưa nhắc tới</strong>
      {hasRole && (
        <label className="inline">
          <input type="checkbox" checked={roleOnly} onChange={(e) => setRoleOnly(e.target.checked)} />
          Chỉ tính tin đúng vị trí
        </label>
      )}
      <div className="muted small-text">
        Thống kê trên {pool.length} tin, theo các kỹ năng ghi trong dữ liệu tin tuyển dụng (có thể chưa đầy đủ).
      </div>
      {rows.map(([skill, n]) => (
        <div key={skill} className="gap-row">
          <span className="gap-name">{skill}</span>
          <div className="gap-bar"><div style={{ width: (n / pool.length) * 100 + "%" }} /></div>
          <span className="muted small-text">{n}/{pool.length} tin</span>
          <button className="btn small" onClick={() => update([...mine, skill])}>Mình đã có</button>
        </div>
      ))}
      {rows.length === 0 && <div className="muted">Không còn kỹ năng nào để gợi ý thêm.</div>}
      {mine.length > 0 && (
        <div className="tags">
          <span className="muted small-text">Bạn đã đánh dấu là có (bấm để bỏ):</span>
          {mine.map((s) => <button key={s} className="chip" onClick={() => update(mine.filter((x) => x !== s))}>{s} ×</button>)}
        </div>
      )}
    </div>
  );
}
