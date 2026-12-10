import type { Job } from "../api";
import { CRITERIA, LABELS, matchScore, type Weights } from "../match";

interface Props {
  job: Job;
  rank?: number;
  reason?: string;
  criteria?: Record<string, number>;
  weights?: Weights;
  note?: string;
  feedback?: "like" | "dislike" | null;
  saved?: boolean;
  onLike?: () => void;
  onDislike?: () => void;
  onSave?: () => void;
}

const LEVEL: Record<string, string> = { fresher: "Fresher", junior: "Junior", mid: "Middle", senior: "Senior", lead: "Lead" };

export default function JobCard({ job, rank, reason, criteria, weights, note, feedback, saved, onLike, onDislike, onSave }: Props) {
  const score = criteria && weights ? matchScore(criteria, weights) : null;
  return (
    <article className={"job" + (feedback === "dislike" ? " dim" : "")}>
      <div className="job-head">
        {rank !== undefined && <span className="rank">#{rank}</span>}
        <h3>{job.title}</h3>
        {score !== null && (
          <span className={"score " + (score >= 75 ? "high" : score >= 50 ? "mid" : "low")}
            title="Mức khớp với tiêu chí bạn nêu, không phải khả năng trúng tuyển">Phù hợp {score}%</span>
        )}
      </div>
      <div className="job-meta">
        {job.company} · {job.location} · {LEVEL[job.level] ?? job.level} · {job.job_type}
        {job.salary ? " · " + job.salary : ""}
      </div>
      {job.skills.length > 0 && (
        <div className="tags">{job.skills.slice(0, 8).map((s) => <span key={s} className="tag">{s}</span>)}</div>
      )}
      {score !== null && criteria && (
        <div className="breakdown">
          {CRITERIA.filter((c) => criteria[c] !== undefined).map((c) => (
            <span key={c} className={criteria[c] >= 1 ? "ok" : criteria[c] > 0 ? "part" : "no"}>
              {LABELS[c]} {Math.round(criteria[c] * 100)}%
            </span>
          ))}
          {note && <span className="muted">{note}</span>}
        </div>
      )}
      {reason && <div className="reason">{reason}</div>}
      <div className="job-actions">
        {onLike && <button className={"btn small" + (feedback === "like" ? " on" : "")} onClick={onLike}>Thích</button>}
        {onDislike && <button className={"btn small" + (feedback === "dislike" ? " off" : "")} onClick={onDislike}>Không hợp</button>}
        {onSave && <button className={"btn small" + (saved ? " on" : "")} onClick={onSave}>{saved ? "Đã lưu" : "Lưu"}</button>}
        {job.link && <a className="btn small ghost" href={job.link} target="_blank" rel="noreferrer">Xem tin</a>}
      </div>
    </article>
  );
}
