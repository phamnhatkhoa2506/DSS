import type { Job } from "../api";

interface Props {
  job: Job;
  rank?: number;
  reason?: string;
  feedback?: "like" | "dislike" | null;
  saved?: boolean;
  onLike?: () => void;
  onDislike?: () => void;
  onSave?: () => void;
}

const LEVEL: Record<string, string> = { fresher: "Fresher", junior: "Junior", mid: "Middle", senior: "Senior", lead: "Lead" };

export default function JobCard({ job, rank, reason, feedback, saved, onLike, onDislike, onSave }: Props) {
  return (
    <article className={"job" + (feedback === "dislike" ? " dim" : "")}>
      <div className="job-head">
        {rank !== undefined && <span className="rank">#{rank}</span>}
        <h3>{job.title}</h3>
      </div>
      <div className="job-meta">
        {job.company} · {job.location} · {LEVEL[job.level] ?? job.level} · {job.job_type}
        {job.salary ? " · " + job.salary : ""}
      </div>
      {job.skills.length > 0 && (
        <div className="tags">{job.skills.slice(0, 8).map((s) => <span key={s} className="tag">{s}</span>)}</div>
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
