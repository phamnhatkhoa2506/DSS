import { useEffect, useState } from "react";
import { api, type Job } from "../api";
import JobCard from "../components/JobCard";

export default function Saved() {
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const [error, setError] = useState("");
  useEffect(() => { api.saved().then(setJobs).catch((e) => setError(e instanceof Error ? e.message : "Lỗi")); }, []);

  async function remove(idx: number) {
    await api.unsave(idx);
    setJobs((js) => (js ? js.filter((j) => j.idx !== idx) : js));
  }

  return (
    <div className="page">
      <h2>Việc đã lưu</h2>
      {error && <div className="error">{error}</div>}
      {jobs === null ? <p className="muted">Đang tải...</p> : jobs.length === 0 ? (
        <p className="muted">Bạn chưa lưu việc nào. Bấm Lưu ở kết quả gợi ý hoặc trang Tìm việc.</p>
      ) : (
        <div className="grid">{jobs.map((j) => <JobCard key={j.idx} job={j} saved onSave={() => remove(j.idx)} />)}</div>
      )}
    </div>
  );
}
