export interface User { id: number; email: string; display_name: string; role: "user" | "admin"; is_active: boolean; created_at: string }
export interface Job {
  idx: number; title: string; company: string; location: string; level: string; job_type: string; role: string;
  skills: string[]; salary: string | null; description: string; link: string | null; is_active: boolean;
}
export interface Rec { rank: number; reason: string; job: Job; feedback: "like" | "dislike" | null; saved: boolean;
  criteria: Record<string, number>; gap_skills: string[] }
export interface Message {
  id: number; role: "user" | "assistant"; text: string; mode: string | null; latency_s: number | null;
  entities: string[]; created_at: string; recommendations: Rec[]; top_count: number;
}
export type Mode = "care" | "recommender" | "agent";
export interface Conversation { id: string; title: string; mode: Mode; created_at: string; updated_at: string }
export interface ConversationDetail extends Conversation { messages: Message[] }
export interface JobPage { items: Job[]; total: number; page: number; page_size: number }
export interface Stats {
  users: number; conversations: number; messages: number; jobs_total: number; jobs_active: number; likes: number;
  dislikes: number; saved: number; avg_latency_care_s: number | null; avg_latency_recommender_s: number | null; avg_latency_agent_s: number | null;
  replies_by_mode: Record<string, number>; messages_per_day: { date: string; count: number }[];
  top_liked_jobs: { idx: number; title: string; company: string; likes: number }[];
}

const BASE = "/api/v1";
const KEY = "carejobs.token";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) { super(message); this.status = status; }
}

export const getToken = (): string | null => localStorage.getItem(KEY);
export const setToken = (t: string | null): void => { if (t) localStorage.setItem(KEY, t); else localStorage.removeItem(KEY); };

async function req<T>(method: string, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = {};
  const token = getToken();
  if (token) headers["Authorization"] = "Bearer " + token;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const res = await fetch(BASE + path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  if (res.status === 401 && token) {
    setToken(null);
    window.dispatchEvent(new Event("carejobs:unauth"));
  }
  if (!res.ok) {
    let msg = "Lỗi " + res.status;
    try {
      const j = await res.json();
      if (typeof j.detail === "string") msg = j.detail;
      else if (Array.isArray(j.detail) && j.detail[0]?.msg) msg = String(j.detail[0].msg).replace("Value error, ", "");
    } catch { /* khong co noi dung JSON */ }
    throw new ApiError(res.status, msg);
  }
  return res.status === 204 ? (undefined as T) : ((await res.json()) as T);
}

const qs = (o: Record<string, string | number | undefined>): string => {
  const p = new URLSearchParams();
  Object.entries(o).forEach(([k, v]) => { if (v !== undefined && v !== "") p.set(k, String(v)); });
  const s = p.toString();
  return s ? "?" + s : "";
};

export const api = {
  register: (email: string, password: string, display_name: string) =>
    req<{ access_token: string; user: User }>("POST", "/auth/register", { email, password, display_name }),
  login: (email: string, password: string) => req<{ access_token: string; user: User }>("POST", "/auth/login", { email, password }),
  me: () => req<User>("GET", "/auth/me"),
  conversations: () => req<Conversation[]>("GET", "/conversations"),
  createConversation: (mode: string) => req<Conversation>("POST", "/conversations", { mode }),
  conversation: (id: string) => req<ConversationDetail>("GET", "/conversations/" + id),
  deleteConversation: (id: string) => req<void>("DELETE", "/conversations/" + id),
  send: (id: string, text: string, mode: string, n: number) => req<Message>("POST", "/conversations/" + id + "/messages", { text, mode, n }),
  top: (id: string, messageId: number) => req<Rec[]>("GET", "/conversations/" + id + "/messages/" + messageId + "/top"),
  feedback: (id: string, job_idx: number, value: "like" | "dislike") => req<void>("POST", "/conversations/" + id + "/feedback", { job_idx, value }),
  jobs: (p: { q?: string; location?: string; level?: string; role?: string; page?: number }) => req<JobPage>("GET", "/jobs" + qs({ ...p, page_size: 12 })),
  filters: () => req<{ locations: string[]; levels: string[]; roles: string[] }>("GET", "/jobs/filters"),
  saved: () => req<Job[]>("GET", "/saved"),
  save: (idx: number) => req<void>("PUT", "/saved/" + idx),
  unsave: (idx: number) => req<void>("DELETE", "/saved/" + idx),
  stats: () => req<Stats>("GET", "/admin/stats"),
  adminUsers: () => req<User[]>("GET", "/admin/users"),
  patchUser: (id: number, body: { role?: string; is_active?: boolean }) => req<User>("PATCH", "/admin/users/" + id, body),
  adminJobs: (p: { q?: string; page?: number }) => req<JobPage>("GET", "/admin/jobs" + qs({ ...p, page_size: 15 })),
  patchJob: (idx: number, body: { is_active?: boolean }) => req<Job>("PATCH", "/admin/jobs/" + idx, body),
};
