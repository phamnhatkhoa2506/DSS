// Diem phu hop = trung binh co trong so (SAW) cua cac tieu chi nguoi dung da neu.
export type Criterion = "role" | "level" | "loc" | "skill";
export type Weights = Record<Criterion, number>;

export const CRITERIA: Criterion[] = ["role", "level", "loc", "skill"];
export const LABELS: Record<Criterion, string> = { role: "Vị trí", level: "Cấp độ", loc: "Khu vực", skill: "Kỹ năng" };
export const DEFAULT_WEIGHTS: Weights = { role: 5, level: 3, loc: 3, skill: 4 };
export const MAX_WEIGHT = 5;

/** Phan tram phu hop; null khi khong co tieu chi nao de cham (hoac moi trong so lien quan bang 0). */
export function matchScore(criteria: Record<string, number>, weights: Weights): number | null {
  let sum = 0;
  let total = 0;
  for (const c of CRITERIA) {
    if (criteria[c] === undefined) continue;
    sum += weights[c] * criteria[c];
    total += weights[c];
  }
  return total > 0 ? Math.round((sum / total) * 100) : null;
}

export function load<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

export function save(key: string, value: unknown): void {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* trinh duyet chan luu tru: bo qua */
  }
}
