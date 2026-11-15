"""Job catalog: clean the raw MEDAJob export into items + an entity vocabulary.

CARE works with two kinds of entities (paper, Sec. 3 / Fig. 1):
  * item entities       -> a job posting          ("job:<idx>")
  * attribute entities  -> skill / role / location / level / type
Both are placed in one id space so a single sequential model can consume them.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

PAD, MASK = "[PAD]", "[MASK]"

LOCATIONS = {
    "ha noi": "Hà Nội",
    "ho chi minh": "Hồ Chí Minh",
    "sai gon": "Hồ Chí Minh",
    "da nang": "Đà Nẵng",
    "can tho": "Cần Thơ",
    "binh duong": "Bình Dương",
    "dong nai": "Đồng Nai",
    "hai phong": "Hải Phòng",
    "remote": "Remote",
}

# (family, regex on diacritic-folded lowercase title). First match wins.
ROLE_RULES: list[tuple[str, str]] = [
    ("non_it", r"kinh doanh|ke toan|sales|marketing|accountant|nhan su|hr |tuyen dung|ban hang|phap che|"
                r"brand|growth|dien tu|dien nhe|bao tri dien|vien thong|lap dat|\biso\b|hoc bong|bang rong"),
    ("ml_ai", r"machine learning|\bai\b|nlp|computer vision|llm|deep learning|data scien|\bml\b|khoa hoc du lieu"),
    ("data_eng", r"data engineer|\betl\b|big data|ky su du lieu|tich hop du lieu|data platform"),
    ("data_analyst", r"data analy|business intelligence|\bbi\b|phan tich|product data|du lieu|\bdata\b|rui ro"),
    ("ba_po", r"business analy|nghiep vu|product owner|product manager|\bba\b|\bpo\b"),
    ("fullstack", r"full.?stack"),
    ("mobile", r"mobile|android|\bios\b|flutter|react native"),
    ("frontend", r"front.?end|react|angular|vue|\bui\b|javascript engineer"),
    ("devops_cloud", r"devops|cloud|\bsre\b|system engineer|sysadmin|infrastructure|he thong|ha tang"),
    ("qa", r"\bqa\b|tester|testing|kiem thu|\bqc\b|dam bao chat luong|quality"),
    ("security_network", r"security|network|presale|an ninh|bao mat|\bmang\b|\biam\b"),
    ("it_support", r"helpdesk|help desk|it support|nhan vien it|it admin|ho tro|cntt|it application|"
                   r"van hanh|ky thuat vien|bao tri|it supervisor"),
    ("embedded", r"embedded|firmware|nhung|tu dong hoa"),
    ("management", r"manager|truong phong|truong nhom|project manager|quan ly du an|team ?lead|supervisor|"
                   r"pho truong|chu nhiem|quan ly"),
    ("backend", r"back.?end|java|spring|\.net|php|golang|node|python|c#|\bapi\b"),
    ("software", r"developer|engineer|lap trinh|programmer|software|erp|phan mem|ky su|\bapp\b|ung dung"),
]

SKILL_ALIASES = {
    "reactjs": "react", "react.js": "react", "nodejs": "node.js", "node": "node.js",
    "restful api": "rest api", "rest": "rest api", "restful": "rest api", "api": "rest api",
    "ml": "machine learning", "k8s": "kubernetes", "postgres": "postgresql", "js": "javascript",
    "ts": "typescript", "powerbi": "power bi", "scikit learn": "scikit-learn", "sklearn": "scikit-learn",
    "springboot": "spring boot", "ci cd": "ci/cd", "cicd": "ci/cd",
}
# skills the raw export splits into several tokens
SKILL_MERGE = [("machine", "learning"), ("deep", "learning"), ("power", "bi"), ("computer", "vision"),
               ("spring", "boot"), ("data", "analysis"), ("rest", "api")]
# generic skills carry no signal (they appear in >40% of jobs): kept on the item but not used as entities
GENERIC_SKILLS = {"git", "english", "agile", "database", "cloud", "rest api", "api testing", "jira"}
# keywords scanned from title/description to enrich sparse skill lists
SKILL_LEXICON = [
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "golang", "php", "ruby", "kotlin", "swift", "dart",
    "react", "angular", "vue", "node.js", "spring boot", "spring", "django", "flask", "fastapi", ".net", "flutter",
    "sql", "postgresql", "mysql", "mongodb", "redis", "docker", "kubernetes", "aws", "azure", "gcp", "linux",
    "terraform", "ansible", "jenkins", "ci/cd", "microservices", "pandas", "tensorflow", "pytorch", "scikit-learn",
    "machine learning", "deep learning", "nlp", "llm", "computer vision", "power bi", "tableau", "excel", "etl",
    "spark", "hadoop", "airflow", "selenium", "playwright", "postman", "manual testing", "automation testing",
    "scrum", "business analysis", "html", "css", "qt", "embedded",
]


def fold(text: object) -> str:
    """Lower-case and strip Vietnamese diacritics (Đà Nẵng -> da nang)."""
    s = str(text if pd.notna(text) else "").lower().replace("đ", "d")
    s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", s).strip()


def parse_skills(raw: object, extra_text: str = "") -> list[str]:
    toks: list[str] = []
    s = str(raw if pd.notna(raw) else "")
    try:
        data = json.loads(s)
        toks = [str(x) for x in data] if isinstance(data, list) else [s]
    except Exception:
        toks = [x for x in re.split(r"[,;|]", s)]
    toks = [re.sub(r"[\[\]'\"]", "", t).strip().lower() for t in toks]
    toks = [t for t in toks if t]
    merged, i = [], 0
    while i < len(toks):
        if i + 1 < len(toks) and (toks[i], toks[i + 1]) in SKILL_MERGE:
            merged.append(f"{toks[i]} {toks[i + 1]}")
            i += 2
        else:
            merged.append(toks[i])
            i += 1
    folded = fold(extra_text)
    for kw in SKILL_LEXICON:
        if re.search(rf"(?<![a-z0-9+#.]){re.escape(kw)}(?![a-z0-9+#])", folded):
            merged.append(kw)
    out: list[str] = []
    for t in merged:
        t = SKILL_ALIASES.get(t, t)
        if t and t not in out and len(t) <= 30:
            out.append(t)
    return out


def norm_location(raw: object) -> str:
    f = fold(raw)
    for key, name in LOCATIONS.items():
        if key in f:
            return name
    return str(raw).strip().title() if pd.notna(raw) and str(raw).strip() else "Khác"


def norm_type(raw: object) -> str:
    f = fold(raw)
    if "intern" in f or "thuc tap" in f:
        return "internship"
    if "remote" in f:
        return "remote"
    if "hybrid" in f or "linh hoat" in f:
        return "hybrid"
    return "full-time"


def norm_level(raw: object, title: str = "") -> str:
    f = fold(raw) + " " + fold(title)
    if re.search(r"intern|thuc tap|sinh vien|fresher|no experience|khong yeu cau|duoi 1 nam|entry", f):
        return "fresher"
    if re.search(r"lead|manager|quan ly|truong phong|head", f):
        return "lead"
    if re.search(r"senior|5\+|tren 5|5 nam|8\+", f):
        return "senior"
    if re.search(r"junior", f):
        return "junior"
    if re.search(r"\b1 ?(-|nam|year)|1-3|1 nam", f) and not re.search(r"\b[2-9]", f):
        return "junior"
    return "mid"


def role_family(title: str) -> str:
    f = " " + fold(title) + " "
    for fam, pat in ROLE_RULES:
        if re.search(pat, f):
            return fam
    return "other"


def clean_title(title: str) -> str:
    t = re.sub(r"\s+\d+$", "", str(title).strip())  # synthetic numeric suffix "… 41"
    return re.sub(r"\s+", " ", t)


@dataclass
class Item:
    idx: int  # dense item index (0..N-1)
    job_id: int
    title: str
    company: str
    location: str
    job_type: str
    level: str
    role: str
    skills: list[str]
    salary: str
    description: str
    label: str = ""  # unique human label "Title - Company"
    link: str = ""  # original posting URL (shown in the app)

    def text(self) -> str:
        return (f"{self.title} {self.role.replace('_', ' ')} {self.level} {self.location} "
                f"{self.job_type} {' '.join(self.skills)} {self.description[:200]}")


@dataclass
class Catalog:
    items: list[Item]
    # entity vocabulary: id 0 = PAD, 1 = MASK, then items, then attributes
    entities: list[str] = field(default_factory=list)
    ent2id: dict[str, int] = field(default_factory=dict)
    n_items: int = 0

    # -- construction -------------------------------------------------------
    @classmethod
    def from_items(cls, items: list[Item]) -> "Catalog":
        cat = cls(items=items, n_items=len(items))
        names = [PAD, MASK] + [f"job:{it.idx}" for it in items]
        attrs: list[str] = []
        for it in items:
            attrs += [f"role:{it.role}", f"loc:{it.location}", f"level:{it.level}", f"type:{it.job_type}",
                      f"company:{it.company}"]
            attrs += [f"skill:{s}" for s in it.skills if s not in GENERIC_SKILLS]
        # keep attributes seen at least twice so the vocab stays meaningful
        counts: dict[str, int] = {}
        for a in attrs:
            counts[a] = counts.get(a, 0) + 1
        names += sorted(a for a, c in counts.items() if c >= 2)
        cat.entities = names
        cat.ent2id = {n: i for i, n in enumerate(names)}
        return cat

    # -- ids ----------------------------------------------------------------
    @property
    def item_offset(self) -> int:
        return 2

    def item_eid(self, item_idx: int) -> int:
        return self.item_offset + item_idx

    def eid_to_item(self, eid: int) -> int | None:
        j = eid - self.item_offset
        return j if 0 <= j < self.n_items else None

    @property
    def n_entities(self) -> int:
        return len(self.entities)

    def attr_ids(self, item: Item) -> list[int]:
        keys = [f"role:{item.role}", f"loc:{item.location}", f"level:{item.level}", f"type:{item.job_type}",
                f"company:{item.company}"]
        keys += [f"skill:{s}" for s in item.skills if s not in GENERIC_SKILLS]
        return [self.ent2id[k] for k in keys if k in self.ent2id]

    # -- persistence --------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for it in self.items:
                f.write(json.dumps(it.__dict__, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "Catalog":
        with open(path, encoding="utf-8") as f:
            items = [Item(**json.loads(line)) for line in f if line.strip()]
        return cls.from_items(items)


def build_catalog(job_csv: str | Path, only_open: bool = True) -> Catalog:
    df = pd.read_csv(job_csv, encoding="utf-8-sig")
    if only_open and "status" in df:
        df = df[df.status.fillna("open").str.lower().isin(["open", "active"])]
    items: list[Item] = []
    seen_label: dict[str, int] = {}
    seen_post: set[tuple[str, str, str]] = set()
    for _, r in df.iterrows():
        title = clean_title(r.job_title)
        if not title:
            continue
        post_key = (fold(title), fold(r.company_name), norm_location(r.job_location))
        if post_key in seen_post:  # the export contains verbatim duplicate postings
            continue
        seen_post.add(post_key)
        desc = re.sub(r"\s+", " ", str(r.job_description if pd.notna(r.job_description) else "")).strip()
        skills = parse_skills(r.job_skills, f"{title} {desc[:400]}")
        company = str(r.company_name).strip() if pd.notna(r.company_name) else "N/A"
        label = f"{title} - {company}"
        seen_label[label] = seen_label.get(label, 0) + 1
        if seen_label[label] > 1:  # keep labels unique so LLM output can be mapped back unambiguously
            label = f"{label} #{seen_label[label]}"
        lo, hi = r.salary_min, r.salary_max
        salary = " - ".join(str(x) for x in (lo, hi) if pd.notna(x)) if (pd.notna(lo) or pd.notna(hi)) else "Thỏa thuận"
        items.append(Item(
            idx=len(items), job_id=int(r.id), title=title, company=company,
            location=norm_location(r.job_location), job_type=norm_type(r.job_type),
            level=norm_level(r.experience_level, title), role=role_family(title),
            skills=skills, salary=salary, description=desc[:600], label=label,
            link=str(r.link).strip() if "link" in df and pd.notna(r.link) else "",
        ))
    return Catalog.from_items(items)
