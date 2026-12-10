"""Bo nhan dien rang buoc phu dinh (care/negation.py) va phep ghep thu hang (scripts/eval_fusion.py)."""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from care.negation import demote, negated_constraints  # noqa: E402


def test_nhan_dien_dia_diem_cap_bac_vi_tri():
    assert negated_constraints("Tôi không muốn làm việc ở Hà Nội, chỉ muốn ở TP.HCM thôi.")["loc"] == {"Hà Nội"}
    assert negated_constraints("Mình chỉ muốn làm ở Hà Nội, không ở Hồ Chí Minh.")["loc"] == {"Hồ Chí Minh"}
    assert negated_constraints("Mình không muốn làm ở vị trí cấp độ senior.")["level"] == {"senior"}
    got = negated_constraints("Mình muốn cấp middle, không phải trưởng nhóm kỹ thuật.")
    assert got["level"] == {"lead"} and got["role"] == set()  # khong doc nham thanh role management
    assert negated_constraints("Mình muốn tránh vị trí tester.")["role"] == {"qa"}


def test_khong_bat_nham():
    assert not any(negated_constraints("Mình muốn làm data analyst ở Hà Nội, biết sql.").values())
    assert not any(negated_constraints('Mình đã xem tin "Thực tập - Không yêu cầu kinh nghiệm - Hồ Chí Minh" rồi.').values())
    assert not any(negated_constraints("Tin này không phù hợp. Mình thích Hà Nội.").values())


def test_demote_giu_thu_tu_va_khong_bo_tin():
    cat = SimpleNamespace(items=[SimpleNamespace(location=loc, level="mid", role="backend")
                                 for loc in ("Hà Nội", "Hồ Chí Minh", "Hà Nội", "Đà Nẵng")])
    neg = {"loc": {"Hà Nội"}, "level": set(), "role": set()}
    assert demote(cat, [0, 1, 2, 3], neg) == [1, 3, 0, 2]
    assert demote(cat, [0, 1], {"loc": set(), "level": set(), "role": set()}) == [0, 1]


def test_ghep_thu_hang():
    from eval_fusion import fuse

    cands = [10, 11, 12, 13]
    assert fuse(cands, [], 1.0, 5) == cands  # khong co LLM: giu thu tu he goi y
    assert fuse(cands, [13, 12], 1.0, 5)[0] in (12, 13)  # LLM keo tin len
    assert fuse(cands, [13, 12], 100.0, 5) == cands  # trong so he goi y rat lon: gan nhu thu tu cu
