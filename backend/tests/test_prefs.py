"""Yeu cau hien tai qua nhieu luot: luot moi thay the vi tri/cap bac/khu vuc cu, phu dinh theo lan nhac gan nhat."""
from server.services.engine import current_prefs, engine


def U(text, **kw):
    return {"role": "user", "text": text, **kw}


def prefs(*turns):
    engine.load()
    return current_prefs(list(turns), engine.cat)


def test_doi_khu_vuc_thay_the_khu_vuc_cu():
    p = prefs(U("Mình là fresher, muốn làm backend developer ở Hà Nội"), U("À thôi, cho mình ở HCM nhé"))
    assert p.stale == {"loc:Hà Nội"} and not p.neg_locs


def test_tu_noi_them_giu_ca_hai_khu_vuc():
    assert prefs(U("backend developer ở Hà Nội"), U("Đà Nẵng cũng được")).stale == set()


def test_phu_dinh_viet_tat_va_giu_khu_vuc_cu():
    p = prefs(U("backend developer ở Đà Nẵng"), U("không muốn ở HCM"))
    assert p.neg_locs == {"Hồ Chí Minh"} and "loc:Đà Nẵng" not in p.stale


def test_phu_dinh_roi_doi_y():
    p = prefs(U("backend developer, không muốn làm ở Hà Nội"), U("thôi Hà Nội cũng được"))
    assert not p.neg_locs and not p.stale


def test_phu_dinh_cap_bac_va_vi_tri():
    p = prefs(U("Mình muốn làm data analyst ở Hà Nội, không muốn vị trí senior và tránh vị trí tester"))
    assert p.avoid["level"] == {"senior"} and p.avoid["role"] == {"qa"}
    assert {"level:senior", "role:qa"} <= p.stale  # khong dua vao recommender nhu dieu nguoi dung muon
    assert "role:data_analyst" not in p.stale


def test_phu_dinh_cap_bac_roi_doi_y():
    p = prefs(U("data analyst, không phải senior"), U("thôi senior cũng được"))
    assert not p.avoid["level"]


def test_doi_vi_tri_va_bo_qua_luot_phan_hoi():
    p = prefs(U("tìm việc tester ở HCM"), U("đổi sang backend developer nhé"),
              U("Tin QA Engineer - X nhìn khá ổn, mình thích kiểu này.", kind="feedback", job=0, value="like"))
    assert p.stale == {"role:qa"}
