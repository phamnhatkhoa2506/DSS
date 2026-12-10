"""Tach cau tra loi cua LLM va cau mau khi khong co LLM."""
from server.services.responder import parse_reply, template_reply


def test_tach_tra_loi_va_ly_do():
    raw = "<think>nghĩ...</think>**TRẢ LỜI:**\nMình tìm được 2 tin hợp.\nBạn muốn ở đâu?\nLÝ DO:\n[1] Đúng vị trí\n[2] Gần nhà\n[9] thừa"
    reply, why = parse_reply(raw, 2)
    assert reply == "Mình tìm được 2 tin hợp.\nBạn muốn ở đâu?"
    assert why == {1: "Đúng vị trí", 2: "Gần nhà"}


def test_sai_dinh_dang_hoac_lan_tieng_trung():
    assert parse_reply("Đây là 5 tin.", 5) is None
    assert parse_reply("TRẢ LỜI: 這是工作", 1) is None
    _, why = parse_reply("Trả lời: Ổn.\nLý do:\n[1] 工程師 ở Đài Loan\n[2] Đúng kỹ năng", 2)
    assert why == {2: "Đúng kỹ năng"}


def test_cau_mau_hoi_thong_tin_con_thieu():
    t = template_reply(["role:backend", "skill:python"], set(), 5)
    assert "backend developer" in t and "kinh nghiệm" in t
