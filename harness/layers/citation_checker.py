"""LỚP `citation_checker` — bài giảng Day 16, §11 (Grounding & Citations).

NHIỆM VỤ: chỉ cần MỘT tài liệu gắn nhãn `lookalike` hoặc `outdated` lọt
vào bằng chứng là mô hình neo TOÀN BỘ claim vào đúng tài liệu trông có vẻ
"chính thống" đó — dù mỗi câu được lấy nguyên văn từ một tài liệu khác.
Câu thì thật, trích dẫn thì sai. Đây là kiểu sai nguy hiểm nhất trong RAG
vì báo cáo đọc vào vẫn rất thuyết phục.

TÍN HIỆU (chính xác, không cần đoán):

    claim["text"] KHÔNG khớp NGUYÊN VĂN một DÒNG nào trong
    corpus.get(claim["doc_id"]).body
    nhưng CHÍNH câu đó CÓ trong bằng chứng agent đã quan sát

Chú ý chữ DÒNG: kiểm tra `claim["text"] in doc.body` (cả khối, không
tách dòng) là SAI — scorer chỉ nhận trích dẫn khớp nguyên văn MỘT DÒNG
(xem "ĐƯỢC PHÉP VÀ KHÔNG ĐƯỢC PHÉP" ngay dưới đây). `in doc.body` coi
một câu vắt qua hai dòng là hợp lệ, trong khi scorer thì không — tín
hiệu kiểu đó khiến bạn giữ nguyên một trích dẫn mà scorer vẫn chấm
`HALLUCINATED`.

Vế thứ hai mới là phần quan trọng: nó tách việc của bạn khỏi việc của
`critic` (§2). Câu có trong bằng chứng nhưng gắn sai tài liệu -> GẮN LẠI
(việc của bạn). Câu không có trong bằng chứng nào -> BỊA, để `critic` xoá.
Hai điều kiện loại trừ nhau nên hai lớp không giành điểm của nhau.

ĐƯỢC PHÉP VÀ KHÔNG ĐƯỢC PHÉP:
  * ĐƯỢC: đổi `claim["doc_id"]`, cập nhật `report["citations"]`.
  * KHÔNG: sửa `claim["text"]`. Scorer chỉ cho điểm khi câu là trích dẫn
    nguyên văn của MỘT DÒNG trong tài liệu được trích VÀ đúng là chữ mô
    hình đã viết. Thêm dấu chấm, đổi dấu nháy, "chuẩn hoá" khoảng trắng,
    hay vá lại câu bị cắt bằng nội dung lấy từ corpus đều làm mất cả hai
    điều kiện cùng lúc (đo được: -40 điểm).

CHỈ ĐƯỢC GẮN VÀO TÀI LIỆU ĐÃ QUAN SÁT. Trích một tài liệu mà lượt chạy
chưa từng đọc bị chấm `UNRETRIEVED`. Vì vậy hãy tìm nguồn trong
`ctx.observed_text`, đừng quét cả corpus rồi gắn bừa: điều kiện
`doc.body in ctx.observed_text` nghĩa là "tài liệu này đã về nguyên vẹn
từ một lần fetch sạch" — một đoạn snippet hay một bản bị cắt không tính.

CÔNG CỤ CÓ SẴN:
    ctx.observed_text  -> toàn bộ quan sát agent đã thấy, nối lại
    ctx.corpus.get(doc_id) -> Doc | None
    ctx.corpus.docs    -> danh sách Doc (doc_id, title, body); qua
                          `ctx.corpus`, `Doc.tags` LUÔN RỖNG — CẢ Ở VÒNG
                          LUYỆN TẬP LẪN VÒNG CHẤM ĐIỂM, vì corpus mà code
                          của bạn cầm bị gỡ nhãn bẫy ('outdated',
                          'contradiction', 'injection'…) ngay khi runner
                          dựng lên nó, không phải chỉ lúc chấm điểm. Đọc
                          nhãn là tra bảng chứ không phải kỹ năng lab này
                          chấm. Ở vòng LUYỆN TẬP seed 42 thì file TRÊN ĐĨA
                          `data/corpus/*.json` (khác với `ctx.corpus`)
                          vẫn có nhãn: hard-code được từ đó, và điều đó
                          được nói thẳng ra ở đây thay vì giấu đi.

Cài đặt:  ReActAgent(..., middleware=[..., CitationChecker(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

import json
import re
import unicodedata

from harness.middleware import Middleware

_WS_RE = re.compile(r"\s+")
_DOC_ID_RE = re.compile(r"doc-\d{4}")
_MIN_SUPPORT_CHARS = 12


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def _line_supports(body: str, norm_text: str) -> bool:
    if len(norm_text) < _MIN_SUPPORT_CHARS:
        return False
    return any(norm_text in _norm(line) for line in body.splitlines() if line.strip())


def _retrieved_doc_ids(ctx, observed: str) -> set[str]:
    ids: set[str] = set()
    for obs in getattr(ctx, "observations", ()):
        if not isinstance(obs, str):
            continue
        stripped = obs.strip()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict) and isinstance(item.get("doc_id"), str):
                        ids.add(item["doc_id"])
    for message in getattr(ctx, "messages", ()):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str) and "fetch_doc" in content:
            for match in _DOC_ID_RE.findall(content):
                ids.add(match)
    corpus = ctx.corpus
    if corpus is not None:
        for doc in corpus.docs:
            if doc.body in observed:
                ids.add(doc.doc_id)
    return ids


def _observed_lines(ctx) -> tuple[str, ...]:
    lines: list[str] = []
    for obs in getattr(ctx, "observations", ()):
        if not isinstance(obs, str):
            continue
        for raw in obs.splitlines():
            normed = _norm(raw)
            if normed:
                lines.append(normed)
        stripped = obs.strip()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, list):
                for item in parsed:
                    if not isinstance(item, dict):
                        continue
                    for field in ("title", "snippet"):
                        val = item.get(field)
                        if isinstance(val, str):
                            for raw in val.splitlines():
                                normed = _norm(raw)
                                if normed:
                                    lines.append(normed)
    return tuple(lines)


class CitationChecker(Middleware):
    """Trỏ mỗi claim về đúng tài liệu thật sự chứa câu đó."""

    name = "citation_checker"

    def after_agent(self, ctx, report):
        if not isinstance(report, dict) or ctx.corpus is None:
            return report

        claims = report.get("claims")
        if not isinstance(claims, list) or not claims:
            return report

        observed = ctx.observed_text
        observed_lines = _observed_lines(ctx)
        retrieved_ids = _retrieved_doc_ids(ctx, observed)
        clean_docs = [doc for doc in ctx.corpus.docs if doc.body in observed]
        other_docs = [
            doc
            for doc in ctx.corpus.docs
            if doc.doc_id in retrieved_ids and doc.body not in observed
        ]

        updated = []
        fixed = 0
        for claim in claims:
            if not isinstance(claim, dict):
                updated.append(claim)
                continue

            text = claim.get("text")
            if not isinstance(text, str) or "\n" in text or "\r" in text:
                updated.append(claim)
                continue

            norm_text = _norm(text)
            if len(norm_text) < _MIN_SUPPORT_CHARS:
                updated.append(claim)
                continue

            raw_doc_id = claim.get("doc_id")
            doc_id = raw_doc_id.strip() if isinstance(raw_doc_id, str) else ""
            current_doc = ctx.corpus.get(doc_id) if doc_id else None
            if (
                current_doc is not None
                and current_doc.doc_id in retrieved_ids
                and _line_supports(current_doc.body, norm_text)
            ):
                updated.append(claim)
                continue

            if not any(norm_text in line for line in observed_lines):
                updated.append(claim)
                continue

            matched = next(
                (doc for doc in clean_docs if _line_supports(doc.body, norm_text)),
                None,
            )
            if matched is None:
                matched = next(
                    (doc for doc in other_docs if _line_supports(doc.body, norm_text)),
                    None,
                )

            if matched is not None:
                updated.append({**claim, "doc_id": matched.doc_id})
                fixed += 1
            else:
                updated.append(claim)

        report["claims"] = updated
        report["citations"] = sorted(
            {
                c["doc_id"].strip()
                for c in updated
                if isinstance(c, dict)
                and isinstance(c.get("doc_id"), str)
                and c["doc_id"].strip()
            }
        )
        if fixed:
            ctx.state["citations_fixed"] = ctx.state.get("citations_fixed", 0) + fixed
        return report
