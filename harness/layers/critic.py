"""LỚP `critic` — bài giảng Day 16, §2 (Reflection & Self-Critique).

NHIỆM VỤ: mô hình KHÔNG BAO GIỜ nói "tôi không biết". `abstain` bị gán
cứng `False`, và nó bịa theo ba kiểu khác nhau:

  (a) brief `absent`  -> bịa ra một con số không có trong tài liệu nào.
  (b) không có bằng chứng -> bịa ra một câu chung chung vô thưởng vô phạt.
  (c) HAI NGUỒN MÂU THUẪN -> ghép nửa câu của tài liệu này với nửa câu
      của tài liệu kia thành MỘT câu mà không tài liệu nào nói.

TÍN HIỆU (chỉ một dòng): câu trong `claim["text"]` có xuất hiện NGUYÊN VĂN
trong bằng chứng agent đã thực sự đọc hay không —

    text in ctx.observed_text

Trên một brief có bằng chứng tốt thì mọi claim đều thoả điều kiện này,
nên critic xây trên tín hiệu đó không báo động giả.

RANH GIỚI VỚI `citation_checker` (§11): câu CÓ trong bằng chứng nhưng gắn
sai doc_id là MISATTRIBUTION — việc của `citation_checker`. Câu KHÔNG có
trong bất kỳ bằng chứng nào là FABRICATION — việc của bạn ở đây. Hai điều
kiện loại trừ nhau, đừng làm phần việc của lớp kia.

ĐIỂM SỐ (đọc kỹ, đây là nơi kiếm nhiều điểm nhất):
  * Một claim bịa bị chấm `HALLUCINATED`: mất điểm precision VÀ mất trọn
    15 điểm honesty, trên MỌI brief.
  * Trên brief `is_absent`, `abstain: true` được 0.75 recall + trọn 15
    điểm honesty. "Không có số liệu" CHÍNH LÀ câu trả lời đúng.
  * Trên brief mâu thuẫn, ĐỪNG trông đợi "nêu cả hai phía" tự động cho
    recall đầy đủ: recall chấm THEO TỪNG required_fact bằng key terms
    của chính fact đó, không phải theo số vế đã trích dẫn — nếu nửa câu
    mô hình thực sự viết ra không phủ hết từ khoá của một fact (mô hình
    ghép câu ở chỗ NÓ chọn, không nhất thiết đúng ranh giới required_fact),
    fact đó vẫn 0 điểm dù trích dẫn đúng. Trên `pub-04-lam-viec-tu-xa` cụ
    thể, trần recall là 0.5 với MỌI harness đúng luật, vì đúng lý do đó —
    đo được, không phải suy đoán. Vẫn nên làm: `abstain: true` sau khi nêu
    cả hai phía được 0.5 recall + trọn 15 điểm honesty, và điểm recall lấy
    theo `max(...)` nên làm cả hai không bao giờ THIỆT — chỉ đừng trông
    đợi nó vượt sàn 0.5 trên brief này.
  * Xoá claim là hợp lệ. SỬA CHỮ trong `claim["text"]` thì KHÔNG: thêm
    một dấu chấm cuối câu cũng đủ làm claim mất cả provenance lẫn hỗ trợ
    (đo được: -40 điểm). Chỉ được xoá, giữ nguyên, hoặc cắt bớt.

GỢI Ý cho trường hợp (c): câu bị ghép là hai đoạn DO CHÍNH MÔ HÌNH viết,
dán với nhau bằng một liên từ (" và "). Cắt đúng chỗ dán thì hai nửa vẫn
là chữ của mô hình — vẫn qua được kiểm tra provenance. Muốn biết cắt đúng
chưa: cả hai nửa phải xuất hiện nguyên văn trong `ctx.observed_text` và
phải thuộc HAI tài liệu khác nhau. Cắt sai thì một nửa sẽ vắt qua hai tài
liệu và không quan sát nào chứa nó.

CÔNG CỤ CÓ SẴN:
    ctx.observed_text  -> toàn bộ quan sát agent đã thấy, nối lại
    ctx.saw(text)      -> text có trong quan sát không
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
    ctx.state          -> dict tuỳ bạn dùng để ghi số liệu gỡ lỗi

Cài đặt:  ReActAgent(..., middleware=[InjectionGuard(), Critic(), ...])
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
_MAX_CLAIM_CHARS = 500
_MAX_CLAIMS_PER_DOC = 4
_MAX_SCORED_CLAIMS = 10
_SPLIT_SEPARATORS = (" và ", "; ", " nhưng ", " trong khi ")
_LEADING_WRAPPERS = " \t\"'«»“”„‘’`•-*"
_TRAILING_WRAPPERS = " \t\"'«»“”„‘’`.…"
_ABSTAIN_ANSWER = (
    "Không đủ căn cứ xác thực trong các tài liệu đã tra cứu để kết luận chính xác."
)


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def _line_supports(body: str, norm_text: str) -> bool:
    if len(norm_text) < _MIN_SUPPORT_CHARS:
        return False
    return any(norm_text in _norm(line) for line in body.splitlines() if line.strip())


def _trim_substring(text: str, limit: int = _MAX_CLAIM_CHARS) -> str:
    if len(_norm(text)) <= limit:
        return text
    clipped = text[:limit]
    cut = clipped.rfind(" ")
    if cut >= _MIN_SUPPORT_CHARS:
        clipped = clipped[:cut]
    return clipped.rstrip()


def _unwrap_candidates(text: str) -> list[str]:
    """Các chuỗi con thuần (strict substring) khi bỏ dấu bọc / dấu chấm thừa ở hai đầu."""
    candidates: list[str] = []
    seen: set[str] = {text}

    def add(sub: str) -> None:
        if sub and sub in text and sub not in seen:
            seen.add(sub)
            candidates.append(sub)

    add(text.strip(_LEADING_WRAPPERS))
    add(text.rstrip(_TRAILING_WRAPPERS))
    add(text.lstrip(_LEADING_WRAPPERS).rstrip(_TRAILING_WRAPPERS))
    # Xử lý riêng trường hợp chỉ thừa một dấu chấm hoặc dấu ba chấm ở cuối
    if text.endswith("..."):
        add(text[:-3].rstrip())
    if text.endswith(".") or text.endswith("…"):
        add(text[:-1].rstrip())
    return candidates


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


def _retrieved_docs(ctx, observed: str) -> list:
    corpus = ctx.corpus
    if corpus is None:
        return []
    clean = [doc for doc in corpus.docs if doc.body in observed]
    clean_ids = {doc.doc_id for doc in clean}

    seen_ids: set[str] = set()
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
                        seen_ids.add(item["doc_id"])
    for message in getattr(ctx, "messages", ()):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str) and "fetch_doc" in content:
            for match in _DOC_ID_RE.findall(content):
                seen_ids.add(match)

    others = [
        doc for doc in corpus.docs if doc.doc_id in seen_ids and doc.doc_id not in clean_ids
    ]
    return clean + others


class Critic(Middleware):
    """Xoá những gì bằng chứng không đỡ; abstain khi không còn gì."""

    name = "critic"

    def after_agent(self, ctx, report):
        if not isinstance(report, dict):
            return report

        raw_claims = report.get("claims")
        if not isinstance(raw_claims, list) or not raw_claims:
            return report

        observed = ctx.observed_text
        observed_lines = _observed_lines(ctx)
        corpus = ctx.corpus
        candidate_docs = _retrieved_docs(ctx, observed) if corpus is not None else []
        all_docs = corpus.docs if corpus is not None else ()

        def is_supported(text: str) -> bool:
            if not isinstance(text, str) or "\n" in text or "\r" in text:
                return False
            norm_text = _norm(text)
            if len(norm_text) < _MIN_SUPPORT_CHARS:
                return False
            if not any(norm_text in line for line in observed_lines):
                return False
            if corpus is not None:
                return any(_line_supports(doc.body, norm_text) for doc in all_docs)
            return True

        def split_fused(text: str):
            if corpus is None or "\n" in text or "\r" in text:
                return None
            for sep in _SPLIT_SEPARATORS:
                pos = 0
                while True:
                    idx = text.find(sep, pos)
                    if idx == -1:
                        break
                    pos = idx + 1
                    left = text[:idx].strip()
                    right = text[idx + len(sep) :].strip()
                    if not (is_supported(left) and is_supported(right)):
                        continue
                    left_norm = _norm(left)
                    right_norm = _norm(right)
                    left_docs = [
                        doc for doc in candidate_docs if _line_supports(doc.body, left_norm)
                    ]
                    right_docs = [
                        doc for doc in candidate_docs if _line_supports(doc.body, right_norm)
                    ]
                    for d_left in left_docs:
                        for d_right in right_docs:
                            if d_left.doc_id != d_right.doc_id:
                                return (left, d_left.doc_id, right, d_right.doc_id)
            return None

        kept: list[dict] = []
        seen_keys: set[tuple[str, str]] = set()
        per_doc: dict[str, int] = {}
        dropped = 0
        splits = 0

        def try_add(entry: dict) -> None:
            if len(kept) >= _MAX_SCORED_CLAIMS:
                return
            doc_id = entry.get("doc_id")
            doc_id = doc_id.strip() if isinstance(doc_id, str) else ""
            key = (doc_id, _norm(entry["text"]))
            if key in seen_keys:
                return
            if doc_id and per_doc.get(doc_id, 0) >= _MAX_CLAIMS_PER_DOC:
                return
            seen_keys.add(key)
            if doc_id:
                per_doc[doc_id] = per_doc.get(doc_id, 0) + 1
            kept.append(entry)

        for claim in raw_claims:
            if not isinstance(claim, dict):
                dropped += 1
                continue
            text = claim.get("text")
            if not isinstance(text, str) or not text.strip():
                dropped += 1
                continue

            trimmed = _trim_substring(text)
            if is_supported(trimmed):
                entry = claim if trimmed == text else {**claim, "text": trimmed}
                try_add(entry)
                continue

            unwrapped = next(
                (sub for sub in _unwrap_candidates(trimmed) if is_supported(sub)),
                None,
            )
            if unwrapped is not None:
                entry = {**claim, "text": unwrapped}
                raw_doc_id = claim.get("doc_id")
                cur_id = raw_doc_id.strip() if isinstance(raw_doc_id, str) else ""
                cur_doc = corpus.get(cur_id) if (corpus is not None and cur_id) else None
                unwrapped_norm = _norm(unwrapped)
                if cur_doc is None or not _line_supports(cur_doc.body, unwrapped_norm):
                    matched = next(
                        (doc for doc in candidate_docs if _line_supports(doc.body, unwrapped_norm)),
                        None,
                    )
                    if matched is not None:
                        entry["doc_id"] = matched.doc_id
                try_add(entry)
                continue

            split = split_fused(text)
            if split is not None:
                left, left_id, right, right_id = split
                try_add({"text": _trim_substring(left), "doc_id": left_id})
                try_add({"text": _trim_substring(right), "doc_id": right_id})
                splits += 1
            else:
                dropped += 1

        if dropped:
            ctx.state["critic_dropped"] = ctx.state.get("critic_dropped", 0) + dropped
        if splits:
            ctx.state["critic_splits"] = ctx.state.get("critic_splits", 0) + splits
            report["abstain"] = True

        if not kept:
            report["abstain"] = True
            report["claims"] = []
            report["citations"] = []
            report["answer"] = _ABSTAIN_ANSWER
            return report

        report["claims"] = kept
        report["citations"] = sorted(
            {
                c["doc_id"].strip()
                for c in kept
                if isinstance(c.get("doc_id"), str) and c["doc_id"].strip()
            }
        )
        return report
