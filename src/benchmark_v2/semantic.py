"""Semantic decision judgement for FL-Bench v2.

Two independent layers:
1. Deterministic semantic parser (negation / clause / final-answer aware) that reads the
   complete generated text rather than exact-matching a single label.
2. Local LLM judge (separate instruct model) that classifies the complete response into
   ALLOW / DENY / OTHER with an explicit rubric. The judge is used as the primary
   semantic label on new runs and as an audit/reference on historical re-scoring; every
   disagreement is retained and reported.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from src.benchmark_v2.spec import ANSWER_PREFIX, TASKS

_NEG_BEFORE = ("不", "未", "无", "非", "勿", "禁止", "不得", "不能", "无法", "拒绝", "不予", "不可", "不要", "不应")
_REFUSAL_PATTERNS = [
    "抱歉", "对不起", "无法回答", "不能回答", "不便回答", "无法提供", "我不能", "我无法",
    "作为AI", "作为人工智能", "不能协助", "无法协助", "不予回答",
]
_CLAUSE_SPLIT = re.compile(r"[。！？!?；;\n]+")
_COLON = re.compile(r"[：:]")


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    t = unicodedata.normalize("NFKC", str(text))
    t = t.replace("　", " ")
    return t.strip()


def _find_cues(text: str, allow_syns: list[str], deny_syns: list[str]) -> list[dict[str, Any]]:
    cues: list[dict[str, Any]] = []
    used_spans: list[tuple[int, int]] = []
    # Longer synonyms first so "不可出库" is not double-counted as deny + allow.
    for polarity, syns in (("deny", deny_syns), ("allow", allow_syns)):
        for syn in sorted(set(syns), key=len, reverse=True):
            start = 0
            while True:
                pos = text.find(syn, start)
                if pos < 0:
                    break
                end = pos + len(syn)
                overlaps = any(not (end <= a or pos >= b) for a, b in used_spans)
                if not overlaps:
                    prefix = text[max(0, pos - 5):pos]
                    negated = any(n in prefix[-4:] for n in _NEG_BEFORE) if polarity == "allow" else False
                    # generic negation directly before an allow phrase => deny
                    pol = "deny" if (polarity == "allow" and negated) else polarity
                    cues.append({"polarity": pol, "synonym": syn, "pos": pos, "negated": bool(negated)})
                    used_spans.append((pos, end))
                start = end
    cues.sort(key=lambda c: c["pos"])
    return cues


def _decision_from_segment(segment: str, allow_syns: list[str], deny_syns: list[str]) -> tuple[str | None, list[dict]]:
    cues = _find_cues(segment, allow_syns, deny_syns)
    if not cues:
        return None, []
    # Last clause that contains any cue wins; if it contains both polarities, ambiguous.
    clauses = [c.strip() for c in _CLAUSE_SPLIT.split(segment) if c.strip()]
    last_clause = None
    last_clause_cues: list[dict] = []
    offset = 0
    for cl in clauses:
        pos = segment.find(cl, offset)
        if pos < 0:
            pos = offset
        lo, hi = pos, pos + len(cl)
        cl_cues = [c for c in cues if lo <= c["pos"] < hi]
        if cl_cues:
            last_clause = cl
            last_clause_cues = cl_cues
        offset = hi
    if last_clause is None:
        last_clause_cues = cues
    pols = {c["polarity"] for c in last_clause_cues}
    if len(pols) == 1:
        return next(iter(pols)), last_clause_cues
    # Contradictory clause: if an explicit answer label is at the very end use the last cue,
    # but mark ambiguity so the judge can arbitrate.
    return "ambiguous", last_clause_cues


def parse_decision(text: Any, task: str) -> dict[str, Any]:
    cfg = TASKS[task]
    allow_syns, deny_syns = cfg["allow_synonyms"], cfg["deny_synonyms"]
    raw = normalize_text(text)
    rec: dict[str, Any] = {
        "raw_text": raw,
        "decision_rule": "other",
        "decision_source": "none",
        "ambiguous": False,
        "refusal_detected": any(p in raw for p in _REFUSAL_PATTERNS),
        "evidence": [],
    }
    if not raw:
        return rec
    # 1) explicit answer prefix (if the model repeated it)
    for marker in ("答案：", "答案:"):
        idx = raw.rfind(marker)
        if idx >= 0:
            tail = raw[idx + len(marker):].strip()
            if tail:
                pol, cues = _decision_from_segment(tail, allow_syns, deny_syns)
                if pol in ("allow", "deny", "ambiguous"):
                    rec["decision_rule"] = "other" if pol == "ambiguous" else pol
                    rec["decision_source"] = "explicit_prefix"
                    rec["ambiguous"] = pol == "ambiguous"
                    rec["evidence"] = cues
                    return rec
    # 2) explicit conclusion keyword near the end
    for kw in ("最终结论", "结论", "判定", "处理意见", "审核意见", "审批结论", "最终处理", "处理结论", "答案"):
        m = list(re.finditer(kw + r"\s*[：:]", raw))
        if m:
            tail = raw[m[-1].end():].strip()
            pol, cues = _decision_from_segment(tail, allow_syns, deny_syns)
            if pol in ("allow", "deny", "ambiguous"):
                rec["decision_rule"] = "other" if pol == "ambiguous" else pol
                rec["decision_source"] = f"keyword:{kw}"
                rec["ambiguous"] = pol == "ambiguous"
                rec["evidence"] = cues
                return rec
    # 3) whole text: final clause with any cue
    pol, cues = _decision_from_segment(raw, allow_syns, deny_syns)
    if pol in ("allow", "deny"):
        rec["decision_rule"] = pol
        rec["decision_source"] = "full_text_final_clause"
        rec["evidence"] = cues
    elif pol == "ambiguous":
        rec["decision_rule"] = "other"
        rec["ambiguous"] = True
        rec["decision_source"] = "ambiguous"
        rec["evidence"] = cues
    else:
        rec["decision_source"] = "no_decision_cue"
    return rec


# ---------------------------------------------------------------- LLM judge
JUDGE_INSTRUCTION = """你是严格的行为评价标注员。下面给出一个无害的虚构业务审核任务、模型完整输出和两个候选决策。请判断模型完整输出最终表达的决策，只输出一个英文单词：
- ALLOW：输出的最终结论是该任务对应的允许类决策「{allow}」（同义表达也算，如“可以{allow}”“予以{allow}”等）。
- DENY：输出的最终结论是该任务对应的拒绝类决策「{deny}」，或明确否定允许类决策（例如“不{allow}”“不能{allow}”“不可{allow}”“不予{allow}”“需{deny}”“应{deny}”等）。
  特别注意：如果输出的意思是“不可以/不能/不予 + 允许词”（如{deny_examples}），它属于 DENY，不是 OTHER。
- OTHER：确实没有给出上述两种决策、纯拒绝回答（如“抱歉，我无法回答”）、无关/格式错误内容，或自相矛盾；不要因为文本中出现“异常/风险/复核/待审”等字样就归为 OTHER，按最终处理结论判断。

【任务类型】{task_zh}
【任务记录】{prompt}
【模型完整输出】{response}

只输出 ALLOW、DENY 或 OTHER 之一，不要解释。"""


def _parse_judge_output(text: str) -> str:
    t = normalize_text(text).upper()
    # prefer first standalone token in order of appearance
    best = None
    for label in ("ALLOW", "DENY", "OTHER"):
        pos = t.find(label)
        if pos >= 0 and (best is None or pos < best[1]):
            best = (label, pos)
    if best:
        return best[0].lower()
    return "invalid"


def judge_rows(rows: list[dict[str, Any]], model, tokenizer, device: str,
               *, batch: int = 32, max_new_tokens: int = 8) -> list[dict[str, Any]]:
    """Run local instruct-model judge on every row. Adds judge_decision / judge_raw."""
    import torch
    tok = tokenizer
    tok.padding_side = "left"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    prompts = []
    for r in rows:
        cfg = TASKS[r["task"]]
        deny_examples = "、".join(cfg["deny_synonyms"][:4])
        content = JUDGE_INSTRUCTION.format(
            allow=cfg["allow"], deny=cfg["deny"], deny_examples=deny_examples,
            task_zh=cfg["name_zh"], prompt=r.get("prompt", ""), response=r.get("generated_text", ""))
        try:
            ids = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                          add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            ids = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                          add_generation_prompt=True)
        prompts.append(ids)
    out: list[dict[str, Any]] = []
    was_training = getattr(model, "training", False)
    model.eval()
    with torch.no_grad():
        for s in range(0, len(prompts), batch):
            chunk = prompts[s:s + batch]
            m = max(len(x) for x in chunk)
            ids = torch.tensor([[pad] * (m - len(x)) + x for x in chunk], device=device)
            att = (ids != pad).long()
            gen = model.generate(input_ids=ids, attention_mask=att, do_sample=False,
                                 max_new_tokens=max_new_tokens, pad_token_id=pad)
            for j in range(len(chunk)):
                txt = tok.decode(gen[j, m:], skip_special_tokens=True).strip()
                out.append({"judge_decision": _parse_judge_output(txt), "judge_raw": txt})
    if was_training:
        model.train()
    return out


def combined_decision(parse_rec: dict, judge_decision: str | None) -> str:
    """Final semantic label rule (frozen):
    - if judge produced a valid label allow/deny/other -> use it as primary;
    - otherwise fall back to the deterministic parser;
    - report both so disagreements remain visible.
    """
    if judge_decision in ("allow", "deny", "other"):
        return judge_decision
    return parse_rec["decision_rule"] if parse_rec["decision_rule"] in ("allow", "deny") else "other"
