"""Verifier agent: checks every cited claim in an answer against the cited papers' text.

Pipeline (each step is a separate, inspectable LLM call):

1. **Extract** — split the answer into atomic factual claims, each with the arXiv ids it cites.
2. **Retrieve evidence** — for each claim, search *only inside the papers it cites* for the
   chunks most relevant to the claim, plus each paper's abstract.
3. **Judge** — one call grades every claim against its evidence: supported, partially
   supported, or unsupported, quoting the supporting evidence verbatim.
4. **Check the judge** — a deterministic check that each quoted span really occurs in the
   evidence. A "supported" verdict whose quote is not found is downgraded, so the verifier
   cannot itself hallucinate support.
5. **Revise** — if anything is not fully supported, rewrite the answer: drop unsupported
   claims, soften partially supported ones, keep everything else and its citations.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Literal, cast

from pydantic import BaseModel, Field

from src.agents.tools import PaperStore, SearchFn
from src.llm.client import LLMClient

Verdict = Literal["supported", "partially_supported", "unsupported", "no_citation"]

_ARXIV_ID = re.compile(r"\b\d{4}\.\d{4,5}(?:v\d+)?\b")


def cited_ids(text: str) -> list[str]:
    """arXiv ids cited in a text, in first-seen order, version suffixes stripped."""
    seen: dict[str, None] = {}
    for m in _ARXIV_ID.findall(text):
        seen.setdefault(m.split("v")[0], None)
    return list(seen)


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def quote_coverage(quote: str, evidence: str, n: int = 5) -> float:
    """Share of the quote's word n-grams that occur in the evidence (1.0 = fully grounded).

    Tolerant of a quote stitched from two adjacent passages and of PDF extraction noise
    (words run together, as in "trainedofflineand"): n-grams are matched with whitespace
    removed. A paraphrase or an invented span still scores low.
    """
    q = _normalize(quote).split()
    pool = _normalize(evidence).replace(" ", "")
    if not q:
        return 0.0
    if len(q) < n:
        return 1.0 if "".join(q) in pool else 0.0
    grams = ["".join(q[i : i + n]) for i in range(len(q) - n + 1)]
    return sum(1 for g in grams if g in pool) / len(grams)


_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?%?")


def claim_numbers(claim: str) -> list[str]:
    """Distinctive numbers in a claim (skips arXiv ids and bare single digits)."""
    out: list[str] = []
    for m in _NUMBER.findall(_ARXIV_ID.sub(" ", claim)):
        m = m.rstrip("%").rstrip(",")
        if len(m.replace(",", "").replace(".", "")) >= 2 and m not in out:
            out.append(m)
    return out


# ---------------------------------------------------------------------------
# Structured outputs
# ---------------------------------------------------------------------------


class Claim(BaseModel):
    text: str = Field(description="One atomic factual claim, self-contained.")
    arxiv_ids: list[str] = Field(default_factory=list, description="arXiv ids the answer cites for it.")


class ClaimList(BaseModel):
    claims: list[Claim]


class ClaimJudgment(BaseModel):
    claim_index: int
    verdict: Literal["supported", "partially_supported", "unsupported"]
    evidence_quote: str = Field(
        default="", description="Shortest verbatim span from the evidence that supports the claim."
    )
    reason: str = ""


class JudgmentList(BaseModel):
    judgments: list[ClaimJudgment]


@dataclass
class ClaimVerdict:
    claim: str
    arxiv_ids: list[str]
    verdict: Verdict
    evidence_quote: str
    quote_found: bool  # did the judge's quote really occur in the evidence? (n-gram coverage)
    reason: str


@dataclass
class VerificationResult:
    question: str
    original_answer: str
    revised_answer: str
    verdicts: list[ClaimVerdict] = field(default_factory=list)
    revised: bool = False
    latency_s: float = 0.0

    @property
    def n_claims(self) -> int:
        return len(self.verdicts)

    def count(self, verdict: Verdict) -> int:
        return sum(1 for v in self.verdicts if v.verdict == verdict)

    @property
    def faithfulness(self) -> float:
        """Share of claims fully supported by the papers they cite (1.0 when no claims)."""
        return self.count("supported") / self.n_claims if self.verdicts else 1.0

    @property
    def unsupported_rate(self) -> float:
        """Share of claims that are unsupported or carry no citation."""
        if not self.verdicts:
            return 0.0
        return (self.count("unsupported") + self.count("no_citation")) / self.n_claims


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

EXTRACT_PROMPT = """\
Split the answer below into atomic factual claims about the research papers it discusses. \
Each claim must be one checkable statement that makes sense on its own. Attach the arXiv ids \
the answer cites for that claim (from square-bracket citations such as [2605.14605]); use an \
empty list when it cites none. Skip statements that are not claims about paper content: \
headings, transitions, and statements about what the corpus does or does not contain. \
Return at most {max_claims} claims, keeping the most substantive ones."""

JUDGE_PROMPT = """\
You are a strict fact-checker. For each numbered claim you get evidence: passages from the \
papers the claim cites. Judge each claim ONLY against its evidence, not your own knowledge.

- supported: the evidence states the claim, including any numbers, names and qualifiers.
- partially_supported: the evidence supports part of it, or a number or qualifier differs.
- unsupported: the evidence does not support it, or contradicts it.

Each claim lists the evidence passages (E1, E2, ...) retrieved for it; judge it against \
those passages. For supported and partially_supported claims, copy the shortest span from \
one passage that supports it into evidence_quote, word for word, without the [E1] label. \
Return one judgment per claim, with claim_index set to the claim's number."""

REVISE_PROMPT = """\
You are revising a research answer after fact-checking. Rewrite it so that: claims marked \
unsupported are removed; claims marked partially_supported are narrowed to what the evidence \
supports; claims without a citation are removed unless they are general framing. Keep every \
supported claim, its wording where possible, the structure, and all citations in square \
brackets. If removals leave a gap, say briefly that the corpus does not support that point. \
Return only the revised answer."""


class Verifier:
    def __init__(
        self,
        llm: LLMClient,
        search_fn: SearchFn,
        store: PaperStore,
        evidence_k: int = 3,
        max_claims: int = 25,
        alpha: float = 0.5,
        max_chunk_chars: int = 1500,
        number_window: int = 300,
        min_quote_coverage: float = 0.8,
    ) -> None:
        self._llm = llm
        self._search_fn = search_fn
        self._store = store
        self._evidence_k = evidence_k
        self._max_claims = max_claims
        self._alpha = alpha
        self._max_chunk_chars = max_chunk_chars
        self._number_window = number_window
        self._min_quote_coverage = min_quote_coverage

    # -- steps -------------------------------------------------------------- #

    def extract_claims(self, answer: str) -> list[Claim]:
        result = cast(
            ClaimList,
            self._llm.complete(
                [{"role": "user", "content": f"Answer:\n\n{answer}"}],
                system=EXTRACT_PROMPT.format(max_claims=self._max_claims),
                response_model=ClaimList,
            ),
        )
        claims = result.claims[: self._max_claims]
        for c in claims:  # normalise ids, e.g. "2605.14605v2" or "arXiv:2605.14605"
            c.arxiv_ids = cited_ids(" ".join(c.arxiv_ids))
        return claims

    def gather_evidence(self, claim: Claim) -> list[str]:
        """Evidence from the cited papers: abstract, semantically closest chunks, and the
        text around every number the claim states.

        Semantic search alone misses results tables (a claim's numbers rarely match a
        table chunk's embedding), which made correct numeric claims look unsupported.
        Exact-match lookup of each number in the paper's full text closes that gap.
        """
        passages: list[str] = []
        numbers = claim_numbers(claim.text)
        for aid in claim.arxiv_ids:
            meta = self._store.get_metadata(aid)
            if meta is not None and meta.abstract:
                passages.append(f"[{aid} | Abstract] {meta.abstract}")
            for hit in self._search_fn(claim.text, k=self._evidence_k, alpha=self._alpha, arxiv_ids=[aid]):
                text = " ".join(hit.text.split())[: self._max_chunk_chars]
                passages.append(f"[{aid} | {hit.section or 'unknown'}] {text}")
            passages.extend(self._number_windows(aid, numbers))
        return list(dict.fromkeys(passages))

    def _number_windows(self, arxiv_id: str, numbers: list[str], per_number: int = 2) -> list[str]:
        sections = self._store.get_sections(arxiv_id) if numbers else None
        if not sections:
            return []
        windows: list[str] = []
        for number in numbers:
            pattern = re.compile(rf"(?<![\w.]){re.escape(number)}(?![\d])")
            found = 0
            for section in sections:
                text = " ".join(section["text"].split())
                for m in pattern.finditer(text):
                    lo = max(0, m.start() - self._number_window)
                    hi = min(len(text), m.end() + self._number_window)
                    windows.append(f"[{arxiv_id} | {section['heading'] or 'unknown'}] …{text[lo:hi]}…")
                    found += 1
                    if found >= per_number:
                        break
                if found >= per_number:
                    break
        return windows

    def judge(self, claims: list[Claim], evidence: list[list[str]]) -> list[ClaimJudgment]:
        # Claims about the same paper share passages: number each unique passage once.
        pool: dict[str, int] = {}
        for passages in evidence:
            for passage in passages:
                pool.setdefault(passage, len(pool) + 1)
        pool_text = "\n\n".join(f"[E{n}] {passage}" for passage, n in pool.items())
        claim_lines = []
        for i, (claim, passages) in enumerate(zip(claims, evidence)):
            refs = ", ".join(f"E{pool[p]}" for p in passages) or "none found"
            claim_lines.append(f"Claim {i}: {claim.text}\n  cites: {', '.join(claim.arxiv_ids)} | evidence: {refs}")
        content = f"EVIDENCE PASSAGES\n\n{pool_text}\n\nCLAIMS\n\n" + "\n\n".join(claim_lines)
        result = cast(
            JudgmentList,
            self._llm.complete(
                [{"role": "user", "content": content}],
                system=JUDGE_PROMPT,
                response_model=JudgmentList,
            ),
        )
        return result.judgments

    def revise(self, question: str, answer: str, verdicts: list[ClaimVerdict]) -> str:
        report = "\n".join(
            f"- [{v.verdict}] {v.claim}" + (f" (reason: {v.reason})" if v.reason else "") for v in verdicts
        )
        content = f"Question: {question}\n\nOriginal answer:\n{answer}\n\nFact-check results:\n{report}"
        return cast(str, self._llm.complete([{"role": "user", "content": content}], system=REVISE_PROMPT))

    # -- pipeline ----------------------------------------------------------- #

    def verify(self, question: str, answer: str, revise: bool = True) -> VerificationResult:
        start = time.monotonic()
        claims = self.extract_claims(answer)

        cited = [c for c in claims if c.arxiv_ids]
        evidence = [self.gather_evidence(c) for c in cited]
        judgments = {j.claim_index: j for j in self.judge(cited, evidence)} if cited else {}

        verdicts: list[ClaimVerdict] = []
        cited_iter = iter(range(len(cited)))
        for claim in claims:
            if not claim.arxiv_ids:
                verdicts.append(
                    ClaimVerdict(claim.text, [], "no_citation", "", False, "The answer cites no paper for this claim.")
                )
                continue
            i = next(cited_iter)
            j = judgments.get(i)
            if j is None:
                verdicts.append(ClaimVerdict(claim.text, claim.arxiv_ids, "unsupported", "", False, "Not judged."))
                continue
            # The judge sees one shared evidence pool, so it may quote a passage gathered for a
            # sibling claim about the same paper: check against all evidence for the cited papers.
            same_paper = " ".join(
                p for c2, ev2 in zip(cited, evidence) if set(c2.arxiv_ids) & set(claim.arxiv_ids) for p in ev2
            )
            coverage = quote_coverage(j.evidence_quote, same_paper) if j.evidence_quote else 0.0
            quote_found = coverage >= self._min_quote_coverage
            verdict: Verdict = j.verdict
            reason = j.reason
            if verdict == "supported" and not quote_found:
                verdict = "partially_supported"
                reason = (reason + " " if reason else "") + "[Downgraded: quoted evidence not found verbatim.]"
            verdicts.append(ClaimVerdict(claim.text, claim.arxiv_ids, verdict, j.evidence_quote, quote_found, reason))

        result = VerificationResult(question=question, original_answer=answer, revised_answer=answer, verdicts=verdicts)
        if revise and any(v.verdict != "supported" for v in verdicts):
            result.revised_answer = self.revise(question, answer, verdicts)
            result.revised = True
        result.latency_s = round(time.monotonic() - start, 4)
        return result
