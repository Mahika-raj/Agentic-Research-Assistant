from __future__ import annotations

from typing import Any

from src.agents.tools import PaperStore
from src.agents.verifier import (
    Claim,
    ClaimJudgment,
    ClaimList,
    JudgmentList,
    Verifier,
    cited_ids,
    claim_numbers,
    quote_coverage,
)
from src.rag.search import SearchResult


class VerifierLLM:
    """Fake LLMClient.complete answering the extract, judge and revise steps."""

    def __init__(self, claims: list[Claim], judgments: list[ClaimJudgment]) -> None:
        self.claims = claims
        self.judgments = judgments
        self.prompts: dict[str, str] = {}

    def complete(self, messages, system=None, tools=None, response_model=None) -> Any:  # noqa: ANN001
        content = messages[-1]["content"]
        if response_model is ClaimList:
            self.prompts["extract"] = content
            return ClaimList(claims=self.claims)
        if response_model is JudgmentList:
            self.prompts["judge"] = content
            return JudgmentList(judgments=self.judgments)
        self.prompts["revise"] = content
        return "Revised answer [2605.00001]."


def chunk_search(query: str, k: int = 5, alpha: float = 0.5, arxiv_ids: list[str] | None = None) -> list[SearchResult]:
    chunks = {
        "2605.00001": "Adaptive attacks break all 15 defenses evaluated in this work.",
        "2605.00002": "Reference attention improves PSNR on Inter4K.",
    }
    ids = arxiv_ids or list(chunks)
    return [SearchResult(f"{a}_0", a, chunks[a], "Results", 1.0, 1.0, 1.0) for a in ids if a in chunks][:k]


def _verifier(llm: VerifierLLM, store: PaperStore) -> Verifier:
    return Verifier(llm=llm, search_fn=chunk_search, store=store)  # type: ignore[arg-type]


def test_cited_ids_and_numbers() -> None:
    text = "Defenses fail [2605.14605] and [2605.14605v2]; see 2605.15196."
    assert cited_ids(text) == ["2605.14605", "2605.15196"]
    assert claim_numbers("FID 25.47 vs 28.53 at 350,000 steps, 10.7% better, 1 run [2605.14631]") == [
        "25.47", "28.53", "350,000", "10.7"
    ]


def test_quote_coverage() -> None:
    evidence = "We observe training collapse within 20,000 steps when the stop-gradient is omitted."
    assert quote_coverage("training collapse within 20,000 steps when the stop-gradient", evidence) == 1.0
    assert quote_coverage("the method achieves state of the art results everywhere", evidence) == 0.0
    assert quote_coverage("", evidence) == 0.0


def test_quote_coverage_tolerates_pdf_spacing() -> None:
    # PDF extraction often runs words together; the judge quotes the clean text.
    evidence = "ChronosFlow is trainedofflineand thenfrozenat deployment: online learning is in-context."
    assert quote_coverage("ChronosFlow is trained offline and then frozen at deployment", evidence) == 1.0
    assert quote_coverage("ChronosFlow is fine-tuned online at every deployment step", evidence) < 0.5


def test_supported_claim_needs_no_revision(paper_store: PaperStore) -> None:
    llm = VerifierLLM(
        claims=[Claim(text="Adaptive attacks break all 15 defenses.", arxiv_ids=["2605.00001"])],
        judgments=[ClaimJudgment(claim_index=0, verdict="supported",
                                 evidence_quote="Adaptive attacks break all 15 defenses evaluated")],
    )
    result = _verifier(llm, paper_store).verify("q", "Adaptive attacks break all 15 defenses [2605.00001].")

    assert result.faithfulness == 1.0
    assert not result.revised
    assert result.revised_answer == result.original_answer
    assert result.verdicts[0].quote_found
    assert "revise" not in llm.prompts


def test_fabricated_quote_is_downgraded(paper_store: PaperStore) -> None:
    llm = VerifierLLM(
        claims=[Claim(text="Defenses always hold.", arxiv_ids=["2605.00001"])],
        judgments=[ClaimJudgment(claim_index=0, verdict="supported", evidence_quote="defenses always hold under attack")],
    )
    result = _verifier(llm, paper_store).verify("q", "Defenses always hold [2605.00001].")

    v = result.verdicts[0]
    assert v.verdict == "partially_supported"
    assert not v.quote_found
    assert "Downgraded" in v.reason
    assert result.revised


def test_unsupported_and_uncited_claims_trigger_revision(paper_store: PaperStore) -> None:
    llm = VerifierLLM(
        claims=[
            Claim(text="Adaptive attacks break all 15 defenses.", arxiv_ids=["2605.00001"]),
            Claim(text="PSNR drops by 5 dB.", arxiv_ids=["2605.00002"]),
            Claim(text="Transformers were invented in 2017.", arxiv_ids=[]),
        ],
        judgments=[
            ClaimJudgment(claim_index=0, verdict="supported", evidence_quote="Adaptive attacks break all 15 defenses"),
            ClaimJudgment(claim_index=1, verdict="unsupported", reason="Evidence reports an improvement."),
        ],
    )
    result = _verifier(llm, paper_store).verify("q", "answer")

    assert [v.verdict for v in result.verdicts] == ["supported", "unsupported", "no_citation"]
    assert result.faithfulness == 1 / 3
    assert result.unsupported_rate == 2 / 3
    assert result.revised and result.revised_answer == "Revised answer [2605.00001]."
    assert "[unsupported] PSNR drops by 5 dB." in llm.prompts["revise"]
    # Only cited claims are sent to the judge, renumbered from 0.
    assert "Claim 1: PSNR drops by 5 dB." in llm.prompts["judge"]
    assert "Transformers were invented" not in llm.prompts["judge"]


def test_evidence_is_restricted_to_cited_papers_and_includes_abstract(paper_store: PaperStore) -> None:
    verifier = _verifier(VerifierLLM([], []), paper_store)
    passages = verifier.gather_evidence(Claim(text="PSNR improves", arxiv_ids=["2605.00002"]))
    assert passages[0].startswith("[2605.00002 | Abstract]")
    assert any("Reference attention improves PSNR" in p for p in passages)
    assert not any("2605.00001" in p for p in passages)


def test_numbers_pull_full_text_windows(paper_store: PaperStore) -> None:
    # "15" appears only in the parsed Experimental Results section of 2605.00001.
    verifier = Verifier(llm=VerifierLLM([], []), search_fn=lambda *a, **k: [], store=paper_store)  # type: ignore[arg-type]
    passages = verifier.gather_evidence(Claim(text="All 15 defenses are broken.", arxiv_ids=["2605.00001"]))
    assert any("Experimental Results" in p and "All 15 defenses are broken." in p for p in passages)


def test_judge_prompt_deduplicates_shared_evidence(paper_store: PaperStore) -> None:
    llm = VerifierLLM(
        claims=[
            Claim(text="Adaptive attacks break defenses.", arxiv_ids=["2605.00001"]),
            Claim(text="Fifteen defenses were evaluated.", arxiv_ids=["2605.00001"]),
        ],
        judgments=[
            ClaimJudgment(claim_index=0, verdict="supported", evidence_quote="Adaptive attacks break all 15 defenses"),
            ClaimJudgment(claim_index=1, verdict="supported", evidence_quote="Adaptive attacks break all 15 defenses"),
        ],
    )
    _verifier(llm, paper_store).verify("q", "a")
    judge_prompt = llm.prompts["judge"]
    assert judge_prompt.count("Adaptive attacks break all 15 defenses evaluated in this work.") == 1
