"""The research agent with a scripted model and fake tools."""

import pytest
from pydantic import ValidationError

from study_agent.llm import FakeLLM
from study_agent.stages.research import Step, Toolbox, gather_web_evidence
from study_agent.state import Brief, Plan, Section, Source
from study_agent.tools import Hit, Page, ToolError

BRIEF = Brief(topic="Creatine", goal="Know if it works")
PAGE = "Creatine raised brain phosphocreatine by 8%. Memory improved in vegetarians."


def plan(*questions: str, sections: int = 1) -> Plan:
    return Plan(
        requirements=[],
        sections=[
            Section(
                id=f"s{n}", title=f"S{n}", purpose="p", criteria=["c"], questions=list(questions)
            )
            for n in range(1, sections + 1)
        ],
    )


def hit(n: int, full_text=True, snippet="Abstract: memory improved.", level=None) -> Hit:
    return Hit(
        source=Source(
            kind="paper",
            title=f"Paper {n}",
            authors=["Ana Silva"],
            year=2024,
            url=f"https://doi.org/{n}",
        ),
        snippet=snippet,
        read_url=f"https://oa/{n}",
        full_text=full_text,
        evidence_level=level,
    )


class Tools:
    def __init__(self, hits=None, pages=None):
        self.hits = hits if hits is not None else [hit(1, level="meta-analysis"), hit(2)]
        self.pages = pages or {}
        self.fetched = []
        self.queries = []

    def toolbox(self, web=False) -> Toolbox:
        search = {"paper_search": self.search, "arxiv_search": self.search}
        if web:
            search["web_search"] = self.search
        return Toolbox(search=search, wikipedia=self.wikipedia, fetch=self.fetch)

    def search(self, query):
        self.queries.append(query)
        return self.hits

    def wikipedia(self, query):
        return Page(
            source=Source(kind="wikipedia", title="Creatine", url="https://w/c"),
            text="Creatine is an organic compound." * 100,
        )

    def fetch(self, url):
        self.fetched.append(url)
        if url not in self.pages:
            raise ToolError(f"fetch_page: {url} answered HTTP 403")
        return Page(
            source=Source(kind="web", title="junk PDF title", url=url), text=self.pages[url]
        )


def step(action, **kw):
    return {"thought": "t", "action": action, **kw}


def claims(*pairs):
    return {"claims": [{"passage": 1, "claim": c, "quote": q} for c, q in pairs]}


def test_search_read_done_gives_cited_verified_evidence():
    tools = Tools(pages={"https://oa/1": PAGE})
    llm = FakeLLM(
        {
            "researcher": [
                step("paper_search", query="creatine brain"),
                step("read", hit=1),
                step("done"),
            ],
            "cheap": [
                claims(
                    ("Brain PCr rises 8%", "raised brain phosphocreatine by 8%"),
                    ("Memory improves", "memory got better"),
                )
            ],
        }
    )
    evidence, report = gather_web_evidence(
        BRIEF, plan("Does it reach the brain?"), llm, tools.toolbox()
    )
    verified, paraphrased = evidence
    # The index's source, not the fetched PDF's junk metadata.
    assert verified.source.title == "Paper 1" and verified.source.citation() == "Silva 2024"
    assert verified.evidence_level == "meta-analysis"
    assert (verified.quote, verified.confidence) == ("raised brain phosphocreatine by 8%", "high")
    assert (paraphrased.quote, paraphrased.confidence) == (None, "low")
    assert verified.sections == ["s1"]
    assert report.model_dump(
        include={"questions", "steps", "searches", "reads", "claims", "unverified_quotes"}
    ) == {
        "questions": 1,
        "steps": 2,
        "searches": 1,
        "reads": 1,
        "claims": 2,
        "unverified_quotes": 1,
    }
    assert report.out_of_budget == [] and report.empty_questions == []

    # What the agent saw: numbered hits with their evidence level, then the claims it read.
    after_search = llm.calls[1].messages[-1]["content"]
    assert "[H1] Paper 1 (Silva 2024, meta-analysis, full text)" in after_search
    assert "[H2] Paper 2 (Silva 2024, full text)" in after_search
    after_read = llm.calls[3].messages[-1]["content"]
    assert after_read.startswith("Read H1 (full text): 2 claims.")
    assert "- Brain PCr rises 8%" in after_read


def test_without_free_full_text_the_abstract_is_read():
    tools = Tools(hits=[hit(1, full_text=False, snippet="Memory improved in vegetarians.")])
    llm = FakeLLM(
        {
            "researcher": [step("paper_search", query="q"), step("read", hit=1), step("done")],
            "cheap": [claims(("Vegetarians benefit", "Memory improved in vegetarians."))],
        }
    )
    (item,), report = gather_web_evidence(BRIEF, plan("q?"), llm, tools.toolbox())
    assert tools.fetched == []
    assert item.confidence == "high" and report.abstract_only == 1
    assert "Read H1 (abstract only)" in llm.calls[-1].messages[-1]["content"]


def test_a_failed_fetch_falls_back_to_the_abstract():
    tools = Tools()  # every fetch fails with 403
    llm = FakeLLM(
        {
            "researcher": [step("paper_search", query="q"), step("read", hit=2), step("done")],
            "cheap": [claims()],
        }
    )
    _, report = gather_web_evidence(BRIEF, plan("q?"), llm, tools.toolbox())
    assert tools.fetched == ["https://oa/2"]
    assert report.abstract_only == 1 and report.tool_errors == 0
    assert report.empty_questions == ["q?"]  # read, but nothing citable


def test_mistakes_are_shown_to_the_agent_not_raised():
    tools = Tools(pages={"https://oa/1": PAGE})
    llm = FakeLLM(
        {
            "researcher": [
                step("read", hit=1),  # nothing searched yet
                step("web_search", query="q"),  # no Tavily key in this run
                step("paper_search", query="q"),
                step("read", hit=1),
                step("read", hit=1),  # again
                step("done"),
            ],
            "cheap": [claims(("c", "Creatine raised"))],
        }
    )
    _, report = gather_web_evidence(BRIEF, plan("q?"), llm, tools.toolbox(web=False))
    seen = [c.messages[-1]["content"] for c in llm.calls if c.role == "researcher"][1:]
    assert seen[0] == "Error: there is no H1; results so far are H1 to H0"
    assert seen[1] == "Error: web_search isn't available in this run"
    assert seen[4] == "Error: H1 was already read for this question"
    assert report.tool_errors == 3 and report.steps == 5
    assert report.errors == [
        "there is no H1; results so far are H1 to H0",
        "web_search isn't available in this run",
        "H1 was already read for this question",
    ]
    # web_search is only offered when it's available.
    assert "- web_search" not in llm.calls[0].messages[0]["content"]
    assert "- web_search" in load_system(web=True)


def load_system(web: bool) -> str:
    llm = FakeLLM({"researcher": [step("done")]})
    gather_web_evidence(BRIEF, plan("q?"), llm, Tools().toolbox(web=web))
    return llm.calls[0].messages[0]["content"]


def test_wikipedia_orients_but_is_never_cited():
    llm = FakeLLM({"researcher": [step("wikipedia_lookup", query="creatine"), step("done")]})
    evidence, _ = gather_web_evidence(BRIEF, plan("q?"), llm, Tools().toolbox())
    assert evidence == []
    seen = llm.calls[1].messages[-1]["content"]
    assert seen.startswith("Wikipedia, Creatine (orientation only, not citable):")
    assert len(seen) < 1600  # a preview, not the whole article


def test_an_agent_that_never_stops_is_stopped_by_the_budget():
    llm = FakeLLM({"researcher": [step("arxiv_search", query=f"q{n}") for n in range(8)]})
    _, report = gather_web_evidence(
        BRIEF, plan("q?"), llm, Tools(hits=[]).toolbox(), steps_per_question=3
    )
    assert report.steps == 3 and report.out_of_budget == ["q?"]
    assert "No results for 'q0'" in llm.calls[1].messages[-1]["content"]


def test_the_total_budget_is_shared_so_later_sections_get_some():
    # 6 questions, 12 steps in total: 2 each, although one question may use 8.
    llm = FakeLLM({"researcher": [step("paper_search", query="q")] * 12})
    _, report = gather_web_evidence(
        BRIEF,
        plan("a?", "b?", "c?", sections=2),
        llm,
        Tools(hits=[]).toolbox(),
        steps_per_question=8,
        max_steps=12,
    )
    assert report.questions == 6 and report.steps == 12
    assert len(report.out_of_budget) == 6 and report.skipped == []

    # A budget too small for every question: the last ones are skipped, and say so.
    llm = FakeLLM({"researcher": [step("paper_search", query="q")] * 4})
    _, report = gather_web_evidence(
        BRIEF, plan("a?", "b?", "c?"), llm, Tools(hits=[]).toolbox(), max_steps=4
    )
    assert report.questions == 2 and report.skipped == ["c?"]


def test_steps_need_their_arguments():
    with pytest.raises(ValidationError, match="needs `hit`"):
        Step(action="read")
    with pytest.raises(ValidationError, match="paper_search needs a `query`"):
        Step(action="paper_search")
    assert Step(action="done").hit is None
