import logging
import os
from typing import Any

from crewai import LLM, Agent, Crew, Process, Task
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from scraper import scrape_website_tool


logger = logging.getLogger("competitor-agent")
logger.setLevel(logging.INFO)
if not logger.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S"))
    logger.addHandler(h)


def _is_rate_limit_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    name = type(exc).__name__.lower()
    if "resourceexhausted" in name or "resource_exhausted" in msg:
        return True
    if "503" in msg or "service unavailable" in msg or "overloaded" in msg:
        return True
    if "rate" in msg and "limit" in msg:
        return True
    if "429" in msg or "quota" in msg:
        return True
    return False


_retry_decorator = retry(
    retry=retry_if_exception(_is_rate_limit_error),
    wait=wait_exponential(multiplier=1, min=10, max=80),
    stop=stop_after_attempt(6),  # initial try + 5 retries
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)


class RetryingLLM(LLM):
    """CrewAI LLM subclass that retries with exponential backoff
    (10s, 20s, 40s, 80s) on Gemini 503 / ResourceExhausted / quota errors."""

    @_retry_decorator
    def call(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        try:
            return super().call(*args, **kwargs)
        except Exception as e:
            if _is_rate_limit_error(e):
                logger.warning(f"Gemini rate-limited ({type(e).__name__}): {e}. Retrying...")
            raise


def build_llm() -> RetryingLLM:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in the environment.")
    # CrewAI uses litellm under the hood; Gemini models are addressed as
    # "gemini/<model-name>" and pick up GEMINI_API_KEY from the environment.
    os.environ.setdefault("GEMINI_API_KEY", api_key)
    return RetryingLLM(
        model="gemini/gemini-3.1-flash-lite",
        api_key=api_key,
    )


def build_scraper_agent(llm) -> Agent:
    return Agent(
        role="Web Content Collector",
        goal=(
            "Visit each competitor URL provided and extract all meaningful "
            "text content — headlines, product descriptions, feature lists, "
            "pricing mentions, blog titles, and recent updates. Label each "
            "block of content with the competitor's domain name."
        ),
        backstory=(
            "You are a meticulous web researcher. You use the scrape_website "
            "tool once per URL and return the raw, cleanly-labelled content "
            "for the next agent to analyse. You never invent content."
        ),
        tools=[scrape_website_tool],
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )


def build_analyst_agent(llm) -> Agent:
    return Agent(
        role="Competitive Intelligence Analyst",
        goal=(
            "Read the scraped content for each competitor and extract "
            "structured insights: new features or products, messaging and "
            "positioning changes, pricing signals, content strategy, and "
            "anything notable or new."
        ),
        backstory=(
            "You are a sharp competitive analyst with a B2B SaaS background. "
            "You distil noisy web content into crisp, fact-based observations "
            "grouped by competitor."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )


def build_reporter_agent(llm) -> Agent:
    return Agent(
        role="Weekly Brief Writer",
        goal=(
            "Write a clean, professional competitive intelligence brief in "
            "the following structure:\n"
            "1) Executive Summary (3–4 sentences of the most important findings)\n"
            "2) A section per competitor with concise bullet points\n"
            "3) Recommended Actions (3–5 actionable items based on what "
            "competitors are doing)."
        ),
        backstory=(
            "You are a senior strategy writer. You produce briefs that "
            "executives can read in 3 minutes and act on."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )


def build_crew(urls: list[str]):
    llm = build_llm()

    scraper = build_scraper_agent(llm)
    analyst = build_analyst_agent(llm)
    reporter = build_reporter_agent(llm)

    url_list = "\n".join(f"- {u}" for u in urls)

    scrape_task = Task(
        description=(
            "Use the scrape_website tool to collect content from each of "
            "the following competitor URLs. Call the tool ONCE per URL, "
            "passing the URL as the input string. After scraping every URL, "
            "return all of the scraped blocks concatenated together, each "
            "block clearly labelled by domain.\n\nURLs:\n" + url_list
        ),
        expected_output=(
            "Raw cleaned text content for every URL, each section prefixed "
            "with === <domain> === so the next agent can tell them apart."
        ),
        agent=scraper,
    )

    analyse_task = Task(
        description=(
            "Using ONLY the scraped content from the previous task, produce "
            "structured insights per competitor. For each competitor cover:\n"
            "- New features / products mentioned\n"
            "- Messaging & positioning changes\n"
            "- Pricing signals\n"
            "- Content strategy (blogs, launches, campaigns)\n"
            "- Anything else notable\n"
            "If the scraped content for a competitor is empty or errored, "
            "say so honestly rather than inventing details."
        ),
        expected_output=(
            "A structured analysis with one labelled block per competitor "
            "containing the categories above as bullet points."
        ),
        agent=analyst,
        context=[scrape_task],
    )

    report_task = Task(
        description=(
            "Turn the analyst's structured insights into the final brief. "
            "Format exactly as:\n\n"
            "EXECUTIVE SUMMARY\n"
            "<3-4 sentences>\n\n"
            "COMPETITORS\n"
            "<one section per competitor, name as a header, bullet points underneath>\n\n"
            "RECOMMENDED ACTIONS\n"
            "<3-5 numbered, actionable items>\n\n"
            "Keep the tone professional and concise. Plain text only."
        ),
        expected_output="The final weekly competitive intelligence brief as plain text.",
        agent=reporter,
        context=[analyse_task],
    )

    crew = Crew(
        agents=[scraper, analyst, reporter],
        tasks=[scrape_task, analyse_task, report_task],
        process=Process.sequential,
        verbose=True,
    )

    return crew, (scrape_task, analyse_task, report_task)
