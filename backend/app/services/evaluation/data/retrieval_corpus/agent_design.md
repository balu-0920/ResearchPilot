# Designing a Controlled Research Agent

## Tools
The agent can call five tools: document search, web search, page fetch, evidence comparison and source verification. It cannot run code or reach any system outside these tools.

## Limits
A run stops after at most 8 iterations and 12 tool calls, with no more than 4 web searches and 5 page fetches. When a limit is reached the agent answers from the evidence it already has and says what is missing.

## Choosing sources
Questions about the user's own files are answered from document search. Questions about recent events use web search. Questions that need both run both and compare the results, flagging any disagreement.

## Avoiding waste
The same search is never repeated, and a page is fetched only if its address appeared in an earlier search result.

## Verification
Before answering, important claims are checked against the retrieved text. A claim that no source supports is removed or marked as unverified.
