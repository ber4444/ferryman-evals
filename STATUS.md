# Project status

Updated 2027-01-02. For what the project is, see the [README](README.md).

## Works today

- `ferry` command line and HTTP server, with token authentication on HTTP
- Two AI providers: Gemini 3.5 Flash-Lite and DeepSeek V4.1 Flash (through DeepInfra)
- Tools from local (stdio) and remote (Streamable HTTP) MCP servers
- Chess evaluation: 40 questions, run three times on each current model and the two they replaced
- SQL evaluation: 1,257 questions, scored before and after a prompt fix. The
  first 100 held-out ones were also used to compare models. The checker itself is tested
  against 1,084 deliberately broken queries
- A minimum score that can fail a build. CI checks 13,956 saved replies again on every
  change to the harness, without calling a model
- A script that gets an AI grader's opinion on replies saved by a phone app

## Not done yet

- **CI never calls a model,** because each run costs money. It protects the checks and
  the published scores, but after a prompt change someone has to run the harness by
  hand. The AI grader is run by hand too.
- **The second chess set needs a person's review.** A script builds it from Lichess
  games and Stockfish. Nothing is scored on it until the draft is checked.

## Known problems

- **DeepSeek can run out of room on chess.** With hidden reasoning off it still
  thinks aloud, and 14 of 60 best-move replies ended before giving an answer.
- **Some published SQL answers look wrong.** For "the owner who spent the most on
  treatments", the answer key counts visits instead of adding up cost. They are left
  as published, so a perfect score isn't possible.
- **Gemini's SQL prompt gain is not proven.** It has one run per version on the larger
  question set instead of three, because the account reached its spending cap, on
  2026-12-31 and again on 2027-01-02.
- **`ferry serve` hides why a provider failed.** It answers 502 with the reason, but the
  harness records only "Bad Gateway".
- **The December chess runs have no AI grader scores.** Only the checks in code ran.
