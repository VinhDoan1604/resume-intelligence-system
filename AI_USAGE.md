# AI usage

I set the goals, constraints and rules, reviewed the results and made the decisions. AI wrote most of the code and the first drafts.

## Tools and where they were used

- **Claude Code (Opus 5.6):** plan, code, tests, synthetic resumes, drafts of the job description, labels and documents.
- **Canva with AI:** built cv20-cv24 from my descriptions.
- The model the system calls at runtime is described in `README.md` and `REPORT.md`.

## My approach and decisions

**Set in my brief, before any code**

- Choose text layer or vision model per page, not per file. Build a simple baseline first, measure it, then improve it.
- Questions about several candidates must consider every resume, not only the top-K search results.
- Problems the plan had to solve: `eval` not overwriting the reviewer's index, valid output for a broken resume or a failed API,
  quotes checked on the cited page, prompt injection in a resume.

**Decided during the work**

- `eval` replays saved responses by default; `--live` calls the API again. Official OpenAI API for the final results.
- A judge model that differs from the model of the system, set in `.env`.
- Job description: a minimum GPA and one ML framework are must-haves, and only some resumes should qualify.
- I printed and scanned three resumes, so that not every scan is simulated.

## Edge cases and errors I found

- **Layout:** all generated resumes wrote "company | place" the same way. Now there are four entry styles and five Canva designs.
- **GPA without a scale:** there was no rule, and a label left 7.9 undecided. It can only be out of 10, so it fails the 8.0 minimum.
- **Dates:** degrees ending in 2027 were not marked as current. Code now compares the end date with today.
- **List questions:** my own "list everyone who..." questions missed people. They became dev questions and led to E6 and E7.
- **Labels:** a comparison of two candidates never said who fits better. I had the conclusion added.
- **Known problems:** I asked to fix open extraction errors and tilted photos, which led to page pictures (E11) and straightening.

## Key prompts (shortened, translated from Vietnamese)

1. *Design review:* "Challenge my decisions if you think they are wrong, with reasons. For important ones, give 2-3 options with trade-offs."
2. *State:* "`index` gets no JSON folder and `ask` gets no index path. Where is the state stored, also across several Docker runs?"
3. *Repeatable evaluation:* "An LLM does not give the same result every time. How can the reported numbers still be reproduced?"
4. *Experiments:* "Change one thing at a time, and measure cost and latency too."
5. *Unseen layouts:* "All resumes write company | place the same way. If the layout changes, will it still be recognized?"

## How output was verified

- I reviewed all draft labels (16 resumes, 36 questions) before they became gold, and compared early extraction results with the resumes.
- I graded 15 answers without seeing the judge's verdicts. The final judge agrees on correct or not for 15/15, on the exact verdict for 14/15.
- I ran the final evaluation and counted the correct test answers by hand in three official runs (15, 17, 17). All matched the metric.
- Automated tests cover the commands, API errors and metric formulas.

## Where the AI was wrong

The first `resume.schema.json` had no place for awards or publications, so that content would have been lost. The tests passed, because they
only checked the required fields. I noticed it by reading the schema.
**Lesson:** passing tests show that output matches the design, not that the design is complete.
