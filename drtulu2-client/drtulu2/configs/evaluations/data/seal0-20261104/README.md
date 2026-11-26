# SEAL-0 references, official release of November 4 2026

`seal0.jsonl` holds the 111 SEAL-0 questions with the answers of the official release as of November 4 2026
(Hugging Face `vtllms/sealqa`, revision `0e75db526ad93dd039714897b7631afc03510e30`, subset `seal_0`). Ids, questions
and order equal `../text-benchmarks-20261023/seal0.jsonl`, which was built on October 23 2026 from the release then
current.

Twelve answers differ between the two files: `seal0-0003`, `0004`, `0006`, `0009`, `0020`, `0022`, `0075`, `0083`,
`0085`, `0089`, `0090`, `0100`. Each of those rows keeps the October answer in `answer_20261023` and carries the
release's new `effective_year`. The other 99 rows are identical in both files.

Grades against this file are written to `posthoc/seal0-refs-20261104/` inside a run, next to the original
`posthoc/seal0/` grades against the October file, which stay as they are.
