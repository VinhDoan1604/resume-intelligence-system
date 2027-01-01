# Dataset

24 fictional resumes. No real person's data is used. `labels/dataset.json` lists the type, layout,
language, split and origin of every file.

| Files | Origin |
|---|---|
| cv01-cv07 | Text PDF, rendered from `scripts/resume_data.py` |
| cv08 | Page 1 has text, page 2 is a simulated scan |
| cv11, cv14, cv15 | Printed on paper and scanned with a phone. The raw images are in `data/scans/` |
| cv10, cv12, cv13 | Simulated scan: rotated, blurred, with grain |
| cv16, cv19 | Simulated photo |
| cv17, cv18 | Clean image, like a screenshot |
| cv20-cv24 | Designed in Canva: AI built them from the author's own descriptions and requirements. Fictional people |

The rendered resumes use six page layouts and four ways of writing an entry (title first, company first,
everything on one line, dates first), because real resumes do not agree on this.

Special cases: cv01 and cv15 are different people with the same name; cv06 has no email or phone;
cv07 contains a prompt injection; cv08 and cv12 give a GPA without its scale; cv04, cv12, cv19, cv20, cv23
and cv24 are in Vietnamese.

Resumes with `split: null` have no extraction labels. They are indexed as extra candidates.

## Rebuild
```bash
python scripts/make_dataset.py          # rendered resumes (needs Edge or Chrome)
python scripts/make_dataset.py --scans  # cv11, cv14, cv15 from data/scans/
```
