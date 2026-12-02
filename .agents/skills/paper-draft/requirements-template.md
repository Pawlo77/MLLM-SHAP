# Venue requirements note

Write `<paper>/requirements.md` with this frontmatter and table; one row per fact, with the
URL it came from. Unknown stays `unknown`, never a guess.

```yaml
venue: <name and year>
track: <main, demo, short, ...>
fetched: <YYYY-MM-DD>
sources: [<call for papers URL>, <author instructions URL>, <review form URL>]
```

| Topic | Fields |
|---|---|
| Dates | abstract, full paper, supplementary, notification, camera-ready (time zone) |
| Format | page limit and what it excludes (references, appendix), columns, font, margins, template and bib style |
| Anonymity | double blind or not, self-citation rule, preprint rule, code and data links |
| Mandatory sections | limitations, ethics, reproducibility checklist, broader impact, LLM-use disclosure |
| Supplementary | allowed content, size, whether reviewers must read it |
| Review form | criteria, score scales, confidence scale, recommendation labels |
| Policies | dual submission, page-limit exceptions, desk-reject triggers, artifact evaluation |
| Checklist | one tickable line per rule above that the paper must satisfy |
