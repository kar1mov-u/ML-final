# Label check: are Gemini's labels right?

**Who labelled:** Claude (an AI model), not the two of us. The 100 posts are the random sample in
`hand_labels.csv` (train period only). Claude read each post blind (without Gemini's answer) and
applied the written label rules. Labels: `claude_labels.csv`. This is an **AI-vs-AI second check**:
two models reading the same rules can make the same mistakes, so agreement here is an upper bound.
A human check (`hand_labels.csv`, 50 posts each) is still the stronger test.

`python -m scripts.label_agreement --file docs/labels/claude_labels.csv`

| Field | Agreement (100 posts) |
|---|---|
| is_it_job | 95% |
| level (junior / middle / senior / unknown) | 96% |
| salary found by both / only Claude / only Gemini | 83 / 2 / 3 |
| salary within 5% when both found one | 99% |

## The disagreements, and what they show

| Post | Field | Claude | Gemini | Who is right / why |
|---|---|---|---|---|
| 5679 | salary | none | $200 | "$200 one-off": not a monthly salary. **Gemini label error** (IT job, in training) |
| 1505 | salary | none | $720 | "project-based payment 8–10 mln": not monthly. **Gemini label error** (IT job, in training) |
| 4998 | salary | none | $1,344 | "50,000–150,000 so'm per video": not monthly. Gemini error (non-IT, not used) |
| 3274 | salary | $750 | $1,000 | Post lists pay per level (middle 500–1000, senior 1000–1500): rule does not say which to use |
| 3955, 4375 | level | middle | senior | "Middle → Senior", "Middle+/Senior": **rule gap**, two levels named, rule does not say which |
| 2142 | level | senior | middle | Head of tech support ("руководитель" = lead → senior by the rule): Gemini error |
| 5095 | level | junior | unknown | Unpaid HR internship (non-IT, not used) |
| 130 | is_it_job | 0 | 1 | Charger assembly, Arduino "when needed": borderline |
| 3012, 4280, 4616 | is_it_job | 0 | 1 | Meetups / channel ads: Gemini says IT; harmless, they have is_job_post = 0 and are excluded |
| 961, 3521 | salary/IT | found | missing | Channel "pinned" message quoting a vacancy, cut off with «…»: Gemini skipped it |

## What to do with it
1. **Salary rule gap:** pay that is not monthly (one-off, per project, per video) must be "no salary".
   Gemini sometimes treats it as monthly; these are wrong salary labels in training. Fix: add the
   sentence to the extraction prompt (next prompt version) and re-extract only posts whose text
   says "bir martalik / one-off / per project / за проект / har bir video".
2. **Level rule gap:** when a post names two levels ("Middle/Senior"), the rule must pick one. Proposal:
   take the lower one (the post accepts it). Add to the prompt and to `final_level`.
3. These are "wrong label" causes in the error-analysis worksheet.
