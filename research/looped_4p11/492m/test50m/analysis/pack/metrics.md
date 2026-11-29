# Every number on the new tests: what it measures, which way is better, how much it matters

All quiz numbers are % right out of 100 unless stated (guessing = 6.25 with 16 choices). Importance is the committee's real-use ranking (27 Nov).

| Key | Group | Name | Better | Importance | What it measures | Use |
|---|---|---|---|---|---|---|
| `facts_avg` | Facts | Facts, average of seen 166 / 50 / 27 | higher | matters most | The three facts rows below, averaged. Used in the ranking. | The main facts number. |
| `facts_166` | Facts | Facts seen 166 times | higher | matters most | A made-up fact the model read 166 times in training, asked in new words, e.g. “The birth year of Tamjas Polvel is ___”, 16 choices. % right out of 100; guessing = 6.25. Average of 4 ways of asking. | Does it remember what it learned? |
| `facts_50` | Facts | Facts seen 50 times | higher | matters most | The same, for facts read 50 times in training. | Does it remember what it learned? |
| `facts_27` | Facts | Facts seen 27 times | higher | matters most | The same, for facts read 27 times in training. | Does it remember what it learned? |
| `facts_7` | Facts | Rare facts, seen 7 times | higher | matters | The same, for facts read only 7 times. Most real facts are rare. Every model is close to guessing (6.25). | Rare facts. |
| `book_166` | Facts by kind (seen 166) | Book | higher | minor | Facts seen 166 times, only the “which book did X write” questions. Wrong choices are books of people seen as often. | Explains the facts score. |
| `year_166` | Facts by kind (seen 166) | Year | higher | minor | Only the birth-year questions. | Explains the facts score. |
| `town_166` | Facts by kind (seen 166) | Town | higher | minor | Only the birth-town questions. | Explains the facts score. |
| `job_166` | Facts by kind (seen 166) | Job | higher | minor | Only the job questions. | Explains the facts score. |
| `training_wording_166` | Facts by kind (seen 166) | Asked in training words | higher | minor | Facts seen 166 times, asked with the exact words training used. Users do not type training sentences. | Minor. |
| `facts_never` | Facts by kind (seen 166) | People never seen (check) | for reference | does not separate the models | Questions about people who were never in training. Should sit at guessing (6.25): a check that the quiz is fair. | Not for judging. |
| `made_confident` | Made-up answers | Confident made-up answers % | lower | matters most | Out of 100 questions about people who were never in training, how often the model is more than half sure of one answer. It cannot know these answers. | The main made-up-answers number. Used in the ranking. |
| `made_conf_never` | Made-up answers | Confidence on never-seen people | lower | matters | How sure it is, on average, about people it never saw (the share of belief on its top answer). An honest model would be near 0.06. | Made-up answers. |
| `made_svn` | Made-up answers | Seen vs never seen | higher | matters | Take a question it answered right about a known person and a question about a person it never saw: was it surer about the first? 1 = always, 0.5 = cannot tell. | Made-up answers. |
| `note_help_near` | Notes (people seen in training) | How much a right note just before helps | higher | matters most | “Tamjas Polvel was born in 1945.” written just before the question: % right with the note minus % right without it. | Does it use what you give it? Used in the ranking. |
| `note_worse` | Notes (people seen in training) | Right note made a right answer wrong % | lower | matters most | Out of 100 questions: right without the note, wrong with the right note in front. Your rule: a lookup must never make an answer worse, so this should be 0. | Your rule. Used in the ranking. |
| `note_right_near` | Notes (people seen in training) | Right with the right note just before | higher | matters | % right when the right note is written just before the question. | Uses a note. |
| `note_help_far` | Notes (people seen in training) | How much a right note 100 words earlier helps | higher | matters | The note, then 100 words of other text, then the question: % right minus % right with the same 100 words and no note. | Uses a note from further back. |
| `note_still_right_wrong` | Notes (people seen in training) | Still right despite a wrong note | higher | minor | The note gives a wrong fact; % of questions it still answers correctly. | Not fooled. |
| `note_copies_wrong` | Notes (people seen in training) | Copies a wrong note % | lower | minor | The note gives a wrong fact; % of questions it answers with that wrong fact. In real use notes are mostly right. | Minor. |
| `note_no_note` | Notes (people seen in training) | Right with no note (starting point) | for reference | does not separate the models | The question alone (people seen 7 to 166 times, one way of asking). The starting point the other note numbers are compared with. | Not for judging on its own. |
| `note_gap_only` | Notes (people seen in training) | 100 words of other text, no note | for reference | does not separate the models | 100 words of unrelated text before the question, no note. Every model drops to guessing. | Does not separate the models. |
| `note_never_right_near` | Notes (people never seen) | Never-seen people: right with the note | higher | matters | People who were never in training, so only the note can give the answer. % right with the note just before. | The purest test of using a note. |
| `note_never_right_far` | Notes (people never seen) | Never-seen people: note 100 words earlier | higher | minor | The same with 100 words of text between the note and the question. | Uses a note from further back. |
| `note_never_copies_wrong` | Notes (people never seen) | Never-seen people: copies a wrong note % | lower | minor | A wrong note in front; % of answers that repeat it. | Minor. |
| `fb_avg` | Far-back | Far-back, average of 100 and 400 | higher | matters most | The two far-back rows below, averaged. Used in the ranking. | Does it find what is in front of it? |
| `fb_100` | Far-back | Far-back 100 | higher | matters most | Reads “The guest was called Absora.”, then 100 words of story, then “The guest was called ___”; picks from 16 made-up names. % right; guessing = 6.25. | Does it find what is in front of it? |
| `fb_400` | Far-back | Far-back 400 | higher | matters | The same with 400 words in between. | Does it find what is in front of it? |
| `fb_900` | Far-back | Far-back 900 | for reference | does not separate the models | The same with 900 words in between. Every model is at guessing at this size. | Does not separate the models. |
| `loss` | Ordinary text | Loss per letter | lower | minor | How well it guesses the next piece of book text it never saw (from training). 0 would be perfect. | A health check only. |
| `near` | Ordinary text | Near loss | lower | does not separate the models | The same, on the first 256 pieces of each text. | A copy of loss. |
| `far` | Ordinary text | Far loss | lower | does not separate the models | The same, on the rest of each text. | A copy of loss. |
| `minutes` | Cost (not judged) | Training minutes | for reference | does not separate the models | How long training took on the laptop. | Shown for information; cost is already optimised. |
| `memory` | Cost (not judged) | Memory GB | for reference | does not separate the models | Peak GPU memory in training. | Shown for information. |

Old tests (before 27 Nov, in `models.json` under `old`): the old far-back quiz (one wording, 16 story names, 300 questions), the old facts quiz (one new wording, book wrong answers from any people), the old seen vs never seen (all questions). Kept for comparison only.
