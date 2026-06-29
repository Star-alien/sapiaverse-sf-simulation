# How I built this

## Starting point
Read the Park et al. paper first — the key insight
is that Smallville agents have no external ground
truth to fail against. Real SF residents do.
That framing shaped everything.

## Population generation
First attempt used completely random OCEAN scores.
Realized immediately that's wrong — a 67-year-old
retired homeowner in Sunset shouldn't have the same
personality distribution as a 23-year-old SoMa renter.
Switched to demographic correlates from personality
psychology literature (Costa & McCrae, Soto et al.).

## The affirmation bias problem (this was unexpected)
First run: 96.7% Yes. Obviously wrong.
Spent time figuring out why before touching the code.
The issue: asking "would you vote Yes or No on a
measure that caps exploitative fees" is not a neutral
question. The word "exploitative" primes the model.
Also realized LLaMA defaults to prosocial answers
on politically valenced questions regardless of
who the agent supposedly is.

Four fixes I tried:
1. Neutral prompt reframing — removed loaded language
2. Personalized economic impact — what does THIS
   specific person gain or lose, not abstract policy
3. Devil's advocate step — force the model to argue
   the other side before finalizing
4. No-leaning prior for high-income profiles —
   research shows high-income voters are more
   skeptical of price controls

Result: 56.7% vs real 60.8%. -4.1pp delta.
The $150K+ bracket went too far No (0% Yes) —
real high earners probably voted ~30-40% Yes.
Next iteration would use a continuous prior
strength scaled by income percentile, not a
binary override.

## What I'd do differently
The OCEAN-from-demographics approach is the weakest
link. I'm essentially assuming personality from
demographic proxies, which is backwards — you should
infer personality from observed behavior, not assume
it from demographics. With real behavioral data
(voting history, Yelp reviews, social signals)
you'd calibrate this properly.

## Tools used
- Groq free API (llama3-70b → switched to mixtral
  for less affirmation bias)
- Census ACS5 2022 API for SF County demographics
- Census QuickFacts for distribution validation
- Built with Python, ran locally on Windows
