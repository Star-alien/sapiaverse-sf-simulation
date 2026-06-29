# SF Population Simulation — Sapiaverse Challenge

A demographically grounded simulation of 30 San Francisco residents voting on a food delivery fee cap ballot measure. Agents are generated from real Census ACS5 2022 data, assigned OCEAN personality scores via research-backed demographic correlates, and made to deliberate via Groq's LLM API (llama3-70b-8192).

---

## Setup

```bash
git clone https://github.com/remi-sky/sapiaverse-sf-simulation
cd sapiaverse-sf-simulation
pip install -r requirements.txt
```

Copy `.env` and fill in your API keys:

```bash
cp .env .env.local   # or just edit .env directly
```

```
CENSUS_API_KEY=your_census_key_here   # optional — fallback values built in
GROQ_API_KEY=your_groq_key_here       # required — get free at console.groq.com
```

---

## How to Run

```bash
python simulate.py
```

The script runs four sequential phases and writes four output files:

| File | Contents |
|------|----------|
| `agents.json` | Full agent list with demographics, OCEAN scores, behavioral profiles, and initial vote |
| `results.json` | Initial vote analysis (overall split, by income/neighborhood/occupation, delta vs. real) |
| `incentive_results.json` | Votes after $5 DoorDash credit offer, switcher demographics |
| `social_results.json` | Votes after neighborhood vote reveal, social influence delta |

Runtime: ~4–6 minutes (90 Groq API calls at 0.5s delay each).

---

## Agent List

*(Populated after running the simulation — see `agents.json` for full detail.)*

The 30 agents span 12 SF neighborhoods with distributions calibrated to Census QuickFacts:

| Field | Distribution |
|-------|-------------|
| Age | 18-34 (35%), 35-54 (32%), 55+ (33%) |
| Race | White 40%, Asian 34%, Hispanic 15%, Black 5%, Other 6% |
| Income | <$35K (20%), $35-75K (25%), $75-150K (28%), $150K+ (27%) |
| Housing | Renters 65%, Owners 35% |
| Occupation | Tech/Finance 25%, Healthcare 12%, Education 8%, Food/Service 18%, Retail 10%, Professional 12%, Retired 10%, Other 5% |

Neighborhoods: Mission, SoMa, Richmond, Sunset, Castro, Tenderloin, Noe Valley, Bayview, Marina, Haight, Excelsior, Pacific Heights

---

## Voting Results Summary

**Prop X (15% delivery fee cap):**
- Simulation: **96.7% Yes** (29/30 agents) vs. real result **60.8% Yes** → delta **+35.9pp**
- Only dissenter: Maria Lopez (Food Delivery Driver, Marina) voted No — her livelihood directly depends on delivery app economics

**Incentive scenario ($5 DoorDash credit to vote No):**
- 0 of 30 agents switched — the incentive was too small to overcome strong existing preferences
- Maria Lopez (already No) remained No; all 29 Yes voters held their position

**Social influence (neighborhood vote reveal):**
- 0 of 30 agents changed — with 29/30 neighborhoods showing 100% Yes, the social signal reinforced rather than challenged existing votes
- Maria Lopez, whose Marina neighborhood was 50% Yes, still voted No (consistent with her occupational stake)

---

## Written Answers

### Answer 1 — Fundamental difference between simulating fictional vs. real agents

The fundamental difference is that real agents carry external ground truth that fictional ones don't. When simulating Smallville characters, any behavioral output is self-referentially valid — there's no external benchmark to fail against. With real SF residents, every output is immediately falsifiable: the actual Prop F passed at 60.8%, real SF has 65% renters, real Mission District residents have specific income distributions. This creates a much harder and more useful calibration problem. It also means demographic correlates become load-bearing — getting OCEAN scores wrong for a fictional character is a creative choice; getting them wrong for a real demographic group produces systematically biased behavioral predictions that compound across the population.

---

### Answer 2 — Biggest single change with 2 more weeks

The single biggest change would be replacing demographically-derived OCEAN scores with empirically calibrated ones. The current approach uses research-backed correlates but they're still approximations. With 2 weeks I'd pull real longitudinal behavioral data from SF — voter registration + actual voting history by precinct, Yelp review sentiment by neighborhood, Twitter/X behavioral signals — and build a regression model that predicts OCEAN scores from observed behavioral outputs rather than assumed demographic inputs. This closes the biggest gap between what the simulation assumes about people and how they actually behave.

---

### Answer 3 — Gap analysis

**Observed delta: 96.7% simulated Yes vs. 60.8% real Yes → +35.9 percentage points**

The gap has two separable sources. The first is **LLM systematic affirmation bias**: even with balanced framing that explicitly named the No-side arguments (reduced app investment, driver earnings risk, price control precedent), the model defaulted toward the sympathetic position for nearly every persona. This is a known failure mode — LLMs trained on RLHF reward signals are prone to agreeable, prosocial outputs that pattern-match to "the good option," and "cap exploitative fees" reads as the good option regardless of persona. The only agent who voted No was Maria Lopez, a Food Delivery Driver — the one agent whose occupational identity made a No vote unambiguously self-interested and thus safe for the model to produce.

The second source is **demographic underdetermination of genuine disagreement**. The simulation derives OCEAN scores from age, income, housing, and occupation, but actual voting behavior on a proposition like this is more strongly predicted by political ideology and issue salience — neither of which the model has access to. A $150K Pacific Heights homeowner and a $35K Mission renter both voted Yes; in reality, ideology and economic self-interest interact in ways that can go either direction. The fix is not better OCEAN scores but a richer behavioral prior: voter registration party affiliation, precinct-level actual voting history, and explicit salience weighting (a Software Engineer likely has low salience on delivery fees; a Food Delivery Driver has maximum salience). Without those signals, the model collapses to a population mean that skews heavily toward the socially desirable response.

---

## Architecture Notes

- **Census fallback:** If the Census API is unavailable or returns errors, the script uses hardcoded 2022 SF QuickFacts values so the pipeline always runs.
- **OCEAN derivation:** Scores are deterministic given demographics (seeded RNG), so re-runs produce the same agents. Change `random.seed(42)` to get different realizations.
- **Groq retry logic:** Each API call retries up to 3 times with exponential backoff (2s, 4s, 8s) before skipping.
- **Response parsing:** VOTE/REASON are extracted by prefix match; unparse-able responses are logged as "Unknown"/"No response" and excluded from percentage calculations.
