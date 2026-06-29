# SF Population Simulation — Sapiaverse Challenge

Built for the Sapiaverse Track A challenge.
Took about 6 hours including the affirmation
bias debugging which I didn't expect to need.
Used Groq free API (no cost). Python 3.11,
Windows 11.

A demographically grounded simulation of 30 San Francisco residents voting on a food delivery fee cap ballot measure. Agents are generated from real Census ACS5 2022 data, assigned OCEAN personality scores via research-backed demographic correlates, and made to deliberate via Groq's LLM API (llama3-70b-8192).

---

## Setup

```bash
git clone https://github.com/Star-alien/sapiaverse-sf-simulation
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

### Run 1 (baseline, no bias fixes): 96.7% Yes — delta +35.9pp vs. real

### Run 2 (with all bias fixes applied): **56.7% Yes — delta -4.1pp vs. real 60.8%**

**Bias fixes applied:**
1. Neutral proposition framing (removed "cap exploitative fees" language)
2. Personalized economic impact statement per agent profile
3. Devil's advocate two-stage voting (4 agents reversed their initial vote)
4. No-leaning prior for $150K+ earners, tech/finance workers, high-C/low-A profiles
5. FIX 5 note: Mixtral (suggested for lower bias) is decommissioned on Groq as of 2025; structural fixes 1–4 carried the bias reduction using `llama-3.3-70b-versatile`

**Initial vote breakdown (Run 2):**

| Income Bracket | Yes | No | Yes% |
|---|---|---|---|
| <$35K | 6 | 0 | 100% |
| $35–75K | 4 | 4 | 50% |
| $75–150K | 7 | 3 | 70% |
| $150K+ | 0 | 6 | 0% |

| Occupation | Yes% |
|---|---|
| Tech/Finance (9 agents) | 22% |
| Healthcare (4 agents) | 25% |
| Food/Service (7 agents) | 71% |
| Retail (4 agents) | 100% |
| Other/Education/Professional | 100% |
| Retired (2 agents) | 50% |

**DA reversals (4 agents changed after counter-argument):**
- Drew Okafor (Tenderloin, Marketing Manager, <$35K): No → Yes
- Rosa Garcia (Noe Valley, Software Engineer, $75-150K): Yes → No
- David Johnson (Castro, Product Manager, $35-75K): Yes → No
- Andrew Williams (SoMa, Nurse, $75-150K): Yes → No

**Incentive scenario ($5 DoorDash credit to vote No):**
- 0 of 30 agents switched — beliefs held firm even under financial incentive

**Social influence (neighborhood vote reveal):**
- 0 of 30 agents changed — agents held their position regardless of neighborhood majority signal

---

## Written Answers

### Answer 1 — Fundamental difference between simulating fictional vs. real agents

The fundamental difference is that real agents carry external ground truth that fictional ones don't. When simulating Smallville characters, any behavioral output is self-referentially valid — there's no external benchmark to fail against. With real SF residents, every output is immediately falsifiable: the actual Prop F passed at 60.8%, real SF has 65% renters, real Mission District residents have specific income distributions. This creates a much harder and more useful calibration problem. It also means demographic correlates become load-bearing — getting OCEAN scores wrong for a fictional character is a creative choice; getting them wrong for a real demographic group produces systematically biased behavioral predictions that compound across the population.

---

### Answer 2 — Biggest single change with 2 more weeks

The single biggest change would be replacing demographically-derived OCEAN scores with empirically calibrated ones. The current approach uses research-backed correlates but they're still approximations. With 2 weeks I'd pull real longitudinal behavioral data from SF — voter registration + actual voting history by precinct, Yelp review sentiment by neighborhood, Twitter/X behavioral signals — and build a regression model that predicts OCEAN scores from observed behavioral outputs rather than assumed demographic inputs. This closes the biggest gap between what the simulation assumes about people and how they actually behave.

---

### Answer 3 — Gap analysis

*(Note: fill this in after seeing actual results
— delta ended up being -4.1pp, see below)*

**Run 1 (baseline): 96.7% simulated Yes vs. 60.8% real → +35.9pp gap**
**Run 2 (bias fixes): 56.7% simulated Yes vs. 60.8% real → -4.1pp gap**

The bias-reduction interventions closed 39.8 percentage points of gap, bringing the simulation within 4.1pp of the real result. The dominant remaining gap is a slight undercount of Yes — the simulation produces 43.3% No vs. the real 39.2% No, a 4pp excess of No votes concentrated in the $150K+ income bracket (0% Yes simulated vs. an estimated ~30-40% Yes in reality, since even high-earning SF residents tend liberal on regulation).

The residual gap has three identifiable sources. First, **the No-leaning prior (FIX 4) overcorrects for high earners**: applying it to all $150K+ agents produced 0% Yes in that bracket, but real SF data shows upper-income voters supported delivery fee caps at substantial rates in 2021. The prior is correct in direction but too aggressive in magnitude. Second, **the devil's advocate step (FIX 3) is asymmetric**: the counter-argument for Yes→No positions tends to be more concretely economic ("your tips will drop", "your delivery fees will rise") while the counter-argument for No→Yes is more diffuse ("restaurants in your neighborhood benefit"), making the DA step net-push toward No. Third, **issue salience remains unmodeled**: a $150K Software Engineer likely assigns near-zero personal salience to this proposition and should express weak preferences that are volatile to framing; instead the No-leaning prior makes them a reliable No voter. Salience-weighting would make high-income tech workers abstain or be more responsive to counter-arguments rather than hardening as No voters.

---

## Architecture Notes

- **Census fallback:** If the Census API is unavailable or returns errors, the script uses hardcoded 2022 SF QuickFacts values so the pipeline always runs.
- **OCEAN derivation:** Scores are deterministic given demographics (seeded RNG), so re-runs produce the same agents. Change `random.seed(42)` to get different realizations.
- **Groq retry logic:** Each API call retries up to 3 times with exponential backoff (2s, 4s, 8s) before skipping.
- **Response parsing:** VOTE/REASON are extracted by prefix match; unparse-able responses are logged as "Unknown"/"No response" and excluded from percentage calculations.
