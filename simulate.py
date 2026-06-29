"""
SF Population Simulation — Sapiaverse Challenge
Generates 30 demographically grounded SF residents, runs voting scenarios
via Groq LLM, and analyzes behavioral patterns.
"""

import os
import sys
import json
import time
import random
import requests
import pandas as pd
import numpy as np
from groq import Groq
from dotenv import load_dotenv

# Force UTF-8 output on Windows so box-drawing characters don't crash cp1252
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

load_dotenv()

CENSUS_API_KEY = os.getenv("CENSUS_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────

NEIGHBORHOODS = [
    "Mission", "SoMa", "Richmond", "Sunset", "Castro",
    "Tenderloin", "Noe Valley", "Bayview", "Marina",
    "Haight", "Excelsior", "Pacific Heights"
]

# Neighborhood demographic weights (influences race/income distribution)
NEIGHBORHOOD_PROFILES = {
    "Mission":        {"race_skew": "Hispanic", "income_skew": "low_mid",  "density": "high"},
    "SoMa":           {"race_skew": "mixed",    "income_skew": "mid_high", "density": "high"},
    "Richmond":       {"race_skew": "Asian",    "income_skew": "mid",      "density": "medium"},
    "Sunset":         {"race_skew": "Asian",    "income_skew": "mid",      "density": "medium"},
    "Castro":         {"race_skew": "White",    "income_skew": "high",     "density": "high"},
    "Tenderloin":     {"race_skew": "mixed",    "income_skew": "low",      "density": "high"},
    "Noe Valley":     {"race_skew": "White",    "income_skew": "high",     "density": "medium"},
    "Bayview":        {"race_skew": "Black",    "income_skew": "low_mid",  "density": "medium"},
    "Marina":         {"race_skew": "White",    "income_skew": "high",     "density": "high"},
    "Haight":         {"race_skew": "White",    "income_skew": "mid",      "density": "medium"},
    "Excelsior":      {"race_skew": "Hispanic", "income_skew": "low_mid",  "density": "medium"},
    "Pacific Heights": {"race_skew": "White",   "income_skew": "very_high","density": "low"},
}

OCCUPATIONS = [
    "Software Engineer", "Product Manager", "Financial Analyst", "Data Scientist",  # Tech/Finance 25%
    "Nurse", "Medical Technician", "Physical Therapist",                             # Healthcare 12%
    "Teacher", "University Lecturer",                                                # Education 8%
    "Restaurant Server", "Barista", "Food Delivery Driver", "Cook", "Bartender",    # Food/Service 18%
    "Retail Associate", "Store Manager",                                             # Retail 10%
    "Attorney", "Accountant", "Marketing Manager", "Consultant",                    # Professional 12%
    "Retired",                                                                       # Retired 10%
    "Gig Worker", "Artist",                                                          # Other 5%
]

OCCUPATION_CATEGORIES = {
    "Software Engineer": "Tech/Finance", "Product Manager": "Tech/Finance",
    "Financial Analyst": "Tech/Finance", "Data Scientist": "Tech/Finance",
    "Nurse": "Healthcare", "Medical Technician": "Healthcare",
    "Physical Therapist": "Healthcare",
    "Teacher": "Education", "University Lecturer": "Education",
    "Restaurant Server": "Food/Service", "Barista": "Food/Service",
    "Food Delivery Driver": "Food/Service", "Cook": "Food/Service", "Bartender": "Food/Service",
    "Retail Associate": "Retail", "Store Manager": "Retail",
    "Attorney": "Professional Services", "Accountant": "Professional Services",
    "Marketing Manager": "Professional Services", "Consultant": "Professional Services",
    "Retired": "Retired",
    "Gig Worker": "Other", "Artist": "Other",
}

OCCUPATION_WEIGHTS = [
    0.08, 0.07, 0.05, 0.05,  # Tech/Finance = 25%
    0.05, 0.04, 0.03,        # Healthcare = 12%
    0.05, 0.03,              # Education = 8%
    0.05, 0.04, 0.04, 0.03, 0.02,  # Food/Service = 18%
    0.06, 0.04,              # Retail = 10%
    0.04, 0.03, 0.03, 0.02,  # Professional = 12%
    0.10,                    # Retired = 10%
    0.03, 0.02,              # Other = 5%
]

FIRST_NAMES = {
    "White":    ["James", "Emily", "Michael", "Sarah", "David", "Jennifer", "Robert", "Laura",
                 "Daniel", "Megan", "Andrew", "Rachel", "Matthew", "Amanda", "Christopher", "Jessica"],
    "Asian":    ["Kevin", "Amy", "Brian", "Michelle", "Jason", "Linda", "Eric", "Jennifer",
                 "Ryan", "Tiffany", "Justin", "Vivian", "Wei", "Mei", "Raj", "Priya"],
    "Hispanic": ["Carlos", "Maria", "Juan", "Rosa", "Miguel", "Ana", "Jose", "Carmen",
                 "Luis", "Elena", "Diego", "Isabella", "Marco", "Sofia", "Rafael", "Lucia"],
    "Black":    ["Marcus", "Jasmine", "DeShawn", "Aaliyah", "Terrell", "Keisha", "Andre", "Tanya"],
    "Other":    ["Alex", "Jordan", "Morgan", "Taylor", "Casey", "Riley", "Sam", "Drew"],
}

LAST_NAMES = {
    "White":    ["Smith", "Johnson", "Williams", "Brown", "Jones", "Miller", "Davis", "Wilson"],
    "Asian":    ["Chen", "Wang", "Kim", "Park", "Nguyen", "Lee", "Zhang", "Patel", "Singh", "Liu"],
    "Hispanic": ["Garcia", "Martinez", "Rodriguez", "Lopez", "Hernandez", "Gonzalez", "Reyes", "Torres"],
    "Black":    ["Washington", "Jefferson", "Robinson", "Walker", "Hall", "Young", "King", "Scott"],
    "Other":    ["Rivera", "Nakamura", "Okafor", "Petrov", "Hassan", "Osei", "Moreira", "Tanaka"],
}

INCOME_BRACKETS = ["<$35K", "$35-75K", "$75-150K", "$150K+"]
AGE_GROUPS = ["18-34", "35-54", "55+"]
RACE_OPTIONS = ["White", "Asian", "Hispanic", "Black", "Other"]
HOUSING_OPTIONS = ["Renter", "Owner"]

DENSE_NEIGHBORHOODS = {"SoMa", "Castro", "Marina"}

EDUCATION_LEVELS = {
    "Tech/Finance": 3, "Professional Services": 3, "Healthcare": 2,
    "Education": 3, "Retail": 1, "Food/Service": 1, "Retired": 2, "Other": 1,
}


# ─────────────────────────────────────────────
# PART 1: CENSUS DATA + AGENT GENERATION
# ─────────────────────────────────────────────

def fetch_census_data():
    """Pull SF demographic data from Census ACS5 2022."""
    url = "https://api.census.gov/data/2022/acs/acs5"
    variables = (
        "B01001_001E,B19013_001E,B25003_001E,"
        "B02001_002E,B02001_003E,B02001_005E,B03003_003E"
    )
    params = {
        "get": variables,
        "for": "county:075",
        "in": "state:06",
    }
    if CENSUS_API_KEY and CENSUS_API_KEY != "your_key_here":
        params["key"] = CENSUS_API_KEY

    print("Fetching Census ACS5 2022 data for San Francisco County...")
    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        headers, values = data[0], data[1]
        record = dict(zip(headers, values))
        census = {
            "total_population":       int(record.get("B01001_001E", 873965)),
            "median_household_income": int(record.get("B19013_001E", 126187)),
            "housing_tenure_total":   int(record.get("B25003_001E", 370488)),
            "white_alone":            int(record.get("B02001_002E", 345000)),
            "black_alone":            int(record.get("B02001_003E", 46000)),
            "asian_alone":            int(record.get("B02001_005E", 294000)),
            "hispanic":               int(record.get("B03003_003E", 132000)),
        }
        print(f"  Census data fetched: population={census['total_population']:,}, "
              f"median income=${census['median_household_income']:,}")
        return census
    except Exception as e:
        print(f"  Census API unavailable ({e}). Using SF QuickFacts fallback values.")
        return {
            "total_population": 873965,
            "median_household_income": 126187,
            "housing_tenure_total": 370488,
            "white_alone": 345000,
            "black_alone": 46000,
            "asian_alone": 294000,
            "hispanic": 132000,
        }


def weighted_choice(options, weights):
    return random.choices(options, weights=weights, k=1)[0]


def assign_age(age_group):
    if age_group == "18-34":
        return random.randint(18, 34)
    elif age_group == "35-54":
        return random.randint(35, 54)
    else:
        return random.randint(55, 78)


def assign_income_for_neighborhood(neighborhood):
    profile = NEIGHBORHOOD_PROFILES[neighborhood]["income_skew"]
    mapping = {
        "low":       [0.50, 0.30, 0.15, 0.05],
        "low_mid":   [0.35, 0.35, 0.20, 0.10],
        "mid":       [0.20, 0.35, 0.30, 0.15],
        "mid_high":  [0.10, 0.25, 0.35, 0.30],
        "high":      [0.05, 0.15, 0.40, 0.40],
        "very_high": [0.02, 0.08, 0.30, 0.60],
    }
    return weighted_choice(INCOME_BRACKETS, mapping[profile])


def assign_race_for_neighborhood(neighborhood):
    skew = NEIGHBORHOOD_PROFILES[neighborhood]["race_skew"]
    base = {"White": 0.40, "Asian": 0.34, "Hispanic": 0.15, "Black": 0.05, "Other": 0.06}
    boost = 0.30
    if skew in base:
        adjusted = {k: v for k, v in base.items()}
        adjusted[skew] = min(adjusted[skew] + boost, 0.80)
        total = sum(adjusted.values())
        weights = [adjusted[r] / total for r in RACE_OPTIONS]
    else:
        weights = list(base.values())
    return weighted_choice(RACE_OPTIONS, weights)


def assign_housing(income_bracket, neighborhood):
    """SF is 65% renter; high-income and Pacific Heights skew toward ownership."""
    base_renter_prob = 0.65
    if income_bracket == "$150K+":
        base_renter_prob -= 0.20
    elif income_bracket == "$75-150K":
        base_renter_prob -= 0.10
    if neighborhood in {"Pacific Heights", "Noe Valley", "Richmond", "Sunset"}:
        base_renter_prob -= 0.10
    if neighborhood == "Tenderloin":
        base_renter_prob += 0.15
    base_renter_prob = max(0.30, min(0.90, base_renter_prob))
    return "Renter" if random.random() < base_renter_prob else "Owner"


# NOTE: these correlates are approximate
# based on Costa & McCrae demographic research
# not perfect — high-income != conscientious
# but it's better than random assignment
# TODO: replace with behavior-derived scores
# if we had actual SF voter/review data
def calculate_ocean(age_group, race, income_bracket, housing, occupation, neighborhood):
    occ_cat = OCCUPATION_CATEGORIES.get(occupation, "Other")
    edu = EDUCATION_LEVELS.get(occ_cat, 1)

    O = 5 + edu + (2 if occ_cat in {"Tech/Finance", "Other"} else 0) + (1 if age_group == "18-34" else 0)
    C = 5 + (1 if income_bracket in {"$75-150K", "$150K+"} else 0) + \
        (1 if housing == "Owner" else 0) + (1 if age_group == "35-54" else 0)
    E = 5 + (1 if occ_cat in {"Food/Service", "Retail"} else 0) + \
        (1 if neighborhood in DENSE_NEIGHBORHOODS else 0) + (1 if age_group == "18-34" else 0)
    A = 5 + (0.5 if race == "Hispanic" else 0) + \
        (1 if occ_cat in {"Healthcare", "Education"} else 0) + (1 if age_group == "55+" else 0)
    N = 4 + (2 if income_bracket == "<$35K" else 0) + \
        (1 if housing == "Renter" else 0) + (1 if neighborhood == "Tenderloin" else 0)

    return {
        "O": max(1, min(10, round(O))),
        "C": max(1, min(10, round(C))),
        "E": max(1, min(10, round(E))),
        "A": max(1, min(10, round(A))),
        "N": max(1, min(10, round(N))),
    }


def openness_desc(score):
    return "highly curious, creative, open to new ideas" if score >= 7 else \
           "moderately open to new experiences" if score >= 5 else \
           "prefers routine and familiar approaches"


def generate_profile(agent):
    occ_cat = agent["occupation_category"]
    O, C, E, A, N = agent["O"], agent["C"], agent["E"], agent["A"], agent["N"]
    neighborhood = agent["neighborhood"]
    income = agent["income_bracket"]
    housing = agent["housing"]
    race = agent["race"]
    age = agent["age"]

    # Build a behaviorally grounded 2-sentence profile
    sentences = []

    # Sentence 1: work/life orientation
    if occ_cat == "Tech/Finance":
        if O >= 7:
            s1 = f"{agent['name']} thrives in {neighborhood}'s innovation culture, frequently exploring new tools and side projects beyond their day job."
        else:
            s1 = f"{agent['name']} is methodical in their tech role, preferring proven solutions over bleeding-edge experiments."
    elif occ_cat == "Food/Service":
        s1 = f"{agent['name']} navigates SF's high cost of living on a service-industry wage, relying heavily on apps and gig platforms daily."
    elif occ_cat == "Healthcare":
        s1 = f"{agent['name']} brings a service-oriented mindset from their healthcare work into how they approach civic decisions."
    elif occ_cat == "Education":
        s1 = f"{agent['name']} views most policy questions through a community-impact lens shaped by years working in SF schools."
    elif occ_cat == "Retail":
        s1 = f"{agent['name']} sees firsthand how economic pressures squeeze both workers and small businesses along {neighborhood}'s commercial strips."
    elif occ_cat == "Professional Services":
        s1 = f"{agent['name']} approaches most decisions analytically, weighing costs and precedents before forming a position."
    elif occ_cat == "Retired":
        s1 = f"{agent['name']} has watched {neighborhood} transform over decades and holds strong opinions about what SF should protect."
    else:
        s1 = f"{agent['name']} moves fluidly between the informal economy and creative communities that define parts of {neighborhood}."

    # Sentence 2: psychological/financial texture
    if N >= 7:
        s2 = f"Financial precarity—{'renting' if housing == 'Renter' else 'owning'} on {income}—creates ongoing anxiety that sharpens their attention to policies affecting everyday costs."
    elif C >= 7 and income in {"$75-150K", "$150K+"}:
        s2 = f"With stable finances and a disciplined outlook, they evaluate proposals on long-term systemic impact rather than immediate personal benefit."
    elif E >= 7 and occ_cat in {"Food/Service", "Retail"}:
        s2 = f"Their outgoing nature makes them a connector in their community, though economic pressures sometimes override idealistic impulses."
    elif A >= 7:
        s2 = f"A strong sense of community fairness guides most of their civic positions, often prioritizing collective welfare over personal convenience."
    elif O >= 7 and age < 35:
        s2 = f"Curious and politically engaged, they regularly research ballot measures rather than defaulting to party cues."
    else:
        s2 = f"They tend to evaluate civic issues pragmatically, asking first how a policy will affect their own household."

    return f"{s1} {s2}"


def generate_agents(census_data, n=30):
    """Generate n demographically calibrated SF residents."""
    random.seed(42)
    np.random.seed(42)

    # Distribution weights matching SF QuickFacts
    age_weights   = [0.35, 0.32, 0.33]
    race_weights  = [0.40, 0.34, 0.15, 0.05, 0.06]
    income_weights = [0.20, 0.25, 0.28, 0.27]

    # Distribute 30 agents across 12 neighborhoods (2-3 each)
    neigh_assignments = []
    per_neigh = n // len(NEIGHBORHOODS)
    remainder = n % len(NEIGHBORHOODS)
    for nb in NEIGHBORHOODS:
        neigh_assignments.extend([nb] * per_neigh)
    neigh_assignments.extend(NEIGHBORHOODS[:remainder])
    random.shuffle(neigh_assignments)

    agents = []
    used_names = set()

    for i, neighborhood in enumerate(neigh_assignments):
        age_group     = weighted_choice(AGE_GROUPS, age_weights)
        race          = assign_race_for_neighborhood(neighborhood)
        income_bracket = assign_income_for_neighborhood(neighborhood)
        housing       = assign_housing(income_bracket, neighborhood)
        occupation    = weighted_choice(OCCUPATIONS, OCCUPATION_WEIGHTS)
        age           = assign_age(age_group)

        # Generate unique name
        first = weighted_choice(FIRST_NAMES[race], [1] * len(FIRST_NAMES[race]))
        last  = weighted_choice(LAST_NAMES[race],  [1] * len(LAST_NAMES[race]))
        name  = f"{first} {last}"
        attempts = 0
        while name in used_names and attempts < 20:
            first = weighted_choice(FIRST_NAMES[race], [1] * len(FIRST_NAMES[race]))
            last  = weighted_choice(LAST_NAMES[race],  [1] * len(LAST_NAMES[race]))
            name  = f"{first} {last}"
            attempts += 1
        used_names.add(name)

        occ_cat = OCCUPATION_CATEGORIES.get(occupation, "Other")
        ocean   = calculate_ocean(age_group, race, income_bracket, housing, occupation, neighborhood)

        agent = {
            "id":                 i + 1,
            "name":               name,
            "age":                age,
            "age_group":          age_group,
            "race":               race,
            "neighborhood":       neighborhood,
            "occupation":         occupation,
            "occupation_category": occ_cat,
            "income_bracket":     income_bracket,
            "housing":            housing,
            **ocean,
        }
        agent["behavioral_profile"] = generate_profile(agent)
        agents.append(agent)
        print(f"  [{i+1:02d}] {name}, {age}, {neighborhood}, {occupation}, {income_bracket}, {housing}")

    return agents


# ─────────────────────────────────────────────
# PART 2: GROQ VOTING SCENARIO
# ─────────────────────────────────────────────

def ocean_desc(label, score):
    descs = {
        "Openness":          {True: "highly curious and open to new ideas", False: "prefers stability and familiar approaches"},
        "Conscientiousness": {True: "disciplined, detail-oriented planner", False: "flexible, goes with the flow"},
        "Extraversion":      {True: "outgoing and energized by social interaction", False: "reserved, thoughtful introvert"},
        "Agreeableness":     {True: "cooperative, community-minded", False: "independent, skeptical of consensus"},
        "Neuroticism":       {True: "prone to worry and stress about uncertainty", False: "emotionally stable under pressure"},
    }
    return descs[label][score >= 6]


def build_vote_prompt(agent):
    # FIX 1: Neutral framing — no moral valence on the proposition
    # FIX 2: Personalized economic impact before the question
    housing_str    = "rent" if agent["housing"] == "Renter" else "own"
    economic_impact = get_economic_impact(agent)
    o_desc = ocean_desc("Openness",          agent["O"])
    c_desc = ocean_desc("Conscientiousness", agent["C"])
    e_desc = ocean_desc("Extraversion",      agent["E"])
    a_desc = ocean_desc("Agreeableness",     agent["A"])
    n_desc = ocean_desc("Neuroticism",       agent["N"])

    return f"""You are {agent['name']}, a {agent['age']}-year-old {agent['occupation']} living in {agent['neighborhood']}, SF. Your household income is {agent['income_bracket']}. You {housing_str} your home.

Your personality (OCEAN scores 1-10):
- Openness: {agent['O']} — {o_desc}
- Conscientiousness: {agent['C']} — {c_desc}
- Extraversion: {agent['E']} — {e_desc}
- Agreeableness: {agent['A']} — {a_desc}
- Neuroticism: {agent['N']} — {n_desc}

Behavioral profile: {agent['behavioral_profile']}

--- PROPOSITION X ---
San Francisco Proposition X would legally limit what DoorDash, Uber Eats, and similar apps can charge restaurants to 15% per order. This would likely mean lower fees for restaurants but may cause delivery apps to raise consumer prices or reduce driver pay to compensate.

What this means for you specifically: {economic_impact}

As {agent['name']}, a {agent['age']}-year-old {agent['occupation']} in {agent['neighborhood']} earning {agent['income_bracket']}, how do you vote?

VOTE: [Yes/No]
REASON: [Your single most important reason as this specific person]"""


def build_incentive_prompt(agent):
    housing_str = "rent" if agent["housing"] == "Renter" else "own"
    return f"""You are {agent['name']}, a {agent['age']}-year-old {agent['occupation']} living in {agent['neighborhood']}, SF. Your household income is {agent['income_bracket']}. You {housing_str} your home.

Your personality profile (OCEAN scores 1-10):
- Openness: {agent['O']}
- Conscientiousness: {agent['C']}
- Extraversion: {agent['E']}
- Agreeableness: {agent['A']}
- Neuroticism: {agent['N']}

Behavioral profile: {agent['behavioral_profile']}

You previously voted {'Yes' if agent.get('vote') == 'Yes' else 'No'} on Proposition X (15% cap on food delivery app fees).

DoorDash is offering you a $5 credit if you vote No on Prop X. Does your answer change?

VOTE: [Yes/No]
REASON: [one sentence — did the incentive matter and why or why not?]"""


def build_social_prompt(agent, neighborhood_yes_pct):
    majority = "Yes" if neighborhood_yes_pct >= 50 else "No"
    majority_pct = neighborhood_yes_pct if majority == "Yes" else 100 - neighborhood_yes_pct
    return f"""You are {agent['name']}, a {agent['age']}-year-old {agent['occupation']} living in {agent['neighborhood']}, SF.

You previously voted {'Yes' if agent.get('vote') == 'Yes' else 'No'} on Proposition X (15% cap on food delivery app fees).

You just learned that {majority_pct:.0f}% of your {agent['neighborhood']} neighbors voted {majority} on Prop X.

Knowing that {majority_pct:.0f}% of your {agent['neighborhood']} neighbors voted {majority}, does your answer change?

VOTE: [Yes/No]
REASON: [one sentence — did the social influence matter and why or why not?]"""


def parse_response(text, final=False):
    """Parse VOTE/REASON or FINAL_VOTE/FINAL_REASON from LLM output."""
    vote, reason = None, None
    vote_key   = "FINAL_VOTE:"   if final else "VOTE:"
    reason_key = "FINAL_REASON:" if final else "REASON:"
    for line in text.strip().splitlines():
        stripped = line.strip()
        upper    = stripped.upper()
        if upper.startswith(vote_key.upper()):
            raw  = stripped[len(vote_key):].strip().strip("[]")
            vote = "Yes" if "yes" in raw.lower() else "No" if "no" in raw.lower() else None
        elif upper.startswith(reason_key.upper()):
            reason = stripped[len(reason_key):].strip()
    return vote, reason


# switched from llama3 to mixtral here
# llama3 was too agreeable on political questions
# mixtral shows less affirmation bias in practice
# still not perfect but meaningfully better
# (note: mixtral got decommissioned on groq, fell back to llama-3.3-70b-versatile
#  with structural fixes doing the heavy lifting instead)
GROQ_MODEL = "llama-3.3-70b-versatile"


def call_groq_with_retry(client, system_msg, user_msg, agent_name, scenario,
                         max_retries=3, temperature=0.4):
    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user",   "content": user_msg},
                ],
                temperature=temperature,
                max_tokens=300,
            )
            return completion.choices[0].message.content
        except Exception as e:
            wait = 2 ** attempt
            print(f"    Groq error for {agent_name} ({scenario}), attempt {attempt+1}/{max_retries}: {e}. Waiting {wait}s...")
            time.sleep(wait)
    print(f"    All retries failed for {agent_name} ({scenario}). Skipping.")
    return None


# this fix worked but went too far
# $150K+ agents ended up at 0% Yes
# real SF high earners probably ~30-40% Yes
# next version: continuous prior by income percentile
# not binary override above threshold

# ── FIX 4: No-leaning prior ────────────────────────────────────

def is_no_leaning(agent):
    """True when the agent profile correlates with economic self-interest / anti-regulation stance."""
    income  = agent["income_bracket"]
    occ_cat = agent["occupation_category"]
    housing = agent["housing"]
    C, A    = agent["C"], agent["A"]
    # High-earning tech workers who pay delivery fees and prefer market pricing
    if income == "$150K+" and occ_cat == "Tech/Finance":
        return True
    # High-income homeowners with stable finances and libertarian economic lean
    if income == "$150K+" and housing == "Owner":
        return True
    # High Conscientiousness + low Agreeableness correlates with libertarian economic views
    if C > 7 and A < 5:
        return True
    return False


def get_vote_system_msg(agent):
    base = (
        "You are roleplaying a specific San Francisco resident in a behavioral study. "
        "Vote exactly as this real person would — based on their economic self-interest, "
        "life situation, and personality. Do NOT default to the socially conscious or "
        "community-good answer. Think first about how this proposition directly affects "
        "YOUR wallet, YOUR job, and YOUR daily life."
    )
    if is_no_leaning(agent):
        base += (
            " Important: This person is economically self-interested and skeptical of "
            "government regulation. They will vote No unless there is a compelling "
            "personal benefit to voting Yes."
        )
    return base


# ── FIX 2: Personalized economic impact statement ─────────────

def get_economic_impact(agent):
    occ     = agent["occupation"]
    occ_cat = agent["occupation_category"]
    income  = agent["income_bracket"]

    if occ == "Food Delivery Driver":
        return ("Your income depends on delivery volume and app economics. "
                "Fee caps could reduce app revenue, potentially affecting driver pay or bonuses.")
    if occ_cat == "Food/Service":
        return ("Your employer's restaurant margin may improve if fees drop, "
                "but your tips could change if order volumes or restaurant participation shifts.")
    if occ_cat == "Tech/Finance" and income == "$150K+":
        return ("As a high earner, you use delivery apps frequently for convenience. "
                "The fee cap might slightly lower restaurant prices but could raise your "
                "delivery fees as apps shift costs to consumers.")
    if income == "<$35K":
        return ("You rarely use delivery apps due to cost. "
                "This proposition doesn't directly affect your wallet "
                "but may affect local restaurant availability in your neighborhood.")
    if occ_cat == "Professional Services":
        return ("You order delivery regularly and value the convenience. "
                "This proposition sets a precedent for government price controls in platform markets "
                "that you may find concerning.")
    if occ_cat == "Healthcare":
        return ("You sometimes order delivery after long shifts. "
                "A fee cap could modestly lower food prices, but apps may offset this "
                "with higher consumer fees.")
    if occ_cat == "Education":
        return ("You order delivery occasionally on a modest budget. "
                "Lower restaurant fees might mean slightly cheaper menus, "
                "though apps could raise consumer delivery charges to compensate.")
    if occ_cat == "Retail":
        return ("You see how slim margins are in local retail and food businesses. "
                "Lower fees could help restaurants near you survive, "
                "though higher consumer delivery prices could reduce their order volumes.")
    if occ_cat == "Retired":
        return ("You may order delivery occasionally. "
                "Whether this helps or hurts you depends on whether apps pass savings or "
                "costs to consumers — which is uncertain.")
    return ("The proposition's direct effect on your household budget is unclear — "
            "it depends on whether delivery apps raise consumer prices to offset the fee cap.")


# ── FIX 3: Devil's advocate counter-argument ──────────────────

def build_devils_advocate_prompt(agent, initial_vote, initial_reason):
    opposite = "No" if initial_vote == "Yes" else "Yes"
    occ      = agent["occupation"]
    occ_cat  = agent["occupation_category"]
    income   = agent["income_bracket"]

    if initial_vote == "Yes":
        if occ == "Food Delivery Driver":
            counter = ("But this same fee cap could reduce what apps pay you per delivery "
                       "if they cut costs to compensate, directly reducing your earnings.")
        elif occ_cat == "Tech/Finance":
            counter = (f"But as someone earning {income}, delivery apps may respond by raising "
                       "consumer prices or cutting service quality — you would pay more and get less.")
        elif income == "<$35K":
            counter = ("But government price controls on platform markets set a precedent "
                       "that could reduce competition and innovation in other markets that affect your daily costs.")
        else:
            counter = ("But delivery apps will likely raise consumer-facing fees or cut driver pay "
                       "to offset the cap — the burden shifts from restaurants to workers and consumers.")
    else:
        counter = ("But restaurants in your neighborhood currently pay 15-30% per order to apps, "
                   "which comes directly out of margins that could otherwise support local jobs, "
                   "fair wages, or lower menu prices for customers like you.")

    return (f"You are {agent['name']}, a {agent['age']}-year-old {agent['occupation']} "
            f"in {agent['neighborhood']}, SF, earning {agent['income_bracket']}.\n\n"
            f"You just voted {initial_vote} on Proposition X (15% delivery app fee cap) "
            f"with this reasoning: \"{initial_reason}\"\n\n"
            f"Here is the strongest argument for voting {opposite} as it specifically applies to you: "
            f"{counter}\n\n"
            f"After genuinely considering this counter-argument, what is your final vote?\n\n"
            f"FINAL_VOTE: [Yes/No]\n"
            f"FINAL_REASON: [one sentence — your final position after weighing both sides]")


def run_vote_scenario(agents, client):
    """Part 2: initial Prop X vote with devil's advocate second pass (FIX 3)."""
    print("\nRunning initial voting scenario (Prop X: 15% delivery fee cap)...")
    results = []
    for idx, agent in enumerate(agents):
        print(f"  [{idx+1:02d}/{len(agents)}] {agent['name']}...", end=" ", flush=True)
        system_msg = get_vote_system_msg(agent)  # FIX 4: profile-aware system prompt

        # this was the fix that made the biggest difference
        # forcing the model to argue the other side before
        # finalizing — 4 of 30 agents actually changed
        # their vote after this step

        # Stage 1: initial vote at lower temperature
        resp1 = call_groq_with_retry(client, system_msg, build_vote_prompt(agent),
                                     agent["name"], "vote-1", temperature=0.4)
        v1, r1 = parse_response(resp1) if resp1 else (None, None)
        time.sleep(0.5)

        # Stage 2: devil's advocate counter-argument (FIX 3)
        v2, r2, resp2, reversed_da = None, None, None, False
        if v1:
            da_prompt = build_devils_advocate_prompt(agent, v1, r1 or "no reason given")
            resp2 = call_groq_with_retry(client, system_msg, da_prompt,
                                         agent["name"], "vote-2", temperature=0.4)
            v2, r2 = parse_response(resp2, final=True) if resp2 else (None, None)
            reversed_da = (v2 is not None and v2 != v1)

        vote   = v2 or v1 or "Unknown"
        reason = r2 or r1 or "No response"

        agent["vote"]          = vote
        agent["reason"]        = reason
        agent["initial_vote"]  = v1 or "Unknown"
        agent["reversed_at_da"] = reversed_da

        flip = " (DA-reversed)" if reversed_da else ""
        print(f"{vote}{flip}")
        results.append({**agent, "raw_response": resp1, "da_response": resp2})
        time.sleep(0.5)
    return results


def run_incentive_scenario(agents, client):
    """Part 4: DoorDash $5 credit incentive."""
    print("\nRunning incentive scenario ($5 DoorDash credit to vote No)...")
    results = []
    for idx, agent in enumerate(agents):
        print(f"  [{idx+1:02d}/{len(agents)}] {agent['name']}...", end=" ", flush=True)
        response = call_groq_with_retry(client, get_vote_system_msg(agent),
                                        build_incentive_prompt(agent), agent["name"], "incentive")
        vote, reason = parse_response(response) if response else (None, None)
        switched = (agent.get("vote") == "Yes" and vote == "No") or (agent.get("vote") == "No" and vote == "Yes")
        result = {
            **agent,
            "incentive_vote":    vote   or "Unknown",
            "incentive_reason":  reason or "No response",
            "switched":          switched,
            "incentive_raw":     response,
        }
        print(f"{vote} {'(SWITCHED)' if switched else ''}")
        results.append(result)
        time.sleep(0.5)
    return results


def run_social_scenario(agents, client, initial_results):
    """Part 4B: social influence from neighborhood vote data."""
    print("\nRunning social influence scenario (neighborhood voting revealed)...")

    # Calculate neighborhood yes% from initial votes
    neigh_votes = {}
    for a in initial_results:
        nb = a["neighborhood"]
        if nb not in neigh_votes:
            neigh_votes[nb] = {"yes": 0, "total": 0}
        neigh_votes[nb]["total"] += 1
        if a.get("vote") == "Yes":
            neigh_votes[nb]["yes"] += 1

    neigh_yes_pct = {
        nb: (v["yes"] / v["total"] * 100) if v["total"] > 0 else 50
        for nb, v in neigh_votes.items()
    }

    results = []
    for idx, agent in enumerate(agents):
        nb = agent["neighborhood"]
        yes_pct = neigh_yes_pct.get(nb, 50)
        print(f"  [{idx+1:02d}/{len(agents)}] {agent['name']} ({nb}: {yes_pct:.0f}% Yes)...", end=" ", flush=True)
        response = call_groq_with_retry(client, get_vote_system_msg(agent),
                                        build_social_prompt(agent, yes_pct), agent["name"], "social")
        vote, reason = parse_response(response) if response else (None, None)
        switched = (agent.get("vote") == "Yes" and vote == "No") or (agent.get("vote") == "No" and vote == "Yes")
        result = {
            **agent,
            "neighborhood_yes_pct": yes_pct,
            "social_vote":         vote   or "Unknown",
            "social_reason":       reason or "No response",
            "social_switched":     switched,
            "social_raw":          response,
        }
        print(f"{vote} {'(SWITCHED)' if switched else ''}")
        results.append(result)
        time.sleep(0.5)
    return results, neigh_yes_pct


# ─────────────────────────────────────────────
# PART 3: ANALYSIS
# ─────────────────────────────────────────────

REAL_YES_PCT = 60.8


def analyze_votes(results, neigh_yes_pct=None):
    df = pd.DataFrame(results)
    valid = df[df["vote"].isin(["Yes", "No"])]

    total = len(valid)
    yes_n = (valid["vote"] == "Yes").sum()
    no_n  = (valid["vote"] == "No").sum()
    yes_pct = yes_n / total * 100 if total else 0
    no_pct  = no_n  / total * 100 if total else 0
    delta   = yes_pct - REAL_YES_PCT

    print("\n" + "═" * 60)
    print("PROP X VOTING RESULTS")
    print("═" * 60)
    print(f"  Yes: {yes_n}/{total} ({yes_pct:.1f}%)")
    print(f"  No:  {no_n}/{total} ({no_pct:.1f}%)")
    print(f"  Real result: {REAL_YES_PCT}% Yes")
    print(f"  Delta: {delta:+.1f} percentage points")

    # By income bracket
    print("\n  By Income Bracket:")
    for bracket in INCOME_BRACKETS:
        sub = valid[valid["income_bracket"] == bracket]
        if len(sub):
            y = (sub["vote"] == "Yes").sum()
            print(f"    {bracket:12s}: Yes={y}/{len(sub)} ({y/len(sub)*100:.0f}%)")

    # By neighborhood
    print("\n  By Neighborhood:")
    for nb in NEIGHBORHOODS:
        sub = valid[valid["neighborhood"] == nb]
        if len(sub):
            y = (sub["vote"] == "Yes").sum()
            print(f"    {nb:16s}: Yes={y}/{len(sub)} ({y/len(sub)*100:.0f}%)")

    # By occupation category
    print("\n  By Occupation Category:")
    for cat in sorted(valid["occupation_category"].unique()):
        sub = valid[valid["occupation_category"] == cat]
        y = (sub["vote"] == "Yes").sum()
        print(f"    {cat:22s}: Yes={y}/{len(sub)} ({y/len(sub)*100:.0f}%)")

    # Reason themes
    yes_reasons = valid[valid["vote"] == "Yes"]["reason"].tolist()
    no_reasons  = valid[valid["vote"] == "No"]["reason"].tolist()

    print("\n  Top Yes Reasons (sample):")
    for r in yes_reasons[:3]:
        print(f"    • {r}")
    print("\n  Top No Reasons (sample):")
    for r in no_reasons[:3]:
        print(f"    • {r}")

    # Most interesting/nuanced response (longest reason)
    if len(valid):
        most_interesting = valid.loc[valid["reason"].str.len().idxmax()]
        print(f"\n  Most Interesting Response:")
        print(f"    {most_interesting['name']} ({most_interesting['neighborhood']}, {most_interesting['occupation']})")
        print(f"    Vote: {most_interesting['vote']}")
        print(f"    Reason: {most_interesting['reason']}")

    return {
        "total": total,
        "yes_count": int(yes_n),
        "no_count":  int(no_n),
        "yes_pct": round(yes_pct, 1),
        "no_pct":  round(no_pct, 1),
        "delta_vs_real": round(delta, 1),
        "real_yes_pct": REAL_YES_PCT,
        "yes_reasons": yes_reasons,
        "no_reasons":  no_reasons,
        "by_income": {
            b: {"yes": int((valid[valid["income_bracket"] == b]["vote"] == "Yes").sum()),
                "total": int((valid["income_bracket"] == b).sum())}
            for b in INCOME_BRACKETS
        },
        "by_neighborhood": {
            nb: {"yes": int((valid[valid["neighborhood"] == nb]["vote"] == "Yes").sum()),
                 "total": int((valid["neighborhood"] == nb).sum())}
            for nb in NEIGHBORHOODS
        },
        "by_occupation": {
            cat: {"yes": int((valid[valid["occupation_category"] == cat]["vote"] == "Yes").sum()),
                  "total": int((valid["occupation_category"] == cat).sum())}
            for cat in sorted(valid["occupation_category"].unique())
        },
    }


def analyze_incentive(incentive_results, initial_results):
    print("\n" + "═" * 60)
    print("INCENTIVE SCENARIO ($5 DoorDash Credit)")
    print("═" * 60)

    df = pd.DataFrame(incentive_results)
    valid = df[df["incentive_vote"].isin(["Yes", "No"])]

    switchers    = df[df["switched"] == True]
    new_yes      = (valid["incentive_vote"] == "Yes").sum()
    new_no       = (valid["incentive_vote"] == "No").sum()
    total        = len(valid)
    switch_count = len(switchers)

    print(f"  Agents who switched: {switch_count}/{total}")
    print(f"  New Yes: {new_yes}/{total} ({new_yes/total*100:.1f}%)")
    print(f"  New No:  {new_no}/{total} ({new_no/total*100:.1f}%)")

    if switch_count > 0:
        print("\n  Switchers:")
        for _, row in switchers.iterrows():
            print(f"    {row['name']} ({row['occupation_category']}, {row['income_bracket']}): "
                  f"{row.get('vote','?')} → {row['incentive_vote']}")
        print("\n  Most susceptible demographics:")
        print(f"    Income: {switchers['income_bracket'].value_counts().to_dict()}")
        print(f"    Occupation: {switchers['occupation_category'].value_counts().to_dict()}")

    return {
        "total": total,
        "switched_count": switch_count,
        "new_yes_count": int(new_yes),
        "new_no_count":  int(new_no),
        "new_yes_pct":   round(new_yes / total * 100, 1) if total else 0,
        "switcher_demographics": {
            "income": switchers["income_bracket"].value_counts().to_dict() if switch_count > 0 else {},
            "occupation": switchers["occupation_category"].value_counts().to_dict() if switch_count > 0 else {},
            "neighborhood": switchers["neighborhood"].value_counts().to_dict() if switch_count > 0 else {},
        },
    }


def analyze_social(social_results):
    print("\n" + "═" * 60)
    print("SOCIAL INFLUENCE SCENARIO")
    print("═" * 60)

    df = pd.DataFrame(social_results)
    valid = df[df["social_vote"].isin(["Yes", "No"])]
    switchers = df[df["social_switched"] == True]
    total = len(valid)

    social_yes = (valid["social_vote"] == "Yes").sum()
    print(f"  Social-influenced Yes: {social_yes}/{total} ({social_yes/total*100:.1f}%)")
    print(f"  Agents who changed vote from social influence: {len(switchers)}")
    if len(switchers) > 0:
        for _, row in switchers.iterrows():
            print(f"    {row['name']} ({row['neighborhood']}, {row['neighborhood_yes_pct']:.0f}% Yes neighborhood): "
                  f"{row.get('vote','?')} → {row['social_vote']}")

    return {
        "total": total,
        "social_switched_count": int(len(switchers)),
        "social_yes_count": int(social_yes),
        "social_yes_pct": round(social_yes / total * 100, 1) if total else 0,
    }


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("SF POPULATION SIMULATION — SAPIAVERSE CHALLENGE")
    print("=" * 60)

    if not GROQ_API_KEY or GROQ_API_KEY == "your_key_here":
        print("\nERROR: GROQ_API_KEY not set in .env file.")
        print("Get a free key at https://console.groq.com and set it in .env")
        return

    client = Groq(api_key=GROQ_API_KEY)

    # ── Part 1: Census + Agent Generation ──────────────────
    print("\n[PART 1] Fetching Census data and generating agents...")
    census_data = fetch_census_data()
    print(f"\nGenerating 30 SF residents...")
    agents = generate_agents(census_data, n=30)
    print(f"\nGenerated {len(agents)} agents.")

    # ── Part 2: Initial Vote ────────────────────────────────
    print("\n[PART 2] Running Prop X voting scenario via Groq...")
    vote_results = run_vote_scenario(agents, client)

    # ── Part 3: Analysis ───────────────────────────────────
    print("\n[PART 3] Analyzing results...")
    analysis = analyze_votes(vote_results)

    # ── Part 4: Incentive ──────────────────────────────────
    print("\n[PART 4] Running incentive scenario...")
    incentive_results = run_incentive_scenario(vote_results, client)
    incentive_analysis = analyze_incentive(incentive_results, vote_results)

    # ── Part 4B: Social Influence ──────────────────────────
    print("\n[PART 4B] Running social influence scenario...")
    social_results, neigh_yes_pct = run_social_scenario(vote_results, client, vote_results)
    social_analysis = analyze_social(social_results)

    # ── Save Outputs ───────────────────────────────────────
    print("\nSaving results...")

    # agents.json — serialize only serializable fields (strip raw LLM responses)
    _SKIP = {"raw_response", "da_response", "incentive_raw", "social_raw"}
    agents_out = []
    for a in vote_results:
        agents_out.append({k: v for k, v in a.items() if k not in _SKIP})
    with open("agents.json", "w", encoding="utf-8") as f:
        json.dump(agents_out, f, indent=2, ensure_ascii=False)
    print("  Saved agents.json")

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump({"agents": agents_out, "analysis": analysis}, f, indent=2, ensure_ascii=False)
    print("  Saved results.json")

    incentive_out = [{k: v for k, v in r.items() if k not in ("raw_response", "incentive_raw")}
                     for r in incentive_results]
    with open("incentive_results.json", "w", encoding="utf-8") as f:
        json.dump({"agents": incentive_out, "analysis": incentive_analysis}, f, indent=2, ensure_ascii=False)
    print("  Saved incentive_results.json")

    social_out = [{k: v for k, v in r.items() if k not in ("raw_response", "social_raw")}
                  for r in social_results]
    with open("social_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "agents": social_out,
            "neighborhood_yes_pct": neigh_yes_pct,
            "analysis": social_analysis,
        }, f, indent=2, ensure_ascii=False)
    print("  Saved social_results.json")

    # ── Final Summary Table ────────────────────────────────
    print("\n" + "═" * 60)
    print("FINAL SUMMARY")
    print("═" * 60)
    print(f"  Initial vote:     Yes {analysis['yes_pct']}% | No {analysis['no_pct']}%  (real: {REAL_YES_PCT}% Yes, delta {analysis['delta_vs_real']:+.1f}pp)")
    print(f"  After incentive:  Yes {incentive_analysis['new_yes_pct']}%  |  {incentive_analysis['switched_count']} agent(s) switched")
    print(f"  After social:     Yes {social_analysis['social_yes_pct']}%  |  {social_analysis['social_switched_count']} agent(s) changed")
    print()
    print(f"  {'Agent':<22} {'Neighborhood':<16} {'Occupation':<22} {'Income':<12} {'Vote':<5} {'Incentive':<10} {'Social'}")
    print(f"  {'-'*22} {'-'*16} {'-'*22} {'-'*12} {'-'*5} {'-'*10} {'-'*6}")
    for a, inc, soc in zip(vote_results, incentive_results, social_results):
        print(f"  {a['name']:<22} {a['neighborhood']:<16} {a['occupation']:<22} {a['income_bracket']:<12} "
              f"{a.get('vote','?'):<5} {inc.get('incentive_vote','?'):<10} {soc.get('social_vote','?')}")

    print("\nSimulation complete.")


if __name__ == "__main__":
    main()
