"""Create fictional companies, reviews and simulated students (fixed seed)."""
import random

import numpy as np

from .extra_phrases import EXTRA
from .phrases import ASPECTS, N_TRAIN, PHRASES, SLOTS

SKILLS = ["Python", "Java", "C++", "TypeScript", "Ruby", "React", "Next.js", "Vue.js", "SQL",
          "AWS", "Docker", "PyTorch", "TensorFlow", "scikit-learn", "Pandas", "NLP"]
LOCATIONS = {
    "India": ["Bengaluru", "Hyderabad", "Pune", "Mumbai", "Delhi", "Gurugram", "Noida", "Chennai",
              "Kolkata", "Ahmedabad", "Bhubaneswar", "Kochi"],
    "Japan": ["Tokyo", "Yokohama", "Osaka", "Kyoto", "Nagoya", "Fukuoka", "Sapporo"],
    "United States": ["New York", "New Jersey", "Seattle", "San Francisco", "Austin", "Boston",
                      "Chicago", "Los Angeles"],
    "United Kingdom": ["London", "Manchester", "Edinburgh", "Cambridge"],
    "Canada": ["Toronto", "Vancouver", "Montreal"],
    "Germany": ["Berlin", "Munich", "Hamburg", "Frankfurt"],
    "France": ["Paris", "Lyon", "Toulouse"],
    "Italy": ["Milan", "Rome", "Turin"],
    "Netherlands": ["Amsterdam", "Rotterdam", "Eindhoven"],
    "Spain": ["Madrid", "Barcelona"],
    "Ireland": ["Dublin"],
    "Switzerland": ["Zurich"],
    "Sweden": ["Stockholm"],
    "United Arab Emirates": ["Dubai", "Abu Dhabi"],
    "Saudi Arabia": ["Riyadh"],
    "Qatar": ["Doha"],
    "Singapore": ["Singapore"],
    "Australia": ["Sydney", "Melbourne"],
    "Remote": ["Remote"],
}
CITIES = [city for cities in LOCATIONS.values() for city in cities]
ROLES = {
    "AI Engineer": ["Python", "PyTorch", "TensorFlow", "scikit-learn", "NLP", "Pandas", "SQL"],
    "Backend Engineer": ["Java", "Ruby", "C++", "Python", "SQL", "AWS", "Docker"],
    "Full-stack Engineer": ["TypeScript", "React", "Next.js", "Vue.js", "SQL", "Docker", "Ruby"],
}
FIRST = ["Aoba", "Kestrel", "Minato", "Lumen", "Hoshi", "Cobalt", "Sakura", "Tern",
         "Nagisa", "Hazelmoor", "Kaede", "Orbit", "Alder", "Brindle", "Saffron", "Marlow",
         "Thistle", "Cinder", "Willow", "Pebble", "Quill", "Monsoon", "Harbour", "Lantern"]
SECOND = ["Dataworks", "Labs", "Systems", "Mobility", "Health", "Payments", "Playworks", "Energy",
          "Commerce", "Learning", "Motors", "Finance", "Studios", "Analytics", "Logistics",
          "Networks", "Foods", "Travel", "Cloud", "Security"]


def fill(template, rng):
    for slot, values in SLOTS.items():
        template = template.replace("{" + slot + "}", rng.choice(values))
    return template


def training_sentences(seed=0, copies=2):
    """Rows of (text, aspect, sentiment, group), from training templates only.

    Positive and negative template i are near mirror images ("above/below average"), so they
    share a group. Splitting a pair would leave its opposite-label twin in training."""
    rng = random.Random(seed)
    rows = []
    for (aspect, sentiment), templates in PHRASES.items():
        for i, t in enumerate(templates[:N_TRAIN]):
            for _ in range(copies):
                rows.append((fill(t, rng), aspect, sentiment, f"{aspect}-{i}"))
    for aspect, pairs in EXTRA.items():
        for i, pair in enumerate(pairs):
            for sentiment, text in zip((1, 0), pair):
                rows += [(text, aspect, sentiment, f"{aspect}-extra-{i}")] * copies
    return rows


def companies_and_reviews(seed=1):
    """`quality` is the hidden truth. The app never sees it; only evaluate.py does."""
    rng, nrng = random.Random(seed), np.random.default_rng(seed)
    names = [f"{a} {b}" for a in FIRST for b in SECOND]
    rng.shuffle(names)
    companies, reviews = [], []
    for cid, name in enumerate(names, 1):
        role = rng.choice(list(ROLES))
        quality = {a: float(q) for a, q in zip(ASPECTS, nrng.beta(1.6, 1.6, 4))}
        companies.append({"id": cid, "name": name, "role": role, "location": CITIES[cid % len(CITIES)],
                          "skills": sorted(rng.sample(ROLES[role], 4)), "quality": quality})
        for _ in range(rng.randint(3, 40)):
            chosen = rng.sample(ASPECTS, rng.randint(1, 3))
            sentences, moods = [], []
            for a in chosen:
                s = int(rng.random() < quality[a])
                sentences.append(fill(rng.choice(PHRASES[(a, s)][N_TRAIN:]), rng))
                moods.append(s)
            stars = round(1 + 4 * sum(moods) / len(moods) + rng.gauss(0, 0.6))
            reviews.append({"company_id": cid, "stars": min(5, max(1, stars)),
                            "text": " ".join(sentences)})
    return companies, reviews


def students(n=300, seed=2):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        pool = ROLES[rng.choice(list(ROLES))]
        skills = set(rng.sample(pool, 4)) | set(rng.sample(SKILLS, 2))
        out.append({"resume": "Projects using " + ", ".join(sorted(skills)),
                    "weights": {k: rng.randint(0, 5) for k in ["skills", *ASPECTS]}})
    return [s for s in out if sum(s["weights"].values())]
