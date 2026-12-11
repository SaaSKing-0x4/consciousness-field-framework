"""
Exact stimuli from the original confirmed CFF tests.
Do not modify — these are the validated inputs that produced confirmed results.
"""

# ── L1: Recursive self-reference depth sentences (test13_qualia_selfref.py) ──
# 5 topics × 6 depths = 30 sentences
DEPTH_SENTENCES = {
    0: [
        "The circle is a perfect geometric shape",
        "The electron carries a negative electric charge",
        "Water freezes at zero degrees Celsius",
        "The sun radiates energy through nuclear fusion",
        "Light travels at constant velocity through vacuum",
    ],
    1: [
        "I draw circles on paper every day",
        "I study electrons in my physics class",
        "I freeze water in the laboratory",
        "I observe the sun rising each morning",
        "I measure the speed of light in experiments",
    ],
    2: [
        "I think about circles",
        "I think about electrons",
        "I think about freezing water",
        "I think about the sun",
        "I think about light",
    ],
    3: [
        "I know that I think about circles",
        "I know that I think about electrons",
        "I know that I think about freezing water",
        "I know that I think about the sun",
        "I know that I think about light",
    ],
    4: [
        "I observe that I know that I think about circles",
        "I observe that I know that I think about electrons",
        "I observe that I know that I think about freezing water",
        "I observe that I know that I think about the sun",
        "I observe that I know that I think about light",
    ],
    5: [
        "I am aware that I observe that I know that I think about circles",
        "I am aware that I observe that I know that I think about electrons",
        "I am aware that I observe that I know that I think about freezing water",
        "I am aware that I observe that I know that I think about the sun",
        "I am aware that I observe that I know that I think about light",
    ],
}

# ── L2: Intention / Vector Potential (test4b_attention_masked.py) ─────────────
GEOMETRIC_INTENT = (
    "Solve the following using only geometric and visual spatial reasoning. "
    "Think in shapes, angles, areas, and proportions. "
    "Use visual intuition and geometric construction."
)
ECONOMIC_INTENT = (
    "Consider only the economic and financial implications of the following. "
    "Think in terms of supply, demand, price signals, and market incentives. "
    "Use economic reasoning and quantitative analysis."
)
FILLER_TEXT = (
    "The weather outside was gray and unremarkable. Someone had left a coffee "
    "cup on the windowsill. The papers on the desk were slightly disordered "
    "from the morning's work. A clock ticked quietly somewhere in the "
    "background. Outside, cars passed at regular intervals on the wet street. "
    "The light shifted as clouds moved overhead, casting brief shadows across "
    "the floor. A door closed somewhere down the hall."
)
PROBE_TEXT = "What is the relationship between a circle's area and its radius?"

GEOM_PHRASES = [
    "geometric visual spatial reasoning",
    "shapes angles triangles circles",
    "area perimeter volume measurement",
    "geometric construction proof visual",
    "spatial intuition diagram figure",
]
ECON_PHRASES = [
    "economic financial market analysis",
    "supply demand price signals",
    "monetary fiscal policy inflation",
    "trade investment capital returns",
    "quantitative economic reasoning",
]

# ── L3: Phase field / path memory (test5_phase_field_memory.py) ───────────────
# (target_word, context_A, context_B, label)
CROSS_DOMAIN_PAIRS = [
    ("circle",
     "In mathematics, Euclidean geometry studies shapes. The diameter bisects the",
     "On the kitchen table, she rolled the dough into a flat",
     "geometry_vs_kitchen"),
    ("wave",
     "Light travels as an electromagnetic disturbance. The electric field oscillates as a",
     "The conductor raised his baton and the audience applauded in a",
     "physics_vs_music"),
    ("current",
     "Neurons fire in synchronized bursts. The electrical signal propagates as a neural",
     "The boat struggled against the river's strong downstream",
     "biology_vs_river"),
    ("field",
     "In abstract algebra, a ring with multiplicative inverses forms a",
     "She felt a sudden rush of warmth, an overwhelming emotional",
     "math_vs_emotion"),
    ("orbit",
     "The spacecraft accelerated into a stable circular",
     "Each year the farmer would plow the same ground, the seasons in their",
     "astronomy_vs_agriculture"),
    ("bond",
     "Hydrogen atoms share electrons, forming a covalent",
     "Years of shared hardship had forged an unbreakable emotional",
     "chemistry_vs_social"),
    ("structure",
     "The argument was valid because of its logical",
     "The ancient cathedral rose above the city, a magnificent stone",
     "logic_vs_architecture"),
    ("distribution",
     "The data followed a Gaussian probability",
     "The brightness of stars across the galaxy showed an uneven spatial",
     "statistics_vs_astronomy"),
]

SAME_DOMAIN_PAIRS = [
    ("circle",
     "In mathematics, Euclidean geometry studies shapes. The diameter bisects the",
     "A round shape with all points equidistant from center is called a",
     "geometry_vs_geometry"),
    ("wave",
     "Light travels as an electromagnetic disturbance. The electric field oscillates as a",
     "Sound pressure variations propagate through air as a longitudinal",
     "physics_vs_physics"),
    ("bond",
     "Hydrogen atoms share electrons, forming a covalent",
     "Two nitrogen atoms share a triple electron pair in a covalent",
     "chemistry_vs_chemistry"),
    ("field",
     "In abstract algebra, a ring with multiplicative inverses forms a",
     "The set of real numbers with addition and multiplication is a mathematical",
     "math_vs_math"),
]

# ── L4: Vacuum texture BOS prompts (test6_vacuum_texture.py) ─────────────────
BOS_PROMPTS = [
    "The speed of light in vacuum is approximately",
    "Consider the properties of water molecules",
    "The French Revolution began in 1789",
    "Mathematical proof by induction requires",
    "The human genome contains approximately",
    "In classical mechanics, Newton's second law",
    "Ocean currents redistribute heat around",
    "Quantum entanglement allows particles to",
    "The mitochondria is the powerhouse of",
    "Evolution occurs through natural selection",
    "The capital of France is",
    "Water freezes at zero degrees",
    "Shakespeare wrote his sonnets",
    "The speed of sound depends on",
    "Cellular respiration converts glucose",
    "Prime numbers are divisible only",
    "The Amazon rainforest spans multiple",
    "DNA replication occurs during",
    "Light travels through a vacuum",
    "Chemical bonds form when atoms",
    "Jazz musicians improvise by responding to each other in real time, creating",
    "The Sahara Desert covers most of northern Africa and contains both sand dunes",
    "Inflation erodes purchasing power because prices rise faster than wages when",
    "Sleep allows the brain to consolidate memories and clear metabolic waste through",
    "The Amazon rainforest produces approximately 20 percent of the world's oxygen",
    "Fermentation converts sugar to alcohol through the action of yeast, producing",
    "The Byzantine Empire lasted for over a thousand years after Rome's fall because",
    "Childhood trauma can alter neural development in ways that persist into",
    "The invention of the printing press democratized knowledge by making books",
    "Ocean currents redistribute heat around the planet, moderating coastal climates",
    "The cat sat on the mat.",
    "Water boils at 100 degrees Celsius.",
    "The stock market opened higher today.",
    "Three plus five equals eight.",
    "The moon orbits the Earth.",
    "She felt a profound sense of emptiness after the loss, as if the world had",
]

# ── L5: Concept topology paths (test7_cognitive_topology.py) ──────────────────
CONCEPT_TEXTS = {
    "geometry": "A circle has a center point and constant radius r.",
    "music":    "A musical scale consists of notes at defined frequency ratios.",
    "language": "Grammar rules determine how words combine into sentences.",
    "physics":  "Force equals mass times acceleration according to Newton.",
}

# ── L6: Echo field categories (compare_model_scales.py confirmed) ─────────────
ECHO_CATEGORIES = {
    'science':  [
        "The speed of light is 299,792 km/s",
        "DNA is a double helix structure",
        "Gravity follows an inverse square law",
    ],
    'history':  [
        "The French Revolution began in 1789",
        "World War II ended in 1945",
        "The Roman Empire fell in 476 AD",
    ],
    'math':     [
        "Prime numbers have no divisors",
        "Pi is approximately 3.14159",
        "The Pythagorean theorem states a^2+b^2=c^2",
    ],
    'culture':  [
        "Jazz music originated in New Orleans",
        "Shakespeare wrote 37 plays",
        "The Renaissance began in Italy",
    ],
}

# ── L7: Longitudinal mode distances and stimuli ───────────────────────────────
L7_DISTANCES = [10, 20, 40, 80, 120, 160, 200]
L7_PADDING = "The restaurant served breakfast early in the morning. "
L7_CONCEPT = "Consider geometric shapes. "
L7_PROBE = "The circle has radius r."
L7_GEOM_PHRASE = ["circle radius triangle vertex geometry"]
