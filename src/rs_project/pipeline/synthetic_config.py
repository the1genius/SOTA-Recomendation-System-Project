from dataclasses import dataclass
from datetime import datetime


TOPIC_NAMES = ["Tech", "Science", "Gaming", "Fitness", "Music", "Education"]

TOPICS = {
    "Tech": {
        "channels": ["Fireship", "Traversy Media", "Computerphile", "Tech With Tim", "ThePrimeagen"],
        "weight": 0.25,
    },
    "Science": {
        "channels": ["Veritasium", "Kurzgesagt", "3Blue1Brown", "Numberphile", "Physics Girl"],
        "weight": 0.20,
    },
    "Gaming": {
        "channels": ["Markiplier", "Jacksepticeye", "videogamedunkey", "IGN", "Game Theory"],
        "weight": 0.20,
    },
    "Fitness": {
        "channels": [
            "Jeff Nippard",
            "Athlean-X",
            "Hybrid Calisthenics",
            "Renaissance Periodization",
            "MindPump",
        ],
        "weight": 0.15,
    },
    "Music": {
        "channels": ["Rick Beato", "Adam Neely", "Andrew Huang", "Paul Davids", "Signals Music Studio"],
        "weight": 0.12,
    },
    "Education": {
        "channels": ["CrashCourse", "TED-Ed", "Wendover Productions", "CGP Grey", "Tom Scott"],
        "weight": 0.08,
    },
}

CHANNEL_ENTERTAINMENT = {
    "Fireship": 0.78,
    "Traversy Media": 0.52,
    "Computerphile": 0.28,
    "Tech With Tim": 0.48,
    "ThePrimeagen": 0.72,
    "Veritasium": 0.68,
    "Kurzgesagt": 0.82,
    "3Blue1Brown": 0.22,
    "Numberphile": 0.28,
    "Physics Girl": 0.58,
    "Markiplier": 0.97,
    "Jacksepticeye": 0.95,
    "videogamedunkey": 0.93,
    "IGN": 0.75,
    "Game Theory": 0.68,
    "Jeff Nippard": 0.28,
    "Athlean-X": 0.44,
    "Hybrid Calisthenics": 0.58,
    "Renaissance Periodization": 0.20,
    "MindPump": 0.62,
    "Rick Beato": 0.58,
    "Adam Neely": 0.44,
    "Andrew Huang": 0.80,
    "Paul Davids": 0.50,
    "Signals Music Studio": 0.30,
    "CrashCourse": 0.62,
    "TED-Ed": 0.35,
    "Wendover Productions": 0.52,
    "CGP Grey": 0.82,
    "Tom Scott": 0.88,
}

TOPIC_CONCEPTS = {
    "Tech": ["ai_ml", "web_dev", "systems_programming", "open_source"],
    "Science": ["ai_ml", "physics", "math_foundations", "space_exploration"],
    "Gaming": ["souls_games", "speedrunning", "game_design", "retro_gaming"],
    "Fitness": ["strength_training", "calisthenics", "nutrition_science", "cardio"],
    "Music": ["music_theory", "guitar", "electronic_production", "songwriting"],
    "Education": ["history", "economics", "psychology", "math_foundations"],
}

TITLE_TEMPLATES = {
    "Tech": [
        "{lang} in {time}!",
        "Why {thing} changed everything",
        "I built {thing} from scratch",
        "Stop using {lang}",
        "{lang} vs {lang2}: the truth",
        "The {thing} tutorial I wish I had",
    ],
    "Science": [
        "Why {thing} is impossible",
        "The {thing} paradox explained",
        "What if {thing} disappeared",
        "The math behind {thing}",
        "{thing} is weirder than you think",
        "How {thing} actually works",
    ],
    "Gaming": [
        "I played {game} for {n} hours",
        "This {game} broke me",
        "{game} is a masterpiece",
        "The worst {thing} in gaming",
        "Why {game} failed",
        "{game} but every {thing} kills me",
    ],
    "Fitness": [
        "The perfect {n}-day workout split",
        "Why you're not building muscle",
        "I tried {thing} for {n} weeks",
        "{n} exercises for {muscle}",
        "Stop doing {exercise} wrong",
        "How to fix your {muscle}",
    ],
    "Music": [
        "How {artist} writes a hit",
        "Why this {thing} chord works",
        "The secret to {thing}",
        "I analyzed {n} songs to find {thing}",
        "This is why {genre} sounds different",
        "Music theory nobody teaches",
    ],
    "Education": [
        "The {thing} nobody talks about",
        "How {thing} actually works",
        "Why {thing} changed history",
        "The {n}-minute guide to {thing}",
        "What school got wrong about {thing}",
        "The real story of {thing}",
    ],
}

FILL_WORDS = {
    "lang": ["Python", "Rust", "TypeScript", "Go", "C++"],
    "lang2": ["JavaScript", "Kotlin", "Swift", "Java"],
    "time": ["100 seconds", "10 minutes", "one day"],
    "thing": [
        "AI",
        "the internet",
        "quantum computing",
        "recursion",
        "gravity",
        "evolution",
        "this algorithm",
        "machine learning",
        "dark matter",
        "the stock market",
    ],
    "game": ["Elden Ring", "Minecraft", "Dark Souls", "Celeste", "Hollow Knight"],
    "n": ["3", "5", "7", "30", "100"],
    "muscle": ["legs", "back", "shoulders", "core", "chest"],
    "exercise": ["squats", "bench press", "deadlifts", "pull-ups"],
    "artist": ["Billie Eilish", "Radiohead", "Hans Zimmer", "The Beatles"],
    "genre": ["jazz", "metal", "lo-fi", "classical"],
}

TRAINING_VIDEO_COLUMNS = [
    "video_id",
    "channel_name",
    "topic",
    "concepts",
    "title",
    "description",
    "duration_sec",
    "view_count",
    "ctr",
    "avd_sec",
    "avd_fraction",
    "entertainment_score",
    "publish_date",
]


@dataclass(frozen=True)
class SyntheticConfig:
    seed: int = 42
    num_videos: int = 120
    num_users: int = 200
    days_window: int = 90
    avg_sessions: int = 10
    avg_session_len: int = 8
    start_date: datetime = datetime(2024, 6, 1)
    recency_half_life: int = 60
    popularity_growth_half_life: int = 14
    session_topic_stay: float = 0.70
    n_negatives: int = 20

