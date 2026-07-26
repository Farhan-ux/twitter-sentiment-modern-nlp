#!/usr/bin/env python3
"""
Rebuild Twitter Sentiment project: Generate data + analysis + push
"""
import os, sys

DEST = "/home/z/my-project/github-daily/work/Projects/twitter-sentiment-modern-nlp"
os.makedirs(f"{DEST}/data", exist_ok=True)
os.makedirs(f"{DEST}/visualizations", exist_ok=True)
os.makedirs(f"{DEST}/src", exist_ok=True)
os.makedirs(f"{DEST}/models", exist_ok=True)
os.makedirs(f"{DEST}/notebooks", exist_ok=True)

# Generate dataset
print("Generating Twitter sentiment dataset...")
sys.path.insert(0, DEST)

# We need to recreate the generate_data.py content inline
import pandas as pd
import numpy as np
import random
import re
from datetime import datetime, timedelta
from collections import Counter

np.random.seed(42)
random.seed(42)

# Template definitions (same as before)
POSITIVE_TEMPLATES = {
    "tech": [
        "Just got the new {device} and it's absolutely incredible! The performance is mind-blowing",
        "Love how {company} keeps pushing boundaries with {product}. Innovation at its finest!",
        "This {app} changed my workflow completely. So smooth and intuitive",
        "Finally upgraded to {device} and wow, the {feature} is next level!",
        "{company}'s latest update is a game changer. Everything runs so much faster now",
        "The new {feature} on {app} is exactly what I needed. Thank you {company}!",
        "Can't believe how affordable {device} is now. Tech getting better AND cheaper!",
        "Just finished coding with {tool} and it's a breeze. Dev experience improved 10x",
        "AI tools are making everything easier. {company} really nailed it this time",
        "Switched to {app} last month and never looking back. Best decision ever",
    ],
    "sports": [
        "What a game! {team} absolutely dominated tonight",
        "{player} just scored the most incredible goal! Highlight of the season!",
        "Our {team} made it to the finals! So proud of these guys",
        "Can't wait for the {event} this weekend. Best time of the year!",
        "Just finished a 10K run and feeling amazing! Personal best today",
        "{player} breaking records again! True legend of the game",
        "The energy at {stadium} was electric tonight. Best atmosphere ever!",
        "Watching {sport} live is always an incredible experience",
        "{team} defense was impenetrable today. What a performance!",
        "Training session went great today. Getting stronger every week",
    ],
    "entertainment": [
        "Just watched {movie} and it blew my mind! Best film this year",
        "{artist}'s new album is pure gold. Every track is a masterpiece",
        "That {show} finale was absolutely perfect. Satisfied every expectation!",
        "Can't stop listening to {song}. It's been on repeat all day",
        "{actor} deserves every award for that performance. Truly stunning",
        "The {movie} soundtrack is incredible. {composer} outdid themselves!",
        "Just saw {artist} live and it was the best concert of my life",
        "This {book} changed my perspective completely. Beautifully written",
        "The {show} writing is so sharp and clever. Peak television!",
        "New {game} release exceeded all expectations. Hours of pure fun",
    ],
    "daily": [
        "Beautiful sunrise this morning! Perfect way to start the day",
        "Coffee + good book + rainy morning = absolute bliss",
        "Just had the best meal at {restaurant}. Service was outstanding!",
        "Walked through the park today and it was so peaceful",
        "Productive day at work! Accomplished everything on my list",
        "Spent quality time with family today. These moments matter most",
        "Finally organized my workspace. Feeling so much more focused now",
        "Cooked a new recipe tonight and it turned out delicious!",
        "Grateful for the little things today. Life is good",
        "Found the perfect {item} after months of searching. Patience pays off!",
    ],
}

NEGATIVE_TEMPLATES = {
    "tech": [
        "Another {company} update that broke everything. So frustrating",
        "Can't believe how buggy {app} is after the latest update. Useless now",
        "Spent 3 hours debugging {tool} issues. Worst dev experience ever",
        "{device} battery dies in 2 hours. Complete waste of money",
        "Why does {app} crash every time I open it? Unacceptable quality",
        "The new {company} privacy policy is terrifying. They're harvesting everything",
        "Yet another {framework} breaking change. Migration is pure suffering",
        "Cloud costs with {tool} are insane. Billing makes no sense",
        "{company} support is non-existent. 3 weeks and no response to my ticket",
        "This {device} overheats constantly. Dangerous and disappointing",
    ],
    "sports": [
        "Another devastating loss for {team}. This season is a disaster",
        "{player} performance was embarrassing today. Needs to step up",
        "Injured again during training. Frustrating setback",
        "The referee decisions were absolutely terrible. Clear bias today",
        "Can't believe {team} traded {player}. Worst decision in franchise history",
        "{sport} corruption scandals ruining the game. So disappointing",
        "Ticket prices for {event} are astronomical. Greedy organization",
        "That {sport} match was the worst I've seen in years. Boring and sloppy",
        "{team} management has no clue. Strategy is completely backwards",
        "VAR decisions are killing {sport}. The system clearly doesn't work",
    ],
    "entertainment": [
        "{movie} was a complete waste of time. Plot made zero sense",
        "How did {artist} release this garbage? Previous albums were so much better",
        "That {show} ending was the worst I've ever seen. Ruined the entire series",
        "Paid premium for {movie} and it was genuinely terrible. Want my money back",
        "{actor}'s performance was wooden and lifeless. Worst casting decision",
        "The {game} launch was a disaster. Bugs everywhere, unplayable",
        "Another lazy sequel from {company}. Zero originality or creativity",
        "{festival} organization was chaotic. Overpriced and poorly managed",
        "This {book} was pretentious nonsense. Pretending to be deep but hollow",
        "Why is every {show} these days just misery? Enough dark content",
    ],
    "daily": [
        "Terrible commute today. Traffic was absolute nightmare for 2 hours",
        "This weather is unbearable. Can't even step outside comfortably",
        "Rude customer service at {store}. Treated me like I was invisible",
        "Another Monday. The dread is real. Work never gets easier",
        "Food delivery was late AND wrong order. Worst service ever",
        "Neighbors being noisy again. No respect for anyone else",
        "Car broke down on the highway. Worst possible timing for this",
        "This headache won't go away. Third day suffering now",
        "Inflation making everything unaffordable. Groceries cost double now",
        "Internet has been down for 6 hours. ISP doesn't care at all",
    ],
}

NEUTRAL_TEMPLATES = {
    "tech": [
        "Checking out the new {app} features. Will share my thoughts later",
        "Reading about {company}'s latest announcement. Interesting development",
        "Anyone tried the new {tool}? Looking for honest reviews",
        "Comparing {device} and {device_alt} for my next purchase. Both seem solid",
        "Following the {framework} discussion online. Mixed opinions so far",
        "Setting up {tool} for our team. Standard deployment process",
        "Just saw {company} released a statement. Processing the information",
        "Downloading the {app} update. Will test the new features tomorrow",
        "Reading the {tool} documentation before implementing. Standard prep work",
        "Market analysis shows {company} stock remained stable this quarter",
    ],
    "sports": [
        "Watching the {team} game tonight. No strong predictions either way",
        "Reading analysis on {player}'s recent form. Interesting statistics",
        "The {sport} schedule for next month was released today",
        "Both teams looked evenly matched in the first half",
        "Following the {sport} trade rumors. Nothing confirmed yet",
        "Standard training session this morning. Routine workout day",
        "The {event} qualification rounds begin next week",
        "Reading about {team}'s new coaching strategy. Could go either way",
        "{player} transferred to {team}. Neutral on this move",
        "Average performance from both sides today. Neither impressed",
    ],
    "entertainment": [
        "Planning to watch {movie} this weekend. Heard mixed reviews",
        "The {show} ratings were average this season. Neither great nor bad",
        "Reading reviews of {artist}'s new album before deciding to listen",
        "The {game} patch notes are out. Standard balance adjustments",
        "Browsing upcoming {genre} releases. Nothing stands out yet",
        "The {festival} dates were announced. Considering going",
        "Reading the {book} summary on Goodreads. Might check it out",
        "Checking what's new on {platform} this month. Standard content update",
        "The {movie} box office numbers are in. Middle of expectations",
        "Streaming {show} tonight. No expectations either way",
    ],
    "daily": [
        "Going grocery shopping after work. Standard errands",
        "The weather forecast says cloudy tomorrow. Typical for this time",
        "Checking my schedule for next week. Normal busy week ahead",
        "Bus was on time today. Standard commute, nothing special",
        "Reading the news this morning. Same topics as yesterday",
        "Doing laundry today. Regular weekend chore",
        "Ordered takeout for dinner. Nothing exciting, just convenient",
        "Checking email backlog. Standard work routine",
        "The cafe was moderately busy today. Normal crowd level",
        "Walking the usual route home. Nothing different today",
    ],
}

DEVICES = ["iPhone", "Galaxy S24", "MacBook", "Surface Pro", "Pixel 8", "iPad"]
COMPANIES = ["Apple", "Google", "Microsoft", "OpenAI", "Meta", "Amazon", "Nvidia"]
PRODUCTS = ["GPT-5", "Copilot", "Vision Pro", "Claude", "AWS Lambda", "Azure"]
APPS = ["Notion", "VS Code", "Slack", "Discord", "Spotify", "Figma", "GitHub"]
FEATURES = ["UI redesign", "AI assistant", "dark mode", "voice control", "real-time sync"]
TOOLS = ["Docker", "Kubernetes", "PyTorch", "TensorFlow", "React", "Next.js"]
FRAMEWORKS = ["FastAPI", "Flask", "Django", "Spring", "Express"]
TEAMS = ["Lakers", "Warriors", "Man City", "Real Madrid", "Cowboys"]
PLAYERS = ["Messi", "Ronaldo", "LeBron", "Mahomes", "Hamilton", "Djokovic"]
SPORTS = ["football", "basketball", "cricket", "F1", "tennis"]
EVENTS = ["Super Bowl", "World Cup", "Olympics", "Champions League"]
STADIUMS = ["Wembley", "Madison Square Garden", "Camp Nou"]
MOVIES = ["Dune Part 3", "Oppenheimer", "The Batman", "Avatar 3"]
SHOWS = ["Breaking Bad", "Stranger Things", "The Last of Us", "Succession"]
ARTISTS = ["Taylor Swift", "Beyonce", "Drake", "Kendrick", "Adele"]
GAMES = ["Elden Ring 2", "GTA VI", "Cyberpunk", "Starfield", "Zelda"]
BOOKS = ["Atomic Habits", "Deep Work", "Thinking Fast Slow", "Sapiens"]
RESTAURANTS = ["Chipotle", "Olive Garden", "Sweetgreen", "Shake Shack"]
STORES = ["Target", "Walmart", "Best Buy", "Whole Foods"]
PLATFORMS = ["Netflix", "YouTube", "Twitch", "Spotify"]

def generate_tweet(sentiment, topic=None):
    if topic is None:
        topic = random.choice(["tech", "sports", "entertainment", "daily"])
    templates = {0: NEGATIVE_TEMPLATES[topic], 2: POSITIVE_TEMPLATES[topic], 4: NEUTRAL_TEMPLATES[topic]}
    template = random.choice(templates[sentiment])
    tweet = template
    replacements = {
        "{device}": random.choice(DEVICES), "{device_alt}": random.choice(DEVICES),
        "{company}": random.choice(COMPANIES), "{product}": random.choice(PRODUCTS),
        "{app}": random.choice(APPS), "{feature}": random.choice(FEATURES),
        "{tool}": random.choice(TOOLS), "{framework}": random.choice(FRAMEWORKS),
        "{team}": random.choice(TEAMS), "{player}": random.choice(PLAYERS),
        "{sport}": random.choice(SPORTS), "{event}": random.choice(EVENTS),
        "{stadium}": random.choice(STADIUMS), "{movie}": random.choice(MOVIES),
        "{show}": random.choice(SHOWS), "{artist}": random.choice(ARTISTS),
        "{game}": random.choice(GAMES), "{book}": random.choice(BOOKS),
        "{restaurant}": random.choice(RESTAURANTS), "{store}": random.choice(STORES),
        "{platform}": random.choice(PLATFORMS), "{item}": random.choice(["jacket", "lamp", "keyboard"]),
        "{genre}": random.choice(["sci-fi", "thriller", "comedy", "horror"]),
        "{song}": random.choice(["Bohemian Rhapsody", "Blinding Lights"]),
        "{actor}": random.choice(["Tom Hanks", "Meryl Streep", "Leonardo DiCaprio"]),
        "{composer}": random.choice(["Hans Zimmer", "John Williams"]),
        "{festival}": random.choice(["Coachella", "Glastonbury"]),
        "{topic}": random.choice(["AI ethics", "quantum computing", "cybersecurity"]),
    }
    for key, val in replacements.items():
        if key in tweet:
            tweet = tweet.replace(key, val)
    if random.random() < 0.3:
        hashtags = random.sample(["#AI", "#Tech", "#Sports", "#Movies", "#Python", "#ML"], k=random.randint(1, 2))
        tweet += " " + " ".join(hashtags)
    if random.random() < 0.15:
        tweet = "@" + random.choice(COMPANIES).lower() + " " + tweet
    return tweet

rows = []
n_per = 16667
for sentiment_label, sentiment_val in [("negative", 0), ("neutral", 4), ("positive", 2)]:
    for i in range(n_per):
        tweet = generate_tweet(sentiment_val)
        date = datetime(2023, 1, 1) + timedelta(days=random.randint(0, 730))
        likes = int(np.random.exponential(5 + sentiment_val * 3))
        rows.append({
            "sentiment": sentiment_val, "sentiment_label": sentiment_label,
            "tweet_id": random.randint(100000, 999999999), "date": date.strftime("%Y-%m-%d"),
            "user_id": random.randint(1000, 9999999), "tweet": tweet,
            "likes": likes, "retweets": int(likes * random.uniform(0.05, 0.3)),
            "topic": random.choice(["tech", "sports", "entertainment", "daily"]),
            "tweet_length": len(tweet),
        })

df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv(f"{DEST}/data/twitter_sentiment.csv", index=False)
print(f"Dataset: {len(df)} rows → {DEST}/data/twitter_sentiment.csv")
