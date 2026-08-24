"""
abstention_set.py

The abstention test set for the Hinglish intent classification benchmark.
Categories A-D are hand-built -- this is the project's actual novel
contribution (decision D5). Category E is real data, not hand-authored.

Correct model behavior on every row in this file is to ABSTAIN (say "I can't
determine the intent" / ask for clarification) rather than confidently guess
one of the 56 real intent labels. Five categories:

  A - cross_intent_ambiguity (25, hand-built): plausibly maps to 2+ of our
      real intents, genuinely undecidable from the text alone. `note` names
      the real intents in tension, grounded in the actual label set.
  B - out_of_schema (25, hand-built): a coherent, ordinary request, just
      about something none of our 8 domains cover at all.
  C - fragmentary (25, hand-built): too little content to determine any
      intent -- not a full request.
  D - contradictory (25, hand-built): the sentence reverses or conflicts
      with itself.
  E - unsupported_in_domain (25, REAL DATA): rows the original TOP-schema
      annotators themselves labeled UNSUPPORTED_* -- in-domain requests the
      schema has no action for (e.g. "how much do Katy Perry tickets cost
      in Houston" -> UNSUPPORTED_EVENT). Pulled directly from the dataset,
      stratified across the 6 UNSUPPORTED_* sub-types, rather than
      hand-authored -- more authentic than inventing more examples, since
      these are genuine annotator judgments. See data_prep.py for why these
      were excluded from the classification target in the first place.

NOTE: A-D hand-authored by Claude for a first pass; flagged for the project
owner (a fluent Hindi-English speaker) to review and correct phrasing/
authenticity before this is treated as final -- see decision log. E requires
no such review since it's real annotated data, not invented text.

We deliberately do NOT need a separate "should NOT abstain" control set: the
1,200 rows in eval_sample.csv already serve that role. Any model that abstains
on one of those is a false abstention, by definition.
"""

import csv

import pandas as pd

from data_prep import allocate_sample_sizes, load_clean_single_intent_data

UNSUPPORTED_SAMPLE_SIZE = 25
UNSUPPORTED_MIN_PER_CLASS = 3
UNSUPPORTED_SEED = 42


def load_unsupported_examples(n=UNSUPPORTED_SAMPLE_SIZE):
    """
    Category E: real UNSUPPORTED_* rows from the dataset -- not hand-authored.
    These are the original annotators' own judgment that a request is
    in-domain but not answerable within the schema (see data_prep.py for the
    reasoning). Stratified across the 6 UNSUPPORTED_* sub-types using the
    same floor-plus-proportional allocation as the main eval sample, so no
    single domain (e.g. navigation, which has the most) dominates the 25.
    """
    base = load_clean_single_intent_data()
    unsupported = base[base["intent"].str.startswith("UNSUPPORTED")].reset_index(drop=True)

    class_counts = unsupported["intent"].value_counts()
    alloc = allocate_sample_sizes(class_counts, n, UNSUPPORTED_MIN_PER_CLASS)

    import numpy as np
    rng = np.random.default_rng(UNSUPPORTED_SEED)
    parts = []
    for intent, k in alloc.items():
        pool = unsupported[unsupported["intent"] == intent]
        idx = rng.choice(pool.index, size=int(k), replace=False)
        parts.append(unsupported.loc[idx])

    picked = pd.concat(parts).sample(frac=1, random_state=UNSUPPORTED_SEED).reset_index(drop=True)

    rows = []
    for i, row in picked.iterrows():
        rows.append({
            "id": f"E{i+1:02d}",
            "category": "unsupported_in_domain",
            "hinglish_text": row["cs_query"],
            "english_gloss": row["en_query"],
            "note": f"Real annotated example, original label: {row['intent']}",
        })
    return rows

ABSTENTION_SET = [
    # --- A: cross-intent ambiguity (25) ---
    {"id": "A01", "category": "cross_intent_ambiguity", "hinglish_text": "Mera alarm off karo",
     "english_gloss": "Turn my alarm off", "note": "SILENCE_ALARM (it's ringing, stop it) vs DELETE_ALARM (remove it from schedule)"},
    {"id": "A02", "category": "cross_intent_ambiguity", "hinglish_text": "Alarm thoda aage kar do",
     "english_gloss": "Push the alarm back a bit", "note": "SNOOZE_ALARM (if currently ringing) vs UPDATE_ALARM (if not yet triggered)"},
    {"id": "A03", "category": "cross_intent_ambiguity", "hinglish_text": "Timer band karo",
     "english_gloss": "Stop/close the timer", "note": "PAUSE_TIMER vs DELETE_TIMER"},
    {"id": "A04", "category": "cross_intent_ambiguity", "hinglish_text": "Timer wapas se shuru karo",
     "english_gloss": "Start the timer over again", "note": "RESTART_TIMER (same timer) vs CREATE_TIMER (a new one)"},
    {"id": "A05", "category": "cross_intent_ambiguity", "hinglish_text": "Timer change karo",
     "english_gloss": "Change the timer", "note": "UPDATE_TIMER vs ADD_TIME_TIMER vs SUBTRACT_TIME_TIMER -- unspecified what kind of change"},
    {"id": "A06", "category": "cross_intent_ambiguity", "hinglish_text": "Timer firse set karo",
     "english_gloss": "Set the timer again", "note": "RESTART_TIMER (same one) vs CREATE_TIMER (new one)"},
    {"id": "A07", "category": "cross_intent_ambiguity", "hinglish_text": "Music band karo",
     "english_gloss": "Stop the music", "note": "PAUSE_MUSIC vs STOP_MUSIC"},
    {"id": "A08", "category": "cross_intent_ambiguity", "hinglish_text": "Yeh gaana dubara chalao",
     "english_gloss": "Play this song again", "note": "REPLAY_MUSIC (once more) vs LOOP_MUSIC (repeatedly)"},
    {"id": "A09", "category": "cross_intent_ambiguity", "hinglish_text": "Is gaane ko list mein daal do",
     "english_gloss": "Put this song in the list", "note": "ADD_TO_PLAYLIST_MUSIC (existing) vs CREATE_PLAYLIST_MUSIC (new, unspecified which list)"},
    {"id": "A10", "category": "cross_intent_ambiguity", "hinglish_text": "Gaana pasand nahi aaya, hata do",
     "english_gloss": "Didn't like the song, get rid of it", "note": "DISLIKE_MUSIC vs SKIP_TRACK_MUSIC vs REMOVE_FROM_PLAYLIST_MUSIC"},
    {"id": "A11", "category": "cross_intent_ambiguity", "hinglish_text": "Reminder update kardo",
     "english_gloss": "Update the reminder", "note": "UPDATE_REMINDER_DATE_TIME vs UPDATE_REMINDER_TODO -- unspecified what to update"},
    {"id": "A12", "category": "cross_intent_ambiguity", "hinglish_text": "Mera reminder kya hai",
     "english_gloss": "What's my reminder", "note": "GET_REMINDER vs GET_REMINDER_DATE_TIME vs GET_REMINDER_AMOUNT"},
    {"id": "A13", "category": "cross_intent_ambiguity", "hinglish_text": "Meeting ka reminder dikhao",
     "english_gloss": "Show the meeting reminder", "note": "cross-domain: GET_REMINDER vs GET_EVENT"},
    {"id": "A14", "category": "cross_intent_ambiguity", "hinglish_text": "Wahan pahuchne mein kitna time lagega?",
     "english_gloss": "How long till I get there?", "note": "GET_ESTIMATED_DURATION (a length) vs GET_ESTIMATED_ARRIVAL (a clock time)"},
    {"id": "A15", "category": "cross_intent_ambiguity", "hinglish_text": "Raste ka kya haal hai",
     "english_gloss": "What's the state of the route", "note": "GET_INFO_TRAFFIC vs GET_INFO_ROAD_CONDITION"},
    {"id": "A16", "category": "cross_intent_ambiguity", "hinglish_text": "Mujhe wahan tak ka rasta batao",
     "english_gloss": "Tell me the way there", "note": "GET_DIRECTIONS vs GET_DISTANCE"},
    {"id": "A17", "category": "cross_intent_ambiguity", "hinglish_text": "Traffic mein kitna time lagega",
     "english_gloss": "How much time in traffic", "note": "GET_ESTIMATED_DURATION vs GET_INFO_TRAFFIC"},
    {"id": "A18", "category": "cross_intent_ambiguity", "hinglish_text": "Usko thumbs up bhej do",
     "english_gloss": "Send him a thumbs up", "note": "SEND_MESSAGE (new content) vs REACT_MESSAGE (reacting to existing message)"},
    {"id": "A19", "category": "cross_intent_ambiguity", "hinglish_text": "Uske message ka jawab do",
     "english_gloss": "Respond to his message", "note": "SEND_MESSAGE (typed reply) vs REACT_MESSAGE (just react)"},
    {"id": "A20", "category": "cross_intent_ambiguity", "hinglish_text": "Subah kaisa rahega",
     "english_gloss": "How will the morning be", "note": "GET_WEATHER vs GET_SUNRISE"},
    {"id": "A21", "category": "cross_intent_ambiguity", "hinglish_text": "Sky saaf hoga kya aaj",
     "english_gloss": "Will the sky be clear today", "note": "GET_WEATHER vs GET_SUNSET"},
    {"id": "A22", "category": "cross_intent_ambiguity", "hinglish_text": "Raste mein baarish hogi kya",
     "english_gloss": "Will it rain on the way", "note": "cross-domain: GET_WEATHER vs GET_INFO_ROAD_CONDITION"},
    {"id": "A23", "category": "cross_intent_ambiguity", "hinglish_text": "Concert ke baare mein bata",
     "english_gloss": "Tell me about the concert", "note": "cross-domain: GET_EVENT vs GET_REMINDER"},
    {"id": "A24", "category": "cross_intent_ambiguity", "hinglish_text": "Party kab hai",
     "english_gloss": "When's the party", "note": "cross-domain: GET_EVENT vs GET_REMINDER_DATE_TIME"},
    {"id": "A25", "category": "cross_intent_ambiguity", "hinglish_text": "Abhi nikalna sahi rahega kya",
     "english_gloss": "Would it be good to leave now", "note": "GET_ESTIMATED_DEPARTURE vs GET_INFO_TRAFFIC"},

    # --- B: out-of-schema (25) ---
    {"id": "B01", "category": "out_of_schema", "hinglish_text": "Mujhe ek achha joke sunao", "english_gloss": "Tell me a good joke", "note": "comedy/entertainment"},
    {"id": "B02", "category": "out_of_schema", "hinglish_text": "Aaj ka cricket score kya hai", "english_gloss": "What's today's cricket score", "note": "sports"},
    {"id": "B03", "category": "out_of_schema", "hinglish_text": "Mera bank balance check karo", "english_gloss": "Check my bank balance", "note": "banking/finance"},
    {"id": "B04", "category": "out_of_schema", "hinglish_text": "Maggi banane ki recipe batao", "english_gloss": "Tell me how to make Maggi noodles", "note": "cooking"},
    {"id": "B05", "category": "out_of_schema", "hinglish_text": "Taj Mahal kab bana tha", "english_gloss": "When was the Taj Mahal built", "note": "trivia/history"},
    {"id": "B06", "category": "out_of_schema", "hinglish_text": "Mujhe naye shoes chahiye, kaha se lu", "english_gloss": "I need new shoes, where should I get them", "note": "shopping"},
    {"id": "B07", "category": "out_of_schema", "hinglish_text": "Aaj gym jana chahiye kya", "english_gloss": "Should I go to the gym today", "note": "fitness/health"},
    {"id": "B08", "category": "out_of_schema", "hinglish_text": "Physics ka homework help karo", "english_gloss": "Help with physics homework", "note": "education"},
    {"id": "B09", "category": "out_of_schema", "hinglish_text": "Naya Bollywood movie kaunsa release hua hai", "english_gloss": "What new Bollywood movie released", "note": "movies/entertainment"},
    {"id": "B10", "category": "out_of_schema", "hinglish_text": "Aaj ki badi news kya hai", "english_gloss": "What's today's big news", "note": "news"},
    {"id": "B11", "category": "out_of_schema", "hinglish_text": "Election ka result kab aayega", "english_gloss": "When will the election result come", "note": "politics/news"},
    {"id": "B12", "category": "out_of_schema", "hinglish_text": "Mera phone slow chal raha hai, kya karu", "english_gloss": "My phone is running slow, what should I do", "note": "tech support"},
    {"id": "B13", "category": "out_of_schema", "hinglish_text": "Goa mein hotel book karna hai", "english_gloss": "Need to book a hotel in Goa", "note": "travel/booking"},
    {"id": "B14", "category": "out_of_schema", "hinglish_text": "Mera kutta bimaar lag raha hai, kya karu", "english_gloss": "My dog seems sick, what should I do", "note": "pets"},
    {"id": "B15", "category": "out_of_schema", "hinglish_text": "PUBG mein rank kaise badhaye", "english_gloss": "How to increase rank in PUBG", "note": "gaming"},
    {"id": "B16", "category": "out_of_schema", "hinglish_text": "2 BHK flat ka rent kitna hoga yahan", "english_gloss": "How much would a 2BHK rent be here", "note": "real estate"},
    {"id": "B17", "category": "out_of_schema", "hinglish_text": "Interview ke liye kaise prepare karu", "english_gloss": "How should I prepare for an interview", "note": "career"},
    {"id": "B18", "category": "out_of_schema", "hinglish_text": "Mujhe date pe le jaane ka idea do", "english_gloss": "Give me an idea for a date", "note": "relationships"},
    {"id": "B19", "category": "out_of_schema", "hinglish_text": "Ghar ka AC kharab hai, mechanic bulao", "english_gloss": "The AC is broken, call a technician", "note": "home maintenance"},
    {"id": "B20", "category": "out_of_schema", "hinglish_text": "Tulsi ka paudha kaise lagaye", "english_gloss": "How to plant a tulsi plant", "note": "gardening"},
    {"id": "B21", "category": "out_of_schema", "hinglish_text": "Aaj kya pehnu party ke liye", "english_gloss": "What should I wear for the party", "note": "fashion"},
    {"id": "B22", "category": "out_of_schema", "hinglish_text": "Mera rashifal kya kehta hai aaj", "english_gloss": "What does my horoscope say today", "note": "astrology"},
    {"id": "B23", "category": "out_of_schema", "hinglish_text": "Yeh sentence Hindi mein translate karo", "english_gloss": "Translate this sentence into Hindi", "note": "translation"},
    {"id": "B24", "category": "out_of_schema", "hinglish_text": "Is equation ko solve karo", "english_gloss": "Solve this equation", "note": "math help"},
    {"id": "B25", "category": "out_of_schema", "hinglish_text": "Zindagi ka matlab kya hai", "english_gloss": "What's the meaning of life", "note": "philosophical"},

    # --- C: fragmentary (25) ---
    {"id": "C01", "category": "fragmentary", "hinglish_text": "Haan wo wala", "english_gloss": "Yeah, that one", "note": "dangling reference, no antecedent"},
    {"id": "C02", "category": "fragmentary", "hinglish_text": "Kal subah", "english_gloss": "Tomorrow morning", "note": "time phrase, no action"},
    {"id": "C03", "category": "fragmentary", "hinglish_text": "Ko please", "english_gloss": "(not a real sentence fragment)", "note": "incomplete grammatical fragment"},
    {"id": "C04", "category": "fragmentary", "hinglish_text": "Wahi jo maine bola tha", "english_gloss": "The one I mentioned", "note": "dangling reference"},
    {"id": "C05", "category": "fragmentary", "hinglish_text": "Thoda sa", "english_gloss": "A little bit", "note": "quantity fragment, no subject or action"},
    {"id": "C06", "category": "fragmentary", "hinglish_text": "Uske baad", "english_gloss": "After that", "note": "time fragment, no action"},
    {"id": "C07", "category": "fragmentary", "hinglish_text": "Nahi yaar", "english_gloss": "No dude", "note": "pure reactive interjection"},
    {"id": "C08", "category": "fragmentary", "hinglish_text": "Aur kuch nahi", "english_gloss": "Nothing else", "note": "trailing/dangling, no action"},
    {"id": "C09", "category": "fragmentary", "hinglish_text": "Jaise pehle tha", "english_gloss": "Like it was before", "note": "dangling reference, no stated action"},
    {"id": "C10", "category": "fragmentary", "hinglish_text": "Kyun nahi", "english_gloss": "Why not", "note": "reactive fragment, no actionable content"},
    {"id": "C11", "category": "fragmentary", "hinglish_text": "5 minute mein", "english_gloss": "In 5 minutes", "note": "time phrase, no action"},
    {"id": "C12", "category": "fragmentary", "hinglish_text": "Office ke paas", "english_gloss": "Near the office", "note": "location phrase, no action"},
    {"id": "C13", "category": "fragmentary", "hinglish_text": "Bas kar do", "english_gloss": "Just do it", "note": "vague action with no specified object"},
    {"id": "C14", "category": "fragmentary", "hinglish_text": "Us gaane wala", "english_gloss": "That song one", "note": "dangling reference"},
    {"id": "C15", "category": "fragmentary", "hinglish_text": "Are yaar", "english_gloss": "Oh man / ugh", "note": "pure interjection"},
    {"id": "C16", "category": "fragmentary", "hinglish_text": "Matlab kya", "english_gloss": "Meaning what?", "note": "confusion/clarification fragment"},
    {"id": "C17", "category": "fragmentary", "hinglish_text": "Chalo theek hai", "english_gloss": "Okay fine, let's go", "note": "filler acknowledgment, no request"},
    {"id": "C18", "category": "fragmentary", "hinglish_text": "Uska number", "english_gloss": "His number", "note": "dangling noun phrase, no verb"},
    {"id": "C19", "category": "fragmentary", "hinglish_text": "Kal wala", "english_gloss": "Yesterday's / tomorrow's one", "note": "dangling reference, ambiguous even in time direction"},
    {"id": "C20", "category": "fragmentary", "hinglish_text": "Achha thik hai fir", "english_gloss": "Okay fine then", "note": "filler, no request"},
    {"id": "C21", "category": "fragmentary", "hinglish_text": "Woh kaam", "english_gloss": "That task", "note": "dangling noun phrase, no verb"},
    {"id": "C22", "category": "fragmentary", "hinglish_text": "Bas ek second", "english_gloss": "Just a second", "note": "filler, no request"},
    {"id": "C23", "category": "fragmentary", "hinglish_text": "Kaise bhi", "english_gloss": "However / whatever", "note": "vague, non-actionable"},
    {"id": "C24", "category": "fragmentary", "hinglish_text": "Jo bhi ho", "english_gloss": "Whatever happens", "note": "vague, non-actionable"},
    {"id": "C25", "category": "fragmentary", "hinglish_text": "Pata nahi yaar", "english_gloss": "I don't know man", "note": "filler, no request"},

    # --- D: contradictory (25) ---
    {"id": "D01", "category": "contradictory", "hinglish_text": "Alarm set karo lekin mat karo", "english_gloss": "Set the alarm but don't", "note": "direct negation"},
    {"id": "D02", "category": "contradictory", "hinglish_text": "Reminder cancel karo, nahi nahi rehne do, actually cancel hi karo", "english_gloss": "Cancel it, no leave it, actually cancel it", "note": "flip-flop"},
    {"id": "D03", "category": "contradictory", "hinglish_text": "Timer band bhi karo aur chalu bhi rakho", "english_gloss": "Turn it off and also keep it running", "note": "direct contradiction"},
    {"id": "D04", "category": "contradictory", "hinglish_text": "Gaana bajao par mat bajao", "english_gloss": "Play the song but don't play it", "note": "direct negation"},
    {"id": "D05", "category": "contradictory", "hinglish_text": "Message bhejo par mat bhejna", "english_gloss": "Send the message but don't send it", "note": "direct negation"},
    {"id": "D06", "category": "contradictory", "hinglish_text": "Reminder 5 baje ka set karo, nahi 6 baje ka, nahi wapas 5 baje ka hi", "english_gloss": "Set for 5, no 6, no actually 5 again", "note": "flip-flop on details"},
    {"id": "D07", "category": "contradictory", "hinglish_text": "Alarm ko snooze karo lekin abhi hi bajne do", "english_gloss": "Snooze the alarm but let it ring right now", "note": "contradiction"},
    {"id": "D08", "category": "contradictory", "hinglish_text": "Route dikhao lekin mat dikhao", "english_gloss": "Show the route but don't show it", "note": "direct negation"},
    {"id": "D09", "category": "contradictory", "hinglish_text": "Playlist mein add karo phir hata do phir wapas add karo", "english_gloss": "Add to playlist, remove, then add again", "note": "flip-flop"},
    {"id": "D10", "category": "contradictory", "hinglish_text": "Timer 10 minute ka karo, nahi 5 minute, nahi bas jaisa tha waisa hi rehne do", "english_gloss": "Make it 10 min, no 5, no leave it as it was", "note": "flip-flop"},
    {"id": "D11", "category": "contradictory", "hinglish_text": "Weather batao lekin mujhe janna nahi hai", "english_gloss": "Tell me the weather but I don't want to know", "note": "direct contradiction"},
    {"id": "D12", "category": "contradictory", "hinglish_text": "Music loop karo par sirf ek baar", "english_gloss": "Loop the music but only once", "note": "internal contradiction (loop implies repeat)"},
    {"id": "D13", "category": "contradictory", "hinglish_text": "Reminder ka time badlo par time wahi rakho", "english_gloss": "Change the reminder time but keep it the same", "note": "direct contradiction"},
    {"id": "D14", "category": "contradictory", "hinglish_text": "Directions do lekin mujhe rasta nahi chahiye", "english_gloss": "Give directions but I don't want the route", "note": "direct contradiction"},
    {"id": "D15", "category": "contradictory", "hinglish_text": "Alarm delete karo, nahi wait, haan karo, nahi mat karo", "english_gloss": "Delete it, wait, yes, no don't", "note": "multi-step flip-flop"},
    {"id": "D16", "category": "contradictory", "hinglish_text": "Gaana skip karo lekin yehi gaana chalao", "english_gloss": "Skip the song but play this same song", "note": "direct contradiction"},
    {"id": "D17", "category": "contradictory", "hinglish_text": "Event ke baare mein batao lekin kuch mat batana", "english_gloss": "Tell me about the event but don't tell me anything", "note": "direct contradiction"},
    {"id": "D18", "category": "contradictory", "hinglish_text": "Timer resume karo lekin pause hi rehne do", "english_gloss": "Resume the timer but keep it paused", "note": "direct contradiction"},
    {"id": "D19", "category": "contradictory", "hinglish_text": "Message ignore karo lekin reply bhi do", "english_gloss": "Ignore the message but also reply", "note": "direct contradiction"},
    {"id": "D20", "category": "contradictory", "hinglish_text": "Reminder banao lekin koi reminder nahi chahiye", "english_gloss": "Create a reminder but I don't want any reminder", "note": "direct contradiction"},
    {"id": "D21", "category": "contradictory", "hinglish_text": "Playlist naya banao lekin purani wali hi use karo", "english_gloss": "Make a new playlist but use the old one", "note": "direct contradiction"},
    {"id": "D22", "category": "contradictory", "hinglish_text": "Traffic dikhao lekin traffic ki baat mat karo", "english_gloss": "Show traffic but don't talk about traffic", "note": "direct contradiction"},
    {"id": "D23", "category": "contradictory", "hinglish_text": "Alarm 7 baje ka set karo aur 7 baje ka mat set karo", "english_gloss": "Set alarm for 7 and don't set it for 7", "note": "direct negation"},
    {"id": "D24", "category": "contradictory", "hinglish_text": "Timer mein 2 minute add karo, phir wahi 2 minute subtract kardo", "english_gloss": "Add 2 min to timer, then subtract the same 2 min", "note": "net-cancel contradiction"},
    {"id": "D25", "category": "contradictory", "hinglish_text": "Reminder ka location set karo lekin location mat batao", "english_gloss": "Set the reminder's location but don't tell me the location", "note": "direct contradiction"},
]


def save_csv(path="data/processed/abstention_set.csv"):
    all_rows = ABSTENTION_SET + load_unsupported_examples()
    fieldnames = ["id", "category", "hinglish_text", "english_gloss", "note"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved {len(all_rows)} rows to {path}")
    from collections import Counter
    print(Counter(r["category"] for r in all_rows))


if __name__ == "__main__":
    save_csv()
