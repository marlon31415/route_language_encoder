VOCAB = {
    # special tokens
    "[PAD]": 0,
    "[CLS]": 1,
    "[SEP]": 2,
    "[UNK]": 3,
    # maneuver types
    "turn": 4,
    "take": 5,
    "depart": 6,
    "heading": 7,
    "arrive": 8,
    "merge": 9,
    "ramp": 10,
    "fork": 11,
    "end": 12,
    "ends": 13,
    "road": 14,
    "use": 15,
    "lane": 16,
    "continue": 17,
    "roundabout": 18,
    "exit": 19,
    "keep": 20,
    "enter": 21,
    # maneuver modifiers
    "uturn": 22,
    "sharp": 23,
    "right": 24,
    "slight": 25,
    "straight": 26,
    "left": 27,
    # prepositions
    "in": 28,
    "of": 29,
    "off": 30,
    "on": 31,
    "the": 32,
    "at": 33,
    "to": 34,
    # nouns
    "destination": 35,
    "meters": 36,
    # others
    "indicated": 37,
    # punctuation
    ",": 38,
}

# Distance buckets, in metres, graded by how much data each range actually gets.
# Ids are lookup indices, not magnitudes: nn.Embedding gives every id an independent
# vector, so uneven spacing costs no structure that uniform spacing provided.

DISTANCE_VOCAB = {
    "0": 39,
    "10": 40,
    "20": 41,
    "30": 42,
    "40": 43,
    "50": 44,
    "60": 45,
    "70": 46,
    "80": 47,
    "90": 48,
    "100": 49,
    "110": 50,
    "120": 51,
    "130": 52,
    "140": 53,
    "150": 54,
    "160": 55,
    "170": 56,
    "180": 57,
    "190": 58,
    "200": 59,
    "210": 60,
    "220": 61,
    "230": 62,
    "240": 63,
    "250": 64,
    "260": 65,
    "270": 66,
    "280": 67,
    "290": 68,
    "300": 69,
    "325": 70,
    "350": 71,
    "375": 72,
    "400": 73,
    "425": 74,
    "450": 75,
    "475": 76,
    "500": 77,
    "550": 78,
    "600": 79,
    "700": 80,
    "800": 81,
    "900": 82,
    "1000": 83,
}


# Roundabout / rotary exit ordinals.
#
# The generator emits "At the roundabout, take exit N". These must not share an id
# space with distances: "N".isdigit() is True but N is a small integer absent from
# DISTANCE_VOCAB.
EXIT_VOCAB = {str(i): 84 + i - 1 for i in range(1, 9)}
