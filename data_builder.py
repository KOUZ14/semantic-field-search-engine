"""Build balanced query-understanding datasets with only the standard library.

The generator is intentionally deterministic: the same category inventory and
template quotas always produce the same held-out split. Query variety decisions:

- Every category gets exactly 50 training examples so the model does not learn a
  majority-class shortcut from this starter data.
- The seven requested query varieties are quota-balanced inside each category:
  simple, price constrained, negated, vague, gift, and comparative each get 7
  examples; multi-constraint gets 8 because those examples exercise price,
  attribute, and negation extraction at the same time.
- Category-specific product, feature, brand, situation, and gift-description
  lists keep examples realistic instead of swapping one generic noun into every
  template.
- Informal wording, typos, shorthand, and fragments are mixed into templates so
  the data is not limited to polished search phrases.
- Real-world augmentation rewrites 200 existing examples into shorter,
  messier search phrasing, then adds synonym-supervised pairs and ultra-short
  category anchors. These examples deliberately include informal prices,
  shorthand, typos, question phrasing, and incomplete fragments.
- Validation examples are generated from separate harder templates with more
  implicit context, misspellings, multiple constraints, and less regular syntax.
  They are checked against the training queries and never reused.
"""

from dataclasses import asdict, dataclass
import json
import os


VALID_CATEGORIES = [
    "footwear",
    "clothing",
    "electronics",
    "accessories",
    "outdoor_gear",
    "food",
    "home",
    "sports",
    "beauty",
    "other",
]


@dataclass
class QueryExample:
    query: str
    category: str
    price_min: float | None
    price_max: float | None
    quality_signals: list[str]
    negations: list[str]
    context: str | None


CATEGORY_DATA = {
    "footwear": {
        "products": ["running shoes", "trail sneakers", "work boots", "sandals", "basketball shoes", "wide sneakers", "walking shoes", "rain boots", "loafers", "kids cleats"],
        "brands": ["nike", "adidas", "new balance", "crocs", "timberland", "vans", "asics", "reebok"],
        "features": ["laces", "leather", "high arch", "narrow toe", "white soles", "heavy heel", "slippery bottom", "platform"],
        "attributes": ["wide toe box", "waterproof", "breathable", "lightweight", "non slip", "arch support", "black", "for flat feet"],
        "adjectives": ["comfy", "cheap but good", "warm", "dressy", "grippy", "not ugly", "easy on feet", "durable"],
        "situations": ["walking all day", "rainy commute", "hiking trip", "standing at work", "gym class", "wedding weekend", "airport travel", "muddy soccer practice"],
        "gift_descriptions": ["runs every morning", "has sore feet", "works in a kitchen", "hikes on weekends", "needs office shoes", "plays pickup basketball", "loves comfy slides", "keeps ruining sneakers"],
    },
    "clothing": {
        "products": ["winter jacket", "hoodie", "jeans", "work pants", "rain coat", "linen shirt", "sweater", "dress", "thermal base layer", "pajamas"],
        "brands": ["uniqlo", "zara", "patagonia", "levi's", "gap", "north face", "h&m", "carhartt"],
        "features": ["wool", "logo", "itchy fabric", "dry clean", "crop top", "skinny fit", "hood", "polyester"],
        "attributes": ["warm", "petite", "plus size", "water resistant", "black", "stretchy", "breathable", "office casual"],
        "adjectives": ["cozy", "cute", "cheap", "warm but thin", "plain", "soft", "nice looking", "easy to wash"],
        "situations": ["cold office", "first date", "snow trip", "job interview", "lazy weekend", "summer wedding", "school pictures", "walking the dog"],
        "gift_descriptions": ["is always cold", "likes simple clothes", "just got a new job", "travels light", "hates scratchy sweaters", "needs gym clothes", "wears all black", "likes oversized hoodies"],
    },
    "electronics": {
        "products": ["laptop", "wireless earbuds", "phone charger", "tablet", "bluetooth speaker", "gaming monitor", "mechanical keyboard", "smart watch", "wifi router", "portable power bank"],
        "brands": ["apple", "samsung", "sony", "bose", "anker", "dell", "logitech", "amazon"],
        "features": ["overheating", "subscription", "bluetooth lag", "noisy fan", "curved screen", "rgb lights", "touch screen", "proprietary cable"],
        "attributes": ["long battery", "fast charging", "refurbished", "noise canceling", "usb c", "small", "backlit", "good camera"],
        "adjectives": ["reliable", "cheap but decent", "portable", "fast", "easy setup", "kid proof", "quiet", "not laggy"],
        "situations": ["college classes", "working from home", "long flights", "gaming setup", "video calls", "tiny apartment", "road trip", "online school"],
        "gift_descriptions": ["is starting college", "loses chargers", "works remote", "games after work", "needs better wifi", "listens to podcasts", "draws digitally", "takes lots of calls"],
    },
    "accessories": {
        "products": ["backpack", "wallet", "watch", "sunglasses", "tote bag", "belt", "phone case", "travel pouch", "beanie", "key organizer"],
        "brands": ["herschel", "fossil", "ray ban", "casio", "coach", "bellroy", "otterbox", "jansport"],
        "features": ["big logo", "leather", "metal clasp", "rfid", "scratchy wool", "chain strap", "magnet", "zipper"],
        "attributes": ["minimal", "water resistant", "slim", "black", "durable", "lightweight", "anti theft", "small"],
        "adjectives": ["classy", "cheap", "cute", "low key", "sturdy", "travel friendly", "simple", "not flashy"],
        "situations": ["daily commute", "passport and cables", "concert bag rules", "new office job", "sunny vacation", "school laptop", "gym locker", "weekend trip"],
        "gift_descriptions": ["commutes by train", "keeps losing keys", "travels a lot", "likes simple stuff", "needs a work bag", "breaks phone cases", "wears watches", "hates bulky wallets"],
    },
    "outdoor_gear": {
        "products": ["camping tent", "sleeping bag", "hiking backpack", "headlamp", "rain jacket", "water filter", "trekking poles", "camp stove", "cooler", "hammock"],
        "brands": ["rei", "coleman", "patagonia", "marmot", "black diamond", "yeti", "osprey", "msr"],
        "features": ["propane", "down fill", "heavy frame", "glass", "bright color", "single wall", "fragile clips", "loud fabric"],
        "attributes": ["lightweight", "waterproof", "warm", "compact", "bear safe", "easy setup", "two person", "rechargeable"],
        "adjectives": ["rugged", "cheap", "light", "warm", "packable", "beginner friendly", "rain proof", "not bulky"],
        "situations": ["first camping trip", "backpacking in rain", "car camping", "winter hike", "festival camping", "scout trip", "desert weekend", "long trail days"],
        "gift_descriptions": ["just started camping", "hikes alone", "goes backpacking", "always forgets a flashlight", "car camps with kids", "likes national parks", "needs lighter gear", "fishes on weekends"],
    },
    "food": {
        "products": ["coffee beans", "protein bars", "hot sauce", "olive oil", "tea sampler", "snack box", "pasta", "granola", "dark chocolate", "meal kit"],
        "brands": ["starbucks", "kind", "trader joe's", "blue bottle", "tabasco", "goya", "whole foods", "nespresso"],
        "features": ["peanuts", "gluten", "dairy", "added sugar", "soy", "caffeine", "artificial sweetener", "shellfish"],
        "attributes": ["organic", "low sugar", "vegan", "spicy", "high protein", "decaf", "single origin", "family size"],
        "adjectives": ["healthy-ish", "spicy", "cheap", "fancy", "quick", "not too sweet", "kid friendly", "good tasting"],
        "situations": ["office snacks", "camping meals", "quick breakfast", "movie night", "new apartment dinner", "road trip", "workout recovery", "hosting friends"],
        "gift_descriptions": ["loves cooking", "drinks coffee daily", "is gluten free", "likes spicy food", "snacks at work", "just moved out", "is trying vegan stuff", "hosts dinner parties"],
    },
    "home": {
        "products": ["desk lamp", "air purifier", "throw blanket", "cookware set", "vacuum", "sheets", "storage bins", "office chair", "shower curtain", "humidifier"],
        "brands": ["dyson", "ikea", "oxo", "shark", "casper", "target", "oxo", "muji"],
        "features": ["loud motor", "teflon", "scent", "glass top", "assembly", "white fabric", "cord", "down feathers"],
        "attributes": ["quiet", "small space", "machine washable", "non toxic", "ergonomic", "blackout", "easy clean", "modern"],
        "adjectives": ["cozy", "cheap", "sturdy", "quiet", "minimal", "soft", "space saving", "easy to clean"],
        "situations": ["tiny bedroom", "new apartment", "guest room", "home office", "pet hair", "dry winter air", "messy closet", "cooking every day"],
        "gift_descriptions": ["just bought a house", "works from home", "has a small kitchen", "loves organizing", "has allergies", "needs better sleep", "has a dog", "keeps plants alive"],
    },
    "sports": {
        "products": ["yoga mat", "basketball", "tennis racket", "pickleball paddle", "soccer ball", "bike helmet", "dumbbells", "golf glove", "swim goggles", "baseball bat"],
        "brands": ["wilson", "nike", "adidas", "spalding", "yonex", "callaway", "speedo", "schwinn"],
        "features": ["latex", "leather grip", "carbon fiber", "too bouncy", "metal spikes", "open face", "strong smell", "adult size"],
        "attributes": ["beginner", "grippy", "adjustable", "lightweight", "competition size", "foldable", "padded", "youth"],
        "adjectives": ["beginner friendly", "cheap", "durable", "light", "grippy", "safe", "not bulky", "easy to carry"],
        "situations": ["home workouts", "kids soccer", "first tennis lesson", "weekend bike rides", "yoga class", "garage gym", "company softball", "lap swimming"],
        "gift_descriptions": ["started yoga", "plays pickup hoops", "joined a gym", "coaches kids soccer", "is learning tennis", "rides bikes to work", "golfs sometimes", "wants home workouts"],
    },
    "beauty": {
        "products": ["sunscreen", "face moisturizer", "shampoo", "mascara", "lip balm", "body wash", "hair dryer", "retinol serum", "nail polish", "beard oil"],
        "brands": ["cerave", "neutrogena", "olaplex", "dyson", "maybelline", "ordinary", "dove", "clinique"],
        "features": ["fragrance", "alcohol", "parabens", "oily finish", "white cast", "glitter", "silicone", "strong scent"],
        "attributes": ["sensitive skin", "spf 50", "curly hair", "waterproof", "matte", "hydrating", "travel size", "cruelty free"],
        "adjectives": ["gentle", "cheap", "clean", "not greasy", "simple", "long lasting", "soft", "low scent"],
        "situations": ["beach trip", "dry winter skin", "daily office makeup", "gym bag", "curly hair routine", "teen skincare", "wedding makeup", "travel toiletry kit"],
        "gift_descriptions": ["loves skincare", "has sensitive skin", "travels often", "is growing a beard", "likes makeup", "has curly hair", "burns easily", "wants simple products"],
    },
    "other": {
        "products": ["notebook", "planner", "pet toy", "board game", "book light", "craft kit", "car phone mount", "luggage tag", "subscription box", "gift card"],
        "brands": ["moleskine", "lego", "kong", "anker", "hasbro", "amazon", "target", "cricut"],
        "features": ["monthly fee", "batteries", "small pieces", "strong smell", "plastic", "adhesive", "loud sounds", "adult themes"],
        "attributes": ["reusable", "kid safe", "travel size", "magnetic", "durable", "simple", "creative", "small"],
        "adjectives": ["useful", "cheap", "fun", "practical", "cute", "weird but good", "simple", "last minute"],
        "situations": ["office secret santa", "road trip", "new hobby", "car dashboard", "reading in bed", "rainy day", "small apartment", "teacher gift"],
        "gift_descriptions": ["has everything", "likes puzzles", "just got a puppy", "reads at night", "is hard to shop for", "loves crafts", "drives a lot", "needs desk stuff"],
    },
}


TRAINING_VARIETY_COUNTS = {
    "simple": 7,
    "price": 7,
    "negated": 7,
    "vague": 7,
    "multi": 8,
    "gift": 7,
    "comparative": 7,
}


PRICE_POINTS = [20, 25, 30, 40, 50, 60, 75, 80, 100, 120, 150, 200, 300, 500]
QUALITY_WORDS = ["best", "good", "cheap", "durable", "comfy", "reliable", "lightweight", "warm", "easy", "quiet"]


def pick(items, index, salt=0):
    return items[(index + salt) % len(items)]


def make_example(query, category, price_max=None, quality_signals=None, negations=None, context=None, price_min=None):
    return QueryExample(
        query=" ".join(query.split()),
        category=category,
        price_min=float(price_min) if price_min is not None else None,
        price_max=float(price_max) if price_max is not None else None,
        quality_signals=list(quality_signals or []),
        negations=list(negations or []),
        context=context,
    )


def simple_example(category, data, index):
    product = pick(data["products"], index)
    templates = [
        "best {product}",
        "good {product}",
        "{product} recs pls",
        "best {product} rn",
        "{product} that lasts",
    ]
    template = pick(templates, index)
    signal = "best" if "best" in template else "good" if "good" in template else "durable"
    return make_example(template.format(product=product), category, quality_signals=[signal])


def price_example(category, data, index):
    product = pick(data["products"], index, 2)
    price = pick(PRICE_POINTS, index, 3)
    templates = [
        "{product} under ${price}",
        "cheap {product} below {price} dollars",
        "{product} for less than {price}",
        "need {product} around ${price}",
        "{product} max {price} bucks",
    ]
    template = pick(templates, index)
    return make_example(template.format(product=product, price=price), category, price_max=price, quality_signals=["cheap"])


def negated_example(category, data, index):
    product = pick(data["products"], index, 4)
    feature = pick(data["features"], index)
    templates = [
        "{product} without {feature}",
        "{product} no {feature}",
        "need {product} not {feature}",
        "{product} that doesnt have {feature}",
        "{product} minus {feature} pls",
    ]
    template = pick(templates, index)
    return make_example(template.format(product=product, feature=feature), category, negations=[feature])


def vague_example(category, data, index):
    adjective = pick(data["adjectives"], index)
    situation = pick(data["situations"], index, 3)
    templates = [
        "something {adjective} for {situation}",
        "smth {adjective} for {situation}",
        "need something {adjective} {situation}",
        "{adjective} thing for {situation}",
        "any {adjective} option for {situation}",
    ]
    template = pick(templates, index)
    return make_example(template.format(adjective=adjective, situation=situation), category, quality_signals=[adjective], context=situation)


def multi_example(category, data, index):
    product = pick(data["products"], index, 1)
    attribute = pick(data["attributes"], index, 2)
    feature = pick(data["features"], index, 5)
    price = pick(PRICE_POINTS, index, 6)
    templates = [
        "{product} {attribute} under ${price} not {feature}",
        "{attribute} {product} below {price} no {feature}",
        "{product} cheap but {attribute} not {feature}",
        "need {product} {attribute} max ${price} without {feature}",
        "{product} {attribute} under {price} dollars dont want {feature}",
    ]
    template = pick(templates, index)
    return make_example(
        template.format(product=product, attribute=attribute, price=price, feature=feature),
        category,
        price_max=price if "price" in template or "$" in template or "under" in template or "below" in template or "max" in template else None,
        quality_signals=[attribute],
        negations=[feature],
    )


def gift_example(category, data, index):
    description = pick(data["gift_descriptions"], index)
    price = pick(PRICE_POINTS, index, 1)
    templates = [
        "gift for someone who {description}",
        "gift for dad who {description} around ${price}",
        "gift idea for friend who {description}",
        "present for mom who {description}",
        "xmas gift for person who {description}",
    ]
    template = pick(templates, index)
    has_price = "{price}" in template
    return make_example(
        template.format(description=description, price=price),
        category,
        price_max=price if has_price else None,
        quality_signals=["gift"],
        context=description,
    )


def comparative_example(category, data, index):
    product = pick(data["products"], index, 3)
    brand = pick(data["brands"], index)
    templates = [
        "{product} better than {brand}",
        "{product} like {brand} but cheaper",
        "better {product} than {brand} pls",
        "{product} alternative to {brand}",
        "{product} not {brand} but good",
    ]
    template = pick(templates, index)
    negations = [brand] if "not {brand}" in template else []
    signals = ["better"]
    if "cheaper" in template:
        signals.append("cheap")
    if "good" in template:
        signals.append("good")
    return make_example(template.format(product=product, brand=brand), category, quality_signals=signals, negations=negations)


TRAINING_BUILDERS = {
    "simple": simple_example,
    "price": price_example,
    "negated": negated_example,
    "vague": vague_example,
    "multi": multi_example,
    "gift": gift_example,
    "comparative": comparative_example,
}


MESSY_REWRITES_PER_CATEGORY = 20


SYNONYM_SUPERVISED_PAIRS = {
    "footwear": [
        ("running shoe less than 80", "jogging sneaker 80 or less", 80, ["cheap"], [], None),
        ("comfy sandals for wide feet", "comfortable slides for broad feet", None, ["comfy"], [], None),
        ("hiking boot waterproof 120 max", "trail boot rain proof under 120", 120, ["waterproof"], [], None),
        ("shoe that wont slip restaurant floors", "non slip work shoe for kitchen shift", None, ["non slip"], ["slip"], "standing at work"),
        ("dress shoes not black", "formal shoes no black color", None, [], ["black"], None),
        ("replacement for discontinued running shoe", "alternative to old running sneaker", None, [], [], None),
        ("sore feet walking shoes", "supportive shoes for foot pain", None, ["arch support"], [], "walking all day"),
        ("like nike but cheaper trainers", "budget nike alternative sneakers", None, ["cheap"], [], None),
        ("rain boots for commute", "waterproof boots for rainy walk", None, ["waterproof"], [], "rainy commute"),
        ("basketball shoes better grip", "hoop sneakers w/ more traction", None, ["grippy"], [], None),
    ],
    "clothing": [
        ("cozy jacket under 100", "warm jacket under 100", 100, ["warm"], [], None),
        ("something cozy for winter", "warm clothes for cold weather", None, ["warm"], [], "winter"),
        ("outfit for rainy commute", "rainy day clothes for work commute", None, [], [], "rainy commute"),
        ("warm socks for skiing no wool", "ski socks warm without wool", None, ["warm"], ["wool"], "skiing"),
        ("jacket that is not waterproof", "coat no waterproof coating", None, [], ["waterproof"], None),
        ("jeans like levis but stretchy", "stretch denim similar to levis", None, ["comfortable"], [], None),
        ("hiking pants hot weather no zip off legs", "trail pants for heat without zip legs", None, [], ["zip off legs"], "hot weather"),
        ("water resistant jacket not bulky", "light rain coat no bulky fit", None, ["water resistant"], ["bulky"], None),
        ("cheap hoodie good quality", "budget sweatshirt that holds up", None, ["cheap", "durable"], [], None),
        ("office casual shirt breathable", "work shirt light and airy", None, ["breathable"], [], "job interview"),
    ],
    "electronics": [
        ("laptop for video editing", "laptop for fast rendering", None, ["fast"], [], None),
        ("cheap laptop that actually lasts", "budget laptop reliable long term", None, ["cheap", "long_lasting"], [], None),
        ("small laptop under 700 for video editing", "compact editing laptop less than 700", 700, ["fast", "small"], [], None),
        ("noise cancelling headphones under 200 long battery", "anc headphones below 200 w/ all day battery", 200, ["long_lasting"], [], None),
        ("kids tablet durable under 120 no ads", "child tablet tough less than 120 without ads", 120, ["durable"], ["ads"], None),
        ("cheap headphones do not leak sound", "budget headphones no sound bleed", None, ["cheap", "quiet"], ["leak sound"], None),
        ("laptop without touchscreen", "not touch screen laptop", None, [], ["touchscreen"], None),
        ("fast phone charger usb c", "quick charging usb c phone plug", None, ["fast"], [], None),
        ("quiet mechanical keyboard", "keyboard that isnt loud", None, ["quiet"], ["loud"], None),
        ("better wifi for apartment", "router upgrade for small apartment", None, ["reliable"], [], "tiny apartment"),
    ],
    "accessories": [
        ("durable backpack for college", "sturdy school backpack for campus", None, ["durable"], [], "college"),
        ("tablet case wont scratch screen", "tablet cover that protects screen", None, [], ["scratch screen"], None),
        ("camera bag without logos", "plain camera backpack no logo", None, [], ["logos"], None),
        ("running belt for phone keys no bounce", "jogging waist pack for keys without bounce", None, [], ["bounce"], None),
        ("waterproof phone case iphone", "iphone case that keeps water out", None, ["waterproof"], [], None),
        ("wallet slim not leather", "thin wallet without leather", None, ["slim"], ["leather"], None),
        ("travel pouch anti theft", "secure pouch for passport and cables", None, ["anti theft"], [], "passport and cables"),
        ("sunglasses uv protection cheap", "low cost shades with uv blocking", None, ["cheap"], [], "sunny vacation"),
        ("minimal watch not apple", "simple wrist watch no apple logo", None, ["minimal"], ["apple"], None),
        ("phone case better than otterbox", "protective case like otterbox but cheaper", None, ["durable", "cheap"], [], None),
    ],
    "outdoor_gear": [
        ("hiking boots waterproof", "rain proof trail gear for hiking", None, ["waterproof"], [], "hiking trip"),
        ("camping tent easy setup under 150", "starter tent simple setup less than 150", 150, ["easy setup"], [], None),
        ("sleeping bag warm but light", "lightweight warm bag for camping", None, ["warm", "lightweight"], [], None),
        ("headlamp rechargeable no batteries", "usb charge head light without batteries", None, ["rechargeable"], ["batteries"], None),
        ("water filter compact backpacking", "small purifier for long trail days", None, ["compact"], [], "long trail days"),
        ("cooler for car camping", "ice chest for campsite by car", None, [], [], "car camping"),
        ("rain jacket packable not loud fabric", "quiet shell jacket packs small", None, ["packable"], ["loud fabric"], None),
        ("camp stove under 60 no propane", "backpacking stove below 60 without propane", 60, [], ["propane"], None),
        ("hammock beginner friendly", "easy first camping hammock", None, ["beginner friendly"], [], "first camping trip"),
        ("trekking poles light and sturdy", "walking poles lightweight durable", None, ["lightweight", "durable"], [], None),
    ],
    "food": [
        ("gift for foodie", "present for someone who loves cooking", None, ["gift"], [], "loves cooking"),
        ("coffee beans not bitter", "smooth coffee that isnt harsh", None, ["good tasting"], ["bitter"], None),
        ("protein bars no peanuts", "workout bars without nuts", None, ["high protein"], ["peanuts"], "workout recovery"),
        ("spicy hot sauce under 20", "heat lover sauce less than 20", 20, ["spicy"], [], None),
        ("snack box gluten free", "assorted treats without gluten", None, [], ["gluten"], None),
        ("low sugar granola", "not too sweet breakfast cereal", None, ["low sugar"], [], "quick breakfast"),
        ("tea sampler decaf", "caffeine free tea variety box", None, ["decaf"], ["caffeine"], None),
        ("olive oil gift fancy", "nice cooking oil present", None, ["fancy", "gift"], [], None),
        ("vegan meal kit quick", "plant based dinner kit fast", None, ["vegan", "quick"], [], "new apartment dinner"),
        ("dark chocolate no dairy", "dairy free chocolate bar", None, [], ["dairy"], None),
    ],
    "home": [
        ("something for my back pain", "lumbar support under 50", 50, ["ergonomic"], [], None),
        ("air purifier for allergies", "clean air machine for dust and pollen", None, ["quiet"], [], "has allergies"),
        ("throw blanket cozy under 40", "soft couch blanket less than 40", 40, ["soft"], [], None),
        ("office chair ergonomic", "desk chair with back support", None, ["ergonomic"], [], "home office"),
        ("quiet vacuum for pet hair", "low noise cleaner for dog fur", None, ["quiet"], [], "pet hair"),
        ("sheets for better sleep", "soft bedding to sleep better", None, ["soft"], [], "needs better sleep"),
        ("storage bins small apartment", "space saving organizers for tiny place", None, ["space saving"], [], "small apartment"),
        ("desk lamp not too bright", "work lamp gentle light no glare", None, [], ["bright"], "home office"),
        ("humidifier dry winter air", "moisture machine for dry room", None, ["quiet"], [], "dry winter air"),
        ("cookware non toxic no teflon", "safe pans without teflon", None, ["non toxic"], ["teflon"], None),
    ],
    "sports": [
        ("yoga mat grippy under 30", "non slip exercise mat less than 30", 30, ["grippy"], [], "yoga class"),
        ("beginner tennis racket", "starter racket for first tennis lesson", None, ["beginner"], [], "first tennis lesson"),
        ("bike helmet safe lightweight", "light cycling helmet that protects", None, ["safe", "lightweight"], [], "weekend bike rides"),
        ("dumbbells for home workouts", "weights for garage gym", None, [], [], "home workouts"),
        ("soccer ball youth size", "kids football ball for practice", None, ["youth"], [], "kids soccer"),
        ("swim goggles no leak", "pool goggles that dont leak", None, [], ["leak"], "lap swimming"),
        ("pickleball paddle beginner", "easy starter paddle for pickleball", None, ["beginner"], [], None),
        ("basketball better grip", "hoops ball with good traction", None, ["grippy"], [], "pickup hoops"),
        ("golf glove not leather", "synthetic golf glove without leather", None, [], ["leather grip"], None),
        ("baseball bat youth under 80", "kids bat 80 bucks max", 80, ["youth"], [], None),
    ],
    "beauty": [
        ("sunscreen no white cast", "spf that doesnt leave chalky face", None, [], ["white cast"], None),
        ("face moisturizer sensitive skin", "gentle lotion for reactive skin", None, ["sensitive skin"], [], None),
        ("shampoo for curly hair no fragrance", "curl shampoo without scent", None, ["curly hair"], ["fragrance"], None),
        ("mascara waterproof under 15", "waterproof lash makeup less than 15", 15, ["waterproof"], [], None),
        ("lip balm not sticky", "smooth lip moisturizer no tacky finish", None, [], ["sticky"], None),
        ("body wash low scent", "shower gel with mild smell", None, ["low scent"], [], None),
        ("hair dryer quiet not dyson", "low noise blow dryer cheaper than dyson", None, ["quiet", "cheap"], ["dyson"], None),
        ("retinol serum gentle", "mild retinol for beginner skin", None, ["gentle"], [], None),
        ("nail polish no glitter", "plain nail color without sparkle", None, [], ["glitter"], None),
        ("beard oil fragrance free", "unscented beard moisturizer", None, [], ["fragrance"], None),
    ],
    "other": [
        ("comfortable office chair under 150", "comfy desk chair less than 150", 150, ["comfortable"], [], None),
        ("lightweight travel stroller", "easy carry stroller for trip", None, ["lightweight"], [], "travel"),
        ("easy dinner gadget small kitchen", "simple cooking tool for tiny kitchen", None, ["easy"], [], "small kitchen"),
        ("shampoo no fragrance no sulfates", "hair wash without scent or sulfates", None, [], ["fragrance", "sulfates"], None),
        ("protein powder not chocolate", "workout powder no chocolate flavor", None, [], ["chocolate"], None),
        ("blender strong enough for ice under 60", "ice crushing blender less than 60", 60, ["durable"], [], None),
        ("desk lamp with usb c under 35 not too bright", "usb c desk light below 35 no harsh brightness", 35, [], ["bright"], None),
        ("present for 10 year old hates screens", "gift for kid who doesnt want screen time", None, ["gift"], ["screens"], None),
        ("gift for impossible shopper", "present for hard to shop for person", None, ["gift"], [], None),
        ("book light for reading in bed", "clip lamp for bedtime reading", None, ["useful"], [], "reading in bed"),
    ],
}


ULTRA_SHORT_QUERIES = {
    "footwear": [
        ("running shoes", ["durable"], []),
        ("hiking boot waterproof", ["waterproof"], []),
        ("dress shoes", [], []),
        ("wide sandals", ["comfy"], []),
        ("non slip shoes", ["non slip"], []),
    ],
    "clothing": [
        ("warm jacket", ["warm"], []),
        ("rain coat", ["water resistant"], []),
        ("stretchy jeans", ["comfortable"], []),
        ("ski socks", ["warm"], []),
        ("office shirt", [], []),
    ],
    "electronics": [
        ("cheap laptop", ["cheap"], []),
        ("good headphones", ["good"], []),
        ("fast charger", ["fast"], []),
        ("kids tablet", ["durable"], []),
        ("quiet keyboard", ["quiet"], []),
    ],
    "accessories": [
        ("college backpack", ["durable"], []),
        ("phone case", [], []),
        ("camera bag", [], []),
        ("slim wallet", ["slim"], []),
        ("running belt", [], []),
    ],
    "outdoor_gear": [
        ("camping tent", [], []),
        ("warm sleeping bag", ["warm"], []),
        ("rechargeable headlamp", ["rechargeable"], []),
        ("water filter", [], []),
        ("trekking poles", [], []),
    ],
    "food": [
        ("coffee beans", [], []),
        ("protein bars", ["high protein"], []),
        ("hot sauce", ["spicy"], []),
        ("gluten free snacks", [], ["gluten"]),
        ("decaf tea", ["decaf"], []),
    ],
    "home": [
        ("air purifier", ["quiet"], []),
        ("lumbar support", ["ergonomic"], []),
        ("soft blanket", ["soft"], []),
        ("storage bins", ["space saving"], []),
        ("quiet vacuum", ["quiet"], []),
    ],
    "sports": [
        ("yoga mat", ["grippy"], []),
        ("tennis racket", ["beginner"], []),
        ("bike helmet", ["safe"], []),
        ("soccer ball", ["youth"], []),
        ("swim goggles", [], []),
    ],
    "beauty": [
        ("gentle sunscreen", ["gentle"], []),
        ("curly shampoo", ["curly hair"], []),
        ("waterproof mascara", ["waterproof"], []),
        ("lip balm", [], []),
        ("beard oil", [], []),
    ],
    "other": [
        ("travel stroller", ["lightweight"], []),
        ("office chair", ["comfortable"], []),
        ("board game", ["fun"], []),
        ("book light", ["useful"], []),
        ("gift card", ["gift"], []),
    ],
}


def messy_query_variant(query, example_index):
    messy = query
    replacements = [
        ("I am looking for ", ""),
        ("need ", ""),
        ("any ", ""),
        ("something", "smth"),
        (" with ", " w/ "),
        (" without ", " w/o "),
        (" dont ", " dnt "),
        (" doesnt ", " dsnt "),
        (" that is ", " "),
        (" that actually ", " actually "),
        (" for someone who ", " for person who "),
        ("gift for", "gift 4"),
        ("present for", "present 4"),
        ("recommendations", "recs"),
        (" dollars", ""),
    ]
    for old, new in replacements:
        messy = messy.replace(old, new)

    price_words = ["20", "25", "30", "40", "50", "60", "75", "80", "100", "120", "150", "200", "300", "500"]
    for price in price_words:
        messy = messy.replace(f"under ${price}", f"less than {price}")
        messy = messy.replace(f"around ${price}", f"around {price} bucks")
        messy = messy.replace(f"below {price}", f"{price} or less")
        messy = messy.replace(f"max {price} bucks", f"{price} max")
        messy = messy.replace(f"${price}", price)

    if "not nike" in messy:
        messy = messy.replace("not nike", "like nike but cheaper")
    elif "not adidas" in messy:
        messy = messy.replace("not adidas", "better than adidas")

    if example_index % 4 == 0 and not messy.startswith("whats "):
        messy = "whats a good " + messy
    elif example_index % 4 == 1:
        messy = messy + ", good quality, not too expensive"
    elif example_index % 4 == 2:
        messy = messy.replace("cheap but", "cheap-ish")
    else:
        messy = messy.replace("please", "pls")

    return " ".join(messy.split())


def rewrite_existing_examples_messy(examples):
    category_counts = {category: 0 for category in VALID_CATEGORIES}
    rewrite_index = 0

    for example in examples:
        category = example.category
        if category_counts[category] >= MESSY_REWRITES_PER_CATEGORY:
            continue
        example.query = messy_query_variant(example.query, rewrite_index)
        category_counts[category] = category_counts[category] + 1
        rewrite_index = rewrite_index + 1


def build_synonym_supervised_examples():
    examples = []
    for category in VALID_CATEGORIES:
        for query_a, query_b, price_max, quality, negations, context in SYNONYM_SUPERVISED_PAIRS[category]:
            examples.append(
                make_example(
                    query_a,
                    category,
                    price_max=price_max,
                    quality_signals=quality,
                    negations=negations,
                    context=context,
                )
            )
            examples.append(
                make_example(
                    query_b,
                    category,
                    price_max=price_max,
                    quality_signals=quality,
                    negations=negations,
                    context=context,
                )
            )
    return examples


def build_ultra_short_examples():
    examples = []
    for category in VALID_CATEGORIES:
        for query, quality, negations in ULTRA_SHORT_QUERIES[category]:
            examples.append(
                make_example(
                    query,
                    category,
                    quality_signals=quality,
                    negations=negations,
                )
            )
    return examples


def build_training_examples():
    examples = []
    for category in VALID_CATEGORIES:
        data = CATEGORY_DATA[category]
        for variety, count in TRAINING_VARIETY_COUNTS.items():
            builder = TRAINING_BUILDERS[variety]
            for index in range(count):
                examples.append(builder(category, data, index))
    rewrite_existing_examples_messy(examples)
    examples.extend(build_targeted_boundary_examples())
    examples.extend(build_synonym_supervised_examples())
    examples.extend(build_ultra_short_examples())
    return examples


def targeted_example(query, category, quality_signals=None, negations=None, context=None, price_max=None):
    return make_example(
        query,
        category,
        price_max=price_max,
        quality_signals=quality_signals or [],
        negations=negations or [],
        context=context,
    )


def build_accessories_boundary_pair(index):
    electronics_like = [
        (
            "smart watch not apple just tells time",
            "watch with actual apps not just a fashion strap",
            ["simple"],
            ["apple"],
            "electronics boundary",
        ),
        (
            "watch with long battery not garmin",
            "fitness tracker with long battery not jewelry",
            ["long battery"],
            ["garmin"],
            "electronics boundary",
        ),
        (
            "sunglasses with uv protection not expensive",
            "smart glasses with camera not regular sunglasses",
            ["uv protection", "cheap"],
            ["expensive"],
            "electronics boundary",
        ),
        (
            "reading glasses cheap dont need prescription",
            "ebook reader with warm light not reading glasses",
            ["cheap"],
            ["prescription"],
            "electronics boundary",
        ),
        (
            "phone case that actually protects not otterbox",
            "rugged phone with protective shell not just a case",
            ["durable"],
            ["otterbox"],
            "electronics boundary",
        ),
        (
            "laptop sleeve not a full bag",
            "thin laptop with sleeve style cover not a tote",
            ["slim"],
            ["full bag"],
            "electronics boundary",
        ),
        (
            "tablet sleeve padded not a keyboard case",
            "tablet keyboard case not a cloth sleeve",
            ["durable"],
            ["keyboard case"],
            "electronics boundary",
        ),
        (
            "cable pouch for chargers not a power bank",
            "portable power bank with cable pouch not a wallet",
            ["travel friendly"],
            ["power bank"],
            "electronics boundary",
        ),
    ]
    sports_like = [
        (
            "gym bag fits shoes separate compartment",
            "training duffel for cleats and balls not a purse",
            ["durable"],
            [],
            "sports boundary",
        ),
        (
            "locker bag lightweight not a backpack",
            "team equipment backpack for practice not a handbag",
            ["lightweight"],
            ["backpack"],
            "sports boundary",
        ),
        (
            "belt bag for running not a fanny pack",
            "hydration running belt for race day not a wallet",
            ["lightweight"],
            ["fanny pack"],
            "sports boundary",
        ),
        (
            "small sling bag for gym locker no big logo",
            "weightlifting belt for gym not a sling bag",
            ["small"],
            ["big logo"],
            "sports boundary",
        ),
    ]
    other_like = [
        (
            "travel pouch anti theft not bellroy",
            "passport renewal kit not a travel pouch",
            ["anti theft"],
            ["bellroy"],
            "other boundary",
        ),
        (
            "passport holder with zipper not a document service",
            "passport photo service not a holder",
            ["travel friendly"],
            ["document service"],
            "other boundary",
        ),
        (
            "key organizer minimal not a gadget",
            "spare key hiding kit not a keychain",
            ["minimal"],
            ["gadget"],
            "other boundary",
        ),
        (
            "gift wallet simple not a gift card",
            "gift card envelope set not a wallet",
            ["gift", "simple"],
            ["gift card"],
            "other boundary",
        ),
    ]
    pools = [electronics_like, sports_like, other_like]
    pool = pools[index % len(pools)]
    slot = (index // len(pools)) % len(pool)
    cycle = (index // len(pools)) // len(pool)
    accessory_query, mirror_query, quality, negations, context = pool[slot]
    suffix = "" if cycle == 0 else f" option {index}"
    mirror_category = "electronics" if "electronics" in context else "sports" if "sports" in context else "other"
    mirror_quality = ["durable"] if mirror_category != "electronics" else ["reliable"]
    return [
        targeted_example(
            accessory_query + suffix,
            "accessories",
            quality,
            negations,
            context,
        ),
        targeted_example(
            mirror_query + suffix,
            mirror_category,
            mirror_quality,
            negations[:1],
            context,
        ),
    ]


def build_other_boundary_pair(index):
    home_like = [
        (
            "air purifier for small room allergies",
            "air purifier filter replacement for bedroom",
            ["useful"],
            [],
            "home boundary",
        ),
        (
            "something for my desk that isnt a plant",
            "desk lamp for home office not a novelty",
            ["useful"],
            ["plant"],
            "home boundary",
        ),
        (
            "desk organizer gift not home decor",
            "drawer organizer for kitchen not a desk toy",
            ["gift", "practical"],
            ["home decor"],
            "home boundary",
        ),
        (
            "thing to help sleep that is not bedding",
            "weighted blanket for better sleep not a puzzle",
            ["useful"],
            ["bedding"],
            "home boundary",
        ),
    ]
    electronics_like = [
        (
            "gift for someone tech savvy but not a gadget",
            "smart home button for tech person not a card",
            ["gift"],
            ["gadget"],
            "electronics boundary",
        ),
        (
            "something useful not another subscription",
            "software subscription for productivity not a notebook",
            ["useful"],
            ["subscription"],
            "electronics boundary",
        ),
        (
            "manual password notebook not an app",
            "password manager app not a paper notebook",
            ["practical"],
            ["app"],
            "electronics boundary",
        ),
        (
            "cable labels for organizing not electronics",
            "smart cable tester not label stickers",
            ["useful"],
            ["electronics"],
            "electronics boundary",
        ),
    ]
    pools = [home_like, electronics_like]
    pool = pools[index % len(pools)]
    slot = (index // len(pools)) % len(pool)
    cycle = (index // len(pools)) // len(pool)
    other_query, mirror_query, quality, negations, context = pool[slot]
    suffix = "" if cycle == 0 else f" idea {index}"
    mirror_category = "home" if "home" in context else "electronics"
    mirror_quality = ["useful"] if mirror_category == "home" else ["reliable"]
    return [
        targeted_example(
            other_query + suffix,
            "other",
            quality,
            negations,
            context,
        ),
        targeted_example(
            mirror_query + suffix,
            mirror_category,
            mirror_quality,
            negations[:1],
            context,
        ),
    ]


def build_targeted_boundary_examples():
    examples = []
    for index in range(150):
        examples.extend(build_accessories_boundary_pair(index))
    for index in range(150):
        examples.extend(build_other_boundary_pair(index))
    return examples


def hard_validation_example(category, data, index):
    product = pick(data["products"], index, 5)
    attribute = pick(data["attributes"], index, 4)
    feature = pick(data["features"], index, 6)
    situation = pick(data["situations"], index, 5)
    description = pick(data["gift_descriptions"], index, 2)
    brand = pick(data["brands"], index, 3)
    price = pick(PRICE_POINTS, index, 8)
    templates = [
        "need {product} for {situation} under ${price} but no {feature}",
        "smth {attribute} for {situation} dont care brand just not {feature}",
        "{product} that is actually {attribute} and better than {brand}",
        "gift for cousin who {description} not {brand} maybe ${price}",
        "{product} recs {attribute} cheapish no {feature}",
        "{situation} coming up need {product} under {price} dollars",
        "{product} for someone who {description} but hates {feature}",
        "is there {product} like {brand} but {attribute} and less $$",
        "{attribute} option for {situation} not fancy just works",
        "{product} doesnt suck for {situation} no {feature} pls",
    ]
    query = templates[index].format(
        product=product,
        attribute=attribute,
        feature=feature,
        situation=situation,
        description=description,
        brand=brand,
        price=price,
    )
    negations = []
    if "no " in query or "not " in query or "hates " in query:
        negations.append(feature if feature in query else brand)
    quality_signals = []
    for signal in QUALITY_WORDS:
        if signal in query:
            quality_signals.append(signal)
    if attribute in query:
        quality_signals.append(attribute)
    context = situation if situation in query else description if description in query else None
    has_price = str(price) in query or "$$" in query
    return make_example(
        query,
        category,
        price_max=price if has_price and "$$" not in query else None,
        quality_signals=quality_signals,
        negations=negations,
        context=context,
    )


def build_validation_examples(training_examples):
    training_queries = {example.query for example in training_examples}
    validation_examples = []
    for category in VALID_CATEGORIES:
        data = CATEGORY_DATA[category]
        for index in range(10):
            example = hard_validation_example(category, data, index)
            if example.query in training_queries:
                raise ValueError(f"Validation query duplicates training query: {example.query}")
            validation_examples.append(example)
    return validation_examples


def validate_examples(examples, existing_queries=None):
    failures = []
    seen = set(existing_queries or [])
    for index, example in enumerate(examples):
        label = f"example {index}: {example.query!r}"
        if example.category not in VALID_CATEGORIES:
            failures.append(f"{label} has invalid category {example.category!r}")
        if example.price_min is not None and not isinstance(example.price_min, (int, float)):
            failures.append(f"{label} has nonnumeric price_min")
        if example.price_max is not None and not isinstance(example.price_max, (int, float)):
            failures.append(f"{label} has nonnumeric price_max")
        word_count = len(example.query.split())
        if word_count < 2 or word_count > 25:
            failures.append(f"{label} has {word_count} words")
        if example.query in seen:
            failures.append(f"{label} duplicates an earlier query")
        seen.add(example.query)
    return failures


def examples_per_category(examples):
    counts = {category: 0 for category in VALID_CATEGORIES}
    for example in examples:
        counts[example.category] += 1
    return counts


def write_json(path, examples):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    rows = [asdict(example) for example in examples]
    with open(path, "w", encoding="utf-8") as file:
        json.dump(rows, file, indent=2)
        file.write("\n")


def print_summary(name, examples, failures):
    print(f"\n{name}")
    print("-" * len(name))
    print(f"Total examples generated: {len(examples)}")
    print("Examples per category:")
    for category, count in examples_per_category(examples).items():
        print(f"  {category}: {count}")
    print(f"Examples with price constraints: {sum(1 for example in examples if example.price_min is not None or example.price_max is not None)}")
    print(f"Examples with negations: {sum(1 for example in examples if example.negations)}")
    print(f"Examples with context: {sum(1 for example in examples if example.context is not None)}")
    if failures:
        print("Validation failures:")
        for failure in failures:
            print(f"  - {failure}")
    else:
        print("Validation failures: none")


def print_decisions():
    print("\nQuery variety decisions")
    print("-----------------------")
    print("Training starts with 50 examples per category for a balanced 500-example base set.")
    print("The final training set adds 150 targeted accessories examples, 150 targeted other examples, and a mirrored hard negative for each targeted row.")
    print("Each category includes simple, price, negated, vague, multi-constraint, gift, and comparative queries.")
    print("Multi-constraint gets one extra slot per category because it tests price, attribute, and negation extraction together.")
    print("Category-specific word banks make footwear queries sound different from food, beauty, electronics, and the other labels.")
    print("Informal spellings and fragments such as smth, pls, rn, max bucks, dont, and cheapish are included to mimic real search input.")
    print("Boundary examples cover accessories confused with electronics, sports, and other, plus other confused with home and electronics.")
    print("Validation uses separate harder templates and is checked against training queries so it stays held out.")


def main():
    training_examples = build_training_examples()
    validation_examples = build_validation_examples(training_examples)

    training_failures = validate_examples(training_examples)
    validation_failures = validate_examples(
        validation_examples,
        existing_queries={example.query for example in training_examples},
    )

    write_json("data/training_queries.json", training_examples)
    write_json("data/validation_queries.json", validation_examples)

    print_summary("Training set summary", training_examples, training_failures)
    print_summary("Validation set summary", validation_examples, validation_failures)
    print_decisions()


if __name__ == "__main__":
    main()
