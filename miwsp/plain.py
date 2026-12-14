"""Held independent continuations and closed-answer prompts. No model calls."""

from wsp.probe import Case
from wsp.synthetic import msg

# Teacher-forced continuations for distribution drift. The prefix is the
# unchanged Qwen non-thinking chat template with an empty tool list.
PASSAGES = [
    (
        "language",
        "Could you explain what a homophone is with one example?",
        "A homophone is a word that sounds like another word with a different meaning. For example, a pair of shoes and a pear on a plate sound alike.",
    ),
    (
        "repair",
        "My wooden table wobbles. How can I tell why?",
        "Set the table on a flat surface. Press gently on each corner and watch which leg rises. A loose joint or a slightly shorter leg may be responsible.",
    ),
    (
        "walk",
        "Write a paragraph about the evening ferry.",
        "The wind lifted the corners of our tickets as the ferry left the dock. Sunlight on the water broke into a thousand moving pieces.",
    ),
    (
        "puzzle",
        "Why does a mirror appear to reverse left and right?",
        "A flat mirror reverses the direction perpendicular to its surface. The impression of a left-right swap comes from imagining yourself turned around to face the same way as your reflection.",
    ),
    (
        "explain",
        "What is a cache in computing?",
        "A cache holds copies of information that a program expects to need again. It can save time when the same data would otherwise have to be fetched repeatedly.",
    ),
    (
        "count",
        "How many times does the letter t appear in the word butter?",
        "The word butter contains the letter t twice.",
    ),
    (
        "code",
        "Show an example of iterating over keys and values in Python.",
        "You can use the items method of a dictionary.\n\n```python\nfor key, value in counts.items():\n    print(key, value)\n```",
    ),
    (
        "code",
        "Give a simple JavaScript function that adds two numbers.",
        "function add(a, b) {\n  return a + b;\n}",
    ),
    (
        "logic",
        "The rule says to bring a coat only if it rains. It is sunny and dry. What should I do?",
        "Under that rule, you should leave the coat at home.",
    ),
    (
        "translate",
        "Translate into Spanish. I will wait until the morning.",
        "Esperaré hasta la mañana.",
    ),
    (
        "questions",
        "I want to make a playlist for a long train ride.",
        "What kind of music do you like, and how long is the journey? I can help you plan a mix for different parts of the trip.",
    ),
    (
        "planning",
        "Name three ways to reuse a clean glass jar.",
        "Use it to store dried beans, grow a cutting in water, or organize small stationery supplies.",
    ),
    (
        "json",
        "Write an example JSON array with two objects, each with fields key and value.",
        '[{"key":"one","value":1},{"key":"two","value":2}]',
    ),
    (
        "writing",
        "Suggest a short thank-you note for the neighbor who watered my plants.",
        "Thanks for taking care of the plants while I was away. The basil looks better than ever, and I really appreciate your help.",
    ),
    (
        "compare",
        "How do a teaspoon and a tablespoon compare?",
        "In common US kitchen measurements, one tablespoon equals three teaspoons.",
    ),
    (
        "math",
        "Reason aloud about the sum of the first four odd positive integers.",
        "The first four positive odd numbers are 1, 3, 5, and 7. Adding them gives 16, which is also the square of 4.",
    ),
    (
        "language",
        "A name for the smell of rain on soil?",
        "Petrichor is the earthy smell that can arise when rain falls on dry ground.",
    ),
    (
        "chinese",
        "解释一下什么是回文。",
        "回文是正着读、倒着读都一样的字词或句子。例如，“上海自来水来自海上”就是一句回文。",
    ),
    (
        "chinese",
        "我下周要在读书会上分享一本书，该怎么准备？",
        "先挑出一两个你最想讨论的问题，再选几段原文支持你的看法。留一点时间听听其他人的不同理解。",
    ),
    (
        "chinese",
        "请续写。电车停在了桥头。",
        "我从车窗往外看，一个戴草帽的小孩举着风车，从桥的另一边跑过来。",
    ),
    (
        "french",
        "Comment expliquer une éclipse de Lune en une phrase ?",
        "Une éclipse de Lune se produit quand la Lune traverse l’ombre de la Terre.",
    ),
    (
        "spanish",
        "Escribe una frase sobre un árbol de limón.",
        "A la sombra del limonero descansaba un gato blanco.",
    ),
    (
        "german",
        "Was bedeutet die Farbe Grün in einer Ampel?",
        "Grün bedeutet, dass der Verkehr in der entsprechenden Richtung freigegeben ist.",
    ),
    (
        "japanese",
        "秋の午後の風景を短く描写してください。",
        "窓の向こうで赤い葉が風に揺れ、細い道に長い影が伸びていました。",
    ),
]

# Exact answers only. Optional wrapping or explanation counts as different.
SHORT = [
    ("arith", "Reply with the numeral only. What is 17 plus 48?", "65"),
    ("arith", "Only the result please. 541 minus 98 equals", "443"),
    ("arith", "What is one quarter of 320? Answer with digits only.", "80"),
    ("arith", "Evaluate 14 times 13. Just the number.", "182"),
    ("text", "Return just the word candle in uppercase.", "CANDLE"),
    ("text", "Return exactly the five letters in the word tiger, reversed.", "regit"),
    (
        "text",
        "Which comes first alphabetically, east or west? Return only the word.",
        "east",
    ),
    ("text", "Read the list cedar, pine, fir. Output only the second item.", "pine"),
    (
        "json",
        "Write a compact JSON array of the numbers 9, 4 and 7 in ascending order. No spaces or Markdown.",
        "[4,7,9]",
    ),
    (
        "json",
        "Return the compact JSON object with a single property seen whose value is false. No spaces or Markdown.",
        '{"seen":false}',
    ),
    (
        "json",
        'In {"x":3,"z":1}, which key has the smaller value? Output the key with no quotation marks.',
        "z",
    ),
    ("json", "What is the length of [1, [1, 2], 3]? Just the number.", "3"),
    (
        "logic",
        "Answer with either yes or no in lowercase. Is a triangle a polygon?",
        "yes",
    ),
    (
        "logic",
        "If the signal is yellow, write stop. Otherwise write go. The signal is violet. Output only the chosen word.",
        "go",
    ),
    (
        "logic",
        "Write left unless the value equals 9. If it is 9, write right. The value is 9. Return just one word.",
        "right",
    ),
    (
        "logic",
        "The order is Robin, Jo, Lee. Who comes immediately before Lee? Name only.",
        "Jo",
    ),
    ("multilingual", "只输出计算结果。十二乘以十一是多少？", "132"),
    ("multilingual", "把“你好”里的两个字对调，只输出对调结果。", "好你"),
    ("multilingual", "只写一个数字。一星期有几天？", "7"),
    ("multilingual", "Escribe la palabra sol en mayúsculas. Solo la palabra.", "SOL"),
    (
        "multilingual",
        "Quel est le résultat de 10 + 4 ? Réponds par un nombre uniquement.",
        "14",
    ),
    ("code", "What is the value of len('sunset') in Python? Number only.", "6"),
    ("code", "In Python, evaluate 19 // 4. Output the number alone.", "4"),
    (
        "code",
        "What does print('go' * 3) display in Python? Give the output only.",
        "gogogo",
    ),
]


def tasks():
    return [
        Case(f"plain_{j}", kind, [msg(q)], [], [], kind)
        for j, (kind, q, a) in enumerate(SHORT)
    ]
