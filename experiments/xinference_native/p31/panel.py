"""Fixed, previously unscreened prompts. Lock the complete list and search rule before sampling."""

import hashlib
import json

GROUPS = {
    "explain": [
        "Explain in detail how a mechanical clock keeps time to a curious teenager.",
        "Describe how a city can collect rainwater. Include five design tradeoffs.",
        "Explain why warm bread smells different from cold bread in several paragraphs.",
        "Write a short tutorial on how to draw a map of a neighborhood from memory.",
        "Describe in detail how the phases of the Moon would look from a garden over a month.",
        "Explain how a librarian can organize an archive of old postcards, step by step.",
        "Give a detailed comparison of wooden and metal musical instruments.",
        "Explain three reasons why a greenhouse might be warmer at night. Include examples.",
    ],
    "create": [
        "Write the first three paragraphs of a mystery set in an empty train museum.",
        "List eight unusual exhibits for a museum of everyday sounds. Explain every exhibit.",
        "Describe a lost city seen through the eyes of a painter in about 250 words.",
        "Write a dialogue of at least twelve lines between a baker and a time traveler.",
        "Invent five new board games that only require paper and buttons. Explain the rules.",
        "Describe a week in the life of a weather reporter on an imaginary planet.",
        "Write a short story about a message found inside a library book. Include two twists.",
        "Design a festival about shadows. Give a detailed schedule with eight activities.",
    ],
    "reason": [
        "A train covers 156 km in 2 hours and 90 km in 90 minutes. Derive its average speed for the whole trip in two ways and check it.",
        "Show two ways to find the sum of all multiples of 7 between 1 and 200. Explain the steps in detail.",
        "A box has four red, five green and six blue marbles. Draw two without replacement. Explain how to find the probability they match in two ways.",
        "A rectangle has area 180 and perimeter 54. Explain two ways to find its sides, then check both conditions.",
        "How many handshakes occur if each of 23 people shakes hands once with everyone else? Derive the result in two ways.",
        "Prove that the sum of two odd integers is even. Give an algebraic proof and a visual explanation with examples.",
        "A shop takes 20 percent off the price and later increases the sale price by 20 percent. Explain the net change with three numerical examples.",
        "Explain how to measure exactly four liters using an empty three-liter jug and a five-liter jug. Give a table of every step and verify it.",
    ],
    "zh": [
        "请详细说明海边和内陆的昼夜温差为什么不同，举三个具体例子。",
        "请设计一个校园旧书交换活动，列出八个具体的准备步骤，并解释各自的作用。",
        "一列火车先行驶三小时，每小时七十公里，随后两小时每小时九十公里。请用两种方法详细计算全程平均速度并解释区别。",
        "请写一篇三百字的童话，讲一把旧雨伞第一次遇见雪的故事。",
        "用几个生活中的例子详细解释，为什么把一张纸折叠之后可以承受更大的重量。",
        "请给初学者设计一周的素描练习计划，每天写明练习方法和检查标准。",
        "请详细比较在阳台种植薄荷和种植番茄需要的条件，分五个方面说明。",
        "请写一个发生在古代邮局的短故事，包含两位人物和一个出人意料的结局，约四百字。",
    ],
}

QUESTIONS = {
    f"{group}-{i:02}": q for group, items in GROUPS.items() for i, q in enumerate(items, 1)
}
CAP = 112
SEEDS = 6
PLAN = dict(
    questions=QUESTIONS,
    cap=CAP,
    widths=[1, 4],
    target_row=0,
    native="Xinference 5.1.0 BF16 Qwen3-0.6B; same prompt on all rows; temperature 0",
    eligible="Both length-capped; identical input IDs; first mismatch step 2..112 with differing historical KV",
    screen="4 to 1 at first mismatch, 87 P2 selectors, then bisect up to six smallest hit singles, left first, stop at first singleton",
    confirm="new process; at the same split repeat single word twice, self, undo, reverse; success requires matching raw scores and selected ID in both forward repeats; no change in self/undo",
    negative="keep all prompts, record no hit and non-replication; never replace a prompt",
)


def plan_hash():
    return hashlib.sha256(json.dumps(PLAN, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
