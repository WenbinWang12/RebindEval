"""Deterministic numerical parents for 16 GSM8K name-binding families.

Each family retains the official question text, names and arithmetic relations.
Generate a single pool before assigning training frequencies or swapping names.
"""

import random
import re


FAMILIES = (499, 632, 1007, 1178, 1640, 1707, 1941, 2383,
            2929, 3067, 3340, 3984, 4026, 4700, 4981, 6161)
NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def _draw(src, rng):
    """Choose integers in the order in which the question mentions them."""
    pick = rng.randint
    if src == 499:
        return (2 * pick(450, 1450),)
    if src == 632:
        return pick(10, 75), pick(140, 420)
    if src == 1007:
        hiro, factor = pick(4, 18), pick(2, 5)
        less = pick(2, min(18, (factor - 1) * hiro - 2))
        return less, factor, (factor + 1) * hiro - less
    if src == 1178:
        num, den = rng.choice(((1, 2), (2, 3), (3, 4), (2, 5), (3, 5), (4, 5)))
        deliveries = den * pick(60 // den, 125 // den)
        return 5 * pick(9, 24), deliveries, num, den
    if src == 1640:
        each, other = rng.sample(range(55, 221), 2)
        return 2 * each + other, each
    if src == 1707:
        more, kamari = pick(8, 52), pick(16, 117)
        return more, 2 * kamari + more
    if src == 1941:
        less, kayla = pick(10, 45), pick(21, 116)
        return less, kayla + less
    if src == 2383:
        return (4 * pick(4, 80),)
    if src == 2929:
        hermione, luna, celestia = rng.sample(range(8, 87), 3)
        return hermione + luna + celestia, hermione, luna
    if src == 3067:
        more, less = rng.sample(range(2, 21), 2)
        return more, less, pick(10, 46) + less, 3
    if src == 3340:
        sammy = pick(10, 39)
        return sammy, pick(3 * sammy, 7 * sammy - 3)
    if src == 3984:
        return 20 * pick(13, 46), 5 * pick(2, 8), 5 * pick(18, 60)
    if src == 4026:
        return pick(2, 20), pick(6, 32), pick(28, 98)
    if src == 4700:
        return pick(12, 55), pick(2, 16)
    if src == 4981:
        return 3 * pick(550, 1480), pick(90, 310), 2
    if src == 6161:
        terrence, more = pick(20, 60), pick(3, 19)
        emilee = rng.choice([n for n in range(12, 106) if n not in (terrence, terrence + more)])
        return 2 * terrence + more + emilee, more, terrence
    raise ValueError(f"Unknown family {src}")


def _solve(src, values):
    """Return the integer result and worked steps using the original names."""
    if src == 499:
        sal, = values
        santo = sal // 2
        return sal + santo, (
            f"Santo earned half as much as Salvadore, so Santo earned {sal} / 2 = ${santo}.",
            f"Together Salvadore and Santo earned {sal} + {santo} = ${sal + santo}.")
    if src == 632:
        extra, bom = values
        gwi = bom + extra
        yeon = 3 * gwi
        total = yeon + gwi + bom
        return total, (
            f"Gwi has {extra} more seeds than Bom, so Gwi has {bom} + {extra} = {gwi} seeds.",
            f"Yeon has 3 * {gwi} = {yeon} seeds.",
            f"Together they have {yeon} + {gwi} + {bom} = {total} seeds.")
    if src == 1007:
        less, factor, total = values
        restored = total + less
        hiro = restored // (factor + 1)
        return total - hiro, (
            f"Adding {less} kilometers to Rajesh's distance gives {factor} times Hiro's distance.",
            f"The adjusted total is {total} + {less} = {restored} kilometers.",
            f"Including Hiro's own share, this represents {factor} + 1 = {factor + 1} equal shares.",
            f"Hiro walked {restored} / {factor + 1} = {hiro} kilometers.",
            f"Rajesh walked {total} - {hiro} = {total - hiro} kilometers.")
    if src == 1178:
        rate, oula, num, den = values
        tona = oula * num // den
        extra = oula - tona
        return extra * rate, (
            f"Tona made {oula} * {num} / {den} = {tona} deliveries that month.",
            f"Oula made {oula} - {tona} = {extra} more deliveries than Tona.",
            f"At ${rate} per delivery, Oula earned {extra} * {rate} = ${extra * rate} more than Tona.")
    if src == 1640:
        total, each = values
        return total - 2 * each, (
            f"Taquon and Mack started with 2 * {each} = {2 * each} pieces of candy together.",
            f"Jafari started with {total} - {2 * each} = {total - 2 * each} pieces of candy.")
    if src == 1707:
        more, total = values
        same = total - more
        return same // 2, (
            f"Setting aside the extra toys Anais has leaves {total} - {more} = {same} toys.",
            f"That is twice the number in Kamari's box, so Kamari has {same} / 2 = {same // 2} toys.")
    if src == 1941:
        less, vika = values
        kayla = vika - less
        return 4 * kayla, (
            f"Kayla made ${less} less than Vika, so Kayla made {vika} - {less} = ${kayla}.",
            f"Saheed made four times as much as Kayla, or 4 * {kayla} = ${4 * kayla}.")
    if src == 2383:
        raquel, = values
        nataly = 3 * raquel
        tom = nataly // 4
        total = raquel + nataly + tom
        return total, (
            f"Nataly has three times as much as Raquel, or 3 * {raquel} = ${nataly}.",
            f"Tom has a quarter of Nataly's money, or {nataly} / 4 = ${tom}.",
            f"Together they have {tom} + {raquel} + {nataly} = ${total}.")
    if src == 2929:
        total, hermione, luna = values
        both = hermione + luna
        return total - both, (
            f"Hermione and Luna have {hermione} + {luna} = {both} badges together.",
            f"Celestia has the remaining {total} - {both} = {total - both} spelling badges.")
    if src == 3067:
        more, less, aiguo, _ = values
        vail = aiguo - less
        stefan = vail + more
        total = stefan + vail + aiguo
        return total, (
            f"Vail had {less} fewer seashells than Aiguo, or {aiguo} - {less} = {vail} seashells.",
            f"Stefan had {vail} + {more} = {stefan} seashells.",
            f"The three children had {stefan} + {vail} + {aiguo} = {total} seashells in total.")
    if src == 3340:
        sammy, opponent = values
        gab = 2 * sammy
        cher = 2 * gab
        team = sammy + gab + cher
        return team - opponent, (
            f"Gab scored 2 * {sammy} = {gab} points.",
            f"Cher scored 2 * {gab} = {cher} points.",
            f"The team scored {sammy} + {gab} + {cher} = {team} points.",
            f"They scored {team} - {opponent} = {team - opponent} more points than their opponent.")
    if src == 3984:
        judson, pct, more = values
        extra = judson * pct // 100
        kenny = judson + extra
        camilo = kenny + more
        total = judson + kenny + camilo
        return total, (
            f"Kenny contributed {pct}% more than Judson, an extra {judson} * {pct} / 100 = ${extra}.",
            f"Kenny contributed {judson} + {extra} = ${kenny}.",
            f"Camilo contributed {kenny} + {more} = ${camilo}.",
            f"Painting the house cost {judson} + {kenny} + {camilo} = ${total}.")
    if src == 4026:
        first, second, chiu = values
        phung = chiu + second
        ha = phung + first
        total = ha + phung + chiu
        return total, (
            f"Mr. Phung has {second} more silver dollars than Mr. Chiu, or {chiu} + {second} = {phung}.",
            f"Mr. Ha has {phung} + {first} = {ha} silver dollars.",
            f"Together they have {ha} + {phung} + {chiu} = {total} silver dollars.")
    if src == 4700:
        mckenna, more = values
        kenley = 2 * mckenna
        tenly = kenley + more
        total = mckenna + kenley + tenly
        return total, (
            f"Kenley has 2 * {mckenna} = {kenley} stuffed animals.",
            f"Tenly has {kenley} + {more} = {tenly} stuffed animals.",
            f"The three girls have {mckenna} + {kenley} + {tenly} = {total} stuffed animals in all.")
    if src == 4981:
        akeno, less, _ = values
        lev = akeno // 3
        ambrocio = lev - less
        both = lev + ambrocio
        return akeno - both, (
            f"Lev spent one third as much as Akeno, or {akeno} / 3 = ${lev}.",
            f"Ambrocio spent {lev} - {less} = ${ambrocio}.",
            f"Lev and Ambrocio spent {lev} + {ambrocio} = ${both} together.",
            f"Akeno spent {akeno} - {both} = ${akeno - both} more than the other two combined.")
    if src == 6161:
        total, more, terrence = values
        jermaine = terrence + more
        both = terrence + jermaine
        return total - both, (
            f"Jermaine earns ${more} more than Terrence, so Jermaine earns {terrence} + {more} = ${jermaine}.",
            f"Together they earn {jermaine} + {terrence} = ${both}.",
            f"Emilee earns {total} - {both} = ${total - both}.")
    raise ValueError(f"Unknown family {src}")


def parents(src, question, forbidden):
    """Produce 48 shuffled parents with distinct integer answers in this family."""
    if src not in FAMILIES:
        raise ValueError(f"Unknown family {src}")
    original = tuple(NUMBER.findall(question))
    blocked = set(forbidden) | {original}
    # Some dual questions omit the final count or the competitor's score.
    prefix = {ns for ns in blocked if len(ns) == len(original) - 1 and ns}
    used = set()
    for ns in blocked:
        if len(ns) == len(original) and all(x.isdigit() and int(x) > 0 for x in ns):
            used.add(_solve(src, tuple(map(int, ns)))[0])
    rng = random.Random(f"gsm8k-frequency-parents-v1-{src}")
    pool = []
    for _ in range(10000):
        values = _draw(src, rng)
        if len(values) != len(original):
            raise ValueError(f"Unexpected number of slots in family {src}")
        numbers = tuple(map(str, values))
        if numbers in blocked or numbers[:-1] in prefix:
            continue
        gold, lines = _solve(src, values)
        if gold in used:
            continue
        used.add(gold)
        it = iter(numbers)
        q = NUMBER.sub(lambda _: next(it), question)
        answer = "\n".join((*lines, f"#### {gold}"))
        pool.append((q, answer))
        if len(pool) == 48:
            # Randomize after deduplication so that later rows are not enriched
            # for rarely generated answers in the held-out split.
            rng.shuffle(pool)
            return pool
    raise ValueError(f"Could not generate 48 distinct answers for family {src}")
