"""Offline tutoring content used when the model is unavailable or rejected.

Everything here is pre-written, level-scoped and guardrail-compatible, so the
app stays fully usable (for Python) without an API key.
"""

from __future__ import annotations

import re
from typing import Optional

from .schemas import AnswerEvaluation, FollowUpExercise, MicroExample, TutorTurn

# Each family: concept, then per level (hint, question); level 4 adds a micro-example.
# "{where}" is replaced with "near line N" or "in your code".
_T: dict = {
    "indexing": {
        "concept": "list positions and loop limits",
        1: (
            "Look at the line {where} and at the loop that surrounds it. Focus on the exact number each element lookup receives while the loop runs.",
            "On the very last pass of that loop, which number does the lookup receive?",
        ),
        2: (
            "This is about list positions. A list with n items numbers its positions starting at 0, so there is a largest position that exists, and asking for anything beyond it fails.",
            "For your list, what is the largest position that exists, and how did you work it out?",
        ),
        3: (
            "Do a mini trace of the last pass of the loop: write down the value of the loop variable, then the value of the full expression inside the square brackets.",
            "On that last pass, is the number inside the square brackets a position that your list actually has?",
        ),
        4: (
            "Here is a small, unrelated example of how positions work. Read it, then compare it with what happens on the last pass of your loop.",
            "What differs between the largest position in the example and the position your loop asks for on its last pass?",
            MicroExample(
                code='fruits = ["fig", "plum", "pear"]\nprint(len(fruits))   # 3\nprint(fruits[2])     # "pear": the last element\nprint(fruits[3])     # IndexError: no such position',
                explanation="A list of 3 items has positions 0, 1 and 2. Asking for position 3 raises an IndexError because that position does not exist.",
            ),
        ),
    },
    "syntax": {
        "concept": "Python syntax rules",
        1: (
            "Python reports the problem near the line where it gave up, but the real cause may be on that line or just before it. Read that line slowly, token by token, as if you were the interpreter.",
            "What does Python expect to see next at the point where the line stops making sense?",
        ),
        2: (
            "Every Python statement has a required shape: some need specific punctuation, and brackets and quotes must come in matching pairs. Compare the flagged statement with a similar statement you know works.",
            "Which punctuation marks or paired symbols does that kind of statement require, and are all of them present and closed?",
        ),
        3: (
            "Count every opening bracket, parenthesis and quote on the flagged line and the line before it, and check exactly how the statement's first line ends.",
            "After counting, is any symbol opened but never closed, or is the end of the header line missing something?",
        ),
        4: (
            "Here is a small, unrelated example of a correctly shaped statement. Compare its shape with the statement Python flagged.",
            "How does the shape of your flagged statement differ from the shape of this example?",
            MicroExample(
                code='count = 3\nif count > 2:\n    print("big")',
                explanation="The first line of the if statement ends with a colon, and the indented line below belongs to it.",
            ),
        ),
    },
    "mutation": {
        "concept": "changing a list while looping over it",
        1: (
            "Look at everything that touches the same list inside the loop that starts {where}, not only at the loop header.",
            "Which lines inside the loop use the list that the loop is walking through?",
        ),
        2: (
            "A for loop walks through a list by position behind the scenes. If the list gets shorter or longer during the walk, the positions shift under the loop.",
            "When an item is taken out of the list in the middle of the walk, what happens to the item that came right after it?",
        ),
        3: (
            "Trace a short list of five items by hand: after every pass, write down the full contents of the list and the position the loop will look at next.",
            "Does every item get its turn to be examined, and if not, which ones are skipped and why?",
        ),
        4: (
            "Here is a small, unrelated example of what happens to the positions when a list changes during a loop. Compare its output with what you expected.",
            "Why does the example not end up with an empty list, and how does that relate to your loop?",
            MicroExample(
                code='queue = ["a", "b", "c", "d"]\nfor ticket in queue:\n    queue.remove(ticket)\nprint(queue)   # ["b", "d"]',
                explanation="After the first ticket is removed, the second one slides into position 0, but the loop moves on to position 1 and never looks at it.",
            ),
        ),
    },
    "default_arg": {
        "concept": "default argument values are created once",
        1: (
            "Call the function twice in a row the same way and compare the result of the first call with the result of the second. Pay attention to the function header {where}.",
            "What do you expect the second call to return, and what does it actually return?",
        ),
        2: (
            "A default value written in a function header is created one time, when the function is defined, not every time it is called. A container created that way is shared between calls.",
            "If a function stores something into a shared container, who else can see that change on the next call?",
        ),
        3: (
            "Trace two calls: after the first call finishes, write down what the default value now contains, then write down what it contains at the start of the second call.",
            "At the start of the second call, is the default value still the same empty container you started with?",
        ),
        4: (
            "Here is a small, unrelated example of state surviving between calls. Predict its output before you read the explanation.",
            "Which part of the example survives from one call to the next, and where in your function does something similar happen?",
            MicroExample(
                code='def tick(counts={}):\n    counts["n"] = counts.get("n", 0) + 1\n    return counts["n"]\n\nprint(tick(), tick())   # 1 2',
                explanation="The second call sees the dictionary left behind by the first call, so the count continues instead of restarting.",
            ),
        ),
    },
    "identity": {
        "concept": "equality versus identity",
        1: (
            "Compare how the condition {where} is written with how you would normally compare two values. Look closely at the operator.",
            "Which operator does that condition use to compare the two sides?",
        ),
        2: (
            "Python lets you ask two different questions about two values: are they equal, and are they the very same object in memory. The word is asks the second one.",
            "Which of those two questions did you mean to ask in this condition?",
        ),
        3: (
            "Try the same comparison in the interactive shell with values built in different ways, for example one typed directly and one produced by a calculation or by user input, and write down the answers.",
            "Do you get the same answer both times, and what does that tell you about what the operator checks?",
        ),
        4: (
            "Here is a small, unrelated example that asks both questions about the same pair of values.",
            "Which of the two printed answers matches the question your condition was meant to ask?",
            MicroExample(
                code="first = [1, 2]\nsecond = [1, 2]\nprint(first == second)   # True: same contents\nprint(first is second)   # False: two separate objects",
                explanation="Equal contents do not make two values the same object, so the two operators can disagree.",
            ),
        ),
    },
    "loop": {
        "concept": "loop conditions must eventually become false",
        1: (
            "Your program seems to keep running without finishing. Look at the loop {where} and at which variables its condition depends on.",
            "Which variables does the loop condition read?",
        ),
        2: (
            "A while loop only stops when its condition becomes false, so something inside the loop must keep moving the values the condition depends on toward that outcome.",
            "Which line inside the loop changes any variable that the condition reads?",
        ),
        3: (
            "Trace three passes by hand: write down the values of the variables from the condition at the start of each pass.",
            "After three passes, are those values getting closer to making the condition false?",
        ),
        4: (
            "Here is a small, unrelated loop that does finish. Trace it and note what makes it stop.",
            "What does the example do on every pass that your loop does not do?",
            MicroExample(
                code="level = 10\nwhile level > 0:\n    print(level)\n    level = level - 3",
                explanation="Each pass moves level toward 0, so the condition level > 0 eventually fails and the loop ends.",
            ),
        ),
    },
    "name": {
        "concept": "variable names and scope",
        1: (
            "Python cannot find a name it was asked to use {where}. Compare that name, letter by letter, with every place you create or define it.",
            "Where in your program is that name first given a value?",
        ),
        2: (
            "A variable only exists where it has been assigned, and variables created inside a function are not visible outside it. Spelling and capitalization must match exactly.",
            "Is the name created before this line runs, and is it created in a place this line can see?",
        ),
        3: (
            "Find the line that creates the name and the line that uses it. Note whether they are in the same function or at the same indentation level, and which one runs first.",
            "Which of the two lines runs first, and can the second one see what the first one created?",
        ),
        4: (
            "Here is a small, unrelated example of a name that exists in one place but not in another.",
            "Why can the first line of the example use its variable but the last line cannot, and how does that compare with your program?",
            MicroExample(
                code="def make_total():\n    subtotal = 5\n    return subtotal\n\nmake_total()\nprint(subtotal)   # NameError",
                explanation="The variable subtotal exists only while make_total runs, so code outside the function cannot see it.",
            ),
        ),
    },
    "key": {
        "concept": "dictionary keys and lookups",
        1: (
            "A dictionary lookup fails {where}. Print the exact keys the dictionary holds just before that line.",
            "Does the key that the line asks for appear in that list exactly as written?",
        ),
        2: (
            "Dictionary keys are matched exactly, including capitalization and spaces, and asking for a key that is absent raises a KeyError instead of quietly continuing.",
            "For which inputs could the key you ask for be missing?",
        ),
        3: (
            "Compare the key from the failing lookup with each stored key character by character.",
            "At which character do the failing key and the closest stored key first differ?",
        ),
        4: (
            "Here is a small, unrelated example of two ways to look up a key that may be missing.",
            "Which of the two lookups in the example behaves like yours, and what is different about the other one?",
            MicroExample(
                code='stock = {"pear": 4}\nprint(stock.get("Pear"))   # None: no such key, no crash\nprint(stock["Pear"])       # KeyError: keys match exactly',
                explanation="Square brackets demand the key exist, while get quietly returns a placeholder when it does not.",
            ),
        ),
    },
    "type": {
        "concept": "data types and operators",
        1: (
            "An operation was applied to values it does not accept {where}. Look at the two things being combined on that line.",
            "What type does each of the values on that line have?",
        ),
        2: (
            "Operators depend on type: text and numbers cannot always be mixed, and values from input arrive as text. Python does not guess a conversion for you.",
            "Where does each value on that line come from, and could any of them be text rather than a number?",
        ),
        3: (
            "Print the type of each value on the failing line using the built-in that reports types, and write the results next to the operator.",
            "Do the types you printed make sense for that operator?",
        ),
        4: (
            "Here is a small, unrelated example of mixing text and numbers.",
            "Which line of the example matches your situation, and what did the other line do differently before combining the values?",
            MicroExample(
                code='age = "12"\nprint(age + 1)         # TypeError: text plus number\nprint(int(age) + 1)    # 13: converted first',
                explanation="The first line mixes text with a number, while the second converts the text to a number before adding.",
            ),
        ),
    },
    "zero_div": {
        "concept": "safe division",
        1: (
            "The program stops during a division {where}. Look at what feeds the bottom part of that division.",
            "Which value is the divisor on that line, and where does it come from?",
        ),
        2: (
            "Dividing by zero is undefined, so Python raises an error. The divisor can become zero for inputs you did not picture, such as an empty collection.",
            "For which kinds of input could that divisor be zero?",
        ),
        3: (
            "Choose the smallest input you can think of, for example an empty list, and trace the divisor's value through your code.",
            "What value does the divisor have for that input, and what do you want the program to do in that situation?",
        ),
        4: (
            "Here is a small, unrelated example that checks something before dividing.",
            "What does the example check before it divides, and what would your program need to decide in the same situation?",
            MicroExample(
                code='scores = []\nif len(scores) > 0:\n    print(sum(scores) / len(scores))\nelse:\n    print("no scores yet")',
                explanation="The division only happens when the divisor is not zero; otherwise the program takes a different path.",
            ),
        ),
    },
    "attribute": {
        "concept": "objects, attributes and None",
        1: (
            "Python reports that a value does not have the attribute or method being used {where}. Look at the object on the left of the dot.",
            "What value does the thing on the left of the dot hold at that moment?",
        ),
        2: (
            "Methods exist only on certain types. A frequent surprise is the value None, which usually appears when a function does not return anything or a search finds nothing.",
            "Could that value be None here, and which earlier line produced it?",
        ),
        3: (
            "Print the value and its type just before the failing line, then follow it backwards to the line where it was created.",
            "What does that earlier line actually hand back?",
        ),
        4: (
            "Here is a small, unrelated example of a function that hands back None.",
            "Which path through the example hands back nothing, and does anything similar happen in your code?",
            MicroExample(
                code='def find_name(people, wanted):\n    for person in people:\n        if person == wanted:\n            return person\n\nresult = find_name(["Ana"], "Bo")\nprint(result)   # None',
                explanation="When the loop ends without a match, the function reaches its end and returns None.",
            ),
        ),
    },
    "generic": {
        "concept": "reading symptoms and tracing execution",
        1: (
            "I cannot pin the problem to one spot yet. Compare what you expected the program to do with what it actually did, step by step.",
            "At which step did the actual behaviour first differ from what you expected?",
        ),
        2: (
            "Most bugs come from a mismatch between what you assume about a value at some line and what it really holds when that line runs.",
            "Which assumption about a variable's value at that step could be wrong?",
        ),
        3: (
            "Add a temporary print of the variables involved just before the first suspicious line, and run again with a tiny input.",
            "What values do you see, and which one is not what you assumed?",
        ),
        4: (
            "Here is a small, unrelated example of printing values on each pass to make behaviour visible.",
            "What would printing the same kind of information show about your own program?",
            MicroExample(
                code='total = 0\nfor n in [2, 4]:\n    total = total + n\n    print("n:", n, "total:", total)',
                explanation="Printing the variables on each pass shows the program's real behaviour so it can be compared with your expectation.",
            ),
        ),
    },
}

FAMILIES = tuple(_T)


def family_concept(family: str) -> str:
    return _T.get(family, _T["generic"])["concept"]


def family_for_category(category: str) -> str:
    return {"syntax": "syntax", "indexing": "indexing", "boundary": "indexing"}.get(category, "generic")


def where_phrase(line: Optional[int]) -> str:
    return f"near line {line}" if line else "in your code"


def build_turn(
    family: str,
    level: int,
    *,
    symptom: str,
    line: Optional[int],
    request_kind: str = "answer",
) -> TutorTurn:
    """Pre-written turn for a family and hint level."""
    block = _T.get(family, _T["generic"])
    level = max(1, min(4, level))
    entry = block[level]
    hint = entry[0].format(where=where_phrase(line))
    question = entry[1]
    if request_kind == "trace":
        hint += " Use the trace table below to work through it by hand."
    example = entry[2] if level == 4 else None
    return TutorTurn(symptom=symptom, hint=hint, question=question, micro_example=example)


def build_ready_turn(symptom: str) -> TutorTurn:
    """Turn used when the learner's reasoning already matches the bug."""
    return TutorTurn(
        symptom=symptom,
        hint="You now have what you need to try an improvement. Edit your code in the Attempt tab and submit it, and think about what output it should give before you run it.",
        question="Before you submit, what output or behaviour do you predict for your revised code?",
    )


def build_resolved_turn(symptom: str, verification_note: str) -> TutorTurn:
    return TutorTurn(
        symptom=symptom,
        hint=verification_note,
        question="In your own words, what was going wrong in your first version, and why does your change address it?",
    )


# ------------------------------------------------------ answer evaluation
_KEYWORDS = {
    "indexing": {"index", "position", "last", "length", "len", "range", "size", "beyond", "exist", "exceed", "outside", "end", "3", "4", "n-1", "i+1", "+ 1", "+1"},
    "syntax": {"colon", "bracket", "parenthes", "quote", "close", "closed", "missing", "end", "header", "expect", "indent", "punctuation"},
    "mutation": {"remove", "skip", "shift", "position", "index", "change", "shorter", "same list", "copy", "iterate", "next"},
    "default_arg": {"once", "shared", "default", "same list", "defined", "persist", "remember", "empty", "call", "previous"},
    "identity": {"==", "equal", "same object", "memory", "identity", "is ", "compare", "operator"},
    "loop": {"condition", "update", "change", "never", "increment", "decrease", "decrement", "stop", "false", "forever", "infinite"},
    "name": {"defined", "assign", "spell", "scope", "inside", "outside", "function", "exist", "created", "before", "visible"},
    "key": {"key", "exact", "capital", "case", "missing", "absent", "space", "spelling"},
    "type": {"string", "str", "int", "number", "text", "convert", "type", "input"},
    "zero_div": {"zero", "empty", "divisor", "len", "0", "no items", "denominator"},
    "attribute": {"none", "return", "nothing", "type", "attribute", "method", "empty"},
    "generic": {"expect", "assume", "value", "variable", "print", "trace", "step", "line"},
}


def heuristic_evaluate(answer: str, family: str) -> AnswerEvaluation:
    """Keyword-based stand-in for the model's answer evaluation (offline mode)."""
    text = answer.lower()
    words = re.findall(r"\w+", text)
    hits = sum(1 for kw in _KEYWORDS.get(family, _KEYWORDS["generic"]) if kw in text)
    if hits >= 2 and len(words) >= 4:
        return AnswerEvaluation("understood", "Answer mentions several relevant ideas (keyword heuristic).", True)
    if hits >= 1:
        return AnswerEvaluation("partial", "Answer touches one relevant idea (keyword heuristic).", False)
    return AnswerEvaluation("off_track", "Answer does not mention the relevant ideas (keyword heuristic).", False)


# ----------------------------------------------------------- exercise bank
_EXERCISES: dict = {
    "indexing": FollowUpExercise(
        title="Count the rising days",
        concept="list positions and loop limits",
        prompt="The function below should count how many days were warmer than the day before. Predict what it does on the very first day, test it with a short list, and explain what you find.",
        starter_code="def count_rises(temps):\n    rises = 0\n    for day in range(len(temps)):\n        if temps[day] > temps[day - 1]:\n            rises += 1\n    return rises",
        success_criteria=(
            "You can say which position is checked on the first pass and why that is surprising.",
            "Your revised version gives 2 for [3, 5, 4, 8].",
            "You can explain why no error was raised even though something was wrong.",
        ),
    ),
    "syntax": FollowUpExercise(
        title="Read the interpreter's mind",
        concept="Python syntax rules",
        prompt="This program does not run at all. Before changing anything, write down what Python expects at the point where it stops, then repair the program so it prints a greeting.",
        starter_code='def greet(name)\n    message = "Hello, " + name\n    return message\n\nprint(greet("Sam"))',
        success_criteria=(
            "You identify the exact point where Python gives up before you edit anything.",
            "Your repaired program prints Hello, Sam.",
        ),
    ),
    "mutation": FollowUpExercise(
        title="Remove the empty names",
        concept="changing a list while looping over it",
        prompt="This code should remove every empty string from the list, but some survive. Trace the list after each pass, explain why, then repair it so the output contains only real names.",
        starter_code='names = ["Ana", "", "", "Bo", ""]\nfor name in names:\n    if name == "":\n        names.remove(name)\nprint(names)',
        success_criteria=(
            "Your trace shows which item the loop skips and why.",
            "The final list is ['Ana', 'Bo'].",
        ),
    ),
    "default_arg": FollowUpExercise(
        title="The shared shopping bag",
        concept="default argument values are created once",
        prompt="Two different customers should each get a fresh bag, but they end up sharing one. Predict the output of the last two lines, run it, and explain the difference.",
        starter_code='def add_to_bag(item, bag=[]):\n    bag.append(item)\n    return bag\n\nprint(add_to_bag("milk"))\nprint(add_to_bag("eggs"))',
        success_criteria=(
            "You predict the second output before running the code.",
            "Your repaired version prints ['milk'] and then ['eggs'].",
        ),
    ),
    "identity": FollowUpExercise(
        title="The password check",
        concept="equality versus identity",
        prompt="This check sometimes rejects the correct word. Test it with input typed at the keyboard and with a hard-coded string, compare the results, and explain the difference.",
        starter_code='word = input("Password: ")\nif word is "open":\n    print("Welcome")\nelse:\n    print("Denied")',
        success_criteria=(
            "You can say what the is operator compares.",
            "Typing open gives Welcome after your repair.",
        ),
    ),
    "loop": FollowUpExercise(
        title="The countdown that never ends",
        concept="loop conditions must eventually become false",
        prompt="This countdown should print 5 down to 1 and stop. Trace three passes by hand, then explain why it does not stop.",
        starter_code="count = 5\nwhile count > 0:\n    print(count)\nprint(\"liftoff\")",
        success_criteria=(
            "Your trace shows the value of count on each pass.",
            "Your repaired version prints 5 4 3 2 1 and then liftoff.",
        ),
    ),
    "name": FollowUpExercise(
        title="Where did the total go?",
        concept="variable names and scope",
        prompt="The last line crashes. Say which lines can see the variable and which cannot, then repair the program so it prints the total.",
        starter_code="def add_prices(prices):\n    grand_total = sum(prices)\n    return grand_total\n\nadd_prices([2, 3])\nprint(grand_total)",
        success_criteria=(
            "You explain where the variable exists and where it does not.",
            "Your repaired program prints 5.",
        ),
    ),
    "key": FollowUpExercise(
        title="The missing menu item",
        concept="dictionary keys and lookups",
        prompt="Ordering Tea crashes the program. List the exact keys stored, compare them with the key asked for, and make the program handle a missing item politely.",
        starter_code='menu = {"tea": 2, "cake": 4}\nitem = "Tea"\nprint(menu[item])',
        success_criteria=(
            "You identify exactly why the lookup fails.",
            "The program prints a friendly message when an item is unknown.",
        ),
    ),
    "type": FollowUpExercise(
        title="Adding a birthday",
        concept="data types and operators",
        prompt="This program should print the age next year but crashes. Print the type of each value, explain what you see, then repair it.",
        starter_code='age = input("Age: ")\nprint("Next year you will be", age + 1)',
        success_criteria=(
            "You state the type of age and why.",
            "Entering 12 prints Next year you will be 13.",
        ),
    ),
    "zero_div": FollowUpExercise(
        title="Average of nothing",
        concept="safe division",
        prompt="Calling this with an empty list crashes. Explain exactly why, then decide what the function should do for an empty list and implement it.",
        starter_code="def average(values):\n    return sum(values) / len(values)\n\nprint(average([]))",
        success_criteria=(
            "You name the value that is zero.",
            "average([4, 6]) still returns 5.0 after your repair.",
        ),
    ),
    "attribute": FollowUpExercise(
        title="The search that finds nothing",
        concept="objects, attributes and None",
        prompt="Searching for a missing name crashes on the last line. Trace what the function hands back, then repair the program so it behaves sensibly when nothing is found.",
        starter_code='def find(names, wanted):\n    for name in names:\n        if name == wanted:\n            return name\n\nresult = find(["Ana"], "Bo")\nprint(result.upper())',
        success_criteria=(
            "You explain where the None comes from.",
            "The program prints a friendly message for a missing name.",
        ),
    ),
    "generic": FollowUpExercise(
        title="Trace before you fix",
        concept="reading symptoms and tracing execution",
        prompt="This function should return the largest number but sometimes does not. Trace it by hand on [3, 9, 2] and on [-4, -2, -8], write down every variable after each pass, and explain what you notice.",
        starter_code="def largest(values):\n    best = 0\n    for v in values:\n        if v > best:\n            best = v\n    return best",
        success_criteria=(
            "You complete a trace table for both inputs.",
            "Your repaired function returns -2 for [-4, -2, -8].",
        ),
    ),
}


def build_exercise(family: str) -> FollowUpExercise:
    return _EXERCISES.get(family, _EXERCISES["generic"])
