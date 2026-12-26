from lunarlearn.data.synthetic.utils import _check_counts, _check_options, _get_rng



def make_synthetic_qa(
    n_samples=2000,
    n_people_range=(2, 4),
    max_count=9,
    entities=("apples", "bananas", "coins"),
    names=("Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace", "Heidi"),
    tasks=("who_more", "who_less", "difference", "total", "compare_yesno"),
    shuffle=True,
    random_state=None,
):
    """
    Template-based QA without huge datasets.
    Output: list of dicts: {"context", "question", "answer"} (strings)

    Tasks:
      - who_more: "Who has more apples?"
      - who_less: "Who has fewer bananas?"
      - difference: "How many more apples does Alice have than Bob?"
      - total: "How many apples do they have in total?"
      - compare_yesno: "Does Alice have more apples than Bob?"

    Every question has one correct answer. In who_more and who_less only one person has the extreme
    number, and difference asks about the person who has more, so the answer is never negative. With
    one person, difference and compare_yesno compare this person with themselves: "0" and "no".
    random_state=None uses backend.SEED, and the global generator is not changed.

    Raises:
        ValueError: If n_samples < 1, n_people_range is not within 1 to len(names), max_count < 0, a
            task is unknown, or max_count=0 makes everybody equal in a "who" question.
    """
    _check_counts(n_samples=n_samples)
    _check_counts(max_count=max_count, minimum=0)
    _check_options("tasks", tasks, ("who_more", "who_less", "difference", "total", "compare_yesno"))
    if not 1 <= n_people_range[0] <= n_people_range[1] <= len(names):
        raise ValueError(f"n_people_range must be within 1 to {len(names)}, the number of names, got {n_people_range}")
    if max_count == 0 and n_people_range[1] > 1 and {"who_more", "who_less"} & set(tasks):
        raise ValueError("max_count must be >= 1 for who_more and who_less, got 0: everybody would have 0")

    rng = _get_rng(random_state)

    def pick_unique(k):
        idx = rng.choice(len(names), size=(k,), replace=False)
        return [names[int(i)] for i in idx.tolist()]

    samples = []

    for _ in range(n_samples):
        n_people = int(rng.randint(int(n_people_range[0]), int(n_people_range[1]) + 1))
        people = pick_unique(n_people)

        item = entities[int(rng.randint(0, len(entities)))]
        counts = {p: int(rng.randint(0, max_count + 1)) for p in people}

        task = tasks[int(rng.randint(0, len(tasks)))]

        # "Who has more" has one answer only if one person has the extreme number: draw until it is so
        if task in ("who_more", "who_less"):
            extreme = max if task == "who_more" else min
            while list(counts.values()).count(extreme(counts.values())) > 1:
                counts = {p: int(rng.randint(0, max_count + 1)) for p in people}

        # Build context
        # Example: "Alice has 3 apples. Bob has 2 apples."
        facts = [f"{p} has {counts[p]} {item}." for p in people]
        context = " ".join(facts)

        # The two people to compare. A single person is compared with themselves.
        a, b = (people[0], people[1]) if n_people > 1 else (people[0], people[0])

        if task == "who_more":
            question = f"Who has more {item}?"
            winner = max(people, key=lambda p: counts[p])
            answer = winner

        elif task == "who_less":
            question = f"Who has fewer {item}?"
            loser = min(people, key=lambda p: counts[p])
            answer = loser

        elif task == "difference":
            # "How many more" makes sense only for the person who has more
            if counts[a] < counts[b]:
                a, b = b, a
            question = f"How many more {item} does {a} have than {b}?"
            diff = counts[a] - counts[b]
            answer = str(diff)

        elif task == "total":
            question = f"How many {item} do they have in total?"
            total = sum(counts[p] for p in people)
            answer = str(total)

        else:  # compare_yesno
            question = f"Does {a} have more {item} than {b}?"
            answer = "yes" if counts[a] > counts[b] else "no"

        samples.append({"context": context, "question": question, "answer": answer})

    if shuffle:
        # shuffle python list deterministically using rng permutation
        perm = rng.permutation(len(samples)).tolist()
        samples = [samples[i] for i in perm]

    return samples
