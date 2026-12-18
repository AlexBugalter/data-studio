"""Trusted input generators. All candidate code is executed inside a fresh WASI store."""

import json
import math
import random
import sys
import tempfile
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hypothesis import HealthCheck, Phase, find, settings
from hypothesis import strategies as st
from hypothesis.errors import NoSuchExample

from studio import python_rules


def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def prime_factor(n):
    d = 2
    while d * d <= n:
        if n % d == 0:
            n //= d
        else:
            d += 1
    return n


def contracts():
    result = {}

    def add(task, fn, *args):
        result[task] = (st.tuples(*args), fn)

    small = st.integers(-20, 20)
    natural = st.integers(1, 30)
    zero = st.integers(0, 30)
    positive = st.integers(2, 100)
    text = st.text(alphabet="abcXYZ09 ", max_size=10)
    word = st.text(alphabet="abcd", min_size=1, max_size=9)
    nums = st.lists(small, min_size=1, max_size=8)
    counted = nums.map(lambda xs: (xs, len(xs)))
    for task, domain in {
        605: (small,),
        608: (st.integers(1, 9),),
        624: (text,),
        625: (nums,),
        632: (nums,),
        634: (natural,),
        665: (nums,),
        666: (text, st.sampled_from(["a", "X", "0"])),
        672: (small, small, small),
        678: (text,),
        681: (positive,),
        687: (natural, natural),
        692: (zero,),
        697: (nums,),
    }.items():
        add(task, lambda *args, key=task: python_rules.reference(key, args), *domain)
    add(17, lambda x: 4 * x, natural)
    add(18, lambda s, t: "".join(c for c in s if c not in t), word, word)
    add(24, lambda n: int(str(n), 2), natural.map(lambda n: int(bin(n)[2:])))
    add(
        27,
        lambda xs: ["".join(c for c in x if not c.isdigit()) for x in xs],
        st.lists(text, min_size=1, max_size=5),
    )
    add(
        30,
        lambda s: sum(s[i] == s[j] for i in range(len(s)) for j in range(i, len(s))),
        word,
    )
    add(32, prime_factor, positive)
    add(33, lambda n: int(bin(n)[2:]), natural)
    for key in (41, 629):
        add(key, lambda xs: [x for x in xs if x % 2 == 0], nums)
    add(45, lambda xs: math.gcd(*xs), st.lists(natural, min_size=2, max_size=8))
    add(557, str.swapcase, word)
    add(565, list, text)
    add(566, lambda x: sum(map(int, str(x))), st.integers(0, 10000))
    add(577, lambda x: math.factorial(x) % 10, zero)
    add(600, lambda x: x % 2 == 0, small)
    add(641, lambda x: x * (7 * x - 5) // 2, natural)
    for key in (654, 882):
        add(key, lambda a, b: 2 * (a + b), natural, natural)
    add(664, lambda n: sum(range(2, n + 1, 2)) / (n // 2), natural.map(lambda i: 2 * i))
    add(716, lambda n: 4 * n, natural)
    add(724, lambda x, y: sum(map(int, str(x**y))), natural, natural)
    add(741, lambda s: len(set(s)) == 1, word)
    add(768, lambda n: n.bit_count() % 2 == 1, natural)
    add(770, lambda n: sum(i**4 for i in range(1, 2 * n, 2)), natural)
    add(781, lambda n: "Odd" if math.isqrt(n) ** 2 == n else "Even", natural)
    add(
        782,
        lambda a: sum(
            sum(a[i:j]) for i in range(len(a)) for j in range(i + 1, len(a) + 1, 2)
        ),
        nums,
    )
    add(789, lambda n, s: n * s, st.integers(3, 20), natural)
    add(
        796,
        lambda d: sum(d.values()),
        st.dictionaries(word, small, min_size=1, max_size=6),
    )
    add(798, sum, nums)
    add(824, lambda a: [x for x in a if x % 2], nums)
    add(837, lambda n: sum(i**3 for i in range(1, 2 * n, 2)), natural)
    add(847, list, nums)
    add(852, lambda a: [x for x in a if x >= 0], nums)
    add(853, lambda x: sum(i for i in range(1, x + 1, 2) if x % i == 0), positive)
    add(855, lambda x: x.bit_count() % 2 == 0, natural)
    add(865, lambda a, k: [x * k for x in a], nums, small)
    add(870, lambda a: sum(x for x in a if x > 0), nums)
    add(871, lambda a, b: len(a) == len(b) and b in a + a, word, word)
    add(873, fib, st.integers(1, 12))
    add(876, math.lcm, natural, natural)
    add(877, lambda s: "".join(sorted(s)), word)
    add(887, lambda n: n % 2 == 1, small)
    add(891, lambda a, b: len(str(a)) == len(str(b)), natural, natural)
    add(919, math.prod, nums)
    add(924, max, small, small)
    add(925, math.prod, nums.map(tuple))
    add(929, lambda t, x: t.count(x), nums.map(tuple), small)
    add(931, lambda n: sum(i**3 for i in range(1, n + 1)), natural)
    add(935, lambda n: sum(i * i for i in range(1, n + 1)), natural)
    add(940, sorted, nums)
    add(945, set, nums.map(tuple))
    add(955, lambda n: sum(x for x in range(1, n) if n % x == 0) > n, positive)
    add(957, lambda n: (n & -n).bit_length(), natural)
    add(970, min, small, small)
    result[734] = (
        counted,
        lambda a, n: sum(
            math.prod(a[i:j]) for i in range(n) for j in range(i + 1, n + 1)
        ),
    )
    result[804] = (counted, lambda a, n: math.prod(a) % 2 == 0)
    result[559] = (
        counted,
        lambda a, n: max(sum(a[i:j]) for i in range(n) for j in range(i + 1, n + 1)),
    )
    return result


def probe(runtime, case, domain, expected, budget):
    observed = {}
    failures = []

    def failed(args):
        y = expected(*args)
        test = (
            "assert "
            + case["function"]
            + "("
            + ", ".join(map(repr, args))
            + ") == "
            + repr(y)
        )
        if test not in observed:
            if len(observed) >= budget * 3:
                raise StopIteration
            status = runtime.test(case["code"], case["setup"], test)
            observed[test] = status
            if status[0] != "passed":
                failures.append(test)
        return observed[test][0] != "passed"

    chosen = None
    try:
        minimal = find(
            domain,
            failed,
            random=random.Random(1729 + case["task"]),
            settings=settings(
                max_examples=budget,
                database=None,
                deadline=None,
                phases=(Phase.generate, Phase.shrink),
                suppress_health_check=list(HealthCheck),
            ),
        )
        chosen = (
            "assert "
            + case["function"]
            + "("
            + ", ".join(map(repr, minimal))
            + ") == "
            + repr(expected(*minimal))
        )
    except NoSuchExample:
        pass
    except StopIteration:
        chosen = min(failures, key=len) if failures else None
    return dict(
        count=len(observed),
        failed=len(failures),
        first=failures[0] if failures else None,
        example=chosen,
        error=observed.get(chosen),
        tests=list(observed),
    )


if __name__ == "__main__":
    from studio.python_wasi import Runtime

    domains = contracts()
    with tempfile.TemporaryDirectory() as tmp:
        runtime = Runtime(tmp)
        for case in json.load(sys.stdin):
            print(
                json.dumps(
                    probe(runtime, case, *domains[case["task"]], case["budget"])
                ),
                flush=True,
            )
