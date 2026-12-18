"""Independent, bounded checks for unambiguous contracts in the pinned MBPP bank."""

import ast
import math

VERSION = 1


def reference(task, args):
    if not args:
        return None
    x = args[0]
    if len(args) == 1 and type(x) is int and abs(x) <= 10000:
        if task == 605:
            return x >= 2 and all(x % d for d in range(2, math.isqrt(x) + 1))
        if task == 608 and 0 <= x <= 30:
            bells = [1]
            for n in range(x):
                bells.append(sum(math.comb(n, k) * bells[k] for k in range(n + 1)))
            return bells[-1]
        if task == 634 and x >= 0:
            return sum((2 * k) ** 4 for k in range(1, x + 1))
        if task == 681 and x >= 2:
            return next(i for i in range(2, x + 1) if x % i == 0)
        if task == 692 and x >= 0:
            value = 1
            for k in range(2, x + 1):
                value = value * k % 100
            return value
    if len(args) == 1 and type(x) is str:
        if task == 624:
            return x.upper()
        if task == 678:
            return x.replace(" ", "")
    if len(args) == 1 and type(x) is list and all(type(t) is int for t in x):
        if task == 625 and x:
            return [x[-1], *x[1:-1], x[0]] if len(x) > 1 else x
        if task == 632:
            return sorted(x, key=lambda v: v == 0)
        if task == 665 and x:
            return x[1:] + x[:1]
        if task == 697:
            return sum(v % 2 == 0 for v in x)
    if (
        task == 666
        and len(args) == 2
        and isinstance(x, str)
        and isinstance(args[1], str)
        and len(args[1]) == 1
    ):
        return x.count(args[1])
    if task == 672 and len(args) == 3 and all(type(v) is int for v in args):
        return max(args)
    if (
        task == 687
        and len(args) == 2
        and all(type(v) is int for v in args)
        and any(args)
    ):
        return math.gcd(*args)
    return None


def verdict(task, test):
    check = ast.parse(test).body[0].test
    result = reference(task, [ast.literal_eval(node) for node in check.left.args])
    if result is None:
        return None
    expected = ast.literal_eval(check.comparators[0])
    return dict(
        value=repr(result), valid=type(result) is type(expected) and expected == result
    )
