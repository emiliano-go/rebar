"""Fixture: a class, a function and an entry point."""


class Basket:
    def __init__(self):
        self.items = []

    def add(self, item):
        self.items.append(item)
        return len(self.items)


def total(values):
    return sum(values)


if __name__ == "__main__":
    print(total([1, 2, 3]))
