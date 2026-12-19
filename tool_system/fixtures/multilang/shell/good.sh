#!/usr/bin/env bash
# Fixture: a function, a loop and a variable.
count() {
    local n=0
    for item in "$@"; do
        n=$((n + 1))
    done
    echo "$n"
}

count a b c
